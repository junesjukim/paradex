import inspect
import os
import time
import glob
import subprocess
from threading import Event
import numpy as np
import chime
chime.theme('pokemon')

from paradex.io.camera_system.remote_camera_controller import remote_camera_controller
from paradex.io.camera_system.signal_generator import UTGE900
from paradex.io.camera_system.timestamp_monitor import TimestampMonitor
from paradex.io.robot_controller import get_arm, get_hand
from paradex.io.tactile import HumanTactileRecorder
from paradex.utils.path import shared_dir
from paradex.retargetor.state import HandStateExtractor
from paradex.retargetor.unimanual import Retargetor
from paradex.calibration.utils import save_current_camparam, save_current_C2R
from paradex.utils.system import network_info


_VIVE_MAX_LINEAR_SPEED_M_S = 0.70
_VIVE_MAX_ANGULAR_SPEED_DEG_S = 240.0
_VIVE_POSITION_MARGIN_M = 0.003
_VIVE_ROTATION_MARGIN_DEG = 1.5
_VIVE_MAX_COMMAND_DT_S = 0.05


# Arm controller names that all share the OpenArm kinematic family. They differ
# only in which hardware/URDF revision ``get_arm`` builds; every retargeting
# frame (DEVICE2WRIST / DEVICE2GLOBAL) is registered under the family name.
_OPENARM_ARM_NAMES = ("openarm", "openarm_v10")

_SESSION_EVENT_KEYS = ("save", "stop", "exit")


def _normalize_optional_name(name):
    if name is not None and isinstance(name, str) and name.strip().lower() in ("", "none", "null"):
        return None
    return name


def _arm_family(arm_name):
    """Collapse a concrete arm controller name onto its retargeting family.

    ``openarm`` and ``openarm_v10`` are two builds of the same robot, so both
    retarget through the ``openarm`` coordinate frames. Every other name is
    returned unchanged.
    """
    if arm_name is None:
        return None
    if arm_name in _OPENARM_ARM_NAMES or str(arm_name).startswith("openarm"):
        return "openarm"
    return arm_name


class _AnyEvent:
    """Read/write fan-out over several ``threading.Event``-like objects.

    ``is_set()`` is an OR across every member, so a session driven by both the
    keyboard and an external episode manager reacts to whichever fires first.
    ``set()`` / ``clear()`` fan out to all of them so the caller can reset the
    whole group through one handle.
    """

    def __init__(self, events):
        self._events = tuple(events)

    def is_set(self):
        return any(event.is_set() for event in self._events)

    def set(self):
        for event in self._events:
            event.set()

    def clear(self):
        for event in self._events:
            event.clear()


def _normalize_session_events(events):
    """Fill in the ``save``/``stop``/``exit`` keys an external driver omitted.

    ``teleop`` indexes all three unconditionally, so a partial mapping — a GUI
    bridge that only publishes ``exit``, say — would otherwise kill the loop
    with a bare ``KeyError``. Missing keys become fresh events that are never
    set, i.e. that control simply is not offered.
    """
    return {
        key: (events[key] if key in events else Event())
        for key in _SESSION_EVENT_KEYS
    }


def _merge_session_events(primary, secondary):
    """Union two ``{"save"/"stop"/"exit": Event}`` maps into one.

    Keys absent from both are left out, so a caller that passed a partial
    ``session_events`` keeps whatever behaviour it had before.
    """
    merged = {}
    for key in _SESSION_EVENT_KEYS:
        members = [
            source[key]
            for source in (primary, secondary)
            if source is not None and key in source
        ]
        if not members:
            continue
        merged[key] = members[0] if len(members) == 1 else _AnyEvent(members)
    return merged


def _resolve_session_control(controller):
    """Adapt an external episode manager onto the teleop loop's own machinery.

    The object is duck-typed rather than imported so that
    ``paradex.dataset_acqusition.episode`` (and the Lichtblick bridge behind it)
    can land independently. It must supply at least one of:

    * ``events`` attribute / ``get_events()`` returning a mapping with any of
      ``save`` / ``stop`` / ``exit`` -> objects exposing ``is_set()``. These are
      merged into ``session_events``.
    * ``poll`` / ``update`` / ``__call__`` taking either no argument or the
      ``CaptureSession``. It is invoked once per teleop tick through the same
      guarded path as ``loop_callback``.

    Returns
    -------
    (events, poll) : (dict or None, callable or None)
    """
    events = getattr(controller, "events", None)
    if events is None and hasattr(controller, "get_events"):
        events = controller.get_events()
    if events is not None and not hasattr(events, "__getitem__"):
        raise TypeError(
            "episode_manager.events must be a mapping of "
            f"{list(_SESSION_EVENT_KEYS)} to threading.Event-like objects, got "
            f"{type(events).__name__}."
        )

    poll = None
    for attribute in ("poll", "update"):
        candidate = getattr(controller, attribute, None)
        if callable(candidate):
            poll = candidate
            break
    if poll is None and callable(controller):
        poll = controller

    if events is None and poll is None:
        raise TypeError(
            "episode_manager/session_control must expose an 'events' mapping "
            "(or get_events()) and/or a poll()/update()/__call__ hook; "
            f"{type(controller).__name__} has neither. This is the seam for "
            "paradex.dataset_acqusition.episode (episode/session state unit) "
            "and paradex.io.teleop.lichtblick_bridge (GUI unit)."
        )

    if poll is not None:
        poll = _bind_zero_or_one_arg(poll)
    return events, poll


def _bind_zero_or_one_arg(func):
    """Return ``f(session)`` regardless of whether ``func`` takes the session.

    The arity is resolved once, up front, instead of per tick.
    """
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func
    positional = [
        parameter
        for parameter in parameters.values()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default is parameter.empty
    ]
    takes_var_positional = any(
        parameter.kind is parameter.VAR_POSITIONAL
        for parameter in parameters.values()
    )
    if positional or takes_var_positional:
        return func
    return lambda _session: func()


def _chain_loop_callbacks(*callbacks):
    """Compose the user callback and the episode-manager poll into one hook."""
    active = [callback for callback in callbacks if callback is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def _chained(session):
        for callback in active:
            callback(session)

    return _chained


class _PoseCommandLimiter:
    def __init__(self, initial_pose, timestamp):
        self.last_sent_pose = np.asarray(initial_pose, dtype=float).copy()
        self.last_raw_pose = self.last_sent_pose.copy()
        self.last_sample_time = float(timestamp)
        self.rejected_count = 0

    def filter(self, candidate_pose, timestamp):
        candidate_pose = np.asarray(candidate_pose, dtype=float)
        timestamp = float(timestamp)
        dt = min(
            max(timestamp - self.last_sample_time, 0.0),
            _VIVE_MAX_COMMAND_DT_S,
        )
        self.last_sample_time = timestamp

        translation_delta = np.linalg.norm(
            candidate_pose[:3, 3] - self.last_raw_pose[:3, 3]
        )
        relative_rotation = (
            self.last_raw_pose[:3, :3].T @ candidate_pose[:3, :3]
        )
        cosine = np.clip(
            (np.trace(relative_rotation) - 1.0) / 2.0,
            -1.0,
            1.0,
        )
        rotation_delta_deg = np.degrees(np.arccos(cosine))

        translation_limit = (
            _VIVE_MAX_LINEAR_SPEED_M_S * dt + _VIVE_POSITION_MARGIN_M
        )
        rotation_limit_deg = (
            _VIVE_MAX_ANGULAR_SPEED_DEG_S * dt
            + _VIVE_ROTATION_MARGIN_DEG
        )
        accepted = (
            np.isfinite(candidate_pose).all()
            and translation_delta <= translation_limit
            and rotation_delta_deg <= rotation_limit_deg
        )
        if accepted:
            filtered_pose = self.last_sent_pose.copy()
            filtered_pose[:3, 3] += (
                candidate_pose[:3, 3] - self.last_raw_pose[:3, 3]
            )
            filtered_pose[:3, :3] = (
                self.last_sent_pose[:3, :3] @ relative_rotation
            )
            self.last_sent_pose = filtered_pose
            self.rejected_count = 0
        else:
            filtered_pose = None
            self.rejected_count += 1

        self.last_raw_pose = candidate_pose.copy()
        return filtered_pose, translation_delta, rotation_delta_deg


class CaptureSession():
    def __init__(
        self,
        camera=False,
        arm=None,
        hand=None,
        hand_left=None,
        hand_right=None,
        teleop=None,
        tactile=False,
        ip=False,
        hand_side="right",
        events=None,
        realsense=False,
        arm_kwargs=None,
        hand_kwargs=None,
        camera_pc_list=None,
        camera_rig=None,
        controllers=None,
        timestamp=True,
        hand_scale=1.0,
        human_tactile=False,
        human_tactile_port="/dev/ttyUSB0",
        human_tactile_baud_rate=115200,
        human_tactile_reset_wait=2.0,
        human_tactile_plot_realtime=False,
        human_tactile_plot_refresh_interval=0.02,
        human_tactile_plot_max_samples=200,
    ):
        """Build the requested devices.

        Parameters
        ----------
        camera_rig : object or None
            Optional secondary camera rig (e.g. the ZED/RealSense teleop rig)
            satisfying the repo device contract: ``start(save_path)``, ``stop()``,
            ``end()``, ``get_data()``, ``is_error()``. It runs *alongside* the
            FLIR ``remote_camera_controller`` path, never instead of it: the rig
            is armed before the UTG trigger fires and torn down after the FLIR
            cameras. When ``None`` the session behaves exactly as before.
        controllers : dict or None
            Pre-built device objects that bypass the ``get_arm``/``get_hand``
            factories and the teleop receiver import. Recognised keys: ``arm``,
            ``arm_left``, ``arm_right``, ``hand``, ``hand_left``, ``hand_right``,
            ``teleop_device``. Used by simulation and tests so a session can run
            without hardware; ``teleop=`` still selects the retargeting frames
            and the VIVE pose limiter.
        """
        arm = _normalize_optional_name(arm)
        hand = _normalize_optional_name(hand)
        hand_left = _normalize_optional_name(hand_left)
        hand_right = _normalize_optional_name(hand_right)

        controllers = {} if controllers is None else dict(controllers)
        unknown_controllers = set(controllers) - {
            "arm", "arm_left", "arm_right",
            "hand", "hand_left", "hand_right",
            "teleop_device",
        }
        if unknown_controllers:
            raise ValueError(
                f"Unknown controllers keys: {sorted(unknown_controllers)}"
            )

        if teleop == "vive" and hand_side not in ("right", "bimanual"):
            raise ValueError(
                "VIVE teleop supports --hand-side right or bimanual."
            )

        if realsense:
            from paradex.io.camera_system.realsense_controller import realsense_controller
            self.realsense = realsense_controller()
        else:
            self.realsense = None
        
        if arm is None and hand is None and hand_left is None and hand_right is None and teleop is not None:
            raise ValueError("Teleop device requires at least one of arm or hand to be specified.")
        
        if camera:
            self.camera = remote_camera_controller(name="dataset_acquisition", pc_list=camera_pc_list)
            self.sync_generator = UTGE900(**network_info["signal_generator"]["param"])
            self.timestamp_monitor = (
                TimestampMonitor(**network_info["timestamp"]["param"])
                if timestamp
                else None
            )
        else:
            self.camera = None
            self.timestamp_monitor = None
            self.sync_generator = None

        self.camera_rig = camera_rig


        if hand_side not in ["right", "left", "bimanual"]:
            raise ValueError("Not supported hand side")

        self.events = events
        self.teleop_name = teleop

        if hand_side == "right":
            self.hand_side = "Right"
            self.hand_side_opposite = "Left"
        elif hand_side == "left":
            self.hand_side = "Left"
            self.hand_side_opposite = "Right"
        else:
            self.hand_side = "Bimanual"

        self.arm = None
        self.arm_left = None
        self.arm_right = None
        self.arm_name = None
        if arm is not None:
            arm_kwargs = {} if arm_kwargs is None else dict(arm_kwargs)
            self.arm_name = arm
            if self.hand_side == "Bimanual":
                left_kwargs = arm_kwargs.pop("left", arm_kwargs.copy())
                right_kwargs = arm_kwargs.pop("right", arm_kwargs.copy())
                left_kwargs.setdefault("namespace", "left")
                right_kwargs.setdefault("namespace", "right")
                self.arm_right = self._build_arm(arm, controllers, "arm_right", right_kwargs)
                self.arm_left = self._build_arm(arm, controllers, "arm_left", left_kwargs)
            else:
                self.arm = self._build_arm(arm, controllers, "arm", arm_kwargs)

        self.hand = None
        self.hand_left = None
        self.hand_right = None
        self.hand_name = None
        self.hand_name_left = None
        self.hand_name_right = None
        hand_kwargs = {} if hand_kwargs is None else dict(hand_kwargs)

        if controllers.keys() & {"hand", "hand_left", "hand_right"}:
            # Injected hands bypass get_hand entirely, but the *names* still
            # select the retargeting maps, so mirror how the factory branches
            # assign them (bimanual sets the per-side names, unimanual sets the
            # shared one).
            self.hand = controllers.get("hand")
            self.hand_left = controllers.get("hand_left")
            self.hand_right = controllers.get("hand_right")
            if self.hand_side == "Bimanual":
                self.hand_name_left = hand_left if hand_left is not None else hand
                self.hand_name_right = hand_right if hand_right is not None else hand
            else:
                self.hand_name = hand
        elif self.hand_side == "Bimanual":
            left_name = hand_left if hand_left is not None else hand
            right_name = hand_right if hand_right is not None else hand
            shared_hand_kwargs = {
                key: value
                for key, value in hand_kwargs.items()
                if key not in ("left", "right")
            }
            left_hand_kwargs = {
                **shared_hand_kwargs,
                **hand_kwargs.get("left", {}),
            }
            right_hand_kwargs = {
                **shared_hand_kwargs,
                **hand_kwargs.get("right", {}),
            }
            if left_name is not None:
                self.hand_name_left = left_name
                self.hand_left = get_hand(
                    hand_name=left_name,
                    tactile=tactile,
                    ip=ip,
                    hand_side="left",
                    **left_hand_kwargs,
                )
            if right_name is not None:
                self.hand_name_right = right_name
                self.hand_right = get_hand(
                    hand_name=right_name,
                    tactile=tactile,
                    ip=ip,
                    hand_side="right",
                    **right_hand_kwargs,
                )
        else:
            if hand is not None:
                self.hand_name = hand
                self.hand = get_hand(
                    hand_name=hand,
                    tactile=tactile,
                    ip=ip,
                    hand_side=self.hand_side.lower(),
                    **hand_kwargs,
                )

        

            
        self.retargetor = None
        self.state_extractor = None
        if teleop is not None:
            if "teleop_device" in controllers:
                self.teleop_device = controllers["teleop_device"]
            elif teleop == "xsens":
                from paradex.io.teleop.xsens.receiver import XSensReceiver
                self.teleop_device = XSensReceiver(**network_info["xsens"]["param"])
            elif teleop == "vive":
                from paradex.io.teleop.vive.receiver import ViveManusROSReceiver
                self.teleop_device = ViveManusROSReceiver(hand_side=hand_side)
            else:
                raise ValueError(f"Unsupported teleop device: {teleop}")

            # elif teleop == "occulus":
            #     from paradex.io.teleop.oculus.receiver import OculusReceiver
            #     self.teleop_device = OculusReceiver()

            # Every arm — OpenArm included — retargets through the same
            # Retargetor. OpenArm used to be skipped here, which left
            # self.retargetor undefined and made teleop() raise AttributeError.
            retarget_arm_name = _arm_family(arm)
            try:
                self.retargetor = Retargetor(
                    arm_name=retarget_arm_name,
                    hand_name=hand,
                    hand_side=self.hand_side,
                    hand_name_left=self.hand_name_left,
                    hand_name_right=self.hand_name_right,
                    hand_scale=hand_scale,
                    teleop_name=teleop,
                )
            except (ValueError, KeyError) as exc:
                wrist_prefix = (
                    f"{retarget_arm_name}_vive"
                    if teleop == "vive"
                    else str(retarget_arm_name)
                )
                raise RuntimeError(
                    f"Cannot build a Retargetor for arm={arm!r} "
                    f"(retargeting family {retarget_arm_name!r}), "
                    f"hand={hand!r}, hand_side={self.hand_side!r}, "
                    f"teleop={teleop!r}: {exc!r}. "
                    "The retargeting frames for this arm/hand are not "
                    "registered yet: paradex.retargetor.unimanual.Retargetor "
                    f"must accept arm_name={retarget_arm_name!r} and "
                    "paradex.transforms.coordinate must define "
                    f"DEVICE2GLOBAL[{retarget_arm_name!r}] plus "
                    f"DEVICE2WRIST['{wrist_prefix}_Left'] / "
                    f"DEVICE2WRIST['{wrist_prefix}_Right'] "
                    "(coordinate/retargeting unit)."
                ) from exc
            self.state_extractor = HandStateExtractor()

        else:
            self.teleop_device = None

        self.human_tactile = None
        if human_tactile:
            self.human_tactile = HumanTactileRecorder(
                port=human_tactile_port,
                baud_rate=human_tactile_baud_rate,
                reset_wait=human_tactile_reset_wait,
                plot_realtime=human_tactile_plot_realtime,
                plot_refresh_interval=human_tactile_plot_refresh_interval,
                plot_max_samples=human_tactile_plot_max_samples,
            )
            self.human_tactile.connect()
            
        self.save_path = None
        self._camera_capture_started = False
        self._timestamp_monitor_started = False
        self._sync_generator_started = False
        self._camera_rig_started = False

    @staticmethod
    def _build_arm(arm_name, controllers, controller_key, kwargs):
        """Resolve one arm controller, preferring an injected instance.

        ``get_arm`` returns ``None`` for names it does not know, which used to
        surface much later as an ``AttributeError`` on ``self.arm.move``. Turn
        that into an actionable failure at construction time instead.
        """
        if controller_key in controllers:
            return controllers[controller_key]
        controller = get_arm(arm_name, **kwargs)
        if controller is None:
            raise RuntimeError(
                f"get_arm({arm_name!r}) returned None: no controller is "
                "registered for that arm in "
                "paradex/io/robot_controller/__init__.py (arm controller "
                f"unit). Known names there today: 'xarm', 'xarm_ik', "
                f"'openarm'. Pass controllers={{'{controller_key}': <obj>}} to "
                "inject a controller instead."
            )
        return controller

    def _start_camera_rig(self, save_path):
        """Arm the optional secondary camera rig before the sync trigger."""
        if self.camera_rig is None:
            return
        self.camera_rig.start(
            os.path.join(shared_dir, save_path, "raw", "camera_rig")
        )
        self._camera_rig_started = True

    def _stop_camera_rig(self):
        """Stop the optional camera rig; safe to call when it never started."""
        if self.camera_rig is None or not self._camera_rig_started:
            return
        try:
            self.camera_rig.stop()
        finally:
            self._camera_rig_started = False

    def start(self, save_path): # Start recording on all sensors
        print("Starting new capture session, saving to:", save_path)
        self.save_path = save_path
        os.makedirs(os.path.join(shared_dir, save_path, "raw"), exist_ok=True)

        if self.human_tactile is not None:
            self.human_tactile.start(os.path.join(shared_dir, save_path, "raw", "human_tactile"))
        
        if self.arm is not None:
            self.arm.start(os.path.join(shared_dir, save_path, "raw", "arm"))
        if self.arm_left is not None:
            self.arm_left.start(os.path.join(shared_dir, save_path, "raw", "arm_left"))
        if self.arm_right is not None:
            self.arm_right.start(os.path.join(shared_dir, save_path, "raw", "arm_right"))
        
        if self.hand is not None:
            self.hand.start(os.path.join(shared_dir, save_path, "raw", "hand"))
        if self.hand_left is not None:
            self.hand_left.start(os.path.join(shared_dir, save_path, "raw", "hand_left"))
        if self.hand_right is not None:
            self.hand_right.start(os.path.join(shared_dir, save_path, "raw", "hand_right"))
            
        if self.teleop_device is not None:
            self.teleop_device.start(os.path.join(shared_dir, save_path, "raw", "teleop"))
            self.state_hist = []
            self.state_time = []

        # The optional camera rig is another trigger consumer, so it is armed
        # before the UTG generator fires and torn down after the FLIR cameras
        # (reverse of start order). When camera_rig is None every statement
        # below reduces to the pre-existing FLIR-only path.
        try:
            self._start_camera_rig(save_path)

            if self.camera is not None:
                try:
                    # Preserve the original Paradex synchronization contract:
                    # every camera is configured, armed and acquiring before the
                    # first UTG edge is emitted.
                    self.camera.start("video", True, os.path.join(save_path, "raw"))
                    self._camera_capture_started = True
                    if self.timestamp_monitor is not None:
                        self.timestamp_monitor.start(os.path.join(shared_dir, save_path, "raw", "timestamps"))
                        self._timestamp_monitor_started = True
                    self.sync_generator.start(fps=30)
                    self._sync_generator_started = True
                    self.camera.validate(timeout=10.0)
                except Exception:
                    try:
                        # Freeze the shared frame boundary before tearing down any
                        # receiver. Direct Aravis streams do not need trigger
                        # pulses for EOS/finalization.
                        if self._sync_generator_started:
                            self.sync_generator.stop()
                            self._sync_generator_started = False
                        try:
                            if self._timestamp_monitor_started and self.timestamp_monitor is not None:
                                self.timestamp_monitor.stop()
                                self._timestamp_monitor_started = False
                        finally:
                            if self._camera_capture_started:
                                self.camera.stop()
                    finally:
                        self._camera_capture_started = False
                    raise
        except Exception:
            self._stop_camera_rig()
            raise

        if self.realsense is not None:
            self.realsense.start(
                save_path=os.path.join(shared_dir, save_path, "depth_cam"),
                fps=30,
                use_depth=True,
            )
        
        
    def stop(self):
        if self.arm is not None:
            self.arm.stop()
        if self.arm_left is not None:
            self.arm_left.stop()
        if self.arm_right is not None:
            self.arm_right.stop()
            
        if self.hand is not None:
            self.hand.stop()
        if self.hand_left is not None:
            self.hand_left.stop()
        if self.hand_right is not None:
            self.hand_right.stop()

        if self.human_tactile is not None:
            self.human_tactile.stop()
                
        if self.teleop_device is not None:
            self.teleop_device.stop()
            os.makedirs(os.path.join(shared_dir, self.save_path, "raw", "state"), exist_ok=True)
            np.save(os.path.join(shared_dir, self.save_path, "raw", "state", "state_hist.npy"), np.array(self.state_hist))
            np.save(os.path.join(shared_dir, self.save_path, "raw", "state", "state_time.npy"), np.array(self.state_time))

        try:
            if self.camera is not None:
                try:
                    if self._camera_capture_started:
                        print("Stopping camera and saving calibration data...")
                        # UTG is the shared clock. Stop it first so every camera
                        # sees the same final trigger edge. The old aravissrc path
                        # needed pulses during teardown; the direct Aravis/appsrc
                        # backend does not.
                        if self._sync_generator_started:
                            self.sync_generator.stop()
                            self._sync_generator_started = False
                        try:
                            if self._timestamp_monitor_started and self.timestamp_monitor is not None:
                                self.timestamp_monitor.stop()
                                self._timestamp_monitor_started = False
                        finally:
                            self.camera.stop()
                            self._camera_capture_started = False
                        print("Camera stopped.")

                        save_current_camparam(os.path.join(shared_dir, self.save_path))
                        if self.arm is not None or self.arm_left is not None or self.arm_right is not None:
                            if self.arm_name == "xarm":
                                save_current_C2R(os.path.join(shared_dir, self.save_path))
                            elif _arm_family(self.arm_name) == "openarm":
                                save_current_C2R(os.path.join(shared_dir, self.save_path), arm="openarm")
                finally:
                    if self._sync_generator_started:
                        self.sync_generator.stop()
                        self._sync_generator_started = False
        finally:
            # Reverse of start order: the rig was armed before the FLIR
            # cameras, so it is released after them.
            self._stop_camera_rig()

        if self.realsense is not None:
            self.realsense.stop()
        self.save_path = None

    def end(self):
        if self.arm is not None:
            self.arm.end()
        if self.arm_left is not None:
            self.arm_left.end()
        if self.arm_right is not None:
            self.arm_right.end()
        
        if self.hand is not None:
            self.hand.end()
        if self.hand_left is not None:
            self.hand_left.end()
        if self.hand_right is not None:
            self.hand_right.end()
        if self.teleop_device is not None:
            self.teleop_device.end()
        
        try:
            if self.camera is not None:
                self.camera.end()
                if self.timestamp_monitor is not None:
                    self.timestamp_monitor.end()
                self.sync_generator.end()
        finally:
            if self.camera_rig is not None:
                self.camera_rig.end()
        if self.realsense is not None:
            self.realsense.end()
        if self.human_tactile is not None:
            self.human_tactile.close()
    
    def teleop(
        self,
        session_events=None,
        state_policy="gesture_control",
        loop_callback=None,
        bimanual_state_provider=None,
        episode_manager=None,
        session_control=None,
        loop_hz=None,
    ):
        """Run the blocking retarget loop until the operator stops or exits.

        Parameters
        ----------
        episode_manager, session_control : object or None
            Aliases for the same optional external driver (episode/session
            state unit, Lichtblick GUI bridge). Its ``events`` mapping is merged
            into ``session_events`` and its ``poll``/``update``/``__call__`` hook
            is chained onto ``loop_callback``, so external start/pause/resume/
            success/fail/discard rides the *existing* control machinery rather
            than a parallel one. See :func:`_resolve_session_control`.
        loop_hz : float or None
            ``None`` (default) keeps the historical unconditional, additive
            ``time.sleep(0.01)`` at the bottom of the loop — real rate lands
            around 80-95 Hz because the tick's own work adds to the sleep. Set a
            number to switch to ``perf_counter`` deadline pacing that subtracts
            the tick's work and holds the requested rate. This never touches the
            arm command path: no filtering, smoothing, interpolation or scaling
            is added either way.

        Returns
        -------
        str
            ``"start"``, ``"stop"`` or ``"exit"``.
        """
        if self.teleop_device is None:
            raise ValueError("No teleop device initialized.")
        if state_policy not in ["gesture_control", "keyboard_control"]:
            raise ValueError(f"Unknown state_policy: {state_policy}")
        if bimanual_state_provider is not None and self.hand_side != "Bimanual":
            raise ValueError("bimanual_state_provider requires hand_side='bimanual'.")
        if episode_manager is not None and session_control is not None:
            raise ValueError(
                "episode_manager= and session_control= are aliases; pass only one."
            )
        if loop_hz is not None and not (np.isfinite(loop_hz) and loop_hz > 0.0):
            raise ValueError(f"loop_hz must be a positive finite number, got {loop_hz}")
        if self.retargetor is None:
            raise ValueError(
                "No retargetor initialized. Build the session with teleop= set."
            )

        if session_events is None:
            session_events = self.events

        controller = episode_manager if episode_manager is not None else session_control
        if controller is not None:
            control_events, control_poll = _resolve_session_control(controller)
            if control_events is not None:
                control_events = _normalize_session_events(control_events)
                session_events = (
                    control_events
                    if session_events is None
                    else _merge_session_events(session_events, control_events)
                )
            loop_callback = _chain_loop_callbacks(loop_callback, control_poll)

        # A raising loop_callback used to be dropped for the rest of the
        # session, which silently kills the GUI control channel. Keep calling it
        # and rate-limit the complaint instead.
        loop_callback_failures = [0]

        def run_loop_callback():
            if loop_callback is None:
                return
            try:
                loop_callback(self)
            except Exception as exc:
                loop_callback_failures[0] += 1
                count = loop_callback_failures[0]
                if count == 1 or count % 100 == 0:
                    print(f"teleop loop_callback failed ({count}x): {exc!r}")

        loop_period = None if loop_hz is None else 1.0 / float(loop_hz)
        next_deadline = time.perf_counter()

        def pace():
            nonlocal next_deadline
            if loop_period is None:
                time.sleep(0.01)
                return
            next_deadline += loop_period
            remaining = next_deadline - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
            else:
                # Fell behind: drop the backlog instead of sprinting to catch up.
                next_deadline = time.perf_counter()

        chime.warning(sync=True)
        exit_counter = 0
        stop_counter = 0

        if self.hand_side == "Bimanual":
            if self.arm_left is not None and self.arm_right is not None:
                home_pose = {
                    "Left": self.arm_left.get_data()["position"],
                    "Right": self.arm_right.get_data()["position"],
                }
            else:
                home_pose = {"Left": np.eye(4), "Right": np.eye(4)}
        else:
            home_pose = self.arm.get_data()["position"] if self.arm is not None else np.eye(4)

        self.retargetor.start(home_pose)
        vive_arm_limiters = {}
        if getattr(self, "teleop_name", None) == "vive":
            limiter_start_time = time.monotonic()
            if self.hand_side == "Bimanual":
                vive_arm_limiters = {
                    side: _PoseCommandLimiter(
                        home_pose[side],
                        limiter_start_time,
                    )
                    for side in ("Left", "Right")
                }
            elif self.arm is not None:
                vive_arm_limiters[self.hand_side] = _PoseCommandLimiter(
                    home_pose,
                    limiter_start_time,
                )

        def move_arm_if_safe(side, arm_controller, wrist_pose):
            if arm_controller is None:
                return
            limiter = vive_arm_limiters.get(side)
            if limiter is None:
                arm_controller.move(wrist_pose.copy())
                return

            filtered_pose, translation_delta, rotation_delta_deg = limiter.filter(
                wrist_pose,
                time.monotonic(),
            )
            if filtered_pose is not None:
                arm_controller.move(filtered_pose)
            elif limiter.rejected_count == 1 or limiter.rejected_count % 100 == 0:
                print(
                    f"Rejected {side} VIVE arm command: "
                    f"translation={translation_delta * 1000.0:.1f} mm, "
                    f"rotation={rotation_delta_deg:.1f} deg"
                )

        while True:
            if session_events is not None and session_events["exit"].is_set():
                chime.success(sync=True)
                return "exit"

            data = self.teleop_device.get_data()

            
            if self.hand_side != "Bimanual":
                if data[self.hand_side] is None:
                    print("No data from teleop device...")
                    if session_events is not None:
                        if self.save_path is None and session_events["save"].is_set():
                            return "start"
                        if self.save_path is not None and session_events["stop"].is_set():
                            chime.info(sync=True)
                            return "stop"
                    pace()
                    continue

                if hasattr(self.teleop_device, "get_state"):
                    state = self.teleop_device.get_state()
                    if state is None:
                        pace()
                        continue
                else:
                    state = self.state_extractor.get_state(
                        data[self.hand_side_opposite]
                    )

                if self.save_path is not None:
                    self.state_hist.append(state)
                    self.state_time.append(time.time())

                run_loop_callback()

                if state == 0:
                    wrist_pose, hand_action = self.retargetor.get_action(data)
                    if self.hand is not None:
                        self.hand.move(hand_action)

                    move_arm_if_safe(self.hand_side, self.arm, wrist_pose)

                if state == 1:   
                    self.retargetor.stop()
                
                if state == 2:
                    self.retargetor.stop()
                    if state_policy == "gesture_control":
                        stop_counter += 1
                
                elif state_policy == "gesture_control":
                    stop_counter = 0
                    
                if state == 3:
                    if state_policy == "gesture_control":
                        exit_counter += 1
                
                elif state_policy == "gesture_control":
                    exit_counter = 0

                if state_policy == "gesture_control":
                    if exit_counter > 90:
                        chime.success(sync=True)
                        return "exit"
                
                    if stop_counter > 90:
                        chime.info(sync=True)
                        return "stop"

                if session_events is not None:
                    if self.save_path is None and session_events["save"].is_set():
                        return "start"
                    if self.save_path is not None and session_events["stop"].is_set():
                        chime.info(sync=True)
                        return "stop"
            
            else:
                if data["Left"] is None or data["Right"] is None:
                    print("No data from teleop device...")
                    if session_events is not None:
                        if self.save_path is None and session_events["save"].is_set():
                            return "start"
                        if self.save_path is not None and session_events["stop"].is_set():
                            chime.info(sync=True)
                            return "stop"
                    pace()
                    continue

                state = 0 if bimanual_state_provider is None else bimanual_state_provider()
                if state not in (0, 1):
                    raise ValueError(f"Bimanual state provider returned invalid state: {state}")

                if self.save_path is not None:
                    self.state_hist.append(state)
                    self.state_time.append(time.time())

                run_loop_callback()

                if state == 0:
                    wrist_pose_left, wrist_pose_right, hand_action_left, hand_action_right = self.retargetor.get_action(data)

                    move_arm_if_safe("Left", self.arm_left, wrist_pose_left)
                    move_arm_if_safe("Right", self.arm_right, wrist_pose_right)
                    if self.hand_left is not None and hand_action_left is not None:
                        self.hand_left.move(hand_action_left)
                    if self.hand_right is not None and hand_action_right is not None:
                        self.hand_right.move(hand_action_right)
                else:
                    self.retargetor.stop()

                if session_events is not None:
                    if self.save_path is None and session_events["save"].is_set():
                        return "start"
                    if self.save_path is not None and session_events["stop"].is_set():
                        chime.info(sync=True)
                        return "stop"

            # else:
            #     if data is None:
            #         continue
            #     if self.hand_left is not None:
            #         wrist_pose, hand_action_left, hand_action_right = self.retargetor.get_action(data)
                    
                    
            #         self.hand_left.move(hand_action_left)
            #     if self.events["save"].is_set():
            #         return "saving"
            #     if self.events["stop"].is_set():
            #         return "stop"
            #     if self.events["exit"].is_set():
            #         return "exit"
            pace()


    def move(self, action_dict):
        if "arm" in action_dict and self.arm is not None:
            self.arm.move(action_dict["arm"])
        if "hand" in action_dict and self.hand is not None:
            self.hand.move(action_dict["hand"])
