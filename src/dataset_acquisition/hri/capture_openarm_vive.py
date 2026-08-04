"""Operator entry point: OpenArm (7+7) teleoperation from VIVE trackers + Manus gloves.

Modelled on ``capture_robot.py`` (the xArm/Inspire entry point) and driven by the
same ``CaptureSession`` lifecycle. Two things differ:

* ``--sim`` swaps the hardware controllers for a MuJoCo model of the OpenArm, so
  the whole path — synthetic VIVE/Manus stream, retargetor, VIVE pose limiter,
  episode recording — can be rehearsed on a dev box with no ROS and no robot.
* The blocking ``input()`` prompt from ``capture_robot.py`` is opt-in
  (``--prompt-paired-episode``); a GUI-driven session must never block on stdin.

Nothing here filters, smooths, interpolates or rescales the arm command path.
The smoothness of the VIVE path comes from the unclamped body-frame rotation
delta in ``Retargetor``, the 1:1 translation delta, the re-anchoring clutch in
``Retargetor.stop()`` and the binary accept/reject ``_PoseCommandLimiter``.
Those four properties are load-bearing — do not add a filter to this path.

Run ``--help`` for flags; ``docs/openarm_vive_teleop.md`` is the runbook.
"""

import argparse
import atexit
import importlib
import json
import os
import time
from threading import Event

import numpy as np

from paradex.dataset_acqusition.capture import CaptureSession
from paradex.utils.file_io import find_latest_index
from paradex.utils.keyboard_listener import listen_keyboard
from paradex.utils.path import shared_dir

DEFAULT_OPENARM_URDF = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/urdf/"
    "robot/v10_complete_mujoco.urdf"
)

# Arm joints in command order, and the actuated hand joints per side.
ARM_JOINTS = {
    side: [f"openarm_{side}_joint{index}" for index in range(1, 8)]
    for side in ("left", "right")
}
HAND_JOINTS = {
    side: [
        f"{side}_hand_{name}_joint"
        for name in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
    ]
    for side in ("left", "right")
}
# Retarget frame: {side}_hand_base_link, xyz (0, 0, 0.0555) rpy (0, 0, +-pi/2)
# inside openarm_{side}_link7.
WRIST_BODY = {side: f"{side}_hand_base_link" for side in ("left", "right")}
# Home/ready pose: zeros except joint4 = 1.57 and joint5 = +-1.57.
HOME_QPOS = {
    "left": np.array([0.0, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0]),
    "right": np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0, 0.0]),
}

_FINGER_CHAINS = {
    "thumb": ("thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip"),
    **{
        finger: (
            f"{finger}_metacarpal",
            f"{finger}_proximal",
            f"{finger}_intermediate",
            f"{finger}_distal",
            f"{finger}_tip",
        )
        for finger in ("index", "middle", "ring", "pinky")
    },
}


# --------------------------------------------------------------------------- #
# Optional units that land in parallel. Imported lazily so this script and its
# tests stand alone; when one is missing the error names it instead of blowing
# up later with an AttributeError.
# --------------------------------------------------------------------------- #

def load_optional(module_path, symbol, unit_description):
    """Import ``symbol`` from ``module_path`` or raise an actionable error."""
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        raise RuntimeError(
            f"{unit_description} is not available: cannot import "
            f"{module_path!r} ({exc}). It has not landed on this branch yet."
        ) from exc
    try:
        return getattr(module, symbol)
    except AttributeError as exc:
        raise RuntimeError(
            f"{unit_description} is not available: {module_path!r} exists but "
            f"does not define {symbol!r}. Expected "
            f"{module_path}.{symbol}; available names: "
            f"{sorted(n for n in vars(module) if not n.startswith('_'))}."
        ) from exc


def load_openarm_model_constants():
    """Prefer the shared OpenArm model module's joint names and home pose.

    ``paradex.robot.openarm.model`` (URDF/model unit) is the single source of
    truth for joint ordering once it merges. Until then the module-level
    constants in this file are used, and they are asserted to agree with it in
    the tests, so the switch-over is a no-op.

    Returns ``(arm_joints, hand_joints, home_qpos, source)``.
    """
    try:
        module = importlib.import_module("paradex.robot.openarm.model")
    except ImportError:
        return ARM_JOINTS, HAND_JOINTS, HOME_QPOS, "capture_openarm_vive (local)"

    actuated = list(getattr(module, "ACTUATED_JOINTS", ()))
    if not actuated:
        return ARM_JOINTS, HAND_JOINTS, HOME_QPOS, "capture_openarm_vive (local)"

    arm_joints = {
        side: [name for name in actuated if name.startswith(f"openarm_{side}_joint")]
        for side in ("left", "right")
    }
    hand_joints = {
        side: [
            name
            for name in actuated
            if name.startswith(f"{side}_hand_") and name in set(HAND_JOINTS[side])
        ]
        for side in ("left", "right")
    }
    for side in ("left", "right"):
        if len(arm_joints[side]) != 7 or len(hand_joints[side]) != 6:
            return ARM_JOINTS, HAND_JOINTS, HOME_QPOS, "capture_openarm_vive (local)"

    home = HOME_QPOS
    home_fn = getattr(module, "home_pose", None)
    if callable(home_fn):
        try:
            pose = home_fn()
            home = {
                side: np.array([float(pose[name]) for name in arm_joints[side]])
                for side in ("left", "right")
            }
        except Exception:
            home = HOME_QPOS
    return arm_joints, hand_joints, home, "paradex.robot.openarm.model"


def build_camera_rig():
    """Build unit 12's ZED/RealSense teleop rig (2x ZED 2i, ZED Mini, 2x D405)."""
    factory = load_optional(
        "paradex.io.camera_system.teleop_rig",
        "TeleopCameraRig",
        "The teleop camera rig (--camera-rig)",
    )
    return factory()


def build_lichtblick_bridge(events, capture_root, name):
    """Build unit 8's Lichtblick GUI bridge as a teleop episode manager."""
    factory = load_optional(
        "paradex.io.teleop.lichtblick_bridge",
        "LichtblickBridge",
        "The Lichtblick GUI bridge (--lichtblick)",
    )
    return factory(events=events, capture_root=capture_root, name=name)


# --------------------------------------------------------------------------- #
# --sim: MuJoCo stand-in for the OpenArm hardware.
#
# These are fakes owned by this script, used only when --sim is passed. They
# never run on hardware and they never touch the command path maths: the sim arm
# receives exactly the pose CaptureSession decided to send.
# --------------------------------------------------------------------------- #

class OpenArmMujocoSim:
    """Shared MuJoCo state for both arms, with damped-least-squares wrist IK."""

    def __init__(self, urdf_path=DEFAULT_OPENARM_URDF, damping=0.08, max_step=0.08,
                 iterations=6):
        import mujoco  # local import: only --sim needs it

        self._mujoco = mujoco
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"OpenArm URDF not found: {urdf_path}")
        self.urdf_path = urdf_path
        self.model = mujoco.MjModel.from_xml_path(urdf_path)
        self.data = mujoco.MjData(self.model)
        self.damping = float(damping)
        self.max_step = float(max_step)
        self.iterations = int(iterations)

        arm_joints, hand_joints, home_qpos, source = load_openarm_model_constants()
        self.joint_source = source
        self.home_qpos = home_qpos
        # MuJoCo joint order is not URDF document order: always resolve by name.
        self.arm_qpos = {
            side: np.array([self._qpos_address(joint) for joint in joints])
            for side, joints in arm_joints.items()
        }
        self.arm_dof = {
            side: np.array([self._dof_address(joint) for joint in joints])
            for side, joints in arm_joints.items()
        }
        self.hand_qpos = {
            side: np.array([self._qpos_address(joint) for joint in joints])
            for side, joints in hand_joints.items()
        }
        self.wrist_body = {
            side: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            for side, body in WRIST_BODY.items()
        }
        for side, body_id in self.wrist_body.items():
            if body_id < 0:
                raise RuntimeError(f"Body {WRIST_BODY[side]!r} missing from {urdf_path}")
        self.reset_home()

    def _joint_id(self, joint_name):
        joint_id = self._mujoco.mj_name2id(
            self.model, self._mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        if joint_id < 0:
            raise RuntimeError(f"Joint {joint_name!r} missing from {self.urdf_path}")
        return joint_id

    def _qpos_address(self, joint_name):
        return int(self.model.jnt_qposadr[self._joint_id(joint_name)])

    def _dof_address(self, joint_name):
        return int(self.model.jnt_dofadr[self._joint_id(joint_name)])

    def reset_home(self):
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        for side, home in self.home_qpos.items():
            self.data.qpos[self.arm_qpos[side]] = home
        self._mujoco.mj_forward(self.model, self.data)

    def prepare_offscreen_rendering(self, width=1280, height=960):
        """Make the URDF renderable: bigger offscreen buffer and a lit scene.

        A URDF carries no lights and no ``<visual><global offwidth>``, so MuJoCo
        caps the offscreen buffer at 640x480 and renders a near-black
        silhouette. Both must be fixed *before* a ``mujoco.Renderer`` is built.
        """
        self.model.vis.global_.offwidth = int(width)
        self.model.vis.global_.offheight = int(height)
        self.model.vis.headlight.ambient[:] = 0.55
        self.model.vis.headlight.diffuse[:] = 0.75
        self.model.vis.headlight.specular[:] = 0.15
        return int(width), int(height)

    def wrist_pose(self, side):
        """World pose of ``{side}_hand_base_link`` as a 4x4."""
        body_id = self.wrist_body[side]
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body_id].reshape(3, 3).copy()
        pose[:3, 3] = self.data.xpos[body_id].copy()
        return pose

    def solve_to(self, side, target_pose):
        """Move ``side``'s arm joints toward ``target_pose`` (world 4x4).

        Damped least squares on the 7 arm DOFs only; the other side and the
        hands are untouched. Returns the achieved wrist pose.
        """
        target_pose = np.asarray(target_pose, dtype=float)
        if target_pose.shape != (4, 4) or not np.isfinite(target_pose).all():
            raise ValueError(f"Invalid target pose for {side}: {target_pose!r}")

        mujoco = self._mujoco
        dof = self.arm_dof[side]
        qpos = self.arm_qpos[side]
        body_id = self.wrist_body[side]
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye6 = np.eye(6)

        for _ in range(self.iterations):
            mujoco.mj_forward(self.model, self.data)
            current = self.wrist_pose(side)
            position_error = target_pose[:3, 3] - current[:3, 3]
            rotation_error = _rotation_vector(target_pose[:3, :3] @ current[:3, :3].T)
            error = np.concatenate([position_error, rotation_error])
            if np.linalg.norm(error) < 1e-6:
                break

            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, body_id)
            jacobian = np.vstack([jacp[:, dof], jacr[:, dof]])
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + (self.damping ** 2) * eye6, error
            )
            norm = np.linalg.norm(delta)
            if norm > self.max_step:
                delta *= self.max_step / norm
            self.data.qpos[qpos] += delta

        mujoco.mj_forward(self.model, self.data)
        return self.wrist_pose(side)

    def set_hand(self, side, values):
        values = np.asarray(values, dtype=float).ravel()
        addresses = self.hand_qpos[side]
        count = min(len(values), len(addresses))
        self.data.qpos[addresses[:count]] = values[:count]
        self._mujoco.mj_forward(self.model, self.data)


def _rotation_vector(matrix):
    """Axis-angle vector of a rotation matrix, without a scipy round-trip cost."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(matrix).as_rotvec()


class _Recorder:
    """Common start/stop/end recording behaviour for the sim controllers."""

    def __init__(self):
        self.save_path = None
        self._log = None

    def _fields(self):
        raise NotImplementedError

    def start(self, save_path):
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        self._log = {name: [] for name in self._fields()}

    def stop(self):
        log, save_path = self._log, self.save_path
        self._log, self.save_path = None, None
        if log is None or save_path is None:
            return
        os.makedirs(save_path, exist_ok=True)
        for name, values in log.items():
            array = (
                np.stack(values, axis=0)
                if values
                else np.zeros((0,), dtype=np.float64)
            )
            np.save(os.path.join(save_path, f"{name}.npy"), array)

    def end(self):
        if self._log is not None:
            self.stop()


class SimArmController(_Recorder):
    """Arm-controller contract backed by :class:`OpenArmMujocoSim`."""

    def __init__(self, sim, side):
        super().__init__()
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.sim = sim
        self.side = side
        self.move_count = 0

    def _fields(self):
        return ("time", "position", "action", "qpos")

    def get_data(self):
        return {
            "position": self.sim.wrist_pose(self.side),
            "qpos": self.sim.data.qpos[self.sim.arm_qpos[self.side]].copy(),
            "time": time.time(),
        }

    def move(self, pose):
        self.move_count += 1
        achieved = self.sim.solve_to(self.side, pose)
        if self._log is not None:
            self._log["time"].append(np.float64(time.time()))
            self._log["position"].append(achieved)
            self._log["action"].append(np.asarray(pose, dtype=float).copy())
            self._log["qpos"].append(
                self.sim.data.qpos[self.sim.arm_qpos[self.side]].copy()
            )

    def is_error(self):
        return False


class SimHandController(_Recorder):
    """Hand-controller contract backed by :class:`OpenArmMujocoSim`."""

    def __init__(self, sim, side):
        super().__init__()
        self.sim = sim
        self.side = side
        self.move_count = 0

    def _fields(self):
        return ("time", "action", "qpos")

    def get_data(self):
        return {
            "qpos": self.sim.data.qpos[self.sim.hand_qpos[self.side]].copy(),
            "time": time.time(),
        }

    def move(self, action):
        self.move_count += 1
        action = np.asarray(action, dtype=float).ravel()
        self.sim.set_hand(self.side, action)
        if self._log is not None:
            self._log["time"].append(np.float64(time.time()))
            self._log["action"].append(action.copy())
            self._log["qpos"].append(
                self.sim.data.qpos[self.sim.hand_qpos[self.side]].copy()
            )

    def is_error(self):
        return False


class SyntheticViveManusStream:
    """A scripted operator: a smooth VIVE wrist trajectory plus Manus frames.

    Satisfies the teleop-device contract consumed by ``CaptureSession.teleop``
    (``get_data`` / ``get_state`` / ``start`` / ``stop`` / ``end`` /
    ``is_error``). ``pause_windows`` are ``(start_tick, end_tick)`` ranges where
    ``get_state()`` reports 1, which exercises the re-anchoring clutch.
    """

    def __init__(self, hand_side="bimanual", pause_windows=(), amplitude=0.10,
                 period_ticks=180.0, seed=0):
        self.hand_side = hand_side
        self.pause_windows = tuple(pause_windows)
        self.amplitude = float(amplitude)
        self.period_ticks = float(period_ticks)
        self.tick = 0
        self.save_path = None
        self._rng = np.random.default_rng(seed)

    def _wrist(self, side):
        phase = 2.0 * np.pi * self.tick / self.period_ticks
        sign = 1.0 if side == "Right" else -1.0
        pose = np.eye(4)
        pose[:3, 3] = [
            self.amplitude * np.sin(phase),
            sign * 0.15 + 0.5 * self.amplitude * (1.0 - np.cos(phase)),
            0.6 * self.amplitude * np.sin(2.0 * phase),
        ]
        from scipy.spatial.transform import Rotation

        pose[:3, :3] = Rotation.from_euler(
            "xyz",
            [
                0.45 * np.sin(phase),
                0.30 * np.sin(phase + 0.7),
                sign * 0.60 * np.sin(phase + 1.3),
            ],
        ).as_matrix()
        return pose

    def _frame(self, side):
        wrist = self._wrist(side)
        frame = {"wrist": wrist}
        for joints in _FINGER_CHAINS.values():
            for depth, joint in enumerate(joints):
                joint_pose = np.eye(4)
                joint_pose[:3, 3] = wrist[:3, 3] + np.array([0.02 * (depth + 1), 0.0, 0.0])
                frame[joint] = joint_pose
        return frame

    def _ergonomics(self):
        grip = 0.5 * (1.0 - np.cos(2.0 * np.pi * self.tick / self.period_ticks))
        values = {}
        for finger in ("Pinky", "Ring", "Middle", "Index"):
            for joint in ("MCP", "PIP", "DIP"):
                values[f"{finger}{joint}Stretch"] = grip * 157.7 / 3.0
        values["ThumbMCPStretch"] = grip * 66.6
        values["ThumbMCPSpread"] = grip * 75.0
        return values

    def get_data(self):
        self.tick += 1
        ergonomics = self._ergonomics()
        return {
            "Left": self._frame("Left"),
            "Right": self._frame("Right"),
            "ergonomics": {"Left": ergonomics, "Right": ergonomics},
            "time": time.time(),
        }

    def get_state(self):
        for start, end in self.pause_windows:
            if start <= self.tick < end:
                return 1
        return 0

    def start(self, save_path):
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)

    def stop(self):
        self.save_path = None

    def end(self):
        pass

    def is_error(self):
        return False


def install_sim_openarm_retarget_frames():
    """Register placeholder OpenArm retarget frames when the real ones are absent.

    SIMULATION ONLY. The authoritative ``DEVICE2WRIST['openarm_vive_*']`` /
    ``DEVICE2GLOBAL['openarm']`` entries and the ``Retargetor`` arm-name
    whitelist belong to the coordinate/retargeting unit. This function never
    overwrites an existing entry, so it becomes a no-op the moment that unit
    lands, and it is only ever called from the ``--sim`` path.

    Returns the list of names it had to invent (empty once the real unit lands).
    """
    from paradex.retargetor import unimanual
    from paradex.transforms import coordinate

    installed = []
    # {side}_hand_base_link sits at rpy (0, 0, +-pi/2) inside openarm_{side}_link7.
    half_pi_z = {
        "Left": np.array(
            [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0555], [0.0, 0.0, 0.0, 1.0]]
        ),
        "Right": np.array(
            [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0555], [0.0, 0.0, 0.0, 1.0]]
        ),
    }
    for side, matrix in half_pi_z.items():
        for key in (f"openarm_vive_{side}", f"openarm_{side}"):
            if key not in coordinate.DEVICE2WRIST:
                coordinate.DEVICE2WRIST[key] = matrix
                installed.append(f"DEVICE2WRIST[{key!r}]")
    if "openarm" not in coordinate.DEVICE2GLOBAL:
        coordinate.DEVICE2GLOBAL["openarm"] = np.eye(4)
        installed.append("DEVICE2GLOBAL['openarm']")

    if not getattr(unimanual.Retargetor.__init__, "_sim_openarm_patch", False):
        try:
            unimanual.Retargetor(arm_name="openarm", hand_side="Right")
        except ValueError:
            _widen_retargetor_arm_whitelist(unimanual)
            installed.append("Retargetor(arm_name='openarm')")
    return installed


def _widen_retargetor_arm_whitelist(unimanual):
    """Let ``Retargetor`` accept ``arm_name='openarm'`` — simulation only.

    Builds the retargetor under a whitelisted arm name so the hand-retargetor
    resolution runs untouched, then overwrites the three arm-derived attributes
    with the placeholder OpenArm frames installed above. Everything else about
    the retargetor — the unclamped body-frame rotation delta, the 1:1
    translation delta and the re-anchoring clutch — is left exactly as is.
    """
    from paradex.transforms.coordinate import DEVICE2GLOBAL, DEVICE2WRIST

    original_init = unimanual.Retargetor.__init__

    def patched_init(self, arm_name=None, *args, **kwargs):
        if arm_name != "openarm":
            original_init(self, arm_name, *args, **kwargs)
            return
        original_init(self, "xarm", *args, **kwargs)
        self.arm_name = "openarm"
        prefix = "openarm_vive" if self.teleop_name == "vive" else "openarm"
        if self.hand_side == "Bimanual":
            self.device2wrist = {
                "Left": DEVICE2WRIST[f"{prefix}_Left"].copy(),
                "Right": DEVICE2WRIST[f"{prefix}_Right"].copy(),
            }
        else:
            self.device2wrist = DEVICE2WRIST[f"{prefix}_{self.hand_side}"].copy()
        self.device2global = DEVICE2GLOBAL["openarm"].copy()

    patched_init._sim_openarm_patch = True
    unimanual.Retargetor.__init__ = patched_init


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser():
    parser = argparse.ArgumentParser(
        description="OpenArm bimanual teleoperation from VIVE trackers + Manus gloves.",
    )
    parser.add_argument('--device', choices=['vive', 'xsens'], default='vive')
    parser.add_argument('--hand-side', choices=['right', 'left', 'bimanual'],
                        default='bimanual')
    parser.add_argument('--arm', type=str, default='openarm_v10',
                        help="Arm controller name ('openarm', 'openarm_v10', or "
                             "'none' to disable arm control).")
    parser.add_argument('--hand', choices=['openarm_rh56f1', 'none'],
                        default='openarm_rh56f1',
                        help="Hand controller/retargetor name, or 'none' for arm-only.")

    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument('--camera', dest='camera', action='store_true')
    camera_group.add_argument('--no-camera', dest='camera', action='store_false',
                              help='Disable FLIR cameras, sync generator and '
                                   'timestamp monitor.')
    parser.set_defaults(camera=True)

    rig_group = parser.add_mutually_exclusive_group()
    rig_group.add_argument('--camera-rig', dest='camera_rig', action='store_true',
                           help='Record the ZED/RealSense teleop rig alongside FLIR.')
    rig_group.add_argument('--no-camera-rig', dest='camera_rig', action='store_false')
    parser.set_defaults(camera_rig=True)

    lichtblick_group = parser.add_mutually_exclusive_group()
    lichtblick_group.add_argument('--lichtblick', dest='lichtblick',
                                  action='store_true',
                                  help='Drive episodes from the Lichtblick GUI '
                                       'in addition to the keyboard.')
    lichtblick_group.add_argument('--no-lichtblick', dest='lichtblick',
                                  action='store_false')
    parser.set_defaults(lichtblick=False)

    parser.add_argument('--no-timestamp', dest='timestamp', action='store_false',
                        help='Disable the timestamp monitor connection.')
    parser.set_defaults(timestamp=True)

    parser.add_argument('--capture_root', type=str, default='openarm/vive_teleop')
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--state-policy',
                        choices=['keyboard_control', 'gesture_control'],
                        default='keyboard_control')
    parser.add_argument('--loop-hz', type=float, default=None,
                        help='Opt in to perf_counter loop pacing at this rate. '
                             'Default (unset) keeps the historical additive '
                             'time.sleep(0.01), which lands around 80-95 Hz.')
    parser.add_argument('--hand-scale', dest='hand_scale', type=float, default=1.0)
    parser.add_argument('--prompt-paired-episode', action='store_true',
                        help='Ask on stdin for a paired human episode number '
                             'after each recording. Off by default because it '
                             'blocks a GUI-driven session.')

    parser.add_argument('--sim', action='store_true',
                        help='Drive a MuJoCo OpenArm instead of hardware. No '
                             'ROS, no robot, no cameras.')
    parser.add_argument('--sim-urdf', type=str, default=DEFAULT_OPENARM_URDF)
    parser.add_argument('--dry-run', action='store_true',
                        help='Resolve the configuration, report it, and exit '
                             'without touching any device.')
    return parser


parser = build_parser()


def resolve_plan(args):
    """Turn parsed args into the exact CaptureSession configuration."""
    hand = None if args.hand == 'none' else args.hand
    arm = None if str(args.arm).strip().lower() in ('', 'none', 'null') else args.arm
    camera = args.camera and not args.sim
    camera_rig = args.camera_rig and not args.sim
    return {
        'teleop': args.device,
        'arm': arm,
        'hand': hand,
        'hand_side': args.hand_side,
        'camera': camera,
        'camera_rig': camera_rig,
        'timestamp': args.timestamp and camera,
        'lichtblick': args.lichtblick,
        'state_policy': args.state_policy,
        'loop_hz': args.loop_hz,
        'capture_root': args.capture_root,
        'name': args.name,
        'sim': args.sim,
    }


def build_sim_controllers(args, plan):
    """Build the MuJoCo sim and the controller bundle CaptureSession will use."""
    warnings = install_sim_openarm_retarget_frames()
    if warnings:
        print(
            "[--sim] Using placeholder OpenArm retarget frames owned by the "
            "coordinate/retargeting unit: " + ", ".join(warnings)
        )
    sim = OpenArmMujocoSim(urdf_path=args.sim_urdf)
    stream = SyntheticViveManusStream(hand_side=plan['hand_side'])
    controllers = {'teleop_device': stream}
    if plan['arm'] is not None:
        if plan['hand_side'] == 'bimanual':
            controllers['arm_left'] = SimArmController(sim, 'left')
            controllers['arm_right'] = SimArmController(sim, 'right')
        else:
            controllers['arm'] = SimArmController(sim, plan['hand_side'])
    if plan['hand'] is not None:
        if plan['hand_side'] == 'bimanual':
            controllers['hand_left'] = SimHandController(sim, 'left')
            controllers['hand_right'] = SimHandController(sim, 'right')
        else:
            controllers['hand'] = SimHandController(sim, plan['hand_side'])
    return sim, stream, controllers


def build_session(args, plan, events, controllers=None):
    camera_rig = build_camera_rig() if plan['camera_rig'] else None
    camera_pc_list = None
    if plan['camera']:
        from paradex.utils.system import get_pc_list

        camera_pc_list = get_pc_list()
    return CaptureSession(
        camera=plan['camera'],
        arm=plan['arm'],
        hand=plan['hand'],
        teleop=plan['teleop'],
        hand_side=plan['hand_side'],
        events=events,
        timestamp=plan['timestamp'],
        camera_pc_list=camera_pc_list,
        camera_rig=camera_rig,
        controllers=controllers,
        hand_scale=args.hand_scale,
    )


def next_episode_index(capture_root, name):
    """``find_latest_index`` + 1, tolerating a non-numeric entry in the folder."""
    directory = os.path.join(shared_dir, "capture", capture_root, name)
    try:
        return int(find_latest_index(directory)) + 1
    except ValueError:
        entries = [entry for entry in os.listdir(directory) if entry.isdigit()]
        latest = max((int(entry) for entry in entries), default=-1)
        print(
            f"Non-numeric entries in {directory}; continuing from episode "
            f"{latest + 1}."
        )
        return latest + 1


def main(argv=None):
    args = parser.parse_args(argv)
    plan = resolve_plan(args)

    print("OpenArm VIVE teleoperation")
    for key, value in plan.items():
        print(f"  {key:>14}: {value}")
    if args.sim:
        print("  [--sim] MuJoCo stand-in; no ROS, no robot, no cameras.")
    if args.dry_run:
        print("--dry-run: configuration resolved, exiting without touching devices.")
        return 0

    stop_event, save_event, exit_event = Event(), Event(), Event()
    grasp_yes_event, grasp_no_event = Event(), Event()
    events = {"save": save_event, "stop": stop_event, "exit": exit_event}

    listen_keyboard({
        "c": save_event,
        "q": exit_event,
        "s": stop_event,
        "y": grasp_yes_event,
        "n": grasp_no_event,
    })
    print("Keyboard: c=start episode, s=stop episode, q=exit, "
          "y=grasp success, n=grasp fail")

    controllers = None
    if args.sim:
        _sim, _stream, controllers = build_sim_controllers(args, plan)

    session = build_session(args, plan, events, controllers=controllers)

    episode_manager = None
    if plan['lichtblick']:
        episode_manager = build_lichtblick_bridge(
            events=events, capture_root=plan['capture_root'], name=plan['name']
        )
        close = getattr(episode_manager, "close", None)
        if callable(close):
            atexit.register(close)

    rig_warned = [False]

    def watch_camera_rig(_session):
        rig = _session.camera_rig
        if rig is None or rig_warned[0] or not rig.is_error():
            return
        rig_warned[0] = True
        print("WARNING: the teleop camera rig reports an error; this episode "
              "may be missing ZED/RealSense frames.")

    teleop_kwargs = dict(
        session_events=events,
        state_policy=plan['state_policy'],
        loop_callback=watch_camera_rig,
        episode_manager=episode_manager,
        loop_hz=plan['loop_hz'],
    )

    episode_index = next_episode_index(plan['capture_root'], plan['name'])
    success_count = 0
    fail_count = 0

    try:
        while not exit_event.is_set():
            # Idle phase. The retargetor and the VIVE limiters are rebuilt on
            # every teleop() call, so the multi-second camera-arming gap below
            # is absorbed by a re-anchor rather than a pose jump.
            state = session.teleop(**teleop_kwargs)
            if state == "exit":
                break
            if state != "start":
                continue

            print(f"Preparing episode {episode_index} of {plan['name']}")
            episode_rel = os.path.join(
                "capture", plan['capture_root'], plan['name'], str(episode_index)
            )
            episode_abs = os.path.join(shared_dir, episode_rel)
            session.start(episode_rel)
            print(f"Recording episode {episode_index}")

            state = session.teleop(**teleop_kwargs)
            session.stop()
            print(f"Stopped episode {episode_index}")

            timestamps = os.path.join(episode_abs, "raw", "timestamps", "timestamp.npy")
            if os.path.exists(timestamps):
                print(f"timestamp.npy length: {len(np.load(timestamps))}")

            save_event.clear()
            stop_event.clear()

            result = wait_for_grasp_result(
                grasp_yes_event, grasp_no_event, exit_event
            )
            success_count += result == "y"
            fail_count += result != "y"
            os.makedirs(episode_abs, exist_ok=True)
            with open(os.path.join(episode_abs, "grasp_result.json"), "w") as stream:
                json.dump(
                    {"episode": episode_index, "grasp_success": result == "y"},
                    stream,
                    indent=2,
                )
            grasp_yes_event.clear()
            grasp_no_event.clear()

            if args.prompt_paired_episode:
                paired = int(input(
                    f"Paired human episode number for {plan['name']}: "
                ))
                with open(
                    os.path.join(episode_abs, "paired_human_episode.json"), "w"
                ) as stream:
                    json.dump(
                        {"robot episode": episode_index,
                         "paired human episode": paired},
                        stream,
                        indent=2,
                    )

            print(f"Success {success_count} / Failure {fail_count}")
            print(f"=========== episode {episode_index} done ===========")
            episode_index += 1

            if state == "exit":
                break
    finally:
        print("Exiting teleoperation recording.")
        session.end()
    return 0


def wait_for_grasp_result(yes_event, no_event, exit_event):
    yes_event.clear()
    no_event.clear()
    print("Grasp success? Press y or n, then Enter.")
    while not exit_event.is_set():
        if yes_event.is_set():
            return "y"
        if no_event.is_set():
            return "n"
        time.sleep(0.01)
    return "n"


if __name__ == "__main__":
    raise SystemExit(main())
