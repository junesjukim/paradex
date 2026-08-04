#!/usr/bin/env python3
"""Closed-loop OpenArm (bimanual 7+7 DoF) arm controller.

Satisfies the repo's duck-typed arm-device contract so it drops straight into
``CaptureSession``: ``start(save_path)``, ``stop()``, ``end()``, ``move(action)``,
``get_data() -> {"qpos", "position", "time"}`` and ``is_error()``.

Shape of the thing (mirrors ``xarm_controller_ros.py``)
-------------------------------------------------------
* ``move()`` only writes a setpoint under a lock and returns immediately.  The
  control thread publishes whatever the latest setpoint is (zero-order hold).
  That decoupling is what keeps the teleop loop from blocking on IK or ROS.
* a 100 Hz ``control_loop`` daemon thread and a 135 Hz ``record_loop`` daemon
  thread, both paced with ``perf_counter()`` + ``sleep(period - elapsed)``.
* one shared ``MultiThreadedExecutor`` spun once in a daemon thread.

OpenArm specifics
-----------------
* ``/openarm/arm_controller/joint_trajectory`` takes **all 14 joints in one
  message** (left 1..7 then right 1..7).  So there is exactly one *core* per
  robot; ``OpenArmArmController(side=...)`` instances are thin per-side facades
  onto a shared, reference-counted core.  ``CaptureSession`` builds two arm
  objects in bimanual mode, and this keeps that working while still emitting a
  single 14-joint message per tick.
* ``/openarm/joint_states`` publishes its 16 joints in a scrambled order
  (``head_pitch, head_yaw, r1, r4, l6, l5, l2, l7, l4, r5, l1, r6, r3, l3, r7,
  r2``).  Everything here reorders by ``msg.name``; indexing by position is a
  latent bug waiting for a firmware update.
* ``get_data()["position"]`` is the **real FK wrist pose**, because
  ``Retargetor.start(home_pose)`` anchors the whole teleop mapping on it.
  ``openarm_state_receiver.py`` returns ``np.eye(4)`` there, which is why
  OpenArm teleop does not currently work.
* ``rclpy`` is imported lazily and every ROS call goes through a small
  :class:`RosBackend`, so the controller runs headless under
  :class:`FakeRosBackend` / :class:`MujocoBackend` in tests and renders.
"""

from __future__ import annotations

import os
import time
from threading import Event, Lock, Thread
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from paradex.robot.openarm.kinematics import (
    ARM_JOINT_NAMES,
    ARM_VELOCITY_LIMIT,
    BIMANUAL_ARM_JOINT_NAMES,
    HEAD_JOINT_NAMES,
    READY_ARM_POSE,
    SIDES,
    OpenArmKinematics,
    default_urdf_path,
    normalize_side,
)

ARM_COMMAND_TOPIC = "/openarm/arm_controller/joint_trajectory"
HEAD_COMMAND_TOPIC = "/openarm/head_controller/joint_trajectory"
JOINT_STATE_TOPIC = "/openarm/joint_states"

#: The order ``/openarm/joint_states`` was observed to publish in.  It is only
#: used to *simulate* the real driver in the fake/mujoco backends -- production
#: code must never index by position, see :func:`reorder_joint_state`.
OBSERVED_JOINT_STATE_ORDER: List[str] = [
    "openarm_head_pitch",
    "openarm_head_yaw",
    "openarm_right_joint1",
    "openarm_right_joint4",
    "openarm_left_joint6",
    "openarm_left_joint5",
    "openarm_left_joint2",
    "openarm_left_joint7",
    "openarm_left_joint4",
    "openarm_right_joint5",
    "openarm_left_joint1",
    "openarm_right_joint6",
    "openarm_right_joint3",
    "openarm_left_joint3",
    "openarm_right_joint7",
    "openarm_right_joint2",
]


def reorder_joint_state(names, values, wanted) -> np.ndarray:
    """Pick ``wanted`` out of ``values`` by looking up ``names``.

    Raises ``KeyError`` if a wanted joint is absent, and ``ValueError`` if the
    message is internally inconsistent.  Never falls back to positional
    indexing: the publish order of ``/openarm/joint_states`` is scrambled and
    not contractual.
    """
    names = list(names)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(names) != values.shape[0]:
        raise ValueError(
            f"joint state name/value length mismatch: {len(names)} vs {values.shape[0]}"
        )
    lookup: Dict[str, int] = {}
    for index, name in enumerate(names):
        key = str(name)
        if key in lookup:
            raise ValueError(f"joint state lists {key!r} more than once")
        lookup[key] = index
    missing = [name for name in wanted if name not in lookup]
    if missing:
        raise KeyError(f"joint state is missing joints: {missing}")
    return np.array([values[lookup[name]] for name in wanted], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #


class RosBackend:
    """Minimal transport interface the controller talks to.

    Implementations: :class:`RclpyOpenArmBackend` (real robot),
    :class:`FakeRosBackend` (tests), :class:`MujocoBackend` (headless render).
    """

    def publish_arm(
        self,
        positions: Sequence[float],
        joint_names: Optional[Sequence[str]] = None,
        time_from_start: float = 0.02,
        velocities: Optional[Sequence[float]] = None,
    ) -> None:
        raise NotImplementedError

    def latest_joint_state(self) -> Optional[Dict[str, object]]:
        """``{"name": [...], "position": [...], "velocity", "effort", "time"}``."""
        raise NotImplementedError

    def spin(self) -> None:
        """Start processing messages.  Must be idempotent."""

    def shutdown(self) -> None:
        """Release transport resources.  Must be idempotent."""


class FakeRosBackend(RosBackend):
    """In-memory backend: records commands, optionally echoes them back as state.

    ``echo_alpha`` < 1 models the tracking lag of a real ``JointTrajectory``
    controller, which is exactly the lag that makes seeding IK from the *sensed*
    state a bad idea.
    """

    def __init__(self, echo: bool = False, echo_alpha: float = 1.0, stamp_fn=None):
        self.published: List[Dict[str, object]] = []
        self.spin_called = 0
        self.shutdown_called = 0
        self.echo = bool(echo)
        self.echo_alpha = float(echo_alpha)
        self._stamp_fn = stamp_fn if stamp_fn is not None else time.time
        self._lock = Lock()
        self._state: Optional[Dict[str, object]] = None
        self._echo_q: Optional[np.ndarray] = None

    def publish_arm(self, positions, joint_names=None, time_from_start=0.02, velocities=None):
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        names = list(joint_names) if joint_names is not None else list(BIMANUAL_ARM_JOINT_NAMES)
        record = {
            "positions": positions.copy(),
            "joint_names": names,
            "time_from_start": float(time_from_start),
            "velocities": None if velocities is None else np.asarray(velocities, float).copy(),
            "stamp": self._stamp_fn(),
        }
        with self._lock:
            self.published.append(record)
            if self.echo:
                if self._echo_q is None:
                    self._echo_q = positions.copy()
                else:
                    self._echo_q += self.echo_alpha * (positions - self._echo_q)
                self._set_state_locked(names, self._echo_q.copy())

    def set_joint_state(self, names, positions, velocities=None, effort=None, stamp=None):
        with self._lock:
            self._state = {
                "name": list(names),
                "position": np.asarray(positions, dtype=np.float64).copy(),
                "velocity": None if velocities is None else np.asarray(velocities, float).copy(),
                "effort": None if effort is None else np.asarray(effort, float).copy(),
                "time": self._stamp_fn() if stamp is None else float(stamp),
            }

    def _set_state_locked(self, names, positions):
        by_name = dict(zip(names, np.asarray(positions, dtype=np.float64)))
        scrambled = [n for n in OBSERVED_JOINT_STATE_ORDER]
        values = [float(by_name.get(n, 0.0)) for n in scrambled]
        self._state = {
            "name": scrambled,
            "position": np.asarray(values, dtype=np.float64),
            "velocity": None,
            "effort": None,
            "time": self._stamp_fn(),
        }

    def latest_joint_state(self):
        with self._lock:
            if self._state is None:
                return None
            return {
                "name": list(self._state["name"]),
                "position": np.asarray(self._state["position"], dtype=np.float64).copy(),
                "velocity": self._state["velocity"],
                "effort": self._state["effort"],
                "time": self._state["time"],
            }

    def spin(self):
        self.spin_called += 1

    def shutdown(self):
        self.shutdown_called += 1


class MujocoBackend(RosBackend):
    """Headless MuJoCo backend used by ``tools/openarm/render_openarm_ik.py``.

    Kinematic playback: the published joint command is written straight into
    ``data.qpos`` (optionally through a first-order lag so the render shows a
    realistic tracking delay), then ``mj_forward`` runs so the scene can be
    rendered.  The reported joint state is deliberately emitted in the
    *scrambled* order the real driver uses, so the reordering path is exercised.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        model=None,
        data=None,
        tracking_alpha: float = 1.0,
        scramble: bool = True,
    ):
        import mujoco  # lazy: mujoco is not needed for ROS operation

        self._mujoco = mujoco
        if model is None:
            if model_path is None:
                raise ValueError("MujocoBackend needs model_path or model")
            model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model = model
        self.data = data if data is not None else mujoco.MjData(model)
        self.tracking_alpha = float(tracking_alpha)
        self.scramble = bool(scramble)
        self.lock = Lock()

        self._qpos_adr: Dict[str, int] = {}
        for jid in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if name is not None:
                self._qpos_adr[name] = int(self.model.jnt_qposadr[jid])
        # latest_joint_state() reports head + arms, so both must exist.
        missing = [
            n
            for n in HEAD_JOINT_NAMES + BIMANUAL_ARM_JOINT_NAMES
            if n not in self._qpos_adr
        ]
        if missing:
            raise ValueError(f"MuJoCo model is missing joints: {missing}")
        mujoco.mj_forward(self.model, self.data)

    def set_joint(self, name: str, value: float) -> None:
        with self.lock:
            self.data.qpos[self._qpos_adr[name]] = float(value)

    def qpos(self) -> np.ndarray:
        with self.lock:
            return np.asarray(self.data.qpos, dtype=np.float64).copy()

    def publish_arm(self, positions, joint_names=None, time_from_start=0.02, velocities=None):
        del time_from_start, velocities
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        names = list(joint_names) if joint_names is not None else list(BIMANUAL_ARM_JOINT_NAMES)
        with self.lock:
            for name, value in zip(names, positions):
                adr = self._qpos_adr.get(name)
                if adr is None:
                    continue
                current = float(self.data.qpos[adr])
                self.data.qpos[adr] = current + self.tracking_alpha * (float(value) - current)
            self._mujoco.mj_forward(self.model, self.data)

    def latest_joint_state(self):
        wanted = HEAD_JOINT_NAMES + BIMANUAL_ARM_JOINT_NAMES
        order = OBSERVED_JOINT_STATE_ORDER if self.scramble else wanted
        with self.lock:
            values = [float(self.data.qpos[self._qpos_adr[n]]) for n in order]
        return {
            "name": list(order),
            "position": np.asarray(values, dtype=np.float64),
            "velocity": None,
            "effort": None,
            "time": time.time(),
        }


_shared_executor = None
_shared_executor_thread = None
_shared_executor_lock = Lock()


def _ensure_shared_executor():
    """One MultiThreadedExecutor spun once, shared by every ROS node here."""
    global _shared_executor, _shared_executor_thread
    from rclpy.executors import MultiThreadedExecutor

    with _shared_executor_lock:
        alive = _shared_executor_thread is not None and _shared_executor_thread.is_alive()
        if _shared_executor is None or not alive:
            # A previous rclpy.shutdown() kills spin() without clearing these
            # globals; reusing the dead executor would add nodes that nobody
            # ever spins, so joint states would silently never arrive.
            _shared_executor = MultiThreadedExecutor(num_threads=4)
            _shared_executor_thread = Thread(target=_shared_executor.spin, daemon=True)
            _shared_executor_thread.start()
        return _shared_executor


def _reset_shared_executor():
    """Drop the shared executor, e.g. right before ``rclpy.shutdown()``."""
    global _shared_executor, _shared_executor_thread
    with _shared_executor_lock:
        executor = _shared_executor
        _shared_executor = None
        _shared_executor_thread = None
    if executor is not None:
        try:
            executor.shutdown()
        except Exception:
            pass


class RclpyOpenArmBackend(RosBackend):
    """Real ROS 2 transport.  ``rclpy`` is imported lazily, inside ``__init__``."""

    def __init__(
        self,
        arm_topic: str = ARM_COMMAND_TOPIC,
        state_topic: str = JOINT_STATE_TOPIC,
        node_name: str = "openarm_arm_controller",
        qos_depth: int = 10,
    ):
        try:
            import rclpy
            from sensor_msgs.msg import JointState
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        except ImportError as exc:
            raise RuntimeError(
                "OpenArmArmController needs ROS 2 (rclpy, sensor_msgs, "
                "trajectory_msgs). Source the OpenArm workspace, or pass an "
                "explicit backend= (FakeRosBackend / MujocoBackend)."
            ) from exc

        self._rclpy = rclpy
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint

        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()

        self.node = rclpy.create_node(f"{node_name}_{os.getpid()}")
        self.arm_pub = self.node.create_publisher(JointTrajectory, str(arm_topic), int(qos_depth))
        self.lock = Lock()
        self._state: Optional[Dict[str, object]] = None
        self.sub = self.node.create_subscription(
            JointState, str(state_topic), self._joint_state_cb, int(qos_depth)
        )
        self._executor = None
        self._closed = False

    def _joint_state_cb(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:
            stamp = time.time()
        with self.lock:
            self._state = {
                "name": list(msg.name),
                "position": np.asarray(msg.position, dtype=np.float64),
                "velocity": np.asarray(msg.velocity, dtype=np.float64) if len(msg.velocity) else None,
                "effort": np.asarray(msg.effort, dtype=np.float64) if len(msg.effort) else None,
                "time": stamp,
            }

    def publish_arm(self, positions, joint_names=None, time_from_start=0.02, velocities=None):
        positions = np.asarray(positions, dtype=np.float64).reshape(-1)
        names = list(joint_names) if joint_names is not None else list(BIMANUAL_ARM_JOINT_NAMES)
        msg = self._JointTrajectory()
        msg.joint_names = names
        point = self._JointTrajectoryPoint()
        point.positions = [float(v) for v in positions]
        if velocities is not None:
            point.velocities = [float(v) for v in np.asarray(velocities, dtype=np.float64)]
        # divmod, not int()+round(): a fractional part that rounds up to 1.0
        # would otherwise emit nanosec == 1e9, which violates the Duration
        # invariant and is rejected by some middleware.
        seconds, nanos = divmod(int(round(float(time_from_start) * 1e9)), 1_000_000_000)
        point.time_from_start.sec = int(seconds)
        point.time_from_start.nanosec = int(nanos)
        msg.points.append(point)
        self.arm_pub.publish(msg)

    def latest_joint_state(self):
        with self.lock:
            if self._state is None:
                return None
            state = dict(self._state)
        state["name"] = list(state["name"])
        state["position"] = np.asarray(state["position"], dtype=np.float64).copy()
        return state

    def spin(self):
        if self._executor is None:
            self._executor = _ensure_shared_executor()
            self._executor.add_node(self.node)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            try:
                self._executor.remove_node(self.node)
            except Exception:
                pass
            self._executor = None
        try:
            self.node.destroy_node()
        except Exception:
            pass
        if self._owns_rclpy and self._rclpy.ok():
            # rclpy.shutdown() stops the shared executor's spin thread, so the
            # module-level handle must go with it or the next controller in this
            # process would attach nodes to a dead executor.
            _reset_shared_executor()
            self._rclpy.shutdown()


# --------------------------------------------------------------------------- #
# Shared core
# --------------------------------------------------------------------------- #

_core_registry: Dict[tuple, "_OpenArmArmCore"] = {}
_core_registry_lock = Lock()


def _acquire_core(key, builder) -> "_OpenArmArmCore":
    """Get-or-create a shared core and take a reference to it, atomically.

    The build happens *inside* the registry lock. That costs one URDF parse
    while blocking other constructors, but it is what makes this safe: a
    lookup-then-attach split lets another thread's ``end()`` drop the refcount
    to zero and shut the core down in between, and a build-then-insert split
    lets a losing racer tear down a caller-supplied backend that the winner is
    still using.
    """
    with _core_registry_lock:
        core = _core_registry.get(key)
        if core is not None and not core.exit_event.is_set():
            core._refcount += 1
            return core
        core = builder(key)
        core._refcount = 1
        _core_registry[key] = core
        return core


class _OpenArmArmCore:
    """Owns the 14-joint publisher, the state subscriber and both worker threads.

    Never instantiate directly -- use :class:`OpenArmArmController`.
    """

    def __init__(
        self,
        kinematics: OpenArmKinematics,
        backend: RosBackend,
        fps: float,
        record_fps: float,
        time_from_start: float,
        publish_velocity: bool,
        velocity_scale: float,
        ik_opts: Dict[str, object],
        joint_limit_margin: float,
        posture: Optional[Dict[str, Sequence[float]]] = None,
        registry_key=None,
    ) -> None:
        self.kin = kinematics
        self.backend = backend
        self.fps = float(fps)
        self.save_fps = float(record_fps)
        self.time_from_start = float(time_from_start)
        self.publish_velocity = bool(publish_velocity)
        self.velocity_scale = float(velocity_scale)
        self.ik_opts = dict(ik_opts)
        self.joint_limit_margin = float(joint_limit_margin)
        self._registry_key = registry_key
        self._refcount = 0

        self.lock = Lock()
        # pinocchio Data is not thread-safe and three threads touch it
        # (control -> ik, record -> fk, callers -> snapshot). Lock order is
        # always self.lock then kin_lock, never the reverse.
        self.kin_lock = Lock()
        self.exit_event = Event()
        self.error_event = Event()

        self._limits = {
            side: self.kin.joint_limits(side, margin=self.joint_limit_margin)
            for side in SIDES
        }
        self._vel_step = ARM_VELOCITY_LIMIT * (1.0 / self.fps) * self.velocity_scale

        # Per-side nullspace posture target (the 7-DoF redundancy resolution).
        # None -> OpenArmKinematics falls back to the ready pose.
        self._posture: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        for side, values in (posture or {}).items():
            s = normalize_side(side)
            self._posture[s] = np.asarray(values, dtype=np.float64).reshape(7)

        # Last *published* joint command per side.  This is the IK seed, on
        # purpose: see OpenArmKinematics.ik's seeding contract.
        self._cmd_q = {side: np.clip(READY_ARM_POSE[side], *self._limits[side]) for side in SIDES}
        self._setpoint: Dict[str, Optional[Tuple[str, np.ndarray]]] = {s: None for s in SIDES}
        self._hold_q: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        # Wrist pose corresponding to the current setpoint, computed by the
        # control thread. The record thread reads it instead of running FK, so
        # recording never needs the (contended) kinematics lock.
        self._action_pose: Dict[str, np.ndarray] = {
            s: np.eye(4, dtype=np.float64) for s in SIDES
        }

        self._sensed_q: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._sensed_v: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._sensed_e: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._sensed_time: Optional[float] = None
        self._last_publish_stamps: List[float] = []

        self.stats = {
            "ticks": 0,
            "publishes": 0,
            "ik_solves": 0,
            "ik_failures": 0,
            "ik_iters_sum": 0,
            "ik_iters_max": 0,
            # Residual of the IK solve itself, i.e. how well the joint command
            # realises the requested wrist pose. Independent of thread
            # scheduling, unlike anything measured from outside the loop.
            "ik_pos_err_sum": 0.0,
            "ik_pos_err_max": 0.0,
            "ik_rot_err_sum": 0.0,
            "ik_rot_err_max": 0.0,
            # joints resting on a margin-shrunk limit at the end of an IK solve
            "ik_limit_saturations": 0,
            "limit_clips": 0,
            "velocity_clamps": 0,
            "nan_rejects": 0,
            "state_errors": 0,
            "solve_errors": 0,
            "record_errors": 0,
        }

        self._sessions: Dict[object, Dict[str, object]] = {}
        self._last_error_print = 0.0

        self.backend.spin()
        self._poll_state()

        self.control_thread = Thread(target=self.control_loop, daemon=True)
        self.control_thread.start()
        self.record_thread = Thread(target=self.record_loop, daemon=True)
        self.record_thread.start()

    # -------------------------------------------------------------- #
    # state ingestion
    # -------------------------------------------------------------- #
    def _report_error(self, message: str, period: float = 2.0) -> None:
        """Set the error flag, but do not spam stdout at the control rate."""
        self.error_event.set()
        now = time.monotonic()
        if now - self._last_error_print >= period:
            self._last_error_print = now
            print(f"[openarm] {message}")

    def _poll_state(self) -> None:
        try:
            state = self.backend.latest_joint_state()
        except Exception as exc:  # transport blew up
            self.stats["state_errors"] += 1
            self._report_error(f"joint state read failed: {exc}")
            return
        if not state:
            return
        names = state.get("name")
        positions = state.get("position")
        if names is None or positions is None:
            return
        try:
            q_by_side = {
                side: reorder_joint_state(names, positions, ARM_JOINT_NAMES[side])
                for side in SIDES
            }
            v_by_side = {s: None for s in SIDES}
            e_by_side = {s: None for s in SIDES}
            velocity = state.get("velocity")
            if velocity is not None and len(velocity) == len(names):
                v_by_side = {
                    side: reorder_joint_state(names, velocity, ARM_JOINT_NAMES[side])
                    for side in SIDES
                }
            effort = state.get("effort")
            if effort is not None and len(effort) == len(names):
                e_by_side = {
                    side: reorder_joint_state(names, effort, ARM_JOINT_NAMES[side])
                    for side in SIDES
                }
        except (KeyError, ValueError) as exc:
            self.stats["state_errors"] += 1
            self._report_error(f"malformed joint_states: {exc}")
            return

        stamp = state.get("time")
        with self.lock:
            for side in SIDES:
                self._sensed_q[side] = q_by_side[side]
                self._sensed_v[side] = v_by_side[side]
                self._sensed_e[side] = e_by_side[side]
                if self._hold_q[side] is None:
                    # Latch once so an uncommanded arm holds still instead of
                    # chasing its own noisy feedback.
                    self._hold_q[side] = np.clip(q_by_side[side], *self._limits[side])
                    # Re-anchor the command on where the robot actually is.
                    # _cmd_q starts at the ready pose, and it is both the IK
                    # seed and the velocity-clamp anchor: leaving it there
                    # would make the first move() ramp from the ready pose
                    # instead of from the real state, which is a real motion
                    # hazard and would defeat the velocity clamp.
                    self._cmd_q[side] = self._hold_q[side].copy()
            self._sensed_time = float(stamp) if stamp is not None else time.time()

    # -------------------------------------------------------------- #
    # setpoints
    # -------------------------------------------------------------- #
    def set_pose(self, side: str, pose: np.ndarray) -> None:
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (4, 4):
            raise ValueError(f"pose action must be 4x4, got {pose.shape}")
        with self.lock:
            self._setpoint[side] = ("pose", pose.copy())

    def set_joints(self, side: str, q7: Sequence[float]) -> None:
        q7 = np.asarray(q7, dtype=np.float64).reshape(-1)
        if q7.shape != (7,):
            raise ValueError(f"joint action must have 7 entries, got {q7.shape}")
        # Reject here rather than in the control loop: a non-finite joint
        # setpoint would otherwise reach FK on the recording path and raise
        # inside a daemon thread.
        if not np.all(np.isfinite(q7)):
            raise ValueError("joint action contains non-finite values")
        with self.lock:
            self._setpoint[side] = ("joint", q7.copy())

    def reset(self, sides: Sequence[str] = SIDES) -> None:
        """Drive the requested arms to the ready pose (joint-space setpoint)."""
        for side in sides:
            s = normalize_side(side)
            self.set_joints(s, np.clip(READY_ARM_POSE[s], *self._limits[s]))

    # -------------------------------------------------------------- #
    # control
    # -------------------------------------------------------------- #
    def _solve_side(self, side, setpoint, seed):
        """Return ``(q7, active, action_pose)`` for one arm.

        Runs inside the control thread.  ``action_pose`` is the wrist pose this
        command corresponds to; the record thread reuses it so recording never
        touches the kinematics.  ``active`` is False while the arm has never
        been commanded, in which case it simply holds position.
        """
        lower, upper = self._limits[side]
        active = True
        action_pose = None

        if setpoint is None:
            active = False
            hold = self._hold_q[side]
            # Fall through to the clamp/clip below rather than returning here:
            # the first tick after _hold_q latches would otherwise publish an
            # unbounded step from the ready pose to the sensed pose.
            q_des = seed if hold is None else hold
            kind = "joint"
            value = q_des
        else:
            kind, value = setpoint

        if kind == "joint":
            q_des = value
        else:
            opts = dict(self.ik_opts)
            if self._posture[side] is not None:
                opts.setdefault("q_posture", self._posture[side])
            with self.kin_lock:
                q_des, info = self.kin.ik(value, seed, side, **opts)
            self.stats["ik_solves"] += 1
            iters = int(info["iterations"])
            self.stats["ik_iters_sum"] += iters
            self.stats["ik_iters_max"] = max(self.stats["ik_iters_max"], iters)
            pos_err = float(info["pos_err"])
            rot_err = float(info["rot_err"])
            if np.isfinite(pos_err) and np.isfinite(rot_err):
                self.stats["ik_pos_err_sum"] += pos_err
                self.stats["ik_rot_err_sum"] += rot_err
                self.stats["ik_pos_err_max"] = max(self.stats["ik_pos_err_max"], pos_err)
                self.stats["ik_rot_err_max"] = max(self.stats["ik_rot_err_max"], rot_err)
            self.stats["ik_limit_saturations"] += int(info["clipped"])
            if info["failed"]:
                self.stats["ik_failures"] += 1
                q_des = seed
            else:
                action_pose = np.asarray(value, dtype=np.float64).copy()

        q_des = np.asarray(q_des, dtype=np.float64).reshape(-1)
        if q_des.shape != (7,) or not np.all(np.isfinite(q_des)):
            self.stats["nan_rejects"] += 1
            self._report_error(f"non-finite {side} joint command rejected")
            return seed.copy(), active, None

        # Per-joint velocity clamp from the model limits.
        delta = q_des - seed
        clamped = np.clip(delta, -self._vel_step, self._vel_step)
        n_clamped = int(np.count_nonzero(np.abs(delta - clamped) > 1e-12))
        if n_clamped:
            self.stats["velocity_clamps"] += n_clamped
        q_cmd = seed + clamped

        clipped = np.clip(q_cmd, lower, upper)
        n_clipped = int(np.count_nonzero(np.abs(q_cmd - clipped) > 1e-12))
        if n_clipped:
            self.stats["limit_clips"] += n_clipped

        if action_pose is None:
            # Joint-mode (or hold) command: record where the wrist ends up.
            with self.kin_lock:
                action_pose = self.kin.fk(clipped, side)
        return clipped, active, action_pose

    def control_loop(self) -> None:
        period = 1.0 / self.fps
        while not self.exit_event.is_set():
            start_time = time.perf_counter()
            self._poll_state()

            with self.lock:
                setpoints = dict(self._setpoint)
                seeds = {s: self._cmd_q[s].copy() for s in SIDES}

            new_cmd = {}
            new_pose = {}
            any_active = False
            for side in SIDES:
                try:
                    q_cmd, active, action_pose = self._solve_side(
                        side, setpoints[side], seeds[side]
                    )
                except Exception as exc:
                    # A dead control thread is the worst possible failure: the
                    # arm freezes on its last command and nothing reports it.
                    # Hold position, flag the error, keep the loop alive.
                    self.stats["solve_errors"] += 1
                    self._report_error(f"{side} solve failed: {exc}")
                    q_cmd, active, action_pose = seeds[side].copy(), False, None
                new_cmd[side] = np.asarray(q_cmd, dtype=np.float64).copy()
                if action_pose is not None:
                    new_pose[side] = action_pose
                any_active = any_active or active

            q14 = np.concatenate([new_cmd["left"], new_cmd["right"]])

            if any_active:
                velocities = None
                if self.publish_velocity:
                    prev14 = np.concatenate([seeds["left"], seeds["right"]])
                    velocities = (q14 - prev14) * self.fps
                try:
                    # Short horizon on purpose. The old standalone teleop set
                    # time_from_start = 1 s on a 50 Hz stream, so the
                    # JointTrajectoryController only ever executed ~2% of each
                    # ramp before the next message preempted it -- that is the
                    # laggy, mushy feel we are removing. ~2 control periods
                    # gives the controller a real but tight ramp to follow.
                    self.backend.publish_arm(
                        q14,
                        joint_names=BIMANUAL_ARM_JOINT_NAMES,
                        time_from_start=self.time_from_start,
                        velocities=velocities,
                    )
                    self.stats["publishes"] += 1
                except Exception as exc:
                    self._report_error(f"publish failed: {exc}")

            with self.lock:
                for side in SIDES:
                    self._cmd_q[side] = new_cmd[side]
                    if side in new_pose:
                        self._action_pose[side] = new_pose[side]
                self.stats["ticks"] += 1
                if any_active:
                    self._last_publish_stamps.append(time.perf_counter())
                    if len(self._last_publish_stamps) > 512:
                        del self._last_publish_stamps[:256]

            elapsed = time.perf_counter() - start_time
            time.sleep(max(0.0, period - elapsed))

    def command_rate_hz(self) -> float:
        with self.lock:
            stamps = list(self._last_publish_stamps)
        if len(stamps) < 2:
            return 0.0
        span = stamps[-1] - stamps[0]
        return (len(stamps) - 1) / span if span > 0 else 0.0

    # -------------------------------------------------------------- #
    # recording
    # -------------------------------------------------------------- #
    def record_loop(self) -> None:
        period = 1.0 / self.save_fps
        while not self.exit_event.is_set():
            start_time = time.perf_counter()
            try:
                with self.lock:
                    if self._sessions:
                        self._append_samples_locked()
            except Exception as exc:
                # One bad frame must not end the recording: an exception
                # escaping here kills the daemon thread and stop() would then
                # silently write a truncated episode.
                self.stats["record_errors"] += 1
                self._report_error(f"recording frame dropped: {exc}")
            elapsed = time.perf_counter() - start_time
            time.sleep(max(0.0, period - elapsed))

    def _append_samples_locked(self) -> None:
        stamp = self._sensed_time if self._sensed_time is not None else time.time()
        nan7 = np.full(7, np.nan, dtype=np.float64)
        for session in self._sessions.values():
            sides = session["sides"]
            data = session["data"]
            position = np.concatenate(
                [self._sensed_q[s] if self._sensed_q[s] is not None else nan7 for s in sides]
            )
            velocity = np.concatenate(
                [self._sensed_v[s] if self._sensed_v[s] is not None else nan7 for s in sides]
            )
            torque = np.concatenate(
                [self._sensed_e[s] if self._sensed_e[s] is not None else nan7 for s in sides]
            )
            # Poses are precomputed by the control thread. Running FK here
            # would mean holding self.lock while waiting on kin_lock behind a
            # multi-millisecond IK solve, which would make move() block.
            actions = [self._action_pose[s].copy() for s in sides]
            action = actions[0] if len(actions) == 1 else np.stack(actions, axis=0)
            action_qpos = np.concatenate([self._cmd_q[s] for s in sides])

            data["time"].append(stamp)
            data["position"].append(position)
            data["velocity"].append(velocity)
            data["torque"].append(torque)
            data["action"].append(action)
            data["action_qpos"].append(action_qpos)

    def start_session(self, key, save_path: str, sides: Sequence[str]) -> None:
        save_path = str(save_path)
        os.makedirs(save_path, exist_ok=True)
        with self.lock:
            self._sessions[key] = {
                "path": save_path,
                "sides": tuple(sides),
                "data": {
                    "time": [],
                    "position": [],
                    "velocity": [],
                    "torque": [],
                    "action": [],
                    "action_qpos": [],
                },
            }

    def stop_session(self, key) -> None:
        with self.lock:
            session = self._sessions.pop(key, None)
        if session is None:
            return
        save_path = session["path"]
        os.makedirs(save_path, exist_ok=True)
        for name, values in session["data"].items():
            np.save(os.path.join(save_path, f"{name}.npy"), np.asarray(values, dtype=object))
        print(f"[openarm] saved {len(session['data']['time'])} frames to {save_path}")

    # -------------------------------------------------------------- #
    # queries / lifecycle
    # -------------------------------------------------------------- #
    def snapshot(self, sides: Sequence[str]):
        with self.lock:
            qpos = {s: (None if self._sensed_q[s] is None else self._sensed_q[s].copy()) for s in sides}
            cmd = {s: self._cmd_q[s].copy() for s in sides}
            stamp = self._sensed_time
        poses = {}
        with self.kin_lock:
            for s in sides:
                # FK of the *sensed* joints: the real wrist pose, which is what
                # Retargetor.start(home_pose) anchors on. Falling back to the
                # last command keeps this a real pose (never identity) before
                # the first joint_states message arrives.
                poses[s] = self.kin.fk(qpos[s] if qpos[s] is not None else cmd[s], s)
        return qpos, cmd, poses, (stamp if stamp is not None else time.time())

    def detach(self) -> None:
        with _core_registry_lock:
            self._refcount -= 1
            dead = self._refcount <= 0
            if dead and self._registry_key is not None:
                # Only evict ourselves; a rebuilt core may already hold the key.
                if _core_registry.get(self._registry_key) is self:
                    _core_registry.pop(self._registry_key, None)
        if dead:
            self.shutdown()

    def shutdown(self) -> None:
        self.exit_event.set()
        self.control_thread.join(timeout=2.0)
        self.record_thread.join(timeout=2.0)
        with self.lock:
            keys = list(self._sessions.keys())
        for key in keys:
            self.stop_session(key)
        if self.control_thread.is_alive() or self.record_thread.is_alive():
            # Tearing the transport down under a live control thread would let
            # it publish on a destroyed node. Leak the backend instead.
            print("[openarm] worker thread did not stop; leaving the backend open")
            return
        # The last reference owns the teardown, including a caller-supplied
        # backend: _acquire_core guarantees one core per key, so nobody else is
        # still using it.
        try:
            self.backend.shutdown()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Public controller
# --------------------------------------------------------------------------- #


class OpenArmArmController:
    """OpenArm arm controller.

    ``side=None`` gives a bimanual controller (``move(action, side=...)``,
    ``get_data()["position"]`` is a ``{"Left": 4x4, "Right": 4x4}`` dict).
    ``side="left"`` / ``"right"`` gives a per-side facade whose
    ``get_data()["position"]`` is a plain 4x4, which is what ``CaptureSession``
    expects in bimanual mode.  Both facades share one core and therefore one
    14-joint ``JointTrajectory`` message per control tick.

    Parameters
    ----------
    side / namespace:
        ``"left"``, ``"right"`` or ``None``.  ``namespace`` is accepted because
        ``CaptureSession`` passes ``namespace="left"/"right"`` to ``get_arm``.
    time_from_start:
        Trajectory horizon in seconds.  Defaults to
        ``horizon_periods / fps`` (2 control periods = 0.02 s at 100 Hz).
    auto_reset:
        If True, immediately command the ready pose.  Off by default because
        that is a real motion; nothing is published until a side is commanded.
    """

    def __init__(
        self,
        side: Optional[str] = None,
        namespace: Optional[str] = None,
        urdf_path: Optional[str] = None,
        fps: float = 100.0,
        record_fps: float = 135.0,
        backend: Optional[RosBackend] = None,
        arm_topic: str = ARM_COMMAND_TOPIC,
        state_topic: str = JOINT_STATE_TOPIC,
        node_name: str = "openarm_arm_controller",
        horizon_periods: float = 2.0,
        time_from_start: Optional[float] = None,
        publish_velocity: bool = False,
        velocity_scale: float = 1.0,
        joint_limit_margin: float = 0.05,
        ik_opts: Optional[Dict[str, object]] = None,
        posture: Optional[Dict[str, Sequence[float]]] = None,
        auto_reset: bool = False,
        shared: bool = True,
        **_ignored,
    ) -> None:
        selector = side if side is not None else namespace
        if selector is None or str(selector).strip().lower() in ("", "none", "both", "bimanual"):
            self.side: Optional[str] = None
            self.sides: Tuple[str, ...] = SIDES
        else:
            self.side = normalize_side(selector)
            self.sides = (self.side,)

        self.fps = float(fps)
        if self.fps <= 0.0:
            raise ValueError("fps must be positive")
        horizon = (
            float(horizon_periods) / self.fps
            if time_from_start is None
            else float(time_from_start)
        )
        if not np.isfinite(horizon) or horizon <= 0.0:
            raise ValueError("time_from_start must be positive and finite")
        self.time_from_start = horizon

        resolved_urdf = str(urdf_path) if urdf_path is not None else default_urdf_path()
        # Every behavioural parameter belongs in the key. A shared core is
        # configured once by whoever creates it, so two controllers asking for
        # the same key but different postures / ik_opts would silently get the
        # first one's settings.
        key = (
            resolved_urdf,
            str(arm_topic),
            str(state_topic),
            round(self.fps, 6),
            round(float(record_fps), 6),
            round(self.time_from_start, 9),
            bool(publish_velocity),
            round(float(velocity_scale), 9),
            round(float(joint_limit_margin), 9),
            repr(sorted((ik_opts or {}).items(), key=lambda item: item[0])),
            repr(
                sorted(
                    (
                        normalize_side(s),
                        tuple(np.asarray(v, dtype=np.float64).reshape(-1).tolist()),
                    )
                    for s, v in (posture or {}).items()
                )
            ),
            id(backend) if backend is not None else 0,
        )

        def _build_core(registry_key):
            transport = backend
            if transport is None:
                transport = RclpyOpenArmBackend(
                    arm_topic=arm_topic, state_topic=state_topic, node_name=node_name
                )
            return _OpenArmArmCore(
                kinematics=OpenArmKinematics(
                    urdf_path=resolved_urdf, joint_limit_margin=joint_limit_margin
                ),
                backend=transport,
                fps=self.fps,
                record_fps=float(record_fps),
                time_from_start=self.time_from_start,
                publish_velocity=bool(publish_velocity),
                velocity_scale=float(velocity_scale),
                ik_opts=dict(ik_opts or {}),
                joint_limit_margin=float(joint_limit_margin),
                posture=posture,
                registry_key=registry_key,
            )

        if shared:
            core = _acquire_core(key, _build_core)
        else:
            core = _build_core(None)
            core._refcount = 1

        self._core = core
        self.kin = core.kin
        self._ended = False
        self._session_key = (id(self), tuple(self.sides))

        if auto_reset:
            self.reset()

    # -------------------------------------------------------------- #
    # device contract
    # -------------------------------------------------------------- #
    def move(self, action, side: Optional[str] = None, is_servo: bool = True) -> None:
        """Write a setpoint and return.  Never blocks on IK or on ROS.

        ``action`` may be a 4x4 wrist pose, a ``(7,)`` joint vector, a ``(14,)``
        bimanual joint vector, or a ``{"Left": ..., "Right": ...}`` dict.
        """
        del is_servo  # accepted for signature compatibility with xarm controllers
        self._check_live()

        if isinstance(action, dict):
            for key, value in action.items():
                self._move_one(value, normalize_side(key))
            return

        array = np.asarray(action, dtype=np.float64)
        if array.shape == (14,):
            self._core.set_joints("left", array[:7])
            self._core.set_joints("right", array[7:])
            return

        target_side = side if side is not None else self.side
        if target_side is None:
            raise ValueError(
                "This is a bimanual controller: pass side='left'/'right', a "
                "(14,) joint vector, or a {'Left': ..., 'Right': ...} dict."
            )
        self._move_one(array, normalize_side(target_side))

    def _move_one(self, action, side: str) -> None:
        if side not in self.sides:
            raise ValueError(f"This controller does not own the {side!r} arm ({self.sides})")
        array = np.asarray(action, dtype=np.float64)
        if array.shape == (4, 4):
            self._core.set_pose(side, array)
        elif array.shape == (7,):
            self._core.set_joints(side, array)
        else:
            raise ValueError(f"action must be 4x4 or (7,), got {array.shape}")

    def _check_live(self) -> None:
        """Fail loudly instead of no-op'ing on a controller that was ended.

        After ``end()`` the core's threads are gone, so a setpoint would never
        be consumed and a recording session would silently produce empty files.
        """
        if self._ended:
            raise RuntimeError("this OpenArmArmController has already been ended")

    def reset(self) -> None:
        """Command the ready pose for the arms this controller owns."""
        self._check_live()
        self._core.reset(self.sides)

    def start(self, save_path: str) -> None:
        self._check_live()
        self._core.start_session(self._session_key, save_path, self.sides)

    def stop(self) -> None:
        self._check_live()
        self._core.stop_session(self._session_key)

    def end(self, set_break: bool = False) -> None:
        del set_break  # no equivalent on the JointTrajectory interface
        if self._ended:
            return
        self._ended = True
        self._core.stop_session(self._session_key)
        self._core.detach()

    def get_data(self, side: Optional[str] = None) -> Dict[str, object]:
        """``{"qpos", "position", "time"}`` with the *real* FK wrist pose.

        Per-side controller: ``position`` is a 4x4.  Bimanual controller:
        ``position`` is ``{"Left": 4x4, "Right": 4x4}`` and ``position_left`` /
        ``position_right`` are also provided.
        """
        wanted = self.sides if side is None else (normalize_side(side),)
        qpos, cmd, poses, stamp = self._core.snapshot(wanted)

        qpos_out = np.concatenate(
            [qpos[s] if qpos[s] is not None else np.full(7, np.nan) for s in wanted]
        )
        cmd_out = np.concatenate([cmd[s] for s in wanted])

        if len(wanted) == 1:
            position = poses[wanted[0]]
        else:
            position = {s.capitalize(): poses[s] for s in wanted}

        result = {
            "qpos": qpos_out,
            "position": position,
            "time": stamp,
            "action_qpos": cmd_out,
        }
        if len(wanted) > 1:
            for s in wanted:
                result[f"position_{s}"] = poses[s]
        return result

    def is_error(self) -> bool:
        return self._core.error_event.is_set()

    # -------------------------------------------------------------- #
    # introspection (used by tools/openarm/render_openarm_ik.py)
    # -------------------------------------------------------------- #
    @property
    def backend(self) -> RosBackend:
        return self._core.backend

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._core.stats)

    def command_rate_hz(self) -> float:
        return self._core.command_rate_hz()

    def commanded_joints(self, side: Optional[str] = None) -> np.ndarray:
        wanted = self.sides if side is None else (normalize_side(side),)
        with self._core.lock:
            return np.concatenate([self._core._cmd_q[s].copy() for s in wanted])


__all__ = [
    "ARM_COMMAND_TOPIC",
    "HEAD_COMMAND_TOPIC",
    "JOINT_STATE_TOPIC",
    "OBSERVED_JOINT_STATE_ORDER",
    "FakeRosBackend",
    "MujocoBackend",
    "OpenArmArmController",
    "RclpyOpenArmBackend",
    "RosBackend",
    "reorder_joint_state",
]
