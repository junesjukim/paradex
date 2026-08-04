"""Pseudo OpenArm controller: robot-like behaviour with no ROS and no hardware.

``OpenArmStateReceiver`` is read-only (``move()`` is a no-op) and reports
``np.eye(4)`` for the wrist pose, which is exactly why OpenArm teleop cannot be
exercised today.  :class:`PseudoOpenArmController` closes that gap for offline
work: it implements the same controller contract the XArm/Franka controllers
expose, backs ``get_data()["position"]`` with real pinocchio forward kinematics,
and simulates the parts of a real arm that break naive teleop code:

* the sensed joint state lags the command through a first-order filter, so
  integrating IK from the sensor instead of the previous command visibly drifts;
* per-joint velocity limiting and joint-limit clamping, both counted;
* injectable faults that trip ``is_error()``.

It also ships :class:`FakeJointStatePublisher`, which emits ``JointState``-shaped
messages in the scrambled name order the real ``/openarm/joint_states`` topic
uses, so name-based reordering can be tested without ROS.
"""

import os
import time
from threading import Event, Lock, Thread
from types import SimpleNamespace

import numpy as np


DEFAULT_OPENARM_URDF = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/urdf/"
    "robot/v10_complete_mujoco.urdf"
)

SIDES = ("left", "right")
HEAD_JOINT_NAMES = ("openarm_head_pitch", "openarm_head_yaw")
ARM_JOINT_NAMES = {
    side: tuple(f"openarm_{side}_joint{index}" for index in range(1, 8))
    for side in SIDES
}
HAND_FINGERS = ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
HAND_JOINT_NAMES = {
    side: tuple(f"{side}_hand_{finger}_joint" for finger in HAND_FINGERS)
    for side in SIDES
}
ACTUATED_JOINT_NAMES = (
    HEAD_JOINT_NAMES
    + ARM_JOINT_NAMES["left"]
    + HAND_JOINT_NAMES["left"]
    + ARM_JOINT_NAMES["right"]
    + HAND_JOINT_NAMES["right"]
)

# Mimic joints exist in the URDF but neither pinocchio nor MuJoCo apply the
# mimic law, so every consumer has to expand them itself.  thumb_4 follows
# thumb_3, which follows thumb_2 -- the chain must be evaluated in order.
_MIMIC_RATIOS = (
    ("thumb_3", "thumb_2", 1.2953),
    ("thumb_4", "thumb_3", 0.8962),
    ("index_2", "index_1", 1.1545),
    ("middle_2", "middle_1", 1.1545),
    ("ring_2", "ring_1", 1.1545),
    ("little_2", "little_1", 1.1545),
)
MIMIC_JOINTS = tuple(
    (
        f"{side}_hand_{child}_joint",
        f"{side}_hand_{parent}_joint",
        ratio,
    )
    for side in SIDES
    for child, parent, ratio in _MIMIC_RATIOS
)

# /openarm/joint_states publishes 16 joints in this (scrambled) order.
JOINT_STATE_NAME_ORDER = (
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
)

_ARM_LOWER = {
    "left": (-3.490659, -3.3161253, -1.570796, 0.0, -1.570796, -0.785398, -1.570796),
    "right": (-1.396263, -0.1745327, -1.570796, 0.0, -1.570796, -0.785398, -1.570796),
}
_ARM_UPPER = {
    "left": (1.396263, 0.1745327, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796),
    "right": (3.490659, 3.3161253, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796),
}
ARM_VELOCITY_LIMITS = (
    16.754666,
    16.754666,
    5.445426,
    5.445426,
    20.943946,
    20.943946,
    20.943946,
)
_HAND_UPPER = {
    "thumb_1": 2.0944,
    "thumb_2": 0.47456,
    "index_1": 1.52856,
    "middle_1": 1.52856,
    "ring_1": 1.52856,
    "little_1": 1.52856,
}
HAND_VELOCITY_LIMIT = 3.0
HEAD_LIMITS = {"openarm_head_pitch": (0.0, 1.570796), "openarm_head_yaw": (-1.570796, 1.570796)}
HEAD_VELOCITY_LIMIT = 10.0


def _build_limit_tables():
    lower, upper, velocity = {}, {}, {}
    for name in HEAD_JOINT_NAMES:
        lower[name], upper[name] = HEAD_LIMITS[name]
        velocity[name] = HEAD_VELOCITY_LIMIT
    for side in SIDES:
        for index, name in enumerate(ARM_JOINT_NAMES[side]):
            lower[name] = _ARM_LOWER[side][index]
            upper[name] = _ARM_UPPER[side][index]
            velocity[name] = ARM_VELOCITY_LIMITS[index]
        for finger, name in zip(HAND_FINGERS, HAND_JOINT_NAMES[side]):
            lower[name] = 0.0
            upper[name] = _HAND_UPPER[finger]
            velocity[name] = HAND_VELOCITY_LIMIT
    return lower, upper, velocity


JOINT_LOWER_LIMITS, JOINT_UPPER_LIMITS, JOINT_VELOCITY_LIMITS = _build_limit_tables()

ACTUATED_LOWER = np.array(
    [JOINT_LOWER_LIMITS[name] for name in ACTUATED_JOINT_NAMES], dtype=np.float64
)
ACTUATED_UPPER = np.array(
    [JOINT_UPPER_LIMITS[name] for name in ACTUATED_JOINT_NAMES], dtype=np.float64
)
ACTUATED_VELOCITY = np.array(
    [JOINT_VELOCITY_LIMITS[name] for name in ACTUATED_JOINT_NAMES], dtype=np.float64
)


def home_qpos():
    """Ready pose: zeros except joint4=1.57 and joint5=+/-1.57 per side."""
    values = dict.fromkeys(ACTUATED_JOINT_NAMES, 0.0)
    values["openarm_left_joint4"] = 1.57
    values["openarm_right_joint4"] = 1.57
    values["openarm_left_joint5"] = 1.57
    values["openarm_right_joint5"] = -1.57
    return np.array(
        [values[name] for name in ACTUATED_JOINT_NAMES], dtype=np.float64
    )


HOME_QPOS = home_qpos()


def actuated_to_dict(qpos):
    """(28,) actuated vector -> {joint name: radians}."""
    qpos = np.asarray(qpos, dtype=np.float64).reshape(len(ACTUATED_JOINT_NAMES))
    return {name: float(qpos[index]) for index, name in enumerate(ACTUATED_JOINT_NAMES)}


def apply_mimic(joint_values):
    """Expand the 28 actuated joints into all 40 URDF joints.

    Neither pinocchio nor MuJoCo evaluates ``<mimic>`` for this URDF, so the
    12 mimic joints must be filled in by hand.  ``thumb_4`` mimics ``thumb_3``
    which mimics ``thumb_2``, so the chain is evaluated in declaration order.
    """
    if not isinstance(joint_values, dict):
        joint_values = actuated_to_dict(joint_values)
    values = dict(joint_values)
    for child, parent, ratio in MIMIC_JOINTS:
        values[child] = ratio * float(values[parent])
    return values


# --------------------------------------------------------------------------- #
# Fake JointState publishing / reordering
# --------------------------------------------------------------------------- #
def make_fake_joint_state(names, positions, velocities=None, efforts=None,
                          stamp=0.0, frame_id=""):
    """sensor_msgs/JointState shaped SimpleNamespace."""
    stamp = float(stamp)
    seconds = int(stamp)
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=str(frame_id),
            stamp=SimpleNamespace(
                sec=seconds, nanosec=int(round((stamp - seconds) * 1.0e9))
            ),
        ),
        name=list(names),
        position=[float(value) for value in positions],
        velocity=[] if velocities is None else [float(v) for v in velocities],
        effort=[] if efforts is None else [float(v) for v in efforts],
    )


def reorder_joint_state(message, wanted_names):
    """Pull ``wanted_names`` out of a JointState message *by name*.

    Returns ``None`` when any requested joint is absent, which is the only safe
    behaviour: the real topic publishes a scrambled order, so positional
    indexing silently mixes the arms up.
    """
    index_by_name = {str(name): index for index, name in enumerate(message.name)}
    positions = np.asarray(message.position, dtype=np.float64)
    result = np.empty(len(wanted_names), dtype=np.float64)
    for slot, name in enumerate(wanted_names):
        index = index_by_name.get(str(name))
        if index is None or index >= positions.shape[0]:
            return None
        result[slot] = positions[index]
    return result


class FakeJointStatePublisher:
    """Emits JointState-shaped messages in a deliberately scrambled name order."""

    def __init__(self, name_order=JOINT_STATE_NAME_ORDER, seed=None, frame_id=""):
        self.name_order = tuple(str(name) for name in name_order)
        self.frame_id = str(frame_id)
        if seed is not None:
            rng = np.random.default_rng(int(seed))
            order = list(self.name_order)
            rng.shuffle(order)
            self.name_order = tuple(order)
        self.published = 0

    def message(self, joint_values, stamp=0.0, velocities=None):
        """Build one message from a {joint name: radians} mapping."""
        if not isinstance(joint_values, dict):
            joint_values = actuated_to_dict(joint_values)
        missing = [name for name in self.name_order if name not in joint_values]
        if missing:
            raise ValueError(
                "FakeJointStatePublisher is missing joints: " + ", ".join(missing)
            )
        positions = [joint_values[name] for name in self.name_order]
        if velocities is not None and not isinstance(velocities, dict):
            velocities = actuated_to_dict(velocities)
        velocity = (
            None if velocities is None else [velocities[name] for name in self.name_order]
        )
        self.published += 1
        return make_fake_joint_state(
            self.name_order,
            positions,
            velocities=velocity,
            stamp=stamp,
            frame_id=self.frame_id,
        )


# --------------------------------------------------------------------------- #
# The pseudo controller
# --------------------------------------------------------------------------- #
class PseudoOpenArmController:
    """A no-hardware OpenArm arm+hand controller with real forward kinematics.

    ``move()`` accepts a ``(4, 4)`` wrist pose (resolved with a damped
    least-squares IK step integrated from the *previous command*), a ``(7,)``
    arm joint command, a ``(13,)`` arm+hand command, or the full ``(28,)``
    actuated vector.  It writes the setpoint under a lock and returns.
    """

    def __init__(
        self,
        side="right",
        urdf_path=DEFAULT_OPENARM_URDF,
        rate=100.0,
        clock="virtual",
        seed=0,
        tracking_time_constant=0.06,
        sensor_noise_rad=0.0,
        velocity_scale=1.0,
        initial_qpos=None,
        wrist_frame=None,
        fault_after_s=None,
        ik_damping=0.08,
        ik_gain=0.9,
        ik_iterations=2,
    ):
        import pinocchio as pin

        self.side = str(side).strip().lower()
        if self.side not in SIDES:
            raise ValueError("side must be 'left' or 'right'.")
        clock = str(clock).strip().lower()
        if clock not in ("virtual", "wall"):
            raise ValueError("clock must be 'virtual' or 'wall'.")

        self.pin = pin
        self.urdf_path = str(urdf_path)
        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"OpenArm URDF not found: {self.urdf_path}")
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.model_data = self.model.createData()

        self.clock = clock
        self.rate = float(rate)
        if not np.isfinite(self.rate) or self.rate <= 0.0:
            raise ValueError("rate must be a positive finite value.")
        self.dt = 1.0 / self.rate
        self.tracking_time_constant = float(tracking_time_constant)
        self.sensor_noise_rad = float(sensor_noise_rad)
        self.velocity_scale = float(velocity_scale)
        self.fault_after_s = None if fault_after_s is None else float(fault_after_s)
        self.ik_damping = float(ik_damping)
        self.ik_gain = float(ik_gain)
        self.ik_iterations = max(1, int(ik_iterations))
        self._rng = np.random.default_rng(int(seed))

        self.wrist_frame = (
            f"openarm_{self.side}_link7" if wrist_frame is None else str(wrist_frame)
        )
        if not self.model.existFrame(self.wrist_frame):
            raise ValueError(f"URDF has no frame '{self.wrist_frame}'.")
        self.wrist_frame_id = self.model.getFrameId(self.wrist_frame)

        self.arm_names = ARM_JOINT_NAMES[self.side]
        self.hand_names = HAND_JOINT_NAMES[self.side]
        self.arm_slots = np.array(
            [ACTUATED_JOINT_NAMES.index(name) for name in self.arm_names]
        )
        self.hand_slots = np.array(
            [ACTUATED_JOINT_NAMES.index(name) for name in self.hand_names]
        )
        self._q_index = {
            name: self.model.joints[self.model.getJointId(name)].idx_q
            for name in ACTUATED_JOINT_NAMES + tuple(entry[0] for entry in MIMIC_JOINTS)
        }
        self._arm_v_index = np.array(
            [self.model.joints[self.model.getJointId(name)].idx_v for name in self.arm_names]
        )

        initial = HOME_QPOS.copy() if initial_qpos is None else np.asarray(
            initial_qpos, dtype=np.float64
        ).reshape(len(ACTUATED_JOINT_NAMES)).copy()
        self.command_qpos = np.clip(initial, ACTUATED_LOWER, ACTUATED_UPPER)
        self.sensed_qpos = self.command_qpos.copy()
        self.sensed_qvel = np.zeros_like(self.sensed_qpos)

        self.lock = Lock()
        # pinocchio's Data is not re-entrant; every FK/Jacobian call takes this.
        self.kinematics_lock = Lock()
        self.save_event = Event()
        self.error_event = Event()
        self.exit_event = Event()
        self.data = None
        self.save_path = None

        self.action = None
        self._target_pose = None
        self._target_qpos = None
        self._hand_target = None
        self._elapsed = 0.0
        self._mono_epoch = 0.0 if self.clock == "virtual" else time.monotonic()
        self.stats = {
            "steps": 0,
            "moves": 0,
            "ik_steps": 0,
            "velocity_clamps": 0,
            "joint_limit_clips": 0,
            "nan_commands": 0,
        }
        self.joint_limit_clips = np.zeros(len(ACTUATED_JOINT_NAMES), dtype=np.int64)

        self.joint_state_publisher = FakeJointStatePublisher()
        self._sensed_pose = self._forward_kinematics(self.sensed_qpos)

        self.control_thread = None
        if self.clock == "wall":
            self.control_thread = Thread(target=self._control_loop, daemon=True)
            self.control_thread.start()

        print(
            f"PseudoOpenArmController({self.side}): urdf={os.path.basename(self.urdf_path)}, "
            f"wrist={self.wrist_frame}, rate={self.rate:.1f} Hz, clock={self.clock}"
        )

    # ------------------------------------------------------------------ #
    # Kinematics
    # ------------------------------------------------------------------ #
    def _full_configuration(self, actuated):
        values = apply_mimic(actuated_to_dict(actuated))
        q = np.zeros(self.model.nq, dtype=np.float64)
        for name, value in values.items():
            q[self._q_index[name]] = value
        return q

    def _forward_kinematics(self, actuated):
        q = self._full_configuration(actuated)
        with self.kinematics_lock:
            self.pin.forwardKinematics(self.model, self.model_data, q)
            self.pin.updateFramePlacements(self.model, self.model_data)
            placement = self.model_data.oMf[self.wrist_frame_id]
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = np.asarray(placement.rotation)
            transform[:3, 3] = np.asarray(placement.translation)
        return transform

    def _ik_step(self, arm_qpos, target_pose, full_actuated):
        """One damped least-squares step of the arm toward ``target_pose``."""
        pin = self.pin
        actuated = full_actuated.copy()
        arm = np.asarray(arm_qpos, dtype=np.float64).copy()
        target = pin.SE3(
            np.asarray(target_pose[:3, :3], dtype=np.float64),
            np.asarray(target_pose[:3, 3], dtype=np.float64),
        )
        with self.kinematics_lock:
            for _ in range(self.ik_iterations):
                actuated[self.arm_slots] = arm
                q = self._full_configuration(actuated)
                pin.forwardKinematics(self.model, self.model_data, q)
                pin.updateFramePlacements(self.model, self.model_data)
                current = self.model_data.oMf[self.wrist_frame_id]
                error = pin.log6(current.actInv(target)).vector
                jacobian = pin.computeFrameJacobian(
                    self.model,
                    self.model_data,
                    q,
                    self.wrist_frame_id,
                    pin.ReferenceFrame.LOCAL,
                )[:, self._arm_v_index]
                gram = jacobian @ jacobian.T + (self.ik_damping ** 2) * np.eye(6)
                delta = jacobian.T @ np.linalg.solve(gram, error)
                arm = arm + self.ik_gain * delta
        self.stats["ik_steps"] += 1
        return arm

    # ------------------------------------------------------------------ #
    # Simulation
    # ------------------------------------------------------------------ #
    def step(self, dt=None):
        """Advance the simulated robot by one control period."""
        dt = self.dt if dt is None else float(dt)
        with self.lock:
            target_pose = None if self._target_pose is None else self._target_pose.copy()
            target_qpos = (
                None if self._target_qpos is None else self._target_qpos.copy()
            )
            hand_target = (
                None if self._hand_target is None else self._hand_target.copy()
            )
            command = self.command_qpos.copy()

        if target_qpos is not None:
            desired = target_qpos
        elif target_pose is not None:
            desired = command.copy()
            desired[self.arm_slots] = self._ik_step(
                command[self.arm_slots], target_pose, command
            )
        else:
            desired = command.copy()

        if hand_target is not None:
            desired[self.hand_slots] = hand_target

        if not np.all(np.isfinite(desired)):
            self.stats["nan_commands"] += 1
            desired = np.where(np.isfinite(desired), desired, command)

        step_limit = ACTUATED_VELOCITY * dt * self.velocity_scale
        delta = desired - command
        clamped = np.clip(delta, -step_limit, step_limit)
        velocity_clamps = int(np.count_nonzero(clamped != delta))
        command = command + clamped

        clipped = np.clip(command, ACTUATED_LOWER, ACTUATED_UPPER)
        clip_mask = clipped != command
        command = clipped

        alpha = (
            1.0
            if self.tracking_time_constant <= 0.0
            else 1.0 - float(np.exp(-dt / self.tracking_time_constant))
        )
        with self.lock:
            self.stats["velocity_clamps"] += velocity_clamps
            self.stats["joint_limit_clips"] += int(np.count_nonzero(clip_mask))
            self.joint_limit_clips += clip_mask.astype(np.int64)
            previous = self.sensed_qpos.copy()
            sensed = previous + alpha * (command - previous)
            if self.sensor_noise_rad > 0.0:
                sensed = sensed + self._rng.normal(
                    0.0, self.sensor_noise_rad, size=sensed.shape
                )
            self.command_qpos = command
            self.sensed_qpos = sensed
            self.sensed_qvel = (sensed - previous) / dt if dt > 0.0 else np.zeros_like(sensed)
            self._elapsed += dt
            self.stats["steps"] += 1
            elapsed = self._elapsed
            save = self.save_event.is_set() and self.data is not None
            action = None if self.action is None else np.asarray(self.action).copy()

        pose = self._forward_kinematics(sensed)
        with self.lock:
            self._sensed_pose = pose

        if self.fault_after_s is not None and elapsed >= self.fault_after_s:
            self.error_event.set()

        if save:
            action_pose = (
                action
                if action is not None and np.asarray(action).shape == (4, 4)
                else self._forward_kinematics(command)
            )
            with self.lock:
                # stop() may have cleared the buffer while FK was running.
                if self.save_event.is_set() and self.data is not None:
                    self.data["time"].append(self._sample_time())
                    self.data["position"].append(sensed[self.arm_slots].copy())
                    self.data["hand_position"].append(sensed[self.hand_slots].copy())
                    self.data["full_position"].append(sensed.copy())
                    self.data["command"].append(command[self.arm_slots].copy())
                    self.data["velocity"].append(
                        self.sensed_qvel[self.arm_slots].copy()
                    )
                    self.data["action"].append(
                        np.asarray(action_pose, dtype=np.float64).copy()
                    )
        return sensed

    def _sample_time(self):
        if self.clock == "virtual":
            return self._elapsed
        return time.time()

    def _control_loop(self):
        while not self.exit_event.is_set():
            start = time.perf_counter()
            try:
                self.step()
            except Exception as exc:  # pragma: no cover - defensive
                print(f"PseudoOpenArmController step failed: {exc}")
                self.error_event.set()
                return
            time.sleep(max(0.0, self.dt - (time.perf_counter() - start)))

    # ------------------------------------------------------------------ #
    # Controller contract
    # ------------------------------------------------------------------ #
    def move(self, action, is_servo=True):
        del is_servo  # kept for compatibility with the legacy controller signature
        action = np.asarray(action, dtype=np.float64)
        with self.lock:
            self.action = action.copy()
            if action.shape == (4, 4):
                self._target_pose = action.copy()
                self._target_qpos = None
            elif action.shape == (len(ACTUATED_JOINT_NAMES),):
                self._target_pose = None
                self._target_qpos = action.copy()
                self._hand_target = None
            elif action.shape == (7,):
                target = self.command_qpos.copy()
                target[self.arm_slots] = action
                self._target_pose = None
                self._target_qpos = target
            elif action.shape == (13,):
                target = self.command_qpos.copy()
                target[self.arm_slots] = action[:7]
                target[self.hand_slots] = action[7:]
                self._target_pose = None
                self._target_qpos = target
                self._hand_target = None
            else:
                raise ValueError(
                    "PseudoOpenArmController.move() accepts a (4,4) pose or a "
                    f"(7,), (13,) or ({len(ACTUATED_JOINT_NAMES)},) joint command, "
                    f"got shape {action.shape}."
                )
            self.stats["moves"] += 1

    def move_hand(self, hand_action):
        """Set only the six actuated hand joints (radians).

        Independent of :meth:`move`, so a pose-driven arm and a retargeted hand
        can be commanded from the same teleop tick.
        """
        hand_action = np.asarray(hand_action, dtype=np.float64).reshape(6)
        with self.lock:
            self._hand_target = hand_action.copy()
            if self._target_qpos is not None:
                self._target_qpos[self.hand_slots] = hand_action
            self.stats["moves"] += 1

    def get_data(self):
        with self.lock:
            sensed = self.sensed_qpos.copy()
            command = self.command_qpos.copy()
            pose = self._sensed_pose.copy()
            sample_time = self._sample_time()
        return {
            "qpos": sensed[self.arm_slots],
            "position": pose,
            "time": sample_time,
            "hand_qpos": sensed[self.hand_slots],
            "full_qpos": sensed,
            "command_qpos": command[self.arm_slots],
        }

    def start(self, save_path):
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)
        with self.lock:
            self.data = {
                "time": [],
                "position": [],
                "hand_position": [],
                "full_position": [],
                "command": [],
                "velocity": [],
                "action": [],
            }
            self.save_event.set()

    def stop(self):
        with self.lock:
            self.save_event.clear()
            data = self.data
            save_path = self.save_path
            self.data = None
            self.save_path = None

        if data is None or save_path is None:
            return
        os.makedirs(save_path, exist_ok=True)
        for name, values in data.items():
            if len(values) == 0:
                array = np.zeros((0,), dtype=np.float64)
            else:
                array = np.stack(
                    [np.asarray(value, dtype=np.float64) for value in values], axis=0
                )
            np.save(os.path.join(save_path, f"{name}.npy"), array)
        print(f"PseudoOpenArmController saved {len(data['time'])} frames to {save_path}")

    def end(self, set_break=False):
        del set_break  # no hardware brake to release
        if self.save_event.is_set():
            self.stop()
        self.exit_event.set()
        if self.control_thread is not None:
            self.control_thread.join(timeout=2.0)

    def is_error(self):
        return self.error_event.is_set()

    def inject_error(self):
        """Trip is_error(), mimicking a controller fault."""
        self.error_event.set()

    # ------------------------------------------------------------------ #
    # Extras used by the pseudo-signal tooling
    # ------------------------------------------------------------------ #
    def publish_joint_state(self, stamp=None):
        """JointState-shaped message of the sensed state, scrambled name order."""
        with self.lock:
            sensed = self.sensed_qpos.copy()
            velocity = self.sensed_qvel.copy()
            sample_time = self._sample_time() if stamp is None else float(stamp)
        return self.joint_state_publisher.message(
            actuated_to_dict(sensed),
            stamp=sample_time,
            velocities=actuated_to_dict(velocity),
        )

    def ingest_joint_state(self, message):
        """Overwrite the sensed arm state from a scrambled JointState, by name."""
        values = reorder_joint_state(message, self.arm_names)
        if values is None:
            return False
        with self.lock:
            self.sensed_qpos[self.arm_slots] = values
            self._sensed_pose = self._forward_kinematics(self.sensed_qpos)
        return True

    def full_joint_values(self, actuated=None):
        """All 40 URDF joint values (mimic law applied) for rendering."""
        with self.lock:
            source = self.sensed_qpos.copy() if actuated is None else np.asarray(
                actuated, dtype=np.float64
            )
        return apply_mimic(actuated_to_dict(source))

    def get_stats(self):
        with self.lock:
            stats = dict(self.stats)
            stats["elapsed_s"] = float(self._elapsed)
            stats["joint_limit_clips_per_joint"] = self.joint_limit_clips.copy()
        return stats
