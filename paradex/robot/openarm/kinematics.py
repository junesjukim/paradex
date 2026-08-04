"""Kinematics for the OpenArm v10 bimanual robot (7 + 7 DoF arms).

This module provides forward kinematics and a damped-least-squares (DLS,
Levenberg-Marquardt style) inverse kinematics solver for the OpenArm wrists.

Why DLS and not a QP?
---------------------
No QP solver (``qpsolvers`` / ``osqp``) is installed in the deployment
environment, so the redundancy resolution is done analytically:

    q_dot = J^+ e + (I - J^+ J) k (q_posture - q)

with ``J^+ = J^T (J J^T + lambda^2 I)^-1`` and an adaptive ``lambda`` that grows
near singularities.  The nullspace term is *not* optional in practice: the arm
has 7 DoF for a 6-D task, and without a posture bias the elbow drifts freely and
the arm self-collides.

Model quirks that this module papers over
-----------------------------------------
* ``v10_complete_mujoco.urdf`` declares 12 ``<mimic>`` joints for the Inspire
  hands.  Pinocchio *and* MuJoCo both silently ignore them (pinocchio reports
  ``nq == nv == 40``), so the mimic couplings are re-applied by hand here, see
  :data:`HAND_MIMIC` and :meth:`OpenArmKinematics.apply_hand_mimic`.
* The arms are attached to a fixed torso, so the two 7-DoF chains are
  kinematically independent and can be solved separately.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import pinocchio as pin

from paradex.robot.robot_wrapper import RobotWrapper

# --------------------------------------------------------------------------- #
# Model constants (verified against v10_complete_mujoco.urdf)
# --------------------------------------------------------------------------- #

SIDES: Tuple[str, str] = ("left", "right")

BASE_FRAME_NAME = "world"

ARM_JOINT_NAMES: Dict[str, List[str]] = {
    "left": [f"openarm_left_joint{i}" for i in range(1, 8)],
    "right": [f"openarm_right_joint{i}" for i in range(1, 8)],
}

#: Order used by ``/openarm/arm_controller/joint_trajectory`` (14 joints,
#: left 1..7 followed by right 1..7 in a single message).
BIMANUAL_ARM_JOINT_NAMES: List[str] = ARM_JOINT_NAMES["left"] + ARM_JOINT_NAMES["right"]

HEAD_JOINT_NAMES: List[str] = ["openarm_head_pitch", "openarm_head_yaw"]

HAND_ACTUATED_JOINT_NAMES: Dict[str, List[str]] = {
    side: [
        f"{side}_hand_{name}_joint"
        for name in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
    ]
    for side in SIDES
}

#: ``child_joint -> (parent_joint, multiplier)``.  ``thumb_3`` follows
#: ``thumb_2`` and ``thumb_4`` follows ``thumb_3``, i.e. the thumb chain is
#: *chained* and must be expanded in order.
HAND_MIMIC: Dict[str, Tuple[str, float]] = {}
for _side in SIDES:
    HAND_MIMIC[f"{_side}_hand_thumb_3_joint"] = (f"{_side}_hand_thumb_2_joint", 1.2953)
    HAND_MIMIC[f"{_side}_hand_thumb_4_joint"] = (f"{_side}_hand_thumb_3_joint", 0.8962)
    for _finger in ("index", "middle", "ring", "little"):
        HAND_MIMIC[f"{_side}_hand_{_finger}_2_joint"] = (
            f"{_side}_hand_{_finger}_1_joint",
            1.1545,
        )
del _side, _finger

#: Expansion order matters because the thumb chain is nested.
_HAND_MIMIC_ORDER: List[str] = [
    name
    for side in SIDES
    for name in (
        f"{side}_hand_thumb_3_joint",
        f"{side}_hand_thumb_4_joint",
        f"{side}_hand_index_2_joint",
        f"{side}_hand_middle_2_joint",
        f"{side}_hand_ring_2_joint",
        f"{side}_hand_little_2_joint",
    )
]

#: Retargeting target frame.  ``{side}_hand_base_link`` sits at
#: ``xyz (0, 0, 0.0555), rpy (0, 0, +-pi/2)`` in ``openarm_{side}_link7``.
WRIST_FRAME_NAME: Dict[str, str] = {
    "left": "left_hand_base_link",
    "right": "right_hand_base_link",
}

#: Home / ready pose: all zeros except joint4 = 1.57 and joint5 = +-1.57.
#: NOTE joint5 sits exactly on its +-1.5708 limit, so any solver/controller that
#: applies a joint-limit margin will clip it slightly inwards.  That is fine.
READY_ARM_POSE: Dict[str, npt.NDArray[np.float64]] = {
    "left": np.array([0.0, 0.0, 0.0, 1.57, 1.57, 0.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0, 0.0], dtype=np.float64),
}

#: rad/s, from the URDF (j1-2 16.75, j3-4 5.45, j5-7 20.94).
ARM_VELOCITY_LIMIT = np.array(
    [16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946],
    dtype=np.float64,
)

#: N.m, from the URDF.
ARM_EFFORT_LIMIT = np.array([40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0], dtype=np.float64)

#: The only URDF variant that loads in *both* pinocchio and MuJoCo.  The other
#: two variants fail (``.dae`` parser bug / mesh path stripping).
_BUNDLE_URDF_PATH = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/urdf/robot/"
    "v10_complete_mujoco.urdf"
)

_VENDORED_URDF_CANDIDATES = (
    os.path.join("robot", "openarm", "v10_complete_mujoco.urdf"),
    os.path.join("robot", "openarm", "openarm_wristcam.urdf"),
    os.path.join("robot", "openarm", "openarm_rh56f1.urdf"),
    os.path.join("robot", "openarm", "openarm_bimanual.urdf"),
)


def default_urdf_path() -> str:
    """Resolve the OpenArm v10 URDF.

    Priority: ``$OPENARM_URDF_PATH`` -> the always-present bundle path ->
    a vendored copy under ``rsc/``.  We deliberately prefer the bundle path so
    this module does not depend on any vendoring work landing first.
    """
    env_path = os.environ.get("OPENARM_URDF_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path
    if os.path.isfile(_BUNDLE_URDF_PATH):
        return _BUNDLE_URDF_PATH
    try:
        from paradex.utils.path import rsc_path
    except Exception:
        rsc_path = None
    if rsc_path is not None:
        for rel in _VENDORED_URDF_CANDIDATES:
            candidate = os.path.join(rsc_path, rel)
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError(
        "Could not locate the OpenArm v10 URDF. Set $OPENARM_URDF_PATH or pass "
        "urdf_path explicitly."
    )


def normalize_side(side) -> str:
    """``'Left'``/``'LEFT'``/``'l'`` -> ``'left'``."""
    if side is None:
        raise ValueError("side must be 'left' or 'right', got None")
    text = str(side).strip().lower()
    if text in ("l", "left"):
        return "left"
    if text in ("r", "right"):
        return "right"
    raise ValueError(f"Unknown side: {side!r} (expected 'left' or 'right')")


def pose_error(current: npt.NDArray, target: npt.NDArray) -> Tuple[float, float]:
    """Return ``(translation_error_m, rotation_error_rad)`` between two 4x4 poses."""
    current = np.asarray(current, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pos = float(np.linalg.norm(target[:3, 3] - current[:3, 3]))
    rot = float(np.linalg.norm(pin.log3(target[:3, :3] @ current[:3, :3].T)))
    return pos, rot


def _as_pose(matrix, name: str) -> npt.NDArray[np.float64]:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 homogeneous matrix, got {matrix.shape}")
    return matrix


# --------------------------------------------------------------------------- #
# Kinematics
# --------------------------------------------------------------------------- #


class OpenArmKinematics:
    """Pinocchio-backed FK / DLS-IK for one or both OpenArm 7-DoF arms.

    Parameters
    ----------
    urdf_path:
        Path to the OpenArm URDF.  Defaults to :func:`default_urdf_path`.
    side:
        ``"left"``, ``"right"`` or ``None`` (both).  Restricting the side only
        gates the public helpers; the underlying pinocchio model is always the
        full 40-DoF model.
    joint_limit_margin:
        Solutions are clipped to ``[lower + margin, upper - margin]`` (rad).
    posture_gain:
        Default nullspace gain ``k``.
    """

    def __init__(
        self,
        urdf_path: Optional[str] = None,
        side: Optional[str] = None,
        base_frame: str = BASE_FRAME_NAME,
        joint_limit_margin: float = 0.05,
        posture_gain: float = 0.5,
    ) -> None:
        self.urdf_path = str(urdf_path) if urdf_path is not None else default_urdf_path()
        if not os.path.isfile(self.urdf_path):
            raise FileNotFoundError(f"URDF not found: {self.urdf_path}")

        self.robot = RobotWrapper(self.urdf_path)
        self.model: pin.Model = self.robot.model
        self.data: pin.Data = self.robot.data

        self.sides: Tuple[str, ...] = (
            SIDES if side is None else (normalize_side(side),)
        )
        self.base_frame = str(base_frame)
        self.joint_limit_margin = float(joint_limit_margin)
        if not np.isfinite(self.joint_limit_margin) or self.joint_limit_margin < 0.0:
            raise ValueError("joint_limit_margin must be finite and non-negative")
        self.posture_gain = float(posture_gain)

        # name -> (idx_q, idx_v).  Every OpenArm joint is a 1-DoF revolute, so
        # idx_q == idx_v, but keep both to stay honest.
        self._joint_index: Dict[str, Tuple[int, int]] = {}
        for jid in range(1, len(self.model.joints)):
            joint = self.model.joints[jid]
            if joint.nq != 1:
                continue
            self._joint_index[self.model.names[jid]] = (joint.idx_q, joint.idx_v)

        missing = [n for n in BIMANUAL_ARM_JOINT_NAMES if n not in self._joint_index]
        if missing:
            raise ValueError(f"URDF is missing OpenArm arm joints: {missing}")

        self._arm_q_idx: Dict[str, npt.NDArray[np.int_]] = {}
        self._arm_v_idx: Dict[str, npt.NDArray[np.int_]] = {}
        for s in SIDES:
            self._arm_q_idx[s] = np.array(
                [self._joint_index[n][0] for n in ARM_JOINT_NAMES[s]], dtype=int
            )
            self._arm_v_idx[s] = np.array(
                [self._joint_index[n][1] for n in ARM_JOINT_NAMES[s]], dtype=int
            )

        self._wrist_frame_id: Dict[str, int] = {}
        for s in SIDES:
            frame_name = WRIST_FRAME_NAME[s]
            frame_id = self.robot.get_link_index(frame_name)
            if frame_id >= len(self.model.frames):
                raise ValueError(f"URDF is missing the wrist frame {frame_name!r}")
            self._wrist_frame_id[s] = int(frame_id)

        self._q_lower_full = np.asarray(self.model.lowerPositionLimit, dtype=np.float64)
        self._q_upper_full = np.asarray(self.model.upperPositionLimit, dtype=np.float64)

        # A persistent full-model configuration.  fk()/ik() write the 7 arm
        # entries for the side they touch and leave the rest alone, so callers
        # can park the hands/head somewhere sensible via set_static_joints().
        self._q_full = pin.neutral(self.model)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def joint_names(self) -> List[str]:
        return list(self.model.names)

    @property
    def dof_joint_names(self) -> List[str]:
        return self.robot.dof_joint_names

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    def arm_joint_names(self, side: str) -> List[str]:
        return list(ARM_JOINT_NAMES[normalize_side(side)])

    def wrist_frame(self, side: str) -> str:
        return WRIST_FRAME_NAME[normalize_side(side)]

    def arm_q_indices(self, side: str) -> npt.NDArray[np.int_]:
        """Indices of this arm's 7 joints inside the full 40-vector."""
        return self._arm_q_idx[normalize_side(side)].copy()

    def joint_limits(self, side: str, margin: Optional[float] = None):
        """Return ``(lower7, upper7)`` in rad, optionally shrunk by ``margin``."""
        idx = self._arm_q_idx[normalize_side(side)]
        lower = self._q_lower_full[idx].copy()
        upper = self._q_upper_full[idx].copy()
        if margin is None:
            return lower, upper
        margin = float(margin)
        shrunk_lower = lower + margin
        shrunk_upper = upper - margin
        # Degenerate ranges (margin wider than the range) collapse to the midpoint.
        mid = 0.5 * (lower + upper)
        bad = shrunk_lower > shrunk_upper
        shrunk_lower[bad] = mid[bad]
        shrunk_upper[bad] = mid[bad]
        return shrunk_lower, shrunk_upper

    @staticmethod
    def velocity_limits(side: Optional[str] = None) -> npt.NDArray[np.float64]:
        del side  # identical for both arms
        return ARM_VELOCITY_LIMIT.copy()

    @staticmethod
    def effort_limits(side: Optional[str] = None) -> npt.NDArray[np.float64]:
        del side
        return ARM_EFFORT_LIMIT.copy()

    @staticmethod
    def ready_pose(side: str) -> npt.NDArray[np.float64]:
        return READY_ARM_POSE[normalize_side(side)].copy()

    @staticmethod
    def ready_pose_bimanual() -> npt.NDArray[np.float64]:
        """The 14-vector (left 1..7 then right 1..7) used by the ROS topic."""
        return np.concatenate([READY_ARM_POSE["left"], READY_ARM_POSE["right"]])

    # ------------------------------------------------------------------ #
    # Full-configuration helpers
    # ------------------------------------------------------------------ #
    def set_static_joints(self, values: Dict[str, float]) -> None:
        """Park non-arm joints (head, hands) at a fixed value for FK."""
        for name, value in values.items():
            if name not in self._joint_index:
                raise KeyError(f"Unknown joint: {name!r}")
            self._q_full[self._joint_index[name][0]] = float(value)
        self.apply_hand_mimic(self._q_full)

    def apply_hand_mimic(self, q_full: npt.NDArray) -> npt.NDArray:
        """Enforce the 12 ``<mimic>`` couplings that pinocchio/MuJoCo drop.

        Modifies ``q_full`` in place (and returns it).  Order matters: the thumb
        chain is ``thumb_3 = 1.2953 * thumb_2`` then ``thumb_4 = 0.8962 * thumb_3``.
        """
        for child in _HAND_MIMIC_ORDER:
            if child not in self._joint_index:
                continue
            parent, multiplier = HAND_MIMIC[child]
            if parent not in self._joint_index:
                continue
            q_full[self._joint_index[child][0]] = (
                multiplier * q_full[self._joint_index[parent][0]]
            )
        return q_full

    def build_full_q(
        self,
        arm_q: Optional[Dict[str, Sequence[float]]] = None,
        hand_q: Optional[Dict[str, Sequence[float]]] = None,
        head_q: Optional[Sequence[float]] = None,
        base: Optional[npt.NDArray] = None,
    ) -> npt.NDArray[np.float64]:
        """Assemble a full 40-vector, with the hand mimic couplings applied.

        ``arm_q`` / ``hand_q`` are ``{side: values}``; ``hand_q`` takes the 6
        actuated finger joints in :data:`HAND_ACTUATED_JOINT_NAMES` order.
        """
        q = (
            self._q_full.copy()
            if base is None
            else np.asarray(base, dtype=np.float64).copy()
        )
        if q.shape != (self.model.nq,):
            raise ValueError(f"base must have shape ({self.model.nq},), got {q.shape}")

        if arm_q:
            for side, values in arm_q.items():
                s = normalize_side(side)
                values = np.asarray(values, dtype=np.float64).reshape(-1)
                if values.shape != (7,):
                    raise ValueError(f"arm_q[{side!r}] must have 7 entries")
                q[self._arm_q_idx[s]] = values
        if hand_q:
            for side, values in hand_q.items():
                s = normalize_side(side)
                values = np.asarray(values, dtype=np.float64).reshape(-1)
                names = HAND_ACTUATED_JOINT_NAMES[s]
                if values.shape != (len(names),):
                    raise ValueError(f"hand_q[{side!r}] must have {len(names)} entries")
                for name, value in zip(names, values):
                    if name in self._joint_index:
                        q[self._joint_index[name][0]] = float(value)
        if head_q is not None:
            head_values = np.asarray(head_q, dtype=np.float64).reshape(-1)
            if head_values.shape != (2,):
                raise ValueError("head_q must have 2 entries")
            for name, value in zip(HEAD_JOINT_NAMES, head_values):
                if name in self._joint_index:
                    q[self._joint_index[name][0]] = float(value)

        return self.apply_hand_mimic(q)

    def joint_index_map(self) -> Dict[str, int]:
        """``joint_name -> index`` into the full configuration vector."""
        return {name: idx_q for name, (idx_q, _) in self._joint_index.items()}

    # ------------------------------------------------------------------ #
    # Forward kinematics
    # ------------------------------------------------------------------ #
    def fk(
        self,
        q_arm7: Sequence[float],
        side: str,
        q_full: Optional[npt.NDArray] = None,
    ) -> npt.NDArray[np.float64]:
        """Wrist pose (``{side}_hand_base_link``) in the ``world`` frame, metres."""
        s = normalize_side(side)
        q = self._write_arm(q_arm7, s, q_full)
        return self._fk_from_full(q, s)

    def fk_link(
        self,
        q_arm7: Sequence[float],
        side: str,
        link_name: str,
        q_full: Optional[npt.NDArray] = None,
    ) -> npt.NDArray[np.float64]:
        """FK of an arbitrary link, useful for elbow / self-collision checks."""
        s = normalize_side(side)
        q = self._write_arm(q_arm7, s, q_full)
        frame_id = self.robot.get_link_index(link_name)
        if frame_id >= len(self.model.frames):
            raise ValueError(f"Unknown link: {link_name!r}")
        self.robot.compute_forward_kinematics(q)
        return np.asarray(self.robot.get_link_pose(int(frame_id)), dtype=np.float64)

    def fk_bimanual(
        self,
        q_by_side: Dict[str, Sequence[float]],
        q_full: Optional[npt.NDArray] = None,
    ) -> Dict[str, npt.NDArray[np.float64]]:
        base = self._q_full if q_full is None else np.asarray(q_full, dtype=np.float64)
        q = base.copy()
        for side, values in q_by_side.items():
            q[self._arm_q_idx[normalize_side(side)]] = np.asarray(
                values, dtype=np.float64
            ).reshape(7)
        return {
            normalize_side(side): self._fk_from_full(q, normalize_side(side))
            for side in q_by_side
        }

    def _write_arm(self, q_arm7, side: str, q_full) -> npt.NDArray[np.float64]:
        q_arm7 = np.asarray(q_arm7, dtype=np.float64).reshape(-1)
        if q_arm7.shape != (7,):
            raise ValueError(f"q_arm7 must have 7 entries, got {q_arm7.shape}")
        if not np.all(np.isfinite(q_arm7)):
            raise ValueError("q_arm7 contains non-finite values")
        base = self._q_full if q_full is None else np.asarray(q_full, dtype=np.float64)
        if base.shape != (self.model.nq,):
            raise ValueError(
                f"q_full must have shape ({self.model.nq},), got {base.shape}"
            )
        q = base.copy()
        q[self._arm_q_idx[side]] = q_arm7
        return q

    def _fk_from_full(self, q_full, side: str) -> npt.NDArray[np.float64]:
        self.robot.compute_forward_kinematics(q_full)
        return np.asarray(
            self.robot.get_link_pose(self._wrist_frame_id[side]), dtype=np.float64
        )

    def jacobian(
        self,
        q_arm7: Sequence[float],
        side: str,
        q_full: Optional[npt.NDArray] = None,
    ) -> npt.NDArray[np.float64]:
        """6x7 wrist Jacobian in ``LOCAL_WORLD_ALIGNED`` (world axes at the frame).

        Rows are ``[vx, vy, vz, wx, wy, wz]``, matching the world-frame residual
        used by :meth:`ik`.
        """
        s = normalize_side(side)
        q = self._write_arm(q_arm7, s, q_full)
        return self._jacobian_from_full(q, s)

    def _jacobian_from_full(self, q_full, side: str) -> npt.NDArray[np.float64]:
        jac = pin.computeFrameJacobian(
            self.model,
            self.data,
            q_full,
            self._wrist_frame_id[side],
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        return np.asarray(jac[:, self._arm_v_idx[side]], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Inverse kinematics
    # ------------------------------------------------------------------ #
    def ik(
        self,
        target_T: npt.NDArray,
        q_seed7: Sequence[float],
        side: str,
        max_iters: int = 60,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        damping: float = 1e-3,
        damping_max: float = 1e-1,
        singular_threshold: float = 1e-2,
        step_scale: float = 1.0,
        max_step: float = 0.35,
        q_posture: Optional[Sequence[float]] = None,
        posture_gain: Optional[float] = None,
        posture_decay: float = 0.7,
        joint_limit_margin: Optional[float] = None,
        q_full: Optional[npt.NDArray] = None,
    ) -> Tuple[npt.NDArray[np.float64], Dict[str, object]]:
        """Damped-least-squares IK for one wrist.

        Redundancy resolution
        ---------------------
        ``posture_gain`` weights the nullspace term ``(I - J^+ J) k (q_post - q)``.
        ``posture_decay`` shrinks that gain geometrically over the iterations
        (``k_i = k * decay**i``).  The damped projector is only an approximate
        nullspace projector and the manifold curves, so an undecayed posture
        term keeps re-injecting task error and the solve stalls above tolerance
        (measured: 111/200 converged undecayed vs 199/200 with decay=0.7).
        Decaying lets the early iterations shape the elbow and the late ones
        polish the 6-D task.  In a control loop the posture term is re-applied
        every tick, so the posture is still regulated over time.

        Seeding contract (IMPORTANT, read before wiring this into a control loop)
        ------------------------------------------------------------------------
        **Pass the previous *command*, not the sensed joint state.**  The sensed
        ``q`` lags the command by the robot's tracking dynamics; if you re-seed
        from the sensor every tick, each tick can only make as much progress as
        the robot actually achieved since the last tick.  A large leader step
        then needs many ticks to converge and the teleop feels mushy and laggy.
        Seeding from the previous command makes the IK an open-loop
        pose-to-joint map that converges in one tick.  This is deliberate; the
        closed loop lives in the joint-trajectory controller on the robot.

        Returns
        -------
        (q7, info)
            ``info`` has ``converged``, ``failed``, ``iterations``, ``pos_err``
            (m), ``rot_err`` (rad), ``clipped`` (number of joints resting on a
            margin-shrunk limit), ``clipped_mask``, ``damping`` and ``reason``.
        """
        s = normalize_side(side)
        margin = (
            self.joint_limit_margin
            if joint_limit_margin is None
            else float(joint_limit_margin)
        )
        gain = self.posture_gain if posture_gain is None else float(posture_gain)
        lower, upper = self.joint_limits(s, margin=margin)

        q_seed = np.asarray(q_seed7, dtype=np.float64).reshape(-1)
        if q_seed.shape != (7,):
            raise ValueError(f"q_seed7 must have 7 entries, got {q_seed.shape}")
        if not np.all(np.isfinite(q_seed)):
            raise ValueError("q_seed7 contains non-finite values; cannot solve IK")

        q_safe = np.clip(q_seed, lower, upper)

        target = np.asarray(target_T, dtype=np.float64)
        if target.shape != (4, 4) or not np.all(np.isfinite(target)):
            # Never propagate garbage into a robot command: hold the seed.
            return q_safe, self._info(
                converged=False,
                failed=True,
                iterations=0,
                pos_err=float("nan"),
                rot_err=float("nan"),
                lower=lower,
                upper=upper,
                q=q_safe,
                damping=damping,
                reason="non-finite or malformed target pose",
            )

        posture = (
            READY_ARM_POSE[s]
            if q_posture is None
            else np.asarray(q_posture, dtype=np.float64).reshape(-1)
        )
        if posture.shape != (7,):
            raise ValueError("q_posture must have 7 entries")
        # The documented ready pose puts joint5 exactly on its limit; clip the
        # posture target into the usable range so it does not permanently pull
        # the nullspace term against the limit clip.
        posture = np.clip(posture, lower, upper)

        base_full = (
            self._q_full if q_full is None else np.asarray(q_full, dtype=np.float64)
        )
        if base_full.shape != (self.model.nq,):
            raise ValueError(
                f"q_full must have shape ({self.model.nq},), got {base_full.shape}"
            )
        q_work = base_full.copy()
        arm_idx = self._arm_q_idx[s]

        target_R = target[:3, :3]
        target_p = target[:3, 3]
        eye6 = np.eye(6, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)

        q = q_safe.copy()
        best_q = q.copy()
        best_cost = np.inf
        best_pos = np.inf
        best_rot = np.inf
        iterations = 0
        converged = False
        failed = False
        reason = "max_iters"
        lam = float(damping)

        for iterations in range(1, int(max_iters) + 1):
            q_work[arm_idx] = q
            current = self._fk_from_full(q_work, s)

            err_pos = target_p - current[:3, 3]
            err_rot = pin.log3(target_R @ current[:3, :3].T)
            err = np.concatenate([err_pos, err_rot])

            pos_err = float(np.linalg.norm(err_pos))
            rot_err = float(np.linalg.norm(err_rot))
            cost = pos_err + 0.1 * rot_err
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()
                best_pos = pos_err
                best_rot = rot_err

            if pos_err < pos_tol and rot_err < rot_tol:
                converged = True
                reason = "converged"
                break

            jac = self._jacobian_from_full(q_work, s)
            if not np.all(np.isfinite(jac)):
                failed = True
                reason = "non-finite jacobian"
                break

            # Adaptive damping (Chiaverini-style): lambda grows as the smallest
            # singular value collapses, so the solver degrades gracefully into a
            # least-squares step instead of blowing up near a singularity.
            try:
                sigma_min = float(np.linalg.svd(jac, compute_uv=False)[-1])
            except np.linalg.LinAlgError:
                sigma_min = 0.0
            if sigma_min >= singular_threshold:
                lam = float(damping)
            else:
                ratio = sigma_min / singular_threshold
                lam = float(
                    max(damping, damping_max * np.sqrt(max(0.0, 1.0 - ratio * ratio)))
                )

            jjt = jac @ jac.T + (lam * lam) * eye6
            try:
                pinv = jac.T @ np.linalg.solve(jjt, eye6)
            except np.linalg.LinAlgError:
                failed = True
                reason = "singular normal equations"
                break

            dq = step_scale * (pinv @ err)
            if gain != 0.0:
                gain_i = gain * (float(posture_decay) ** (iterations - 1))
                if gain_i > 1e-6:
                    nullspace = eye7 - pinv @ jac
                    dq = dq + nullspace @ (gain_i * (posture - q))

            if not np.all(np.isfinite(dq)):
                failed = True
                reason = "non-finite step"
                break

            step_norm = float(np.linalg.norm(dq))
            if max_step is not None and max_step > 0.0 and step_norm > max_step:
                dq *= max_step / step_norm

            q = np.clip(q + dq, lower, upper)

        if failed:
            q_out = best_q if np.all(np.isfinite(best_q)) else q_safe
            pos_err, rot_err = best_pos, best_rot
        else:
            q_out = q if np.all(np.isfinite(q)) else best_q
            q_work[arm_idx] = q_out
            current = self._fk_from_full(q_work, s)
            pos_err = float(np.linalg.norm(target_p - current[:3, 3]))
            rot_err = float(np.linalg.norm(pin.log3(target_R @ current[:3, :3].T)))
            # The final iterate was never scored inside the loop, and DLS with a
            # decaying posture term does oscillate near the tolerance boundary,
            # so keep whichever iterate is actually better.
            if pos_err + 0.1 * rot_err > best_cost and np.all(np.isfinite(best_q)):
                q_out, pos_err, rot_err = best_q, best_pos, best_rot
            converged = pos_err < pos_tol and rot_err < rot_tol
            if converged:
                reason = "converged"

        if not np.all(np.isfinite(q_out)):
            q_out = q_safe
            failed = True
            reason = "non-finite solution"
            pos_err = float("nan")
            rot_err = float("nan")

        q_out = np.clip(q_out, lower, upper)
        return q_out, self._info(
            converged=bool(converged),
            failed=bool(failed),
            iterations=int(iterations),
            pos_err=float(pos_err),
            rot_err=float(rot_err),
            lower=lower,
            upper=upper,
            q=q_out,
            damping=lam,
            reason=reason,
        )

    def ik_bimanual(
        self,
        targets: Dict[str, npt.NDArray],
        seeds: Dict[str, Sequence[float]],
        **opts,
    ) -> Tuple[Dict[str, npt.NDArray[np.float64]], Dict[str, Dict[str, object]]]:
        """Solve both wrists.

        The two arms share only a fixed torso, so independent per-side solves are
        exact (not an approximation).
        """
        solutions: Dict[str, npt.NDArray[np.float64]] = {}
        infos: Dict[str, Dict[str, object]] = {}
        for side, target in targets.items():
            s = normalize_side(side)
            seed = seeds.get(side)
            if seed is None:
                seed = seeds.get(s)
            if seed is None:
                seed = seeds.get(s.capitalize())
            if seed is None:
                seed = READY_ARM_POSE[s]
            solutions[s], infos[s] = self.ik(target, seed, s, **opts)
        return solutions, infos

    @staticmethod
    def _info(
        *,
        converged: bool,
        failed: bool,
        iterations: int,
        pos_err: float,
        rot_err: float,
        lower,
        upper,
        q,
        damping: float,
        reason: str,
    ) -> Dict[str, object]:
        clipped_mask = (q <= lower + 1e-9) | (q >= upper - 1e-9)
        return {
            "converged": bool(converged),
            "failed": bool(failed),
            "iterations": int(iterations),
            "pos_err": float(pos_err),
            "rot_err": float(rot_err),
            "clipped": int(np.count_nonzero(clipped_mask)),
            "clipped_mask": clipped_mask.copy(),
            "damping": float(damping),
            "reason": str(reason),
        }


__all__ = [
    "ARM_EFFORT_LIMIT",
    "ARM_JOINT_NAMES",
    "ARM_VELOCITY_LIMIT",
    "BASE_FRAME_NAME",
    "BIMANUAL_ARM_JOINT_NAMES",
    "HAND_ACTUATED_JOINT_NAMES",
    "HAND_MIMIC",
    "HEAD_JOINT_NAMES",
    "OpenArmKinematics",
    "READY_ARM_POSE",
    "SIDES",
    "WRIST_FRAME_NAME",
    "default_urdf_path",
    "normalize_side",
    "pose_error",
]
