"""Wrist-camera geometry for the OpenArm v10 bimanual robot.

Two Intel RealSense **D405** cameras are bolted to 3D-printed brackets on the two
wrists.  Their images are only useful once we can say where the camera was, in
the robot frame, at the instant the frame was grabbed.  This module owns that
answer: it parses the wrist-camera kinematic chain out of the URDF, composes it,
and hands back rigid transforms, projection helpers and an extrinsics export
that plugs into the rest of paradex.

Frame chain (per side, every joint ``fixed``)::

    openarm_<side>_link7
      └─ <side>_wrist_camera_mount_joint  → <side>_wrist_camera_mount_link
           └─ <side>_wrist_camera_joint   → <side>_wrist_camera_bottom_screw_frame
                └─ <side>_wrist_camera_link_joint → <side>_wrist_camera_link
                     └─ (this module)     → <side>_wrist_camera_<stream>_optical_frame

Naming / direction convention
-----------------------------
Every 4x4 in this module is named ``<to>_from_<from>`` and maps **column
vectors expressed in the "from" frame into the "to" frame**::

    p_to = T_to_from_from @ p_from        (p homogeneous, metres)

So ``base_from_camera`` takes a point in camera coordinates and returns it in
robot-base coordinates.  There is deliberately no matrix in this module whose
name does not say which way it points.

Two rotation conventions live side by side, and mixing them is the classic way
this code goes wrong:

``<side>_wrist_camera_link``  -- **REP-103 body frame**: +X forward (out of the
    lens), +Y left, +Z up.  This is the frame the URDF publishes.

``<side>_wrist_camera_<stream>_optical_frame`` -- **optical / OpenCV frame**:
    +Z forward (out of the lens), +X right, +Y down.  This is the frame a
    pinhole projection ``u = fx*X/Z + cx`` is written in, and the frame every
    intrinsics matrix in this repo belongs to.

The two differ by a constant rotation, ``rpy(-pi/2, 0, -pi/2)`` applied in the
link frame (:data:`OPTICAL_RPY` / :data:`R_LINK_FROM_OPTICAL`).

.. warning::
   **The optical frames are not in the shipped URDF.**  Upstream gates them
   behind the xacro arg ``wrist_camera_nominal_extrinsics``, which defaults to
   ``false``.  This module computes them instead, which is why
   :data:`OPTICAL_RPY` is asserted in the test suite.

.. warning::
   The bundle README flags the xacro arg ``camera_roll_180`` as **UNVERIFIED**.
   If the live D405 feed comes out upside down, the URDF is wrong by a 180 deg
   roll about the optical axis.  Rather than force a URDF rebuild, every entry
   point here takes ``roll_180=True`` to apply that correction at runtime.  See
   ``docs/openarm_wristcam.md``.

Verified numbers (regression fixtures, see ``tests/test_openarm_wristcam.py``)::

    link7_from_camera_link, left :  xyz (0.105130, -0.008921, 0.070390) m
                                    rpy (0, -1.221730, pi)
    link7_from_camera_link, right:  xyz (0.105131, -0.009086, 0.070390) m
                                    rpy (0, -1.221730, pi)
    optical axis                 :  exactly 20.00 deg off link7 +Z
    camera_link +X in link7      :  (-0.34202, 0, 0.93969)
    zero-pose world FK           :  left  [0.1051,  0.1624, 0.1916]
                                    right [0.1051, -0.1444, 0.1916]

This module stands alone: it uses pinocchio directly plus a small ElementTree
URDF read, and does not import the other ``paradex.robot.openarm`` modules.
"""

from __future__ import annotations

import glob
import math
import os
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "SIDES",
    "D405_SUBFRAMES",
    "D405_SUBFRAME_OFFSETS",
    "OPTICAL_RPY",
    "R_LINK_FROM_OPTICAL",
    "NOMINAL_TILT_DEG",
    "D405_MASS_KG",
    "D405_COLLISION_BOX_M",
    "WRIST_CAM_BRACKET_MASS_KG",
    "ARM_JOINT_ORDER_14",
    "HEAD_JOINT_ORDER",
    "MIMIC_LAWS",
    "WristCamChain",
    "D405Intrinsics",
    "default_urdf_path",
    "link7_frame",
    "camera_link_frame",
    "optical_frame_name",
    "load_wristcam_chain",
    "apply_mimic_joints",
    "resolve_qpos",
    "wrist_camera_pose_in_link7",
    "wrist_camera_optical_in_link7",
    "wrist_camera_pose",
    "link7_pose",
    "d405_nominal_intrinsics",
    "project_points",
    "unproject",
    "camera_rays",
    "wristcam_extrinsics",
    "save_wristcam_extrinsics",
]


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

SIDES: Tuple[str, str] = ("left", "right")

#: D405 sub-streams.  On a D405 the colour imager *is* the left infrared imager,
#: so ``color``, ``depth`` and ``infra1`` are the exact same physical frame; only
#: ``infra2`` (the right IR imager) is offset, by the 18 mm stereo baseline.
D405_SUBFRAMES: Tuple[str, ...] = ("color", "depth", "infra1", "infra2")

#: Sub-frame origin offsets from ``<side>_wrist_camera_link``, expressed in the
#: camera-link (REP-103) frame, metres.  These match what upstream's xacro emits
#: when ``wrist_camera_nominal_extrinsics:=true``.
D405_SUBFRAME_OFFSETS: Dict[str, Tuple[float, float, float]] = {
    "color": (0.0, 0.0, 0.0),
    "depth": (0.0, 0.0, 0.0),
    "infra1": (0.0, 0.0, 0.0),
    "infra2": (0.0, -0.018, 0.0),
}

#: REP-103 body frame -> optical frame, as fixed-axis roll/pitch/yaw.
OPTICAL_RPY: Tuple[float, float, float] = (-math.pi / 2.0, 0.0, -math.pi / 2.0)

#: Nominal optical-axis tilt off ``link7`` +Z, degrees (exact by construction:
#: the URDF pitches the camera by ``-1.2217304763960306`` rad = -70 deg, and the
#: REP-103 -> optical rotation takes the remaining 90 deg back out).
NOMINAL_TILT_DEG: float = 20.0

D405_MASS_KG: float = 0.072
D405_COLLISION_BOX_M: Tuple[float, float, float] = (0.023, 0.042, 0.042)
WRIST_CAM_BRACKET_MASS_KG: float = 0.0284

#: Arm joints in the order the rest of the repo uses for 14-DoF vectors
#: (``TARGET_QPOS_ORDER`` in ``src/util/robot/project/project_all_openarm.py``).
ARM_JOINT_ORDER_14: Tuple[str, ...] = tuple(
    [f"openarm_left_joint{i}" for i in range(1, 8)]
    + [f"openarm_right_joint{i}" for i in range(1, 8)]
)

#: Head joints, prefixed onto 16-DoF ``/openarm/joint_states``-ordered vectors.
HEAD_JOINT_ORDER: Tuple[str, str] = ("openarm_head_pitch", "openarm_head_yaw")

#: ``child -> (parent, multiplier)`` for the 12 ``<mimic>`` joints in the URDF.
#: **Both pinocchio and MuJoCo silently ignore ``<mimic>``** (``nq == 40``,
#: ``neq == 0``), so anything that poses the hands has to apply these itself.
#: Note ``thumb_4`` mimics ``thumb_3``, which itself mimics ``thumb_2`` -- the
#: law is *chained* and must be evaluated in dependency order.
MIMIC_LAWS: Dict[str, Tuple[str, float]] = {}
for _side in SIDES:
    MIMIC_LAWS[f"{_side}_hand_thumb_3_joint"] = (f"{_side}_hand_thumb_2_joint", 1.2953)
    MIMIC_LAWS[f"{_side}_hand_thumb_4_joint"] = (f"{_side}_hand_thumb_3_joint", 0.8962)
    for _finger in ("index", "middle", "ring", "little"):
        MIMIC_LAWS[f"{_side}_hand_{_finger}_2_joint"] = (
            f"{_side}_hand_{_finger}_1_joint",
            1.1545,
        )
del _side, _finger

#: Evaluation order for :data:`MIMIC_LAWS` (parents before children).
_MIMIC_EVAL_ORDER: Tuple[str, ...] = tuple(
    [f"{s}_hand_thumb_3_joint" for s in SIDES]
    + [f"{s}_hand_thumb_4_joint" for s in SIDES]
    + [
        f"{s}_hand_{f}_2_joint"
        for s in SIDES
        for f in ("index", "middle", "ring", "little")
    ]
)

#: Home / ready pose: zeros except ``joint4 = 1.57`` on both arms and
#: ``joint5 = +1.57`` (left) / ``-1.57`` (right).
READY_POSE: Dict[str, float] = {
    "openarm_left_joint4": 1.57,
    "openarm_right_joint4": 1.57,
    "openarm_left_joint5": 1.57,
    "openarm_right_joint5": -1.57,
}

#: Absolute fallback for the wrist-camera URDF.  Unit 1 vendors a copy into the
#: repo; :func:`default_urdf_path` prefers the vendored copy when it exists.
BUNDLE_URDF_PATH = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/urdf/robot/"
    "v10_complete_mujoco.urdf"
)

#: Environment override, checked first by :func:`default_urdf_path`.
URDF_ENV_VAR = "PARADEX_OPENARM_URDF"

_VENDORED_DIRS = ("openarm_v10", "openarm")
_VENDORED_PREFERRED_NAMES = (
    "v10_complete_mujoco.urdf",
    "v10_complete.urdf",
    "v10_complete_relative.urdf",
)


# --------------------------------------------------------------------------- #
# Small rigid-transform helpers (no scipy dependency, URDF fixed-axis rpy)
# --------------------------------------------------------------------------- #


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> 3x3 rotation, i.e. ``Rz(y) Ry(p) Rx(r)``."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rpy_to_matrix` (pitch restricted to ``[-pi/2, pi/2]``)."""
    R = np.asarray(R, dtype=np.float64)
    sp = -R[2, 0]
    sp = min(1.0, max(-1.0, float(sp)))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-9:  # gimbal lock: fold roll into yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    else:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


def make_transform(
    xyz: Sequence[float] = (0.0, 0.0, 0.0), rpy: Sequence[float] = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """Build a 4x4 rigid transform from a URDF-style ``xyz`` / ``rpy`` origin."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a rigid 4x4 (transpose the rotation, no ``np.linalg.inv``)."""
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def is_rigid(T: np.ndarray, tol: float = 1e-9) -> bool:
    """True when ``T`` is a valid 4x4 rigid transform (``R'R = I``, ``det R = +1``)."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        return False
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=tol):
        return False
    if not np.isclose(np.linalg.det(R), 1.0, atol=tol):
        return False
    return bool(np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol))


#: ``camera_link_from_optical``.  Columns are the optical axes written in the
#: REP-103 camera-link frame: optical +X (right) -> link -Y, optical +Y (down)
#: -> link -Z, optical +Z (forward) -> link +X.
R_LINK_FROM_OPTICAL: np.ndarray = rpy_to_matrix(OPTICAL_RPY)

#: ``camera_link_from_optical`` as a 4x4.
T_LINK_FROM_OPTICAL: np.ndarray = make_transform(rpy=OPTICAL_RPY)

#: The ``camera_roll_180`` correction: 180 deg about the camera-link +X axis,
#: which is the optical axis.  Post-multiplied onto ``*_from_camera_link``.
#: Equivalent to 180 deg about optical +Z, and involutive (``Rx(pi)^2 == I``).
T_ROLL_180: np.ndarray = make_transform(rpy=(math.pi, 0.0, 0.0))

#: MuJoCo cameras look down their own **-Z** with +X right and +Y up (OpenGL).
#: The optical frame looks down +Z with +Y down, so the two differ by
#: ``Rx(pi)``.  ``mujoco_cam_from_optical == optical_from_mujoco_cam``.
T_OPTICAL_FROM_MUJOCO_CAM: np.ndarray = make_transform(rpy=(math.pi, 0.0, 0.0))


# --------------------------------------------------------------------------- #
# Frame / joint naming
# --------------------------------------------------------------------------- #


def _check_side(side: str) -> str:
    side = str(side).lower()
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return side


def _check_subframe(subframe: Optional[str]) -> Optional[str]:
    if subframe is None:
        return None
    subframe = str(subframe).lower()
    if subframe not in D405_SUBFRAME_OFFSETS:
        raise ValueError(
            f"subframe must be one of {D405_SUBFRAMES} (or None), got {subframe!r}"
        )
    return subframe


def link7_frame(side: str) -> str:
    """URDF link name of the wrist flange the camera bracket bolts to."""
    return f"openarm_{_check_side(side)}_link7"


def camera_link_frame(side: str) -> str:
    """URDF link name of the D405 body frame (REP-103)."""
    return f"{_check_side(side)}_wrist_camera_link"


def mount_link_frame(side: str) -> str:
    """URDF link name of the 3D-printed bracket."""
    return f"{_check_side(side)}_wrist_camera_mount_link"


def optical_frame_name(side: str, subframe: str = "color") -> str:
    """Name the optical frame would have if ``wrist_camera_nominal_extrinsics:=true``.

    These frames are **not** in the shipped URDF -- this module computes them.
    The name is returned so exports and TF-style consumers can agree on it.
    """
    return f"{_check_side(side)}_wrist_camera_{_check_subframe(subframe)}_optical_frame"


def subframe_name(side: str, subframe: str = "color") -> str:
    """Name of the REP-103 sub-stream frame (``*_color_frame`` etc.)."""
    return f"{_check_side(side)}_wrist_camera_{_check_subframe(subframe)}_frame"


def chain_joint_names(side: str) -> Tuple[str, str, str]:
    """The three fixed joints from ``link7`` down to ``*_wrist_camera_link``."""
    side = _check_side(side)
    return (
        f"{side}_wrist_camera_mount_joint",
        f"{side}_wrist_camera_joint",
        f"{side}_wrist_camera_link_joint",
    )


# --------------------------------------------------------------------------- #
# URDF discovery + chain parsing
# --------------------------------------------------------------------------- #


def _repo_rsc_robot_dir() -> Optional[str]:
    try:
        from paradex.utils.path import rsc_path  # local import: keeps this module light
    except Exception:  # pragma: no cover - only if paradex.utils is unavailable
        return None
    return os.path.normpath(os.path.join(rsc_path, "robot"))


def _urdf_has_wristcam(path: str) -> bool:
    """Cheap text probe: does this URDF actually carry the wrist-camera chain?"""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return False
    return all(
        f'<joint name="{name}"' in text
        for name in chain_joint_names("left") + chain_joint_names("right")
    )


def _candidate_urdf_paths() -> Tuple[str, ...]:
    candidates = []
    env = os.environ.get(URDF_ENV_VAR)
    if env:
        candidates.append(env)

    rsc_robot = _repo_rsc_robot_dir()
    if rsc_robot is not None:
        for sub in _VENDORED_DIRS:
            d = os.path.join(rsc_robot, sub)
            for name in _VENDORED_PREFERRED_NAMES:
                candidates.append(os.path.join(d, name))
            candidates.extend(sorted(glob.glob(os.path.join(d, "*.urdf"))))

    candidates.append(BUNDLE_URDF_PATH)

    seen, out = set(), []
    for c in candidates:
        c = os.path.normpath(c)
        if c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def default_urdf_path() -> str:
    """Locate the OpenArm v10 URDF that carries the wrist-camera chain.

    Search order:

    1. ``$PARADEX_OPENARM_URDF``.
    2. The vendored copy under ``rsc/robot/openarm_v10/`` (or ``rsc/robot/openarm/``).
    3. The absolute bundle path, :data:`BUNDLE_URDF_PATH`.

    A candidate is only accepted if it actually contains all six wrist-camera
    joints, so a partial vendoring silently falling back is not possible.
    """
    tried = _candidate_urdf_paths()
    for path in tried:
        if os.path.isfile(path) and _urdf_has_wristcam(path):
            return path
    raise FileNotFoundError(
        "No OpenArm URDF with the wrist-camera chain found. Tried:\n  "
        + "\n  ".join(tried)
        + f"\nSet ${URDF_ENV_VAR} to point at one."
    )


def _parse_origin(joint_el: ET.Element) -> np.ndarray:
    origin = joint_el.find("origin")
    xyz = (0.0, 0.0, 0.0)
    rpy = (0.0, 0.0, 0.0)
    if origin is not None:
        if origin.get("xyz"):
            xyz = tuple(float(v) for v in origin.get("xyz").split())
        if origin.get("rpy"):
            rpy = tuple(float(v) for v in origin.get("rpy").split())
    return make_transform(xyz, rpy)


@dataclass(frozen=True)
class WristCamChain:
    """The parsed ``link7 -> *_wrist_camera_link`` chain for one side.

    Every value here is read out of the URDF at load time -- nothing is
    hardcoded -- so if the URDF moves, this follows and the regression test in
    ``tests/test_openarm_wristcam.py`` catches the change.
    """

    side: str
    urdf_path: str
    #: joint name -> 4x4 ``child_from_parent``... no: ``parent_from_child``.
    #: A URDF ``<origin>`` on a fixed joint places the *child* frame in the
    #: *parent* frame, so each matrix is ``parent_from_child``.
    joint_origins: Tuple[Tuple[str, np.ndarray], ...]
    #: ``link7_from_camera_link``: camera-link coords -> link7 coords.
    link7_from_camera_link: np.ndarray

    @property
    def origins(self) -> Dict[str, np.ndarray]:
        return {name: T.copy() for name, T in self.joint_origins}

    @property
    def xyz(self) -> np.ndarray:
        """Camera-link origin in ``link7`` coordinates, metres."""
        return self.link7_from_camera_link[:3, 3].copy()

    @property
    def rpy(self) -> np.ndarray:
        """Camera-link orientation in ``link7``, fixed-axis rpy."""
        return matrix_to_rpy(self.link7_from_camera_link[:3, :3])

    @property
    def forward_axis_in_link7(self) -> np.ndarray:
        """Camera-link +X (the optical axis) written in ``link7`` coordinates."""
        return self.link7_from_camera_link[:3, 0].copy()

    @property
    def tilt_deg(self) -> float:
        """Angle between the optical axis and ``link7`` +Z, degrees."""
        v = self.forward_axis_in_link7
        c = float(np.clip(v[2] / np.linalg.norm(v), -1.0, 1.0))
        return math.degrees(math.acos(c))


@lru_cache(maxsize=8)
def _parse_urdf_joints(urdf_path: str) -> Dict[str, np.ndarray]:
    root = ET.parse(urdf_path).getroot()
    out: Dict[str, np.ndarray] = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name is None:
            continue
        out[name] = _parse_origin(joint)
    return out


@lru_cache(maxsize=8)
def load_wristcam_chain(side: str, urdf_path: Optional[str] = None) -> WristCamChain:
    """Parse and compose the wrist-camera chain for ``side`` out of the URDF.

    Cached per ``(side, urdf_path)``.  Pass ``urdf_path=None`` to use
    :func:`default_urdf_path`.
    """
    side = _check_side(side)
    path = os.path.normpath(urdf_path) if urdf_path else default_urdf_path()
    joints = _parse_urdf_joints(path)

    names = chain_joint_names(side)
    missing = [n for n in names if n not in joints]
    if missing:
        raise KeyError(
            f"URDF {path} is missing wrist-camera joint(s) {missing}. "
            "It was probably generated without the wrist cameras."
        )

    T = np.eye(4, dtype=np.float64)
    origins = []
    for name in names:
        origins.append((name, joints[name].copy()))
        T = T @ joints[name]

    if not is_rigid(T, tol=1e-9):
        raise ValueError(f"Composed chain for {side} is not a rigid transform: {T!r}")

    return WristCamChain(
        side=side,
        urdf_path=path,
        joint_origins=tuple(origins),
        link7_from_camera_link=T,
    )


# --------------------------------------------------------------------------- #
# link7-relative poses
# --------------------------------------------------------------------------- #


def wrist_camera_pose_in_link7(
    side: str,
    *,
    optical: bool = False,
    subframe: Optional[str] = None,
    roll_180: bool = False,
    urdf_path: Optional[str] = None,
) -> np.ndarray:
    """``link7_from_camera``: camera coords -> ``openarm_<side>_link7`` coords.

    Parameters
    ----------
    side : {'left', 'right'}
    optical : bool
        ``False`` (default) returns the **REP-103** camera frame (+X forward,
        +Y left, +Z up), which is what the URDF publishes.  ``True`` returns the
        **optical / OpenCV** frame (+Z forward, +X right, +Y down), which is the
        frame intrinsics and :func:`project_points` live in.
    subframe : {'color', 'depth', 'infra1', 'infra2'} or None
        Which D405 sub-stream.  ``None`` (default) is the camera body frame
        itself.  On a D405 ``color == depth == infra1`` exactly; only ``infra2``
        differs, by the 18 mm stereo baseline.
    roll_180 : bool
        Apply the **unverified** ``camera_roll_180`` correction (180 deg about
        the optical axis).  Default ``False`` matches the shipped URDF.
    urdf_path : str, optional
        Override the URDF.  Defaults to :func:`default_urdf_path`.

    Returns
    -------
    (4, 4) float64 rigid transform.
    """
    chain = load_wristcam_chain(_check_side(side), urdf_path)
    T = chain.link7_from_camera_link.copy()

    # The physical roll happens at the mount, i.e. before anything internal to
    # the camera, so it is applied to the camera-link frame first and the
    # sub-stream offsets ride along with it.
    if roll_180:
        T = T @ T_ROLL_180

    subframe = _check_subframe(subframe)
    if subframe is not None:
        T = T @ make_transform(D405_SUBFRAME_OFFSETS[subframe])

    if optical:
        T = T @ T_LINK_FROM_OPTICAL
    return T


def wrist_camera_optical_in_link7(
    side: str,
    *,
    subframe: str = "color",
    roll_180: bool = False,
    urdf_path: Optional[str] = None,
) -> np.ndarray:
    """``link7_from_optical``: optical (OpenCV) coords -> ``link7`` coords.

    Convenience wrapper for ``wrist_camera_pose_in_link7(..., optical=True)``
    that defaults ``subframe`` to ``'color'``.
    """
    return wrist_camera_pose_in_link7(
        side,
        optical=True,
        subframe=subframe,
        roll_180=roll_180,
        urdf_path=urdf_path,
    )


# --------------------------------------------------------------------------- #
# Joint-configuration handling
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=4)
def _pin_model(urdf_path: str):
    """Cached ``(model, data)`` for one URDF.

    The ``pin.Data`` is **shared** by every caller, and each FK call overwrites
    it, so this module is **not thread-safe**: two threads calling
    :func:`wrist_camera_pose` concurrently can interleave their
    ``forwardKinematics`` and read each other's results.  Every public function
    here re-runs FK before reading and copies the result out, so single-threaded
    use is always correct.  If you need concurrency, build your own
    ``pin.Data`` per thread.
    """
    import pinocchio as pin

    model = pin.buildModelFromUrdf(urdf_path)
    return model, model.createData()


@lru_cache(maxsize=4)
def joint_order(urdf_path: Optional[str] = None) -> Tuple[str, ...]:
    """Joint names in pinocchio's ``q`` order for this URDF.

    Pinocchio sorts a body's child joints alphabetically, so this is **not** the
    URDF/MuJoCo declaration order for the hand joints.  Always index by name.
    """
    path = os.path.normpath(urdf_path) if urdf_path else default_urdf_path()
    model, _ = _pin_model(path)
    return tuple(
        name for i, name in enumerate(model.names) if model.nqs[i] > 0
    )


def apply_mimic_joints(qmap: Mapping[str, float]) -> Dict[str, float]:
    """Fill in the 12 ``<mimic>`` joints that pinocchio and MuJoCo both ignore.

    ``thumb_4`` mimics ``thumb_3`` which mimics ``thumb_2``, so the laws are
    applied in dependency order.  Values already present for a mimic child are
    overwritten -- the URDF says they are not free.
    """
    out = dict(qmap)
    for child in _MIMIC_EVAL_ORDER:
        parent, mult = MIMIC_LAWS[child]
        if parent in out:
            out[child] = mult * float(out[parent])
    return out


QLike = Union[None, Mapping[str, float], Sequence[float], np.ndarray]


def resolve_qpos(
    q: QLike = None,
    *,
    urdf_path: Optional[str] = None,
    apply_mimic: bool = True,
) -> np.ndarray:
    """Normalise a joint configuration into pinocchio's ``q`` vector.

    Accepted inputs:

    ``None``
        All zeros (the URDF zero pose).
    ``Mapping[str, float]``
        Joint name -> value; unnamed joints stay at zero.
    length-14 array
        Arm joints in :data:`ARM_JOINT_ORDER_14` (the repo's ``TARGET_QPOS_ORDER``).
    length-16 array
        :data:`HEAD_JOINT_ORDER` followed by the 14 arm joints
        (``/openarm/joint_states`` layout after reordering).
    length-``model.nq`` array
        Taken as-is, already in pinocchio order.

    ``apply_mimic`` runs :func:`apply_mimic_joints` first for the mapping /
    short-vector forms.  A full-length vector is trusted verbatim.
    """
    path = os.path.normpath(urdf_path) if urdf_path else default_urdf_path()
    model, _ = _pin_model(path)
    names = joint_order(path)
    nq = model.nq

    if q is None:
        return np.zeros(nq, dtype=np.float64)

    if isinstance(q, Mapping):
        qmap = {str(k): float(v) for k, v in q.items()}
        unknown = [k for k in qmap if k not in names]
        if unknown:
            raise KeyError(f"Unknown joint name(s) for {path}: {sorted(unknown)}")
        if apply_mimic:
            qmap = apply_mimic_joints(qmap)
        vec = np.zeros(nq, dtype=np.float64)
        index = {n: i for i, n in enumerate(names)}
        for k, v in qmap.items():
            vec[index[k]] = v
        return vec

    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size == nq:
        return arr.copy()
    if arr.size == 14:
        qmap = dict(zip(ARM_JOINT_ORDER_14, arr))
        return resolve_qpos(qmap, urdf_path=path, apply_mimic=apply_mimic)
    if arr.size == 16:
        qmap = dict(zip(HEAD_JOINT_ORDER + ARM_JOINT_ORDER_14, arr))
        return resolve_qpos(qmap, urdf_path=path, apply_mimic=apply_mimic)
    raise ValueError(
        f"Cannot interpret a length-{arr.size} joint vector; expected 14, 16 or {nq} "
        "(or a {name: value} mapping)."
    )


def ready_qpos(urdf_path: Optional[str] = None) -> np.ndarray:
    """The home/ready configuration as a full pinocchio ``q`` vector."""
    return resolve_qpos(READY_POSE, urdf_path=urdf_path)


# --------------------------------------------------------------------------- #
# World-frame poses
# --------------------------------------------------------------------------- #

_FRAMES = ("link7", "base", "world")


def _frame_pose(name: str, q: QLike, urdf_path: Optional[str]) -> np.ndarray:
    """``base_from_<name>`` by pinocchio FK at configuration ``q``."""
    import pinocchio as pin

    path = os.path.normpath(urdf_path) if urdf_path else default_urdf_path()
    model, data = _pin_model(path)
    qvec = resolve_qpos(q, urdf_path=path)
    if not model.existFrame(name):
        raise KeyError(f"URDF {path} has no frame named {name!r}")
    fid = model.getFrameId(name)
    pin.forwardKinematics(model, data, qvec)
    return np.array(pin.updateFramePlacement(model, data, fid).homogeneous, dtype=np.float64)


def link7_pose(
    q: QLike = None,
    side: str = "left",
    *,
    world_from_base: Optional[np.ndarray] = None,
    urdf_path: Optional[str] = None,
) -> np.ndarray:
    """``base_from_link7`` (or ``world_from_link7`` if ``world_from_base`` is given)."""
    T = _frame_pose(link7_frame(side), q, urdf_path)
    if world_from_base is not None:
        T = np.asarray(world_from_base, dtype=np.float64) @ T
    return T


def wrist_camera_pose(
    q: QLike = None,
    side: str = "left",
    *,
    frame: str = "world",
    optical: bool = False,
    subframe: Optional[str] = None,
    roll_180: bool = False,
    world_from_base: Optional[np.ndarray] = None,
    urdf_path: Optional[str] = None,
) -> np.ndarray:
    """``<frame>_from_camera``: camera coords -> the requested frame.

    Parameters
    ----------
    q : None | mapping | array
        Joint configuration; see :func:`resolve_qpos`.  Ignored when
        ``frame='link7'`` (that pose is configuration-independent).
    side : {'left', 'right'}
    frame : {'world', 'base', 'link7'}
        ``'link7'``  -- relative to ``openarm_<side>_link7``.
        ``'base'``   -- relative to the URDF root link (``world`` link at the
        robot base), via pinocchio FK.
        ``'world'``  -- same as ``'base'`` unless ``world_from_base`` is given,
        in which case it is left-multiplied.  Pass the repo's ``C2R.npy`` there
        (it is ``world_from_robot``; see :func:`wristcam_extrinsics`) to land in
        the camera-rig / COLMAP world frame.
    optical : bool
        Return the optical (OpenCV, +Z forward) frame instead of the REP-103
        camera-link frame.
    subframe : {'color', 'depth', 'infra1', 'infra2'} or None
    roll_180 : bool
        Apply the unverified ``camera_roll_180`` correction.
    world_from_base : (4, 4), optional
    urdf_path : str, optional

    Returns
    -------
    (4, 4) float64 rigid transform.
    """
    side = _check_side(side)
    frame = str(frame).lower()
    if frame not in _FRAMES:
        raise ValueError(f"frame must be one of {_FRAMES}, got {frame!r}")

    link7_from_camera = wrist_camera_pose_in_link7(
        side,
        optical=optical,
        subframe=subframe,
        roll_180=roll_180,
        urdf_path=urdf_path,
    )
    if frame == "link7":
        if world_from_base is not None:
            raise ValueError("world_from_base is meaningless with frame='link7'")
        return link7_from_camera

    base_from_link7 = _frame_pose(link7_frame(side), q, urdf_path)
    T = base_from_link7 @ link7_from_camera

    if frame == "world" and world_from_base is not None:
        T = np.asarray(world_from_base, dtype=np.float64) @ T
    elif frame == "base" and world_from_base is not None:
        raise ValueError("world_from_base is only applied for frame='world'")
    return T


# --------------------------------------------------------------------------- #
# Intrinsics
# --------------------------------------------------------------------------- #

#: Datasheet nominal for the Intel RealSense D405 depth/RGB imager.
D405_NOMINAL_HFOV_DEG: float = 87.0
#: Native sensor resolution the nominal FOV refers to.
D405_NATIVE_RESOLUTION: Tuple[int, int] = (1280, 720)


@dataclass(frozen=True)
class D405Intrinsics:
    """Pinhole intrinsics for one D405 stream, in the **optical / OpenCV** frame.

    ``K`` maps a point ``(X, Y, Z)`` in optical coordinates (metres, +Z out of
    the lens) to pixels as ``u = fx*X/Z + cx``, ``v = fy*Y/Z + cy``, with the
    pixel origin at the **centre of the top-left pixel** and +v pointing down.

    ``source`` is the whole point of this class.  It is either ``'measured'``
    (read off the camera's own calibration at capture time -- what unit 11
    records) or ``'nominal'`` (a datasheet-derived guess).  Silently
    substituting nominal for measured is exactly how projection code goes
    quietly wrong, so the field is required, it is carried into every export,
    and :func:`project_points` warns once per process when it sees a nominal
    one.
    """

    K: np.ndarray
    width: int
    height: int
    dist: np.ndarray
    source: str
    stream: str = "color"
    serial: Optional[str] = None

    def __post_init__(self):
        K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(
            self.dist if self.dist is not None else np.zeros(5), dtype=np.float64
        ).reshape(-1)
        if self.source not in ("measured", "nominal"):
            raise ValueError(
                f"source must be 'measured' or 'nominal', got {self.source!r}"
            )
        if self.stream not in D405_SUBFRAMES:
            raise ValueError(f"stream must be one of {D405_SUBFRAMES}, got {self.stream!r}")
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise ValueError("width and height must be positive")
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "dist", dist)
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))

    # -- accessors ---------------------------------------------------------- #
    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def is_measured(self) -> bool:
        return self.source == "measured"

    @property
    def hfov_deg(self) -> float:
        return 2.0 * math.degrees(math.atan2(0.5 * self.width, self.fx))

    @property
    def vfov_deg(self) -> float:
        return 2.0 * math.degrees(math.atan2(0.5 * self.height, self.fy))

    # -- constructors ------------------------------------------------------- #
    @classmethod
    def from_measured(
        cls,
        K,
        width: int,
        height: int,
        dist=None,
        *,
        stream: str = "color",
        serial: Optional[str] = None,
    ) -> "D405Intrinsics":
        """Build from a camera's own calibration.  Always prefer this."""
        return cls(
            K=K,
            width=width,
            height=height,
            dist=np.zeros(5) if dist is None else dist,
            source="measured",
            stream=stream,
            serial=serial,
        )

    @classmethod
    def from_realsense(cls, intr, *, stream: str = "color", serial: Optional[str] = None):
        """Build from a ``pyrealsense2.intrinsics``-like object or a plain dict.

        Accepts anything exposing ``fx, fy, ppx, ppy, width, height`` (and
        optionally ``coeffs``) as attributes or dict keys -- which is what
        unit 11's D405 recorder writes alongside each clip.  Marked
        ``source='measured'``.
        """

        def get(name, default=None):
            if isinstance(intr, Mapping):
                return intr.get(name, default)
            return getattr(intr, name, default)

        fx, fy = get("fx"), get("fy")
        ppx, ppy = get("ppx", get("cx")), get("ppy", get("cy"))
        width, height = get("width"), get("height")
        if None in (fx, fy, ppx, ppy, width, height):
            raise ValueError(
                "RealSense intrinsics need fx, fy, ppx/cx, ppy/cy, width, height; "
                f"got {intr!r}"
            )
        K = np.array(
            [[float(fx), 0.0, float(ppx)], [0.0, float(fy), float(ppy)], [0.0, 0.0, 1.0]]
        )
        coeffs = get("coeffs", get("dist", None))
        return cls.from_measured(
            K,
            int(width),
            int(height),
            np.zeros(5) if coeffs is None else np.asarray(coeffs, dtype=np.float64),
            stream=stream,
            serial=serial or get("serial"),
        )

    # -- derived ------------------------------------------------------------ #
    def scaled(self, width: int, height: int) -> "D405Intrinsics":
        """Rescale to another resolution (assumes the same field of view)."""
        sx = float(width) / float(self.width)
        sy = float(height) / float(self.height)
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return replace(self, K=K, width=int(width), height=int(height))

    def to_paradex_dict(self) -> Dict[str, object]:
        """Emit the intrinsics dict shape used by ``paradex.calibration.utils``.

        Keys match ``load_camparam`` (``original_intrinsics``,
        ``intrinsics_undistort``, ``dist_params``, ``height``, ``width``), so the
        result drops straight into ``BatchRenderer(intrinsics, extrinsics)``.
        ``intrinsics_undistort`` equals ``original_intrinsics`` here because
        RealSense already delivers rectified colour/depth streams; the extra
        ``source`` / ``stream`` / ``serial`` keys are additive and ignored by
        the existing consumers.
        """
        return {
            "original_intrinsics": self.K.copy(),
            "intrinsics_undistort": self.K.copy(),
            "dist_params": self.dist.copy(),
            "height": self.height,
            "width": self.width,
            "source": self.source,
            "stream": self.stream,
            "serial": self.serial,
        }

    def opengl_projection(self, near: float = 0.01, far: float = 2.0) -> np.ndarray:
        """OpenGL 4x4 projection for this ``K``, for nvdiffrast/``BatchRenderer``.

        Delegates to :func:`paradex.image.projection.intr_opencv_to_opengl_proj`.
        Note ``BatchRenderer`` already applies this *and* a ``diag(1, -1, -1, 1)``
        z-flip internally -- feed it ``to_paradex_dict()`` plus a **world->camera**
        ``(3, 4)`` extrinsic and let it do the conversion.  This method is for
        the cases where you drive nvdiffrast yourself.
        """
        from paradex.image.projection import intr_opencv_to_opengl_proj

        return intr_opencv_to_opengl_proj(self.K, self.width, self.height, near, far)


def d405_nominal_intrinsics(
    width: int = 848, height: int = 480, *, stream: str = "color"
) -> D405Intrinsics:
    """Datasheet-derived **fallback** intrinsics for a D405.  Not a calibration.

    Derivation: the D405 imager is ``1280 x 720`` with a nominal ``87 deg``
    horizontal FOV, so ``f = (1280/2) / tan(87 deg / 2) = 674.4 px`` at native
    resolution.  RealSense's ``848 x 480`` mode is the same field scaled down,
    so ``f`` scales with width: ``fx = fy = 674.4 * 848/1280 = 446.8 px``.
    Pixels are square, hence ``fy == fx``.  The principal point is taken at the
    image centre, ``cx = width/2 = 424.0``, ``cy = height/2 = 240.0``, giving a
    vertical FOV of ``~56.2 deg``.  Distortion is taken as zero because the
    D405 colour/depth streams come out already rectified.

    Expect a few percent of error against a real unit -- a real D405 has its
    principal point a few pixels off centre and ``f`` a few px off nominal.  Use
    :meth:`D405Intrinsics.from_realsense` with the values the camera reports at
    capture time whenever you have them; ``source`` will say which you used.
    """
    native_w, _native_h = D405_NATIVE_RESOLUTION
    f_native = (native_w / 2.0) / math.tan(math.radians(D405_NOMINAL_HFOV_DEG) / 2.0)
    f = f_native * (width / native_w)  # square pixels: fx == fy
    K = np.array(
        [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return D405Intrinsics(
        K=K,
        width=width,
        height=height,
        dist=np.zeros(5),
        source="nominal",
        stream=stream,
    )


_NOMINAL_WARNED: set = set()


def _warn_if_nominal(intrinsics: D405Intrinsics, where: str) -> None:
    if intrinsics.is_measured:
        return
    key = (where, intrinsics.stream, intrinsics.width, intrinsics.height)
    if key in _NOMINAL_WARNED:
        return
    _NOMINAL_WARNED.add(key)
    warnings.warn(
        f"{where}() is using NOMINAL D405 intrinsics ({intrinsics.width}x"
        f"{intrinsics.height}, fx={intrinsics.fx:.1f}). These are datasheet "
        "estimates, not a calibration -- pixel coordinates will be off by a few "
        "percent. Pass D405Intrinsics.from_realsense(...) with the values "
        "recorded at capture time.",
        RuntimeWarning,
        stacklevel=3,
    )


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #


def _camera_from_frame(
    q: QLike,
    side: str,
    *,
    frame: str,
    subframe: Optional[str],
    roll_180: bool,
    world_from_base: Optional[np.ndarray],
    urdf_path: Optional[str],
) -> np.ndarray:
    """``optical_from_<frame>`` -- the world->camera extrinsic for projection."""
    frame_from_camera = wrist_camera_pose(
        q,
        side,
        frame=frame,
        optical=True,
        subframe=subframe,
        roll_180=roll_180,
        world_from_base=world_from_base,
        urdf_path=urdf_path,
    )
    return invert_transform(frame_from_camera)


def project_points(
    points: np.ndarray,
    q: QLike = None,
    side: str = "left",
    *,
    intrinsics: D405Intrinsics,
    frame: str = "world",
    subframe: str = "color",
    roll_180: bool = False,
    world_from_base: Optional[np.ndarray] = None,
    urdf_path: Optional[str] = None,
    distort: bool = False,
) -> Dict[str, np.ndarray]:
    """Project 3-D points into the wrist camera's image.

    Everything is **OpenCV convention**: the optical frame is +Z forward /
    +X right / +Y down, ``u`` grows right, ``v`` grows down, the pixel origin is
    the centre of the top-left pixel, and all lengths are metres.  (OpenGL /
    nvdiffrast wants a different projection -- use
    :meth:`D405Intrinsics.opengl_projection` or hand
    :meth:`D405Intrinsics.to_paradex_dict` to ``BatchRenderer``, which converts
    internally.)

    Parameters
    ----------
    points : (N, 3) or (3,) array
        Points in ``frame`` coordinates, metres.
    q, side, frame, subframe, roll_180, world_from_base, urdf_path
        As for :func:`wrist_camera_pose`.  ``intrinsics`` is required and has no
        default on purpose -- see :class:`D405Intrinsics`.
    distort : bool
        Apply ``intrinsics.dist`` (OpenCV Brown-Conrady) before projecting.
        Default ``False``: RealSense colour/depth streams are already rectified,
        and the round-trip with :func:`unproject` is only exact when this is off.

    Returns
    -------
    dict with
        ``uv``       (N, 2) float64 pixel coordinates.
        ``z``        (N,)   float64 depth **along the optical +Z axis** (not ray
                            length) -- the same quantity a RealSense depth frame
                            reports.
        ``in_front`` (N,)   bool, ``z > 0``.
        ``valid``    (N,)   bool, ``in_front`` and inside the image.
        ``points_camera`` (N, 3) the inputs in optical coordinates.
        ``camera_from_frame`` (4, 4) the extrinsic that was used.
    """
    _warn_if_nominal(intrinsics, "project_points")
    pts = np.asarray(points, dtype=np.float64)
    squeeze = pts.ndim == 1
    pts = np.atleast_2d(pts)
    if pts.shape[-1] != 3:
        raise ValueError(f"points must be (N, 3), got {pts.shape}")

    cam_from_frame = _camera_from_frame(
        q,
        side,
        frame=frame,
        subframe=subframe,
        roll_180=roll_180,
        world_from_base=world_from_base,
        urdf_path=urdf_path,
    )
    pc = pts @ cam_from_frame[:3, :3].T + cam_from_frame[:3, 3]

    z = pc[:, 2]
    in_front = z > 1e-9
    safe_z = np.where(in_front, z, 1.0)
    xn = pc[:, 0] / safe_z
    yn = pc[:, 1] / safe_z

    if distort:
        xn, yn = _apply_brown_conrady(xn, yn, intrinsics.dist)

    u = intrinsics.fx * xn + intrinsics.cx
    v = intrinsics.fy * yn + intrinsics.cy
    uv = np.stack([u, v], axis=1)
    uv[~in_front] = np.nan

    inside = (
        (uv[:, 0] >= -0.5)
        & (uv[:, 0] <= intrinsics.width - 0.5)
        & (uv[:, 1] >= -0.5)
        & (uv[:, 1] <= intrinsics.height - 0.5)
    )
    valid = in_front & inside

    out = {
        "uv": uv[0] if squeeze else uv,
        "z": z[0] if squeeze else z,
        "in_front": bool(in_front[0]) if squeeze else in_front,
        "valid": bool(valid[0]) if squeeze else valid,
        "points_camera": pc[0] if squeeze else pc,
        "camera_from_frame": cam_from_frame,
        "intrinsics_source": intrinsics.source,
    }
    return out


def _apply_brown_conrady(xn, yn, dist):
    d = np.zeros(5, dtype=np.float64)
    d[: min(5, len(dist))] = np.asarray(dist, dtype=np.float64)[:5]
    k1, k2, p1, p2, k3 = d
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    x = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    y = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return x, y


def camera_rays(
    uv: np.ndarray,
    q: QLike = None,
    side: str = "left",
    *,
    intrinsics: D405Intrinsics,
    frame: str = "world",
    subframe: str = "color",
    roll_180: bool = False,
    world_from_base: Optional[np.ndarray] = None,
    urdf_path: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Back-project pixels to rays in ``frame`` coordinates.

    Returns
    -------
    dict with
        ``origin``    (3,)    the camera centre in ``frame`` coordinates.
        ``direction`` (N, 3)  unit ray directions in ``frame`` coordinates.
        ``direction_camera`` (N, 3) the same rays in optical coordinates,
                              normalised so ``z == 1`` (so ``p = d * depth``
                              recovers a point from a RealSense Z-depth).
        ``frame_from_camera`` (4, 4).
    """
    _warn_if_nominal(intrinsics, "camera_rays")
    px = np.asarray(uv, dtype=np.float64)
    squeeze = px.ndim == 1
    px = np.atleast_2d(px)
    if px.shape[-1] != 2:
        raise ValueError(f"uv must be (N, 2), got {px.shape}")

    frame_from_camera = wrist_camera_pose(
        q,
        side,
        frame=frame,
        optical=True,
        subframe=subframe,
        roll_180=roll_180,
        world_from_base=world_from_base,
        urdf_path=urdf_path,
    )

    xn = (px[:, 0] - intrinsics.cx) / intrinsics.fx
    yn = (px[:, 1] - intrinsics.cy) / intrinsics.fy
    dir_cam = np.stack([xn, yn, np.ones_like(xn)], axis=1)  # z == 1

    dir_frame = dir_cam @ frame_from_camera[:3, :3].T
    norms = np.linalg.norm(dir_frame, axis=1, keepdims=True)
    dir_unit = dir_frame / norms

    return {
        "origin": frame_from_camera[:3, 3].copy(),
        "direction": dir_unit[0] if squeeze else dir_unit,
        "direction_camera": dir_cam[0] if squeeze else dir_cam,
        "frame_from_camera": frame_from_camera,
        "intrinsics_source": intrinsics.source,
    }


def unproject(
    uv: np.ndarray,
    depth: Union[float, np.ndarray],
    q: QLike = None,
    side: str = "left",
    *,
    intrinsics: D405Intrinsics,
    frame: str = "world",
    subframe: str = "color",
    roll_180: bool = False,
    world_from_base: Optional[np.ndarray] = None,
    urdf_path: Optional[str] = None,
) -> np.ndarray:
    """Inverse of :func:`project_points`: pixels + depth -> 3-D points.

    ``depth`` is **Z-depth along the optical axis**, matching both the ``z`` key
    returned by :func:`project_points` and what a RealSense depth frame reports
    (it is *not* ray length).  With ``distort=False`` on the forward pass this
    round-trips exactly.

    Returns
    -------
    (N, 3) points in ``frame`` coordinates (or ``(3,)`` for a single pixel).
    """
    rays = camera_rays(
        uv,
        q,
        side,
        intrinsics=intrinsics,
        frame=frame,
        subframe=subframe,
        roll_180=roll_180,
        world_from_base=world_from_base,
        urdf_path=urdf_path,
    )
    dir_cam = np.atleast_2d(rays["direction_camera"])
    d = np.atleast_1d(np.asarray(depth, dtype=np.float64))
    if d.size == 1:
        d = np.repeat(d, dir_cam.shape[0])
    if d.shape[0] != dir_cam.shape[0]:
        raise ValueError(
            f"depth has {d.shape[0]} entries but {dir_cam.shape[0]} pixels were given"
        )
    pts_cam = dir_cam * d[:, None]
    T = rays["frame_from_camera"]
    pts = pts_cam @ T[:3, :3].T + T[:3, 3]
    return pts[0] if np.asarray(uv).ndim == 1 else pts


# --------------------------------------------------------------------------- #
# Extrinsics export
# --------------------------------------------------------------------------- #

#: Spelled out so nobody has to re-derive it from ``src/planner/taeksoo_xarm_ik.py``.
C2R_CONVENTION = (
    "C2R.npy is world_from_robot: it maps points in the ROBOT BASE frame into "
    "the camera-rig / COLMAP WORLD frame (p_world = C2R @ p_robot). This is "
    "despite the 'camera-to-robot' name; the repo uses it as "
    "cam_from_robot = cam_from_world @ C2R and robot_from_world = inv(C2R)."
)


def wristcam_extrinsics(
    q: QLike = None,
    side: str = "left",
    *,
    subframe: str = "color",
    optical: bool = True,
    roll_180: bool = False,
    c2r: Optional[np.ndarray] = None,
    intrinsics: Optional[D405Intrinsics] = None,
    urdf_path: Optional[str] = None,
) -> Dict[str, object]:
    """Where the wrist camera is, in every frame downstream code asks for.

    **Direction convention.**  Every matrix below is named ``<to>_from_<from>``
    and maps points *from* the second frame *to* the first::

        p_base   = base_from_camera  @ p_camera
        p_camera = camera_from_base  @ p_base
        p_world  = world_from_camera @ p_camera
        p_camera = camera_from_world @ p_world

    ``camera`` here is the **optical / OpenCV** frame (+Z forward, +X right,
    +Y down) when ``optical=True`` (the default -- it is the frame intrinsics
    belong to), or the REP-103 camera-link frame when ``optical=False``.

    **Relation to the repo's ``C2R.npy``.**  ``C2R.npy`` is ``world_from_robot``
    (see :data:`C2R_CONVENTION`).  Pass it as ``c2r`` and this returns the wrist
    camera in the same world frame the static rig lives in::

        world_from_camera = C2R @ base_from_camera

    ``world_from_camera`` is therefore the exact wrist-camera analogue of
    ``C2R.npy``: same direction, same world frame, camera in place of robot
    base.  Its inverse, ``camera_from_world``, has the same direction as the
    static rig's ``extrinsics.json`` entries, so ``extrinsic_3x4`` drops
    straight into ``BatchRenderer`` / ``get_cammtx`` alongside them.

    Parameters
    ----------
    q, side, subframe, roll_180, urdf_path
        As for :func:`wrist_camera_pose`.
    optical : bool
        Default ``True``.  Set ``False`` to export the REP-103 frame instead.
    c2r : (4, 4), optional
        ``world_from_robot``, i.e. the contents of ``C2R.npy``.
    intrinsics : D405Intrinsics, optional
        Included in the export (with its ``source``) when given.

    Returns
    -------
    dict
        Keys: ``side``, ``subframe``, ``frame_id``, ``optical``, ``roll_180``,
        ``urdf_path``, ``base_from_camera``, ``camera_from_base``,
        ``link7_from_camera``, and -- when ``c2r`` is given --
        ``world_from_base``, ``world_from_camera``, ``camera_from_world``,
        ``extrinsic_3x4``.  Plus ``intrinsics`` / ``intrinsics_source`` when
        ``intrinsics`` is given, and ``convention`` describing all of the above.
    """
    side = _check_side(side)
    base_from_camera = wrist_camera_pose(
        q,
        side,
        frame="base",
        optical=optical,
        subframe=subframe,
        roll_180=roll_180,
        urdf_path=urdf_path,
    )
    link7_from_camera = wrist_camera_pose_in_link7(
        side, optical=optical, subframe=subframe, roll_180=roll_180, urdf_path=urdf_path
    )

    out: Dict[str, object] = {
        "side": side,
        "subframe": subframe,
        "frame_id": (
            optical_frame_name(side, subframe) if optical else subframe_name(side, subframe)
        ),
        "optical": bool(optical),
        "roll_180": bool(roll_180),
        "urdf_path": load_wristcam_chain(side, urdf_path).urdf_path,
        "base_from_camera": base_from_camera,
        "camera_from_base": invert_transform(base_from_camera),
        "link7_from_camera": link7_from_camera,
        "convention": (
            "Matrices are named <to>_from_<from> and map p_to = T @ p_from. "
            "'camera' is the OpenCV optical frame (+Z forward, +X right, +Y down)"
            if optical
            else "Matrices are named <to>_from_<from> and map p_to = T @ p_from. "
            "'camera' is the REP-103 camera_link frame (+X forward, +Y left, +Z up)"
        ) + ". " + C2R_CONVENTION,
    }

    if c2r is not None:
        c2r = np.asarray(c2r, dtype=np.float64)
        if c2r.shape == (3, 4):
            tmp = np.eye(4)
            tmp[:3, :] = c2r
            c2r = tmp
        if c2r.shape != (4, 4):
            raise ValueError(f"c2r must be (4, 4) or (3, 4), got {c2r.shape}")
        world_from_camera = c2r @ base_from_camera
        camera_from_world = invert_transform(world_from_camera)
        out["world_from_base"] = c2r
        out["world_from_camera"] = world_from_camera
        out["camera_from_world"] = camera_from_world
        out["extrinsic_3x4"] = camera_from_world[:3, :]

    if intrinsics is not None:
        out["intrinsics"] = intrinsics.to_paradex_dict()
        out["intrinsics_source"] = intrinsics.source

    return out


def save_wristcam_extrinsics(
    save_dir: str,
    q: QLike = None,
    side: str = "left",
    **kwargs,
) -> str:
    """Write ``wristcam_C2R_<side>.npy`` next to a capture's ``C2R.npy``.

    The saved 4x4 is ``world_from_camera`` when ``c2r`` was supplied, otherwise
    ``base_from_camera`` -- i.e. always the "place the camera in the reference
    frame" direction, exactly matching ``C2R.npy``'s ``world_from_robot``.  A
    sibling ``wristcam_extrinsics_<side>.json`` records the convention, the
    frame id, the URDF used, the ``roll_180`` flag and the intrinsics source, so
    a reader never has to guess.
    """
    import json

    info = wristcam_extrinsics(q, side, **kwargs)
    os.makedirs(save_dir, exist_ok=True)

    key = "world_from_camera" if "world_from_camera" in info else "base_from_camera"
    npy_path = os.path.join(save_dir, f"wristcam_C2R_{info['side']}.npy")
    np.save(npy_path, np.asarray(info[key], dtype=np.float64))

    meta = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in info.items()
        if k != "intrinsics"
    }
    meta["saved_matrix"] = key
    meta["saved_matrix_direction"] = f"p_{key.split('_from_')[0]} = M @ p_camera"
    if "intrinsics" in info:
        meta["intrinsics"] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in info["intrinsics"].items()
        }
    with open(
        os.path.join(save_dir, f"wristcam_extrinsics_{info['side']}.json"),
        "w",
        encoding="utf-8",
    ) as fh:
        json.dump(meta, fh, indent=2)
    return npy_path
