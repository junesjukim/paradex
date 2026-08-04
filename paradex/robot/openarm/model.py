"""Canonical model contract for the OpenArm v10 bimanual robot.

The asset lives in ``rsc/robot/openarm_v10`` and is a vendored, STL-only copy of
``openarm_description``.  ``v10_complete_mujoco.urdf`` is the canonical file: it
loads in pinocchio (kinematics + visual + collision geometry), yourdfpy and
MuJoCo.  Everything in this module is derived from that URDF at import time, so
if the asset changes the code follows.

The robot is 7+7 DOF (two OpenArm v10 arms), a 2-DOF pan/tilt head, and two
Inspire RH56F1 hands.  Each hand has 12 revolute joints but only 6 actuators;
the remaining 6 are ``<mimic>`` joints.

Joint counts
------------
=====================  ====  =========================================
name                   size  contents
=====================  ====  =========================================
``ACTUATED_JOINTS``      28  what a controller commands
``FULL_JOINTS``          40  every revolute joint in the URDF
``MIMIC_JOINTS``         12  ``FULL`` minus ``ACTUATED``
``ARM_AND_HEAD_JOINTS``  16  what the real robot's ``/joint_states`` carries
=====================  ====  =========================================

Mimic handling
--------------
Neither pinocchio nor MuJoCo implements URDF ``<mimic>`` (both report ``nq=40``
and ``neq=0``), so the coupling has to be enforced in software before every
``forwardKinematics`` / ``mj_step``.  Use :func:`expand_mimic` for that.  Note
that ``{side}_hand_thumb_4_joint`` mimics ``..._thumb_3_joint``, which is itself
a mimic joint -- :data:`MIMIC_RESOLVED` collapses that chain down to the
actuated driver, so a naive one-pass expansion (which would freeze ``thumb_4``
at zero) is not possible through this API.

Known model asymmetry
---------------------
``right_hand_index_force_sensor`` does not exist even though
``left_hand_index_force_sensor`` does (see :data:`MISSING_FRAMES`).  It is a
massless leaf and kinematically irrelevant, but do not assume left/right link
name symmetry.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from paradex.utils.path import rsc_path

# --------------------------------------------------------------------------- #
# Asset paths
# --------------------------------------------------------------------------- #

ASSET_DIR = os.path.abspath(os.path.join(rsc_path, "robot", "openarm_v10"))

#: Canonical URDF.  Relative mesh paths, STL only, carries the ``<mujoco>``
#: compiler element that MuJoCo needs (``strippath="false"``).
URDF_PATH = os.path.join(ASSET_DIR, "urdf", "robot", "v10_complete_mujoco.urdf")

#: Same kinematics without the MuJoCo compiler element, for tools that dislike
#: unknown top-level tags.  Does *not* load in MuJoCo.
URDF_PATH_PLAIN = os.path.join(ASSET_DIR, "urdf", "robot", "v10_complete_relative.urdf")

#: Mesh filenames in the URDF are relative to the URDF's own directory.  Pass
#: this to ``pinocchio.buildGeomFromUrdf(..., package_dirs=MESH_PACKAGE_DIRS)``
#: or geometry loading fails with "Mesh ... could not be found".
MESH_PACKAGE_DIRS = [os.path.dirname(URDF_PATH)]

SIDES: Tuple[str, str] = ("left", "right")


def get_urdf_path(mujoco: bool = True) -> str:
    """Return the vendored OpenArm v10 URDF path.

    Args:
        mujoco: ``True`` for the canonical MuJoCo-compatible file, ``False`` for
            the plain variant without the ``<mujoco>`` compiler element.
    """
    return URDF_PATH if mujoco else URDF_PATH_PLAIN


# --------------------------------------------------------------------------- #
# Canonical joint names and ordering
# --------------------------------------------------------------------------- #

HEAD_JOINTS: List[str] = ["openarm_head_pitch", "openarm_head_yaw"]

ARM_JOINTS_LEFT: List[str] = [f"openarm_left_joint{i}" for i in range(1, 8)]
ARM_JOINTS_RIGHT: List[str] = [f"openarm_right_joint{i}" for i in range(1, 8)]
ARM_JOINTS: Dict[str, List[str]] = {"left": ARM_JOINTS_LEFT, "right": ARM_JOINTS_RIGHT}

#: Finger order used everywhere in this module (thumb first, little last).
HAND_FINGERS: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

#: The 6 driven joints of an Inspire RH56F1, in the order the hardware SDK uses
#: for a 6-vector command.
HAND_JOINTS_ACTUATED: Dict[str, List[str]] = {
    side: [
        f"{side}_hand_{name}_joint"
        for name in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
    ]
    for side in SIDES
}

#: All 12 revolute joints of one hand, driver immediately followed by the joints
#: it drives.
HAND_JOINTS_FULL: Dict[str, List[str]] = {
    side: [
        f"{side}_hand_thumb_1_joint",
        f"{side}_hand_thumb_2_joint",
        f"{side}_hand_thumb_3_joint",
        f"{side}_hand_thumb_4_joint",
        f"{side}_hand_index_1_joint",
        f"{side}_hand_index_2_joint",
        f"{side}_hand_middle_1_joint",
        f"{side}_hand_middle_2_joint",
        f"{side}_hand_ring_1_joint",
        f"{side}_hand_ring_2_joint",
        f"{side}_hand_little_1_joint",
        f"{side}_hand_little_2_joint",
    ]
    for side in SIDES
}

#: **The canonical 28-DOF ordering.**  Downstream code indexes against this, so
#: it must not change without bumping every consumer.  Layout::
#:
#:     [ 0: 2]  head        openarm_head_pitch, openarm_head_yaw
#:     [ 2: 9]  left arm    openarm_left_joint1 .. openarm_left_joint7
#:     [ 9:16]  right arm   openarm_right_joint1 .. openarm_right_joint7
#:     [16:22]  left hand   thumb_1, thumb_2, index_1, middle_1, ring_1, little_1
#:     [22:28]  right hand  thumb_1, thumb_2, index_1, middle_1, ring_1, little_1
#:
#: Rationale: head first (it is the only non-side-specific group), then the two
#: arms as contiguous 7-blocks so an arm-only IK solution slices out cleanly,
#: then the two hands as contiguous 6-blocks matching the RH56F1 command vector.
ACTUATED_JOINTS: List[str] = (
    HEAD_JOINTS
    + ARM_JOINTS_LEFT
    + ARM_JOINTS_RIGHT
    + HAND_JOINTS_ACTUATED["left"]
    + HAND_JOINTS_ACTUATED["right"]
)

#: All 40 revolute joints, same grouping as :data:`ACTUATED_JOINTS` but with the
#: mimic joints inserted after their drivers::
#:
#:     [ 0: 2]  head
#:     [ 2: 9]  left arm
#:     [ 9:16]  right arm
#:     [16:28]  left hand   (all 12)
#:     [28:40]  right hand  (all 12)
FULL_JOINTS: List[str] = (
    HEAD_JOINTS
    + ARM_JOINTS_LEFT
    + ARM_JOINTS_RIGHT
    + HAND_JOINTS_FULL["left"]
    + HAND_JOINTS_FULL["right"]
)

#: The 16 joints the real robot publishes on ``/joint_states``.  The publisher
#: emits them in an arbitrary, publisher-dependent order -- always go through
#: :func:`joint_states_to_canonical` rather than slicing by index.
ARM_AND_HEAD_JOINTS: List[str] = HEAD_JOINTS + ARM_JOINTS_LEFT + ARM_JOINTS_RIGHT

N_ACTUATED = len(ACTUATED_JOINTS)  # 28
N_FULL = len(FULL_JOINTS)  # 40

#: Slices into an ``ACTUATED_JOINTS``-ordered vector.
IDX_HEAD = slice(0, 2)
IDX_ARM: Dict[str, slice] = {"left": slice(2, 9), "right": slice(9, 16)}
IDX_HAND: Dict[str, slice] = {"left": slice(16, 22), "right": slice(22, 28)}

#: Slices into a ``FULL_JOINTS``-ordered vector.
IDX_FULL_HEAD = slice(0, 2)
IDX_FULL_ARM: Dict[str, slice] = {"left": slice(2, 9), "right": slice(9, 16)}
IDX_FULL_HAND: Dict[str, slice] = {"left": slice(16, 28), "right": slice(28, 40)}


# --------------------------------------------------------------------------- #
# URDF-derived data
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class JointLimit:
    """A revolute joint's ``<limit>`` element, in URDF units (rad, N m, rad/s)."""

    lower: float
    upper: float
    effort: float
    velocity: float


@dataclass(frozen=True)
class MimicSpec:
    """``child = multiplier * driver + offset``."""

    joint: str
    multiplier: float
    offset: float


def _floats(text: Optional[str], default: Sequence[float]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=float)
    return np.asarray([float(v) for v in text.split()], dtype=float)


def _parse_urdf(urdf_path: str):
    """Read joint limits, mimic couplings and the fixed-joint tree out of a URDF."""
    root = ET.parse(urdf_path).getroot()

    limits: Dict[str, JointLimit] = {}
    mimic: Dict[str, MimicSpec] = {}
    revolute: List[str] = []
    # child link -> (parent link, joint name, joint type, xyz, rpy), for frame math.
    tree: Dict[str, Tuple[str, str, str, np.ndarray, np.ndarray]] = {}
    links = [link.get("name") for link in root.findall("link")]

    for joint in root.findall("joint"):
        name = joint.get("name")
        joint_type = joint.get("type")
        child = joint.find("child").get("link")
        parent = joint.find("parent").get("link")
        origin = joint.find("origin")
        xyz = _floats(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
        rpy = _floats(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
        tree[child] = (parent, name, joint_type, xyz, rpy)

        if joint_type == "fixed":
            continue
        revolute.append(name)

        limit = joint.find("limit")
        if limit is not None:
            limits[name] = JointLimit(
                lower=float(limit.get("lower")),
                upper=float(limit.get("upper")),
                effort=float(limit.get("effort")),
                velocity=float(limit.get("velocity")),
            )
        mimic_el = joint.find("mimic")
        if mimic_el is not None:
            mimic[name] = MimicSpec(
                joint=mimic_el.get("joint"),
                multiplier=float(mimic_el.get("multiplier", 1.0)),
                offset=float(mimic_el.get("offset", 0.0)),
            )

    return links, revolute, limits, mimic, tree


_LINKS, _REVOLUTE, JOINT_LIMITS, MIMIC_RAW, _TREE = _parse_urdf(URDF_PATH)

#: Every link name in the URDF.
LINK_NAMES: Tuple[str, ...] = tuple(_LINKS)

if set(_REVOLUTE) != set(FULL_JOINTS):
    raise RuntimeError(
        "OpenArm v10 URDF joint set does not match FULL_JOINTS; "
        f"only in URDF: {sorted(set(_REVOLUTE) - set(FULL_JOINTS))}, "
        f"only in FULL_JOINTS: {sorted(set(FULL_JOINTS) - set(_REVOLUTE))}"
    )

# ``MIMIC_RAW`` is ``<mimic>`` exactly as written in the URDF: ``thumb_4`` still
# points at ``thumb_3``, which is itself a mimic joint.  Use ``MIMIC_RESOLVED``.

#: The 12 mimic joints, in :data:`FULL_JOINTS` order.
MIMIC_JOINTS: List[str] = [name for name in FULL_JOINTS if name in MIMIC_RAW]

#: Mimic table with chains collapsed: every entry's ``joint`` is an *actuated*
#: joint, so a single pass over this table is enough.
MIMIC_RESOLVED: Dict[str, MimicSpec] = {}


def _resolve_mimic() -> None:
    actuated = set(ACTUATED_JOINTS)
    for name in MIMIC_JOINTS:
        spec = MIMIC_RAW[name]
        multiplier, offset, driver = spec.multiplier, spec.offset, spec.joint
        seen = {name}
        while driver not in actuated:
            if driver in seen:
                raise RuntimeError(f"Cyclic <mimic> chain through {driver!r}")
            if driver not in MIMIC_RAW:
                raise RuntimeError(f"{name!r} mimics unknown joint {driver!r}")
            seen.add(driver)
            parent = MIMIC_RAW[driver]
            # child = m*(mp*d + op) + o = (m*mp)*d + (m*op + o)
            offset = multiplier * parent.offset + offset
            multiplier = multiplier * parent.multiplier
            driver = parent.joint
        MIMIC_RESOLVED[name] = MimicSpec(joint=driver, multiplier=multiplier, offset=offset)


_resolve_mimic()

if set(FULL_JOINTS) - set(MIMIC_JOINTS) != set(ACTUATED_JOINTS):
    raise RuntimeError("ACTUATED_JOINTS is not exactly FULL_JOINTS minus the mimic joints")

_FULL_INDEX = {name: i for i, name in enumerate(FULL_JOINTS)}
_ACTUATED_INDEX = {name: i for i, name in enumerate(ACTUATED_JOINTS)}

#: ``FULL_JOINTS`` index of each entry of ``ACTUATED_JOINTS``.
ACTUATED_INDEX_IN_FULL: np.ndarray = np.array(
    [_FULL_INDEX[name] for name in ACTUATED_JOINTS], dtype=int
)
_MIMIC_FULL_IDX = np.array([_FULL_INDEX[name] for name in MIMIC_JOINTS], dtype=int)
_MIMIC_DRIVER_ACT_IDX = np.array(
    [_ACTUATED_INDEX[MIMIC_RESOLVED[name].joint] for name in MIMIC_JOINTS], dtype=int
)
_MIMIC_DRIVER_FULL_IDX = np.array(
    [_FULL_INDEX[MIMIC_RESOLVED[name].joint] for name in MIMIC_JOINTS], dtype=int
)
_MIMIC_MULTIPLIER = np.array([MIMIC_RESOLVED[name].multiplier for name in MIMIC_JOINTS])
_MIMIC_OFFSET = np.array([MIMIC_RESOLVED[name].offset for name in MIMIC_JOINTS])


# --------------------------------------------------------------------------- #
# Mimic expansion
# --------------------------------------------------------------------------- #


def expand_mimic(q_actuated) -> np.ndarray:
    """Expand a 28-DOF command into the 40-DOF vector the simulators need.

    Args:
        q_actuated: ``(..., 28)`` array in :data:`ACTUATED_JOINTS` order.

    Returns:
        ``(..., 40)`` array in :data:`FULL_JOINTS` order with all 12 ``<mimic>``
        couplings applied, chains included.
    """
    q = np.asarray(q_actuated, dtype=float)
    if q.ndim == 0 or q.shape[-1] != N_ACTUATED:
        raise ValueError(f"expected trailing dimension {N_ACTUATED}, got shape {q.shape}")
    out = np.zeros(q.shape[:-1] + (N_FULL,), dtype=float)
    out[..., ACTUATED_INDEX_IN_FULL] = q
    out[..., _MIMIC_FULL_IDX] = q[..., _MIMIC_DRIVER_ACT_IDX] * _MIMIC_MULTIPLIER + _MIMIC_OFFSET
    return out


def reduce_to_actuated(q_full) -> np.ndarray:
    """Drop the mimic joints from a 40-DOF vector.

    Args:
        q_full: ``(..., 40)`` array in :data:`FULL_JOINTS` order.

    Returns:
        ``(..., 28)`` array in :data:`ACTUATED_JOINTS` order.  Any inconsistency
        in the mimic joints is silently discarded -- use :func:`mimic_residual`
        first if you need to detect it.
    """
    q = np.asarray(q_full, dtype=float)
    if q.ndim == 0 or q.shape[-1] != N_FULL:
        raise ValueError(f"expected trailing dimension {N_FULL}, got shape {q.shape}")
    return q[..., ACTUATED_INDEX_IN_FULL]


def mimic_residual(q_full) -> np.ndarray:
    """Per-mimic-joint violation of the coupling constraint.

    Args:
        q_full: ``(..., 40)`` array in :data:`FULL_JOINTS` order.

    Returns:
        ``(..., 12)`` array in :data:`MIMIC_JOINTS` order,
        ``q[child] - (multiplier * q[driver] + offset)``.  Zero everywhere for
        anything produced by :func:`expand_mimic`.
    """
    q = np.asarray(q_full, dtype=float)
    if q.ndim == 0 or q.shape[-1] != N_FULL:
        raise ValueError(f"expected trailing dimension {N_FULL}, got shape {q.shape}")
    expected = q[..., _MIMIC_DRIVER_FULL_IDX] * _MIMIC_MULTIPLIER + _MIMIC_OFFSET
    return q[..., _MIMIC_FULL_IDX] - expected


# --------------------------------------------------------------------------- #
# Joint limits
# --------------------------------------------------------------------------- #


def joint_limits_array(joint_order: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(lower, upper)`` arrays for ``joint_order`` (default: actuated)."""
    names = ACTUATED_JOINTS if joint_order is None else list(joint_order)
    lower = np.array([JOINT_LIMITS[name].lower for name in names], dtype=float)
    upper = np.array([JOINT_LIMITS[name].upper for name in names], dtype=float)
    return lower, upper


def clip_to_limits(q, joint_order: Optional[Sequence[str]] = None) -> np.ndarray:
    """Clip a configuration into the URDF joint limits."""
    lower, upper = joint_limits_array(joint_order)
    return np.clip(np.asarray(q, dtype=float), lower, upper)


def is_within_limits(q, joint_order: Optional[Sequence[str]] = None, tol: float = 1e-9) -> bool:
    """Whether every entry of ``q`` lies inside its joint limits (within ``tol``)."""
    lower, upper = joint_limits_array(joint_order)
    arr = np.asarray(q, dtype=float)
    return bool(np.all(arr >= lower - tol) and np.all(arr <= upper + tol))


# --------------------------------------------------------------------------- #
# Joint state plumbing
# --------------------------------------------------------------------------- #


def joint_states_to_canonical(
    names: Sequence[str],
    positions: Sequence[float],
    joint_order: Optional[Sequence[str]] = None,
    default: Optional[float] = None,
) -> np.ndarray:
    """Reorder a ROS ``JointState`` message **by name** into canonical order.

    The real robot publishes its 16 joints in a publisher-dependent order (one
    observed ordering is ``head_pitch, head_yaw, r1, r4, l6, l5, l2, l7, l4, r5,
    l1, r6, r3, l3, r7, r2``), so never slice a ``JointState`` by index.

    Args:
        names: ``msg.name``.
        positions: ``msg.position``, same length as ``names``.
        joint_order: target order, default :data:`ACTUATED_JOINTS`.  Pass
            :data:`ARM_AND_HEAD_JOINTS` for the 16-joint robot feedback topic.
        default: value for joints absent from ``names``.  ``None`` (the default)
            raises instead.

    Returns:
        Array of ``len(joint_order)`` floats.

    Raises:
        ValueError: ``names`` and ``positions`` have different lengths.
        KeyError: a requested joint is missing and ``default`` is ``None``.
    """
    names = list(names)
    values = np.asarray(positions, dtype=float).reshape(-1)
    if len(names) != values.shape[0]:
        raise ValueError(
            f"names/positions length mismatch: {len(names)} names, {values.shape[0]} positions"
        )
    order = ACTUATED_JOINTS if joint_order is None else list(joint_order)

    lookup = dict(zip(names, values))  # extra names are simply ignored
    missing = [name for name in order if name not in lookup]
    if missing and default is None:
        raise KeyError(
            f"JointState is missing {len(missing)} canonical joint(s): {missing}. "
            f"Received {len(names)} name(s): {names}"
        )
    fill = 0.0 if default is None else float(default)
    return np.array([lookup.get(name, fill) for name in order], dtype=float)


def canonical_to_joint_states(
    q, joint_order: Optional[Sequence[str]] = None
) -> Tuple[List[str], np.ndarray]:
    """Inverse of :func:`joint_states_to_canonical`: ``(names, positions)``."""
    order = list(ACTUATED_JOINTS if joint_order is None else joint_order)
    arr = np.asarray(q, dtype=float).reshape(-1)
    if arr.shape[0] != len(order):
        raise ValueError(f"expected {len(order)} values, got {arr.shape[0]}")
    return order, arr


# --------------------------------------------------------------------------- #
# Named poses
# --------------------------------------------------------------------------- #

_ELBOW_ANGLE = 1.57
_WRIST_ROLL = 1.57


def home_pose() -> np.ndarray:
    """A safe bimanual "arms bent, palms facing in" configuration.

    Zero everywhere except elbow ``joint4 = 1.57`` on both arms, ``joint5 =
    +1.57`` on the left arm and ``joint5 = -1.57`` on the right arm.  Returned
    in :data:`ACTUATED_JOINTS` order; guaranteed inside the URDF limits.
    """
    q = np.zeros(N_ACTUATED, dtype=float)
    q[_ACTUATED_INDEX["openarm_left_joint4"]] = _ELBOW_ANGLE
    q[_ACTUATED_INDEX["openarm_right_joint4"]] = _ELBOW_ANGLE
    q[_ACTUATED_INDEX["openarm_left_joint5"]] = _WRIST_ROLL
    q[_ACTUATED_INDEX["openarm_right_joint5"]] = -_WRIST_ROLL
    return q


#: Alias of :func:`home_pose`; the OpenArm has a single named rest pose.
ready_pose = home_pose


def zero_pose() -> np.ndarray:
    """The URDF zero configuration (arms straight down), 28 DOF."""
    return np.zeros(N_ACTUATED, dtype=float)


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #

#: Root link of the URDF.
WORLD_FRAME = "world"

#: Torso link; both arm bases and the head hang off this.
TORSO_FRAME = "openarm_body_link0"

ARM_BASE_FRAME: Dict[str, str] = {side: f"openarm_{side}_link0" for side in SIDES}

#: Distal arm link.  The wrist camera bracket is bolted to this.
WRIST_FRAME: Dict[str, str] = {side: f"openarm_{side}_link7" for side in SIDES}

#: Hand mounting plate between ``link7`` and the hand base.
HAND_MOUNT_FRAME: Dict[str, str] = {side: f"{side}_hand_mount" for side in SIDES}

#: **Wrist retarget frame.**  Vive/Manus wrist targets are expressed here, not
#: in ``link7``: it sits at ``(0, 0, 0.0555)`` in ``link7`` and is yawed by
#: ``+pi/2`` (left) / ``-pi/2`` (right).
HAND_BASE_FRAME: Dict[str, str] = {side: f"{side}_hand_base_link" for side in SIDES}

FINGERTIP_FRAMES: Dict[str, List[str]] = {
    side: [f"{side}_hand_{finger}_tip" for finger in HAND_FINGERS] for side in SIDES
}

WRIST_CAMERA_FRAME: Dict[str, str] = {side: f"{side}_wrist_camera_link" for side in SIDES}

#: Head (ZED) camera link.
HEAD_CAMERA_FRAME = "camera"

#: Fingertip force-sensor frames that actually exist in the URDF.  Asymmetric --
#: see :data:`MISSING_FRAMES`.
FORCE_SENSOR_FRAMES: Dict[str, List[str]] = {
    side: [
        name
        for name in ([f"{side}_hand_palm_force_sensor"] + [f"{side}_hand_{f}_force_sensor" for f in HAND_FINGERS])
        if name in _LINKS
    ]
    for side in SIDES
}

#: Links you might expect from left/right symmetry that the URDF does not have.
MISSING_FRAMES: Tuple[str, ...] = ("right_hand_index_force_sensor",)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw (``R = Rz @ Ry @ Rx``) to a rotation matrix."""
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _homogeneous(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = _rpy_to_matrix(rpy)
    transform[:3, 3] = xyz
    return transform


def fixed_transform(parent_link: str, child_link: str) -> np.ndarray:
    """Constant 4x4 transform of ``child_link`` expressed in ``parent_link``.

    Used for mount offsets that are baked into the URDF.

    Raises:
        KeyError: either link name is unknown.
        ValueError: ``child_link`` is not a descendant of ``parent_link``, or a
            non-``fixed`` joint sits between them (in which case the transform
            would depend on the configuration and is not a constant).
    """
    if parent_link not in _LINKS or child_link not in _LINKS:
        raise KeyError(f"unknown link(s): {parent_link!r}, {child_link!r}")
    transform = np.eye(4)
    link = child_link
    while link != parent_link:
        if link not in _TREE:
            raise ValueError(f"{child_link!r} is not a descendant of {parent_link!r}")
        parent, joint_name, joint_type, xyz, rpy = _TREE[link]
        if joint_type != "fixed":
            raise ValueError(
                f"{child_link!r} is not rigidly attached to {parent_link!r}: "
                f"joint {joint_name!r} is {joint_type!r}"
            )
        transform = _homogeneous(xyz, rpy) @ transform
        link = parent
    return transform


#: ``openarm_{side}_link0`` in ``openarm_body_link0``.  ``xyz (0, +-0.031,
#: 0.698)``, ``rpy (-+1.5708, 0, 0)``.
ARM_BASE_IN_TORSO: Dict[str, np.ndarray] = {
    side: fixed_transform(TORSO_FRAME, ARM_BASE_FRAME[side]) for side in SIDES
}

#: ``{side}_hand_base_link`` in ``openarm_{side}_link7``.  ``xyz (0, 0,
#: 0.0555)``, ``rpy (0, 0, +-pi/2)``.
HAND_BASE_IN_WRIST: Dict[str, np.ndarray] = {
    side: fixed_transform(WRIST_FRAME[side], HAND_BASE_FRAME[side]) for side in SIDES
}

#: ``{side}_wrist_camera_link`` in ``openarm_{side}_link7``.
WRIST_CAMERA_IN_WRIST: Dict[str, np.ndarray] = {
    side: fixed_transform(WRIST_FRAME[side], WRIST_CAMERA_FRAME[side]) for side in SIDES
}


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


def load_pinocchio(with_geometry: bool = False):
    """Build the pinocchio model (and optionally its geometry models).

    ``pinocchio`` cannot resolve the URDF's relative mesh paths on its own, so
    :data:`MESH_PACKAGE_DIRS` is passed for you.

    Returns:
        ``model`` if ``with_geometry`` is false, else
        ``(model, visual_model, collision_model)``.
    """
    import pinocchio as pin

    model = pin.buildModelFromUrdf(URDF_PATH)
    if not with_geometry:
        return model
    visual = pin.buildGeomFromUrdf(model, URDF_PATH, pin.GeometryType.VISUAL, package_dirs=MESH_PACKAGE_DIRS)
    collision = pin.buildGeomFromUrdf(
        model, URDF_PATH, pin.GeometryType.COLLISION, package_dirs=MESH_PACKAGE_DIRS
    )
    return model, visual, collision


def load_mujoco():
    """Load the canonical URDF as a ``mujoco.MjModel``."""
    import mujoco

    return mujoco.MjModel.from_xml_path(URDF_PATH)


def mujoco_qpos_indices(mj_model, joint_order: Optional[Sequence[str]] = None) -> np.ndarray:
    """``qpos`` addresses for ``joint_order`` (default :data:`FULL_JOINTS`).

    MuJoCo's internal joint order is not the URDF document order, so always look
    joints up by name before writing ``data.qpos``.
    """
    import mujoco

    names = FULL_JOINTS if joint_order is None else list(joint_order)
    indices = []
    for name in names:
        joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise KeyError(f"joint {name!r} not found in the MuJoCo model")
        indices.append(int(mj_model.jnt_qposadr[joint_id]))
    return np.array(indices, dtype=int)
