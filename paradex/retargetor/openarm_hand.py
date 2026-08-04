"""MANUS ergonomics -> Inspire RH56F1 hand mapping for the OpenArm bimanual robot.

Ground truth of the input schema (established from our own code, not from a
datasheet):

* ``paradex/io/teleop/vive/receiver.py:204`` ``manus_ergonomics_to_dict`` builds a
  ``{str(item.type): float(item.value)}`` mapping and drops non-finite values, so
  ``receiver.get_data()["ergonomics"]`` is
  ``{"Left": {name: float}, "Right": {name: float}}`` --- a **name -> value dict**,
  *not* a 20-element array.
* The values are **degrees**.  Evidence:
  ``receiver.py:229`` ``_pause_state_from_ergonomics(..., straight_threshold=40.0)``
  compares raw values against 40, and
  ``hand_regargetor.py:538-540`` normalises the same values by
  ``_INSPIRE_FINGER_ANGLE_RANGE_DEG = 176.7 - 19.0`` /
  ``_INSPIRE_THUMB_BEND_RANGE_DEG = 53.6 - (-13.0)`` /
  ``_INSPIRE_THUMB_ROTATE_RANGE_DEG = 165.0 - 90.0``.  Those are degree ranges.
* The key vocabulary our code actually consumes
  (``hand_regargetor.py:551-568``) is
  ``{Thumb,Index,Middle,Ring,Pinky}{MCP,PIP,DIP}Stretch`` plus ``ThumbMCPSpread``.
  Note ``Pinky`` --- MANUS names the fifth finger *Pinky* while the RH56F1 URDF
  names the corresponding joint *little*.  That rename is the single most common
  source of "the wrong finger moves".
* **A larger ``...Stretch`` value means more flexion (more curl).**  Evidence:
  ``hand_regargetor.py:546`` ``_open_to_closed_command`` returns
  ``(1 - flexion/range) * 1000`` and the Inspire raw convention is 1000 = open,
  0 = closed; ``tests/test_capture_bimanual_state.py:261-279`` asserts that a
  157.7 deg Pinky flexion produces command ``0.0`` (fully closed) while
  ``tests/test_capture_bimanual_state.py:282-310`` asserts that 0 deg everywhere
  produces ``1000.0`` (fully open).  (The ``straight_threshold`` name inside
  ``_pause_state_from_ergonomics`` reads the other way round; it is a misnomer,
  the retargeting path above is the authority.)

Optionally a raw 20-value MANUS ergonomics vector is also accepted; it is
interpreted with the conventional layout (4 values per finger, thumb -> index ->
middle -> ring -> little, and within a finger: spread, MCP, PIP, DIP) and
converted into the same named dict before mapping.

Output schema (Inspire RH56F1 as mounted on OpenArm):

* 6 actuated joints per hand, ``{side}_hand_{thumb_1,thumb_2,index_1,middle_1,
  ring_1,little_1}_joint``.
* 6 further *mimic* joints per hand.  **pinocchio and MuJoCo both silently ignore
  ``<mimic>``** -- verified on ``v10_complete_mujoco.urdf``: pinocchio 4.0.0 and
  MuJoCo 3.6.0 each report ``nq = 40`` with all 12 hand joints per hand as
  independent DOFs.  (pinocchio also orders joints alphabetically rather than in
  document order, which is why everything here resolves joints *by name*.)  So
  they are enforced in software::

      thumb_3  = 1.2953 * thumb_2
      thumb_4  = 0.8962 * thumb_3      <- chained, mimics a mimic
      {index,middle,ring,little}_2 = 1.1545 * {...}_1

  ``thumb_4`` depends on ``thumb_3``, which is itself a mimic.  A naive one-pass
  expansion that reads ``thumb_3`` before it is written leaves ``thumb_4`` stuck
  at zero; :func:`expand_rh56f1` resolves the chain to a fixed point instead.
* Left/right mirroring lives in the URDF *axis signs*
  (``{L,R}_hand_thumb_1_joint`` axis ``8.7274e-05 0 (+/-)1``), and both hands have
  identical non-negative joint limits.  Therefore the same 6-vector drives both
  hands into mirrored poses and the default ``direction`` is ``+1`` on both
  sides.  ``direction`` stays per-side tunable in YAML anyway.

How to tune ``configs/openarm/hand_rh56f1_{left,right}.yaml``
------------------------------------------------------------
* **The wrong finger moves** -> fix ``joints.<joint>.source`` (and
  ``weights``).  Remember MANUS ``Pinky*`` feeds the robot ``little_1``.
* **A finger moves backwards** -> flip ``joints.<joint>.direction`` (``1`` <-> ``-1``).
* **A finger hits its limit too early / saturates** -> lower ``joints.<joint>.scale``.
* **The hand looks pre-curled at rest** -> raise ``joints.<joint>.offset`` (the
  operator's open-hand reading, in degrees).  Or just run
  :func:`calibrate_hand_config` on an open/closed recording.
* **Everything chatters against the limits** -> raise ``joint_limit_margin``.

Thumb/finger self-contact (measured, not a bug)
-----------------------------------------------
Driving ``thumb_2`` (thumb flexion) to full travel *at the same time* as the
fingers puts the thumb pad onto the index/middle fingers.  Measured in MuJoCo on
``v10_complete_mujoco.urdf``, worst intra-hand penetration depth:

===================================  ==================  ==================
condition                            ``thumb_2`` onset   depth at full travel
===================================  ==================  ==================
fingers closed, ``thumb_1`` = 0      ~0.36 rad           10.2 mm
fingers closed, ``thumb_1`` = full   ~0.16 rad           12.5 mm
fingers open,   ``thumb_1`` = full   ~0.44 rad            4.2 mm
===================================  ==================  ==================

``thumb_1`` (opposition) alone never collides: with ``thumb_2 = 0`` the whole
0..2.0944 sweep is clean, and **no finger ever reaches the palm**.  So this is
the real hand closing onto itself, which is exactly what a grasp is -- it is not
clamped away by default.  For free-space teleop where you do not want the
actuators pressing against each other, cap the thumb in YAML::

    joints:
      thumb_2:
        upper: 0.16      # instead of the URDF 0.474555024
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import yaml

from paradex.utils.file_io import load_yaml

SIDES = ("left", "right")

# The 6 actuated joints, in the canonical order used everywhere in this module
# and in the ROS ``Float64MultiArray`` command.
ACTUATED_JOINTS = (
    "thumb_1",
    "thumb_2",
    "index_1",
    "middle_1",
    "ring_1",
    "little_1",
)

# The 12 joints the URDF/MuJoCo model actually exposes per hand.
MODEL_JOINTS = (
    "thumb_1",
    "thumb_2",
    "thumb_3",
    "thumb_4",
    "index_1",
    "index_2",
    "middle_1",
    "middle_2",
    "ring_1",
    "ring_2",
    "little_1",
    "little_2",
)

# ROS command order for /{left,right}_hand/position_controller/commands.
COMMAND_ORDER = ACTUATED_JOINTS

# The order produced by the legacy xsens path
# (paradex/io/robot_controller/openarm_f1_xsens_standalone.py:191-205).
LEGACY_XSENS_ORDER = (
    "little_1",
    "ring_1",
    "middle_1",
    "index_1",
    "thumb_1",
    "thumb_2",
)

# URDF <limit lower=... upper=...> in radians.  Identical on both hands.
JOINT_LIMITS = {
    "thumb_1": (0.0, 2.0943951),
    "thumb_2": (0.0, 0.474555024),
    "thumb_3": (0.0, 3.14),
    "thumb_4": (0.0, 3.14),
    "index_1": (0.0, 1.52855936),
    "index_2": (0.0, 3.14),
    "middle_1": (0.0, 1.52855936),
    "middle_2": (0.0, 3.14),
    "ring_1": (0.0, 1.52855936),
    "ring_2": (0.0, 3.14),
    "little_1": (0.0, 1.52855936),
    "little_2": (0.0, 3.14),
}

# URDF <mimic joint=... multiplier=.../>.  Order is *not* load bearing:
# expand_rh56f1() resolves to a fixed point so the thumb_4 -> thumb_3 -> thumb_2
# chain works whatever order these appear in.
MIMIC_JOINTS = {
    "thumb_3": ("thumb_2", 1.2953),
    "thumb_4": ("thumb_3", 0.8962),
    "index_2": ("index_1", 1.1545),
    "middle_2": ("middle_1", 1.1545),
    "ring_2": ("ring_1", 1.1545),
    "little_2": ("little_1", 1.1545),
}

# Sign of the URDF joint axis (z component).  This is where the left/right
# mirroring lives.
JOINT_AXIS_SIGN = {
    "left": {
        "thumb_1": 1.0,
        "thumb_2": 1.0,
        "thumb_3": 1.0,
        "thumb_4": 1.0,
        "index_1": -1.0,
        "index_2": -1.0,
        "middle_1": -1.0,
        "middle_2": -1.0,
        "ring_1": -1.0,
        "ring_2": -1.0,
        "little_1": -1.0,
        "little_2": -1.0,
    },
    "right": {
        "thumb_1": -1.0,
        "thumb_2": -1.0,
        "thumb_3": -1.0,
        "thumb_4": -1.0,
        "index_1": -1.0,
        "index_2": -1.0,
        "middle_1": -1.0,
        "middle_2": -1.0,
        "ring_1": -1.0,
        "ring_2": -1.0,
        "little_1": -1.0,
        "little_2": -1.0,
    },
}

# URDF <limit velocity=.../> for every hand joint.  The two models we have
# disagree: the wristcam bundle
# (openarm_wristcam_bundle/.../urdf/robot/v10_complete_mujoco.urdf) says
# velocity="3", while the in-repo rsc/robot/openarm/openarm_rh56f1.urdf says
# velocity="2" on all 24 hand joints.  We take the smaller one: a rate limit that
# is too loose is a hardware risk, and being wrong in the safe direction only
# costs a little tracking lag.  Raise it to 3.0 only once the driver's own limit
# has been confirmed on the rig.
MAX_JOINT_VELOCITY = 2.0

# Fingertip frames of the model (left has an extra index force sensor link that
# the right hand does not have -- do not assume link-name symmetry).
FINGERTIP_FRAMES = ("thumb", "index", "middle", "ring", "little")

# MANUS finger name -> RH56F1 finger name.  MANUS calls the fifth finger Pinky.
MANUS_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
MANUS_TO_ROBOT_FINGER = {
    "Thumb": "thumb",
    "Index": "index",
    "Middle": "middle",
    "Ring": "ring",
    "Pinky": "little",
}

# Layout of the raw 20-value MANUS ergonomics array, used only by the optional
# vector input path.  4 values per finger, thumb -> index -> middle -> ring ->
# little; within a finger: spread, MCP flex, PIP flex, DIP flex.
MANUS_ERGONOMICS_VECTOR_NAMES = tuple(
    f"{finger}{suffix}"
    for finger in MANUS_FINGERS
    for suffix in ("MCPSpread", "MCPStretch", "PIPStretch", "DIPStretch")
)

# Full-scale operator ranges in degrees, reused from the existing Inspire path
# (paradex/retargetor/hand_regargetor.py:538-540) so the two mappings agree.
FINGER_FLEXION_RANGE_DEG = 176.7 - 19.0
THUMB_BEND_RANGE_DEG = 53.6 - (-13.0)
THUMB_SPREAD_RANGE_DEG = 165.0 - 90.0

# Weights over (MCP, PIP, DIP) used to squash the operator's three flexion
# degrees of freedom into the single robot curl joint.  They sum to 1, so the
# combined value stays in degrees.
FINGER_FLEXION_WEIGHTS = (0.4, 0.4, 0.2)

DEFAULT_JOINT_LIMIT_MARGIN = 0.01

# "hold": any missing/non-finite source degrades the whole tick.
# "renormalize": drop the missing sources of a joint and renormalize the rest.
MISSING_SOURCE_POLICIES = ("hold", "renormalize")


def joint_name(side, joint):
    """Full URDF joint name, e.g. ``left_hand_thumb_1_joint``."""
    return f"{_normalize_side(side)}_hand_{joint}_joint"


def actuated_joint_names(side):
    return tuple(joint_name(side, name) for name in ACTUATED_JOINTS)


def model_joint_names(side):
    return tuple(joint_name(side, name) for name in MODEL_JOINTS)


def fingertip_frame_names(side):
    normalized = _normalize_side(side)
    return tuple(f"{normalized}_hand_{finger}_tip" for finger in FINGERTIP_FRAMES)


def _normalize_side(side):
    normalized = str(side).strip().lower()
    if normalized in ("l", "left"):
        return "left"
    if normalized in ("r", "right"):
        return "right"
    raise ValueError(f"side must be 'left' or 'right', got {side!r}")


def side_from_is_right(is_right):
    return "right" if bool(is_right) else "left"


@dataclass
class JointMap:
    """Per-joint gather -> combine -> affine -> clip recipe."""

    name: str
    source: Tuple[str, ...]
    weights: Tuple[float, ...]
    offset: float = 0.0
    direction: float = 1.0
    scale: float = 1.0
    lower: Optional[float] = None
    upper: Optional[float] = None

    def __post_init__(self):
        if self.name not in ACTUATED_JOINTS:
            raise ValueError(
                f"unknown actuated joint {self.name!r}; expected one of {ACTUATED_JOINTS}"
            )
        self.source = tuple(str(item) for item in self.source)
        self.weights = tuple(float(item) for item in self.weights)
        if len(self.source) == 0:
            raise ValueError(f"joint {self.name!r} has no source")
        if len(self.source) != len(self.weights):
            raise ValueError(
                f"joint {self.name!r}: {len(self.source)} sources but "
                f"{len(self.weights)} weights"
            )
        for field_name in ("offset", "direction", "scale"):
            value = float(getattr(self, field_name))
            if not np.isfinite(value):
                raise ValueError(f"joint {self.name!r}: {field_name} must be finite")
            setattr(self, field_name, value)
        if not all(np.isfinite(self.weights)):
            raise ValueError(f"joint {self.name!r}: weights must be finite")

        # YAML lower/upper may only ever *tighten* the URDF limits.  The tuning
        # guide tells operators to edit `upper` (e.g. thumb_2 -> 0.16), so a typo
        # here would otherwise put an out-of-range command on real hardware.
        limit_lower, limit_upper = JOINT_LIMITS[self.name]
        requested_lower = limit_lower if self.lower is None else float(self.lower)
        requested_upper = limit_upper if self.upper is None else float(self.upper)
        if not np.isfinite(requested_lower) or not np.isfinite(requested_upper):
            raise ValueError(f"joint {self.name!r}: lower/upper must be finite")
        if requested_upper < requested_lower:
            raise ValueError(f"joint {self.name!r}: upper < lower")
        self.lower = max(requested_lower, limit_lower)
        self.upper = min(requested_upper, limit_upper)
        if self.upper < self.lower:
            raise ValueError(
                f"joint {self.name!r}: [{requested_lower}, {requested_upper}] does "
                f"not overlap the URDF limits [{limit_lower}, {limit_upper}]"
            )
        if requested_lower < limit_lower or requested_upper > limit_upper:
            print(
                f"[openarm_hand] joint {self.name!r}: clamped configured range "
                f"[{requested_lower}, {requested_upper}] to the URDF limits "
                f"[{limit_lower}, {limit_upper}]"
            )

    def to_dict(self):
        return {
            "source": list(self.source),
            "weights": [float(value) for value in self.weights],
            "offset": float(self.offset),
            "direction": float(self.direction),
            "scale": float(self.scale),
            "lower": float(self.lower),
            "upper": float(self.upper),
        }


@dataclass
class HandMapConfig:
    """Everything the mapping needs, fully described by YAML."""

    side: str = "right"
    joint_limit_margin: float = DEFAULT_JOINT_LIMIT_MARGIN
    missing_source_policy: str = "hold"
    rest_pose: Tuple[float, ...] = (0.0,) * len(ACTUATED_JOINTS)
    joints: Dict[str, JointMap] = field(default_factory=dict)

    def __post_init__(self):
        self.side = _normalize_side(self.side)
        self.joint_limit_margin = float(self.joint_limit_margin)
        if self.joint_limit_margin < 0.0:
            raise ValueError("joint_limit_margin must be >= 0")
        if self.missing_source_policy not in MISSING_SOURCE_POLICIES:
            raise ValueError(
                "missing_source_policy must be one of "
                f"{MISSING_SOURCE_POLICIES}, got {self.missing_source_policy!r}"
            )
        rest = np.asarray(self.rest_pose, dtype=np.float64).reshape(-1)
        if rest.shape[0] != len(ACTUATED_JOINTS):
            raise ValueError(
                f"rest_pose must have {len(ACTUATED_JOINTS)} values, got {rest.shape[0]}"
            )
        if not np.all(np.isfinite(rest)):
            # rest_pose is the last-resort fallback of the "never emit NaN"
            # guarantee, so a NaN here would defeat the whole contract.
            raise ValueError("rest_pose must be finite")
        self.rest_pose = tuple(float(value) for value in rest)
        missing = [name for name in ACTUATED_JOINTS if name not in self.joints]
        if missing:
            raise ValueError(f"config is missing joints: {', '.join(missing)}")
        collapsed = [
            name
            for name in ACTUATED_JOINTS
            if self.joints[name].upper - self.joint_limit_margin
            < self.joints[name].lower
        ]
        if collapsed:
            raise ValueError(
                f"joint_limit_margin={self.joint_limit_margin} collapses the range "
                f"of: {', '.join(collapsed)}"
            )

    def clip_bounds(self, name):
        """Usable range: ``[lower, upper - joint_limit_margin]``.

        The margin is applied to the **upper** bound only.  ``lower`` is 0 rad --
        the fully-open rest position the hand mechanically sits at -- so holding
        the command off it would pre-curl the hand at rest (the exact symptom the
        tuning guide warns about) and would make every resting frame count as
        "clipped".  The margin exists to keep the actuator off the hard *closing*
        stop.
        """
        joint = self.joints[name]
        return joint.lower, joint.upper - self.joint_limit_margin

    def rest_pose_array(self):
        rest = np.asarray(self.rest_pose, dtype=np.float64)
        return clip_to_limits(rest, self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        joints_data = data.get("joints") or {}
        unknown = [name for name in joints_data if name not in ACTUATED_JOINTS]
        if unknown:
            # A typo'd joint key used to be dropped in silence, leaving the
            # operator wondering why their tuning had no effect.
            raise ValueError(
                f"unknown joint(s) in config: {', '.join(sorted(unknown))}; "
                f"expected {ACTUATED_JOINTS}"
            )
        joints = {}
        for name in ACTUATED_JOINTS:
            if name not in joints_data:
                continue
            joints[name] = JointMap(name=name, **dict(joints_data[name]))
        return cls(
            side=data.get("side", "right"),
            joint_limit_margin=data.get(
                "joint_limit_margin", DEFAULT_JOINT_LIMIT_MARGIN
            ),
            missing_source_policy=data.get("missing_source_policy", "hold"),
            rest_pose=data.get("rest_pose", (0.0,) * len(ACTUATED_JOINTS)),
            joints=joints,
        )

    @classmethod
    def load(cls, path):
        """Load from a YAML path, a dict, or an existing config."""
        if isinstance(path, HandMapConfig):
            return path
        if isinstance(path, Mapping):
            return cls.from_dict(path)
        return cls.from_dict(load_yaml(str(path)))

    def to_dict(self):
        return {
            "side": self.side,
            "joint_limit_margin": float(self.joint_limit_margin),
            "missing_source_policy": self.missing_source_policy,
            "rest_pose": [float(value) for value in self.rest_pose],
            "joints": {
                name: self.joints[name].to_dict() for name in ACTUATED_JOINTS
            },
        }


def default_config(side="right"):
    """Ship-able defaults; identical for both hands except for ``side``.

    The mirroring is in the URDF axis signs, so both hands take the same
    non-negative command.  ``direction`` stays per-side tunable regardless.
    """
    normalized = _normalize_side(side)
    joints = {}
    joints["thumb_1"] = JointMap(
        name="thumb_1",
        source=("ThumbMCPSpread",),
        weights=(1.0,),
        offset=0.0,
        direction=1.0,
        scale=JOINT_LIMITS["thumb_1"][1] / THUMB_SPREAD_RANGE_DEG,
    )
    joints["thumb_2"] = JointMap(
        name="thumb_2",
        source=("ThumbMCPStretch",),
        weights=(1.0,),
        offset=0.0,
        direction=1.0,
        scale=JOINT_LIMITS["thumb_2"][1] / THUMB_BEND_RANGE_DEG,
    )
    finger_scale = JOINT_LIMITS["index_1"][1] / (FINGER_FLEXION_RANGE_DEG / 3.0)
    for manus_finger in ("Index", "Middle", "Ring", "Pinky"):
        robot_finger = MANUS_TO_ROBOT_FINGER[manus_finger]
        name = f"{robot_finger}_1"
        joints[name] = JointMap(
            name=name,
            source=(
                f"{manus_finger}MCPStretch",
                f"{manus_finger}PIPStretch",
                f"{manus_finger}DIPStretch",
            ),
            weights=FINGER_FLEXION_WEIGHTS,
            offset=0.0,
            direction=1.0,
            scale=finger_scale,
        )
    return HandMapConfig(
        side=normalized,
        joint_limit_margin=DEFAULT_JOINT_LIMIT_MARGIN,
        missing_source_policy="hold",
        rest_pose=(0.0,) * len(ACTUATED_JOINTS),
        joints=joints,
    )


def default_config_path(side):
    """Path of the shipped YAML for ``side`` (may not exist in every checkout)."""
    normalized = _normalize_side(side)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "configs", "openarm", f"hand_rh56f1_{normalized}.yaml")


def load_hand_config(side="right", path=None):
    """Load the YAML for ``side``, falling back to :func:`default_config`."""
    if path is not None:
        return HandMapConfig.load(path)
    candidate = default_config_path(side)
    if os.path.exists(candidate):
        return HandMapConfig.load(candidate)
    return default_config(side)


YAML_HEADER = """\
# MANUS ergonomics -> Inspire RH56F1 mapping for one OpenArm hand.
#
# Input : receiver.get_data()["ergonomics"][side], a name -> DEGREES dict.
#         A larger "...Stretch" value means more flexion (more curl).
#         MANUS calls the fifth finger "Pinky"; the robot joint is "little_1".
# Output: 6 actuated joints in radians, order
#         [thumb_1, thumb_2, index_1, middle_1, ring_1, little_1].
#
# Per joint the pipeline is
#   gather  -> pick source[i] out of the ergonomics dict
#   combine -> value = dot(weights, sources)
#   affine  -> joint = (value - offset) * direction * scale
#   clip    -> [lower + joint_limit_margin, upper - joint_limit_margin]
# and the 6 actuated joints are then expanded to the 12 model joints via the
# URDF mimic law (thumb_3 = 1.2953*thumb_2, thumb_4 = 0.8962*thumb_3,
# {index,middle,ring,little}_2 = 1.1545*{...}_1).
#
# How to tune:
#   wrong finger moves        -> fix `source` (and `weights`)
#   finger moves backwards    -> flip `direction`
#   hits its limit too early  -> lower `scale`
#   pre-curled at rest        -> raise `offset` to the operator's open reading
#   chatters against a limit  -> raise `joint_limit_margin`
# Or record an open/closed pair and run
# paradex.retargetor.openarm_hand.calibrate_and_save().
#
# Left/right mirroring lives in the URDF axis signs, so both hands take the same
# non-negative command and both default to direction = +1.
#
# Thumb/finger self-contact: thumb_2 at full travel together with closed fingers
# puts the thumb pad onto the index/middle finger (up to 12.5 mm of measured
# interpenetration).  That is a grasp, so it is not clamped by default.  For
# free-space teleop set `upper: 0.16` on thumb_2 below.  thumb_1 alone never
# collides and no finger ever reaches the palm.
"""


def save_hand_config(config, path):
    """Write ``config`` back out as YAML (used by the calibration helper)."""
    directory = os.path.dirname(os.path.abspath(str(path)))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(str(path), "w") as handle:
        handle.write(YAML_HEADER)
        yaml.safe_dump(config.to_dict(), handle, default_flow_style=False, sort_keys=False)
    return str(path)


def ergonomics_to_dict(ergonomics):
    """Normalise the accepted ergonomics inputs into a name -> float dict.

    Accepts the receiver's name -> degrees mapping (the real path), a raw
    20-value MANUS vector, or a sequence of ``(type, value)`` message items.
    """
    if ergonomics is None:
        return None
    if isinstance(ergonomics, Mapping):
        values = {}
        for name, value in ergonomics.items():
            try:
                values[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        return values
    array = np.asarray(ergonomics, dtype=object).reshape(-1)
    if array.shape[0] == 0:
        return {}
    first = array[0]
    if hasattr(first, "type") and hasattr(first, "value"):
        values = {}
        for item in array:
            try:
                values[str(item.type)] = float(item.value)
            except (TypeError, ValueError):
                continue
        return values
    try:
        numeric = np.asarray(ergonomics, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if numeric.shape[0] != len(MANUS_ERGONOMICS_VECTOR_NAMES):
        raise ValueError(
            "a raw MANUS ergonomics vector must have "
            f"{len(MANUS_ERGONOMICS_VECTOR_NAMES)} values, got {numeric.shape[0]}"
        )
    return {
        name: float(value)
        for name, value in zip(MANUS_ERGONOMICS_VECTOR_NAMES, numeric)
    }


def gather_sources(values, joint, policy="hold"):
    """Step 1: pick the source values for one joint.

    Returns ``(inputs, weights, missing)``.  ``inputs``/``weights`` are empty
    when the joint cannot be evaluated.

    Under the opt-in ``"renormalize"`` policy the surviving weights are rescaled
    to sum to their original total.  Because the shipped weights already sum to
    1, that *preserves* the joint's gain for a uniformly flexing finger (dropping
    ``DIPStretch`` from ``(0.4, 0.4, 0.2)`` gives ``(0.5, 0.5)``, and a finger
    bent evenly still maps to the same angle) instead of silently losing 20% of
    the travel.  The default policy is ``"hold"``, which does not renormalise at
    all -- it declines the tick.
    """
    inputs = []
    weights = []
    missing = []
    for name, weight in zip(joint.source, joint.weights):
        value = values.get(name)
        if value is None or not np.isfinite(value):
            missing.append(name)
            continue
        inputs.append(float(value))
        weights.append(float(weight))
    if missing and policy == "hold":
        return (), (), tuple(missing)
    if not inputs:
        return (), (), tuple(missing)
    if missing:
        surviving = float(np.sum(weights))
        if abs(surviving) < 1e-12:
            return (), (), tuple(missing)
        # Rescale to the *original* total, not to 1, so a config whose weights
        # deliberately do not sum to 1 keeps its gain too.
        original = float(np.sum(joint.weights))
        weights = [weight * original / surviving for weight in weights]
    return tuple(inputs), tuple(weights), tuple(missing)


def combine_sources(inputs, weights):
    """Step 2: weighted sum ``out = dot(weights, inputs)``."""
    if len(inputs) == 0:
        return 0.0
    return float(np.dot(np.asarray(weights, dtype=np.float64),
                        np.asarray(inputs, dtype=np.float64)))


def apply_affine(value, joint):
    """Step 3: ``joint = (value - offset) * direction * scale``."""
    return (float(value) - joint.offset) * joint.direction * joint.scale


def clip_to_limits(q6, config):
    """Step 4: clip into ``config.clip_bounds``.

    NaN-safe: Python ``min``/``max`` and ``np.clip`` both *propagate* NaN, which
    would punch a hole straight through the "never emit NaN" guarantee, so
    non-finite entries are replaced by the joint's lower bound first.
    """
    values = np.asarray(q6, dtype=np.float64).reshape(-1).copy()
    if values.shape[0] != len(ACTUATED_JOINTS):
        raise ValueError(
            f"expected {len(ACTUATED_JOINTS)} actuated values, got {values.shape[0]}"
        )
    for index, name in enumerate(ACTUATED_JOINTS):
        lower, upper = config.clip_bounds(name)
        value = values[index]
        if not np.isfinite(value):
            value = lower
        values[index] = min(max(value, lower), upper)
    return values


def limit_clip_mask(q6, config, tol=1e-9):
    """Which joints clipping would actually *move* -- i.e. genuine saturation.

    Measured against the **raw** command, before clipping, and reported only when
    the value lands outside the usable range by more than ``tol``.  Comparing
    "sits on a bound" instead would flag the legitimate fully-open pose (0 rad on
    the lower bound) on every resting frame and make the signal useless.
    """
    values = np.asarray(q6, dtype=np.float64).reshape(-1)
    mask = np.zeros(values.shape[0], dtype=bool)
    for index, name in enumerate(ACTUATED_JOINTS):
        lower, upper = config.clip_bounds(name)
        value = values[index]
        if not np.isfinite(value):
            mask[index] = True
            continue
        mask[index] = value < lower - tol or value > upper + tol
    return mask


def expand_rh56f1(q6):
    """Step 5: 6 actuated joints -> the 12 joints the model exposes.

    ``<mimic>`` is silently ignored by both pinocchio and MuJoCo, so the chain
    ``thumb_4 = 0.8962 * thumb_3 = 0.8962 * 1.2953 * thumb_2`` has to be resolved
    here.  The resolution is iterative (to a fixed point), so it is correct no
    matter what order ``MIMIC_JOINTS`` is declared in.
    """
    values = np.asarray(q6, dtype=np.float64)
    squeeze = values.ndim == 1
    values = np.atleast_2d(values)
    if values.shape[1] != len(ACTUATED_JOINTS):
        raise ValueError(
            f"expand_rh56f1 expects {len(ACTUATED_JOINTS)} actuated values, "
            f"got shape {np.shape(q6)}"
        )

    out = np.zeros((values.shape[0], len(MODEL_JOINTS)), dtype=np.float64)
    index_of = {name: i for i, name in enumerate(MODEL_JOINTS)}
    resolved = set()
    for i, name in enumerate(ACTUATED_JOINTS):
        out[:, index_of[name]] = values[:, i]
        resolved.add(name)

    pending = dict(MIMIC_JOINTS)
    # At most len(pending) passes are needed for any acyclic chain.
    for _ in range(len(MIMIC_JOINTS) + 1):
        if not pending:
            break
        progressed = False
        for name in list(pending):
            parent, ratio = pending[name]
            if parent not in resolved:
                continue
            out[:, index_of[name]] = out[:, index_of[parent]] * ratio
            resolved.add(name)
            del pending[name]
            progressed = True
        if not progressed:
            break
    if pending:
        raise ValueError(
            "unresolvable mimic chain for: " + ", ".join(sorted(pending))
        )
    return out[0] if squeeze else out


def contract_rh56f1(q12):
    """Inverse of :func:`expand_rh56f1`: keep only the actuated joints."""
    values = np.asarray(q12, dtype=np.float64)
    squeeze = values.ndim == 1
    values = np.atleast_2d(values)
    if values.shape[1] != len(MODEL_JOINTS):
        raise ValueError(
            f"contract_rh56f1 expects {len(MODEL_JOINTS)} model values, "
            f"got shape {np.shape(q12)}"
        )
    index_of = {name: i for i, name in enumerate(MODEL_JOINTS)}
    out = np.stack(
        [values[:, index_of[name]] for name in ACTUATED_JOINTS], axis=1
    )
    return out[0] if squeeze else out


def mimic_residual(q12):
    """``|child - ratio * parent|`` for every mimic joint; all should be ~0."""
    values = np.asarray(q12, dtype=np.float64)
    values = np.atleast_2d(values)
    index_of = {name: i for i, name in enumerate(MODEL_JOINTS)}
    residual = {}
    for name, (parent, ratio) in MIMIC_JOINTS.items():
        residual[name] = np.abs(
            values[:, index_of[name]] - ratio * values[:, index_of[parent]]
        )
    return residual


def manus_to_rh56f1(
    ergonomics,
    side="right",
    config=None,
    previous=None,
    return_status=False,
):
    """Map MANUS ergonomics to the 6 actuated RH56F1 joint angles (radians).

    Args:
        ergonomics: name -> degrees mapping from
            ``receiver.get_data()["ergonomics"][side]``, or a raw 20-vector.
        side: ``"left"`` or ``"right"``.
        config: :class:`HandMapConfig`, a dict, or a YAML path.  ``None`` loads
            ``configs/openarm/hand_rh56f1_<side>.yaml`` when present.
        previous: last good command, returned unchanged when the input degrades.
        return_status: also return a status dict.

    Returns:
        ``(6,)`` float array, never containing NaN.
    """
    normalized = _normalize_side(side)
    config = load_hand_config(normalized) if config is None else HandMapConfig.load(config)

    # The fallback backs the "never emit NaN" guarantee, so a caller that hands
    # us a poisoned `previous` must not be able to poison the output through it.
    fallback = config.rest_pose_array()
    if previous is not None:
        candidate = np.asarray(previous, dtype=np.float64).reshape(-1)
        if candidate.shape[0] == len(MODEL_JOINTS):
            candidate = contract_rh56f1(candidate)
        if candidate.shape[0] != len(ACTUATED_JOINTS):
            raise ValueError(
                f"previous must have {len(ACTUATED_JOINTS)} or "
                f"{len(MODEL_JOINTS)} values, got {candidate.shape[0]}"
            )
        if np.all(np.isfinite(candidate)):
            fallback = clip_to_limits(candidate, config)
    status = {
        "ok": True,
        "reason": None,
        "missing": (),
        "clipped": (),
        "side": normalized,
    }

    try:
        values = ergonomics_to_dict(ergonomics)
    except ValueError as exc:
        status.update(ok=False, reason=str(exc))
        return (fallback, status) if return_status else fallback

    if not values:
        status.update(ok=False, reason="ergonomics is empty or None")
        return (fallback, status) if return_status else fallback

    q6 = np.zeros(len(ACTUATED_JOINTS), dtype=np.float64)
    missing_all = []
    for index, name in enumerate(ACTUATED_JOINTS):
        joint = config.joints[name]
        inputs, weights, missing = gather_sources(
            values, joint, policy=config.missing_source_policy
        )
        if missing:
            missing_all.extend(missing)
        if not inputs:
            status.update(
                ok=False,
                reason=f"no usable source for {name}",
                missing=tuple(sorted(set(missing_all))),
            )
            return (fallback, status) if return_status else fallback
        q6[index] = apply_affine(combine_sources(inputs, weights), joint)

    if not np.all(np.isfinite(q6)):
        status.update(ok=False, reason="mapping produced non-finite values")
        return (fallback, status) if return_status else fallback

    clipped = limit_clip_mask(q6, config)
    q6 = clip_to_limits(q6, config)
    status["missing"] = tuple(sorted(set(missing_all)))
    status["clipped"] = tuple(
        name for name, hit in zip(ACTUATED_JOINTS, clipped) if hit
    )
    return (q6, status) if return_status else q6


class OpenArmHandRetargetor:
    """Stateful wrapper that holds the last good command for graceful holding."""

    def __init__(self, side="right", config=None):
        self.side = _normalize_side(side)
        self.config = (
            load_hand_config(self.side) if config is None else HandMapConfig.load(config)
        )
        self.previous = self.config.rest_pose_array()
        self.degraded = False
        self.status = {"ok": True, "reason": None, "missing": (), "clipped": ()}

    def reset(self):
        self.previous = self.config.rest_pose_array()
        self.degraded = False

    def __call__(self, hand_pose_frame=None, ergonomics=None, is_right=None):
        """Match the ``_HAND_RETARGETORS`` calling convention of unimanual.py.

        ``hand_pose_frame`` is accepted and ignored: this mapping is driven by
        the MANUS ergonomics stream, not by the reconstructed bone frames.
        """
        if is_right is not None:
            self.side = side_from_is_right(is_right)
        q6, status = manus_to_rh56f1(
            ergonomics,
            side=self.side,
            config=self.config,
            previous=self.previous,
            return_status=True,
        )
        self.status = status
        self.degraded = not status["ok"]
        self.previous = q6
        return q6

    def get_qpos(self):
        """Last command expanded to the 12 model joints."""
        return expand_rh56f1(self.previous)


def openarm_rh56f1(hand_pose_frame=None, is_right=True, ergonomics=None, config=None):
    """Stateless entry point registered in ``_HAND_RETARGETORS``.

    Degrades to the configured rest pose (there is no previous command to hold).
    """
    return manus_to_rh56f1(
        ergonomics,
        side=side_from_is_right(is_right),
        config=config,
    )


# Registration helpers for paradex/retargetor/unimanual.py (owned by unit 3).
OPENARM_HAND_RETARGETORS = {"openarm_rh56f1": openarm_rh56f1}
ERGONOMICS_HAND_NAMES = frozenset({"openarm_rh56f1"})
IS_RIGHT_HAND_NAMES = frozenset({"openarm_rh56f1"})


def register_openarm_hand_retargetors(registry):
    """Add this unit's retargetors to a ``_HAND_RETARGETORS``-style dict."""
    registry.update(OPENARM_HAND_RETARGETORS)
    return registry


def calibrate_hand_config(
    open_records,
    closed_records,
    side="right",
    config=None,
    min_span_deg=1.0,
):
    """Solve ``offset``/``scale`` per joint from open/closed hand recordings.

    Args:
        open_records: iterable of ergonomics samples with the hand fully open.
        closed_records: iterable of ergonomics samples with the hand fully closed.
        side: ``"left"`` or ``"right"``.
        config: starting config (defaults to the shipped one); its ``source``
            and ``weights`` are kept, only ``offset``/``direction``/``scale`` move.
        min_span_deg: joints whose open->closed travel is smaller than this keep
            their previous calibration (and are reported).

    Returns:
        ``(HandMapConfig, report)`` where ``report`` maps joint name to a dict
        with ``open``, ``closed``, ``span``, ``offset``, ``scale``, ``direction``
        and ``skipped``.
    """
    normalized = _normalize_side(side)
    config = (
        load_hand_config(normalized) if config is None else HandMapConfig.load(config)
    )

    open_values = [ergonomics_to_dict(record) or {} for record in open_records]
    closed_values = [ergonomics_to_dict(record) or {} for record in closed_records]
    if not open_values or not closed_values:
        raise ValueError("calibration needs at least one open and one closed sample")

    joints = {}
    report = {}
    for name in ACTUATED_JOINTS:
        joint = config.joints[name]
        open_combined = _median_combined(open_values, joint)
        closed_combined = _median_combined(closed_values, joint)
        entry = {
            "open": open_combined,
            "closed": closed_combined,
            "span": None,
            "offset": joint.offset,
            "direction": joint.direction,
            "scale": joint.scale,
            "skipped": True,
        }
        if open_combined is None or closed_combined is None:
            entry["reason"] = "no usable samples"
            joints[name] = joint
            report[name] = entry
            continue

        span = closed_combined - open_combined
        entry["span"] = span
        if abs(span) < float(min_span_deg):
            entry["reason"] = f"|span| < {min_span_deg}"
            joints[name] = joint
            report[name] = entry
            continue

        # Target the *usable* range (clip_bounds), not the raw URDF range, so a
        # fully-closed operator hand lands exactly on the clip bound instead of
        # overshooting it -- otherwise the last slice of operator travel is dead
        # and every closed frame reports as saturated.
        bound_lower, bound_upper = config.clip_bounds(name)
        travel = bound_upper - bound_lower
        direction = 1.0 if span > 0.0 else -1.0
        scale = travel / abs(span)
        joints[name] = JointMap(
            name=name,
            source=joint.source,
            weights=joint.weights,
            offset=open_combined,
            direction=direction,
            scale=scale,
            lower=joint.lower,
            upper=joint.upper,
        )
        entry.update(offset=open_combined, direction=direction, scale=scale, skipped=False)
        report[name] = entry

    calibrated = HandMapConfig(
        side=config.side,
        joint_limit_margin=config.joint_limit_margin,
        missing_source_policy=config.missing_source_policy,
        rest_pose=config.rest_pose,
        joints=joints,
    )
    return calibrated, report


def _median_combined(records, joint):
    combined = []
    for values in records:
        inputs, weights, _ = gather_sources(values, joint, policy="renormalize")
        if not inputs:
            continue
        combined.append(combine_sources(inputs, weights))
    if not combined:
        return None
    return float(np.median(np.asarray(combined, dtype=np.float64)))


def calibrate_and_save(
    open_records,
    closed_records,
    side="right",
    config=None,
    path=None,
):
    """:func:`calibrate_hand_config` plus a YAML write.  Returns (config, report, path)."""
    calibrated, report = calibrate_hand_config(
        open_records, closed_records, side=side, config=config
    )
    target = default_config_path(side) if path is None else path
    save_hand_config(calibrated, target)
    return calibrated, report, str(target)


def command_from_q6(q6, input_order=COMMAND_ORDER, output_order=COMMAND_ORDER):
    """Reorder a 6-vector from ``input_order`` into ``output_order``."""
    values = np.asarray(q6, dtype=np.float64).reshape(-1)
    if values.shape[0] != len(ACTUATED_JOINTS):
        raise ValueError(f"expected 6 values, got {values.shape[0]}")
    input_order = tuple(input_order)
    output_order = tuple(output_order)
    if sorted(input_order) != sorted(ACTUATED_JOINTS):
        raise ValueError(f"input_order must be a permutation of {ACTUATED_JOINTS}")
    if sorted(output_order) != sorted(ACTUATED_JOINTS):
        raise ValueError(f"output_order must be a permutation of {ACTUATED_JOINTS}")
    lookup = {name: values[index] for index, name in enumerate(input_order)}
    return np.asarray([lookup[name] for name in output_order], dtype=np.float64)
