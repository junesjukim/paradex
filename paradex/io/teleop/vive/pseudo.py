"""Pseudo VIVE + MANUS teleop source.

A drop-in replacement for :class:`ViveManusROSReceiver` that needs no ROS 2, no
VIVE trackers and no MANUS gloves.  It synthesises the same fused frames the
real receiver publishes, routed through the *real* message-to-frame conversion
code, and it can inject the sensor imperfections that make live hardware hard:
noise, tracking dropouts, pose pops, timing jitter and NaN quaternions.

Typical use::

    from paradex.io.teleop.vive.pseudo import PseudoViveManusSource

    source = PseudoViveManusSource(motion="reach_and_grasp", rate=100.0, seed=0)
    source.start("/tmp/session/teleop")
    for _ in range(2000):
        data = source.get_data()
        state = source.get_state()
        ...
    source.stop()
    source.end()

Clocks
------
``clock="virtual"`` (default) advances an internal clock by ``1 / rate`` every
:meth:`PseudoViveManusSource.get_data` call.  Nothing sleeps, the run is fast
and, for a fixed ``seed``, byte-identical between runs.  ``clock="wall"`` spins
a daemon thread that publishes at ``rate`` against ``time.monotonic()``, which
is closer to how the real receiver behaves but is not reproducible.

Handedness
----------
The left hand is the exact mirror image of the right hand (``mirror_left=True``,
the anatomically correct choice).  Note that the wrist frame the receiver
reconstructs is right-handed for both hands, so a mirrored left hand curls its
fingers toward ``-wrist_z`` while the right hand curls toward ``+wrist_z``.
That is a genuine property of live MANUS data through this receiver; pass
``mirror_left=False`` if you want a left hand with right-hand chirality.
"""

import time
from threading import Event, Lock, Thread
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from paradex.io.teleop.vive.receiver import (
    ViveManusROSReceiver,
    _copy_frame,
    _pause_state_from_ergonomics,
    apply_vive_tracker_mount_rotation,
    manus_ergonomics_to_dict,
    manus_message_to_frame,
    pose_to_matrix,
    reparent_frame,
)


FINGERS = ("index", "middle", "ring", "pinky")
MOTIONS = (
    "hold",
    "circle",
    "line",
    "reach_and_grasp",
    "wrist_roll_sweep",
    "bimanual_handover",
)
HAND_MOTIONS = (
    "auto",
    "open",
    "fist",
    "pinch",
    "finger_wave",
    "thumb_opposition",
)
DROPOUT_SOURCES = ("vive_right", "vive_left", "manus_right", "manus_left")
POP_SOURCES = ("vive_right", "vive_left")

# MANUS reports "stretch" as an extension angle in degrees: large means the
# joint is straight.  inspire_from_manus_ergonomics() maps MCP+PIP+DIP against
# a 157.7 deg range, so ~52.5 deg per joint is a fully open finger.
_STRETCH_OPEN_DEG = 52.5
_THUMB_STRETCH_OPEN_DEG = 53.6
_THUMB_STRETCH_CLOSED_DEG = -13.0
_THUMB_SPREAD_MIN_DEG = 90.0
_THUMB_SPREAD_RANGE_DEG = 75.0

# Right-hand skeleton in a canonical hand frame (metres):
#   +x  pinky -> index,  +y  wrist -> fingertips,  +z  palm normal.
_MCP_POSITIONS = {
    "index": (0.020, 0.075, 0.000),
    "middle": (0.000, 0.078, 0.000),
    "ring": (-0.020, 0.074, -0.002),
    "pinky": (-0.038, 0.066, -0.004),
}
_FINGER_BONES = {
    "index": (0.040, 0.025, 0.020, 0.018),
    "middle": (0.045, 0.028, 0.022, 0.019),
    "ring": (0.042, 0.026, 0.020, 0.018),
    "pinky": (0.033, 0.020, 0.018, 0.016),
}
_FINGER_SPLAY = {
    "index": 0.10,
    "middle": 0.02,
    "ring": -0.06,
    "pinky": -0.16,
}
_THUMB_BASE_POSITION = (0.028, 0.018, -0.008)
_THUMB_BONES = (0.038, 0.032, 0.026)
_THUMB_BASE_DIRECTION = (0.62, 0.72, -0.15)
_THUMB_OPPOSITION_RANGE_RAD = np.deg2rad(100.0)
_THUMB_BEND_RANGE_RAD = np.deg2rad(55.0)
_MCP_FLEXION_RANGE_RAD = np.deg2rad(88.0)

# Where the wrist trackers live in the SteamVR world frame (metres).
_WRIST_BASE_POSITION = {
    "Right": (0.30, -0.20, 1.00),
    "Left": (0.30, 0.20, 1.00),
}
# Constant MANUS-global offset per hand.  reparent_frame() cancels it exactly,
# so it exists purely to prove the cancellation is real.
_MANUS_GLOBAL_OFFSET = {
    "Right": (1.10, -0.35, 0.55),
    "Left": (1.10, 0.35, 0.55),
}
_MANUS_GLOBAL_ROTATION_DEG = {"Right": (12.0, -25.0, 40.0), "Left": (-12.0, 25.0, 40.0)}

_DEFAULT_VIVE_RIGHT_TOPIC = "/vive_trackers/right_hand/pose"
_DEFAULT_VIVE_LEFT_TOPIC = "/vive_trackers/left_hand/pose"
_DEFAULT_MANUS_TOPICS = ("/manus_glove_0", "/manus_glove_1")


# --------------------------------------------------------------------------- #
# Fake ROS message builders
# --------------------------------------------------------------------------- #
def _manus_node_spec():
    """(node_id, parent_id, chain_type, joint_type, canonical_name) per node."""
    spec = [(0, 0, "Hand", "Invalid", "wrist")]
    node_id = 1
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        if finger == "Thumb":
            joints = (("MCP", "metacarpal"), ("PIP", "proximal"), ("DIP", "distal"), ("TIP", "tip"))
        else:
            joints = (
                ("MCP", "metacarpal"),
                ("PIP", "proximal"),
                ("IP", "intermediate"),
                ("DIP", "distal"),
                ("TIP", "tip"),
            )
        parent_id = 0
        for joint_type, suffix in joints:
            spec.append(
                (node_id, parent_id, finger, joint_type, f"{finger.lower()}_{suffix}")
            )
            parent_id = node_id
            node_id += 1
    return tuple(spec)


MANUS_NODE_SPEC = _manus_node_spec()
MANUS_JOINT_NAMES = tuple(entry[4] for entry in MANUS_NODE_SPEC)


def make_fake_pose(position=(0.0, 0.0, 0.0), quaternion=(0.0, 0.0, 0.0, 1.0)):
    """geometry_msgs/Pose shaped SimpleNamespace (quaternion is xyzw)."""
    return SimpleNamespace(
        position=SimpleNamespace(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
        ),
        orientation=SimpleNamespace(
            x=float(quaternion[0]),
            y=float(quaternion[1]),
            z=float(quaternion[2]),
            w=float(quaternion[3]),
        ),
    )


def make_fake_pose_stamped(
    position=(0.0, 0.0, 0.0),
    quaternion=(0.0, 0.0, 0.0, 1.0),
    frame_id="world",
    stamp=0.0,
):
    """geometry_msgs/PoseStamped shaped SimpleNamespace."""
    stamp = float(stamp)
    seconds = int(stamp)
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=str(frame_id),
            stamp=SimpleNamespace(
                sec=seconds,
                nanosec=int(round((stamp - seconds) * 1.0e9)),
            ),
        ),
        pose=make_fake_pose(position, quaternion),
    )


def make_fake_pose_stamped_from_matrix(transform, frame_id="world", stamp=0.0):
    """PoseStamped-shaped message carrying a 4x4 transform."""
    transform = np.asarray(transform, dtype=np.float64)
    quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return make_fake_pose_stamped(
        position=transform[:3, 3],
        quaternion=quaternion,
        frame_id=frame_id,
        stamp=stamp,
    )


def make_fake_manus_node(
    node_id,
    parent_node_id,
    chain_type,
    joint_type,
    position,
    quaternion=(0.0, 0.0, 0.0, 1.0),
):
    """manus_ros2_msgs/ManusNode shaped SimpleNamespace."""
    return SimpleNamespace(
        node_id=int(node_id),
        parent_node_id=int(parent_node_id),
        chain_type=chain_type,
        joint_type=joint_type,
        pose=make_fake_pose(position, quaternion),
    )


def make_fake_ergonomics(values):
    """[SimpleNamespace(type=..., value=...)] from a name -> degrees mapping."""
    return [
        SimpleNamespace(type=str(name), value=float(value))
        for name, value in values.items()
    ]


def default_ergonomics_values(flex=0.0, thumb_stretch=None, thumb_spread=None):
    """Full MANUS ergonomics mapping with every finger joint at ``flex`` deg."""
    values = {}
    for finger in ("Index", "Middle", "Ring", "Pinky"):
        for joint in ("MCP", "PIP", "DIP"):
            values[f"{finger}{joint}Stretch"] = float(flex)
    values["ThumbMCPStretch"] = (
        float(flex) if thumb_stretch is None else float(thumb_stretch)
    )
    values["ThumbMCPSpread"] = (
        _THUMB_SPREAD_MIN_DEG if thumb_spread is None else float(thumb_spread)
    )
    return values


def _default_joint_positions():
    """Synthetic ramp positions, the shape used by tests/test_vive_manus_receiver."""
    positions = {"wrist": (1.0, 2.0, 3.0)}
    joint_index = 0
    for node_id, parent_id, _chain, _joint_type, name in MANUS_NODE_SPEC:
        if name == "wrist":
            continue
        joint_index = 0 if parent_id == 0 else joint_index + 1
        positions[name] = (1.0 + node_id * 0.01, 2.0 + joint_index * 0.01, 3.0)
    return positions


def make_fake_manus_message(
    side="Right",
    glove_id=42,
    joint_positions=None,
    ergonomics=None,
    invalid_orientations=False,
    flex=0.0,
):
    """manus_ros2_msgs/ManusGlove shaped SimpleNamespace.

    ``joint_positions`` maps canonical joint names (``"wrist"``,
    ``"index_distal"``, ...) to ``(3,)`` positions in metres.  ``ergonomics``
    maps MANUS ergonomics names to degrees; when omitted every finger joint gets
    ``flex`` degrees of stretch.  ``invalid_orientations=True`` emits NaN
    quaternions, exactly what live MANUS gloves do when tracking degrades.
    """
    if joint_positions is None:
        joint_positions = _default_joint_positions()
    quaternion = (
        (np.nan, np.nan, np.nan, np.nan)
        if invalid_orientations
        else (0.0, 0.0, 0.0, 1.0)
    )

    nodes = []
    for node_id, parent_id, chain_type, joint_type, name in MANUS_NODE_SPEC:
        position = joint_positions.get(name)
        if position is None:
            continue
        nodes.append(
            make_fake_manus_node(
                node_id,
                parent_id,
                chain_type,
                joint_type,
                position,
                quaternion,
            )
        )

    if ergonomics is None:
        ergonomics_values = default_ergonomics_values(flex=flex)
    else:
        ergonomics_values = dict(ergonomics)

    return SimpleNamespace(
        side=str(side),
        glove_id=int(glove_id),
        raw_nodes=nodes,
        ergonomics=make_fake_ergonomics(ergonomics_values),
    )


# --------------------------------------------------------------------------- #
# Hand pose generation
# --------------------------------------------------------------------------- #
def _rot_x(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _rot_z(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1.0e-12 else vector


def hand_joint_positions(curls, thumb_opposition=0.0, thumb_bend=0.0, is_right=True,
                         mirror=True):
    """Canonical MANUS joint positions for one hand.

    ``curls`` is a 4-vector of flexion fractions in ``[0, 1]`` for index,
    middle, ring and pinky.  ``thumb_opposition`` sweeps the thumb across the
    palm and ``thumb_bend`` curls it toward the palm.  Positions are metres in
    the hand frame with the wrist at the origin.
    """
    curls = np.clip(np.asarray(curls, dtype=np.float64).reshape(4), 0.0, 1.0)
    positions = {"wrist": np.zeros(3, dtype=np.float64)}

    for index, finger in enumerate(FINGERS):
        base = np.asarray(_MCP_POSITIONS[finger], dtype=np.float64)
        direction = _unit((_FINGER_SPLAY[finger], 1.0, 0.0))
        theta = float(curls[index]) * _MCP_FLEXION_RANGE_RAD
        angles = (theta, theta * 2.1, theta * 2.9, theta * 2.9)
        chain = ("metacarpal", "proximal", "intermediate", "distal", "tip")
        point = base
        positions[f"{finger}_{chain[0]}"] = point.copy()
        for bone_index, length in enumerate(_FINGER_BONES[finger]):
            point = point + length * (_rot_x(angles[bone_index]) @ direction)
            positions[f"{finger}_{chain[bone_index + 1]}"] = point.copy()

    opposition = float(np.clip(thumb_opposition, 0.0, 1.0)) * _THUMB_OPPOSITION_RANGE_RAD
    bend = float(np.clip(thumb_bend, 0.0, 1.0)) * _THUMB_BEND_RANGE_RAD
    thumb_direction = _rot_z(opposition) @ _unit(_THUMB_BASE_DIRECTION)
    thumb_chain = ("metacarpal", "proximal", "distal", "tip")
    point = np.asarray(_THUMB_BASE_POSITION, dtype=np.float64)
    positions[f"thumb_{thumb_chain[0]}"] = point.copy()
    for bone_index, length in enumerate(_THUMB_BONES):
        angle = bend * (0.4, 1.0, 1.6)[bone_index]
        point = point + length * (_rot_x(angle) @ thumb_direction)
        positions[f"thumb_{thumb_chain[bone_index + 1]}"] = point.copy()

    if not is_right and mirror:
        for name in positions:
            positions[name] = positions[name] * np.array([-1.0, 1.0, 1.0])
    return positions


def hand_ergonomics_values(curls, thumb_opposition=0.0, thumb_bend=0.0):
    """MANUS ergonomics degrees consistent with :func:`hand_joint_positions`."""
    curls = np.clip(np.asarray(curls, dtype=np.float64).reshape(4), 0.0, 1.0)
    values = {}
    for index, finger in enumerate(("Index", "Middle", "Ring", "Pinky")):
        stretch = (1.0 - float(curls[index])) * _STRETCH_OPEN_DEG
        for joint in ("MCP", "PIP", "DIP"):
            values[f"{finger}{joint}Stretch"] = stretch
    bend = float(np.clip(thumb_bend, 0.0, 1.0))
    values["ThumbMCPStretch"] = (
        _THUMB_STRETCH_OPEN_DEG
        + bend * (_THUMB_STRETCH_CLOSED_DEG - _THUMB_STRETCH_OPEN_DEG)
    )
    values["ThumbMCPSpread"] = _THUMB_SPREAD_MIN_DEG + float(
        np.clip(thumb_opposition, 0.0, 1.0)
    ) * _THUMB_SPREAD_RANGE_DEG
    return values


def hand_motion_pose(hand_motion, phase, grip=0.0):
    """(curls, thumb_opposition, thumb_bend) for a named hand motion.

    ``phase`` is the fraction of the hand-motion period in ``[0, 1)``; ``grip``
    is the aperture requested by the wrist trajectory and is used by ``auto``.
    """
    grip = float(np.clip(grip, 0.0, 1.0))
    angle = 2.0 * np.pi * float(phase)

    if hand_motion == "auto":
        return np.full(4, grip), 0.85 * grip, 0.80 * grip
    if hand_motion == "open":
        return np.zeros(4), 0.0, 0.0
    if hand_motion == "fist":
        return np.full(4, 1.0), 0.85, 0.80
    if hand_motion == "pinch":
        return np.array([0.78, 0.26, 0.20, 0.16]), 0.78, 0.55
    if hand_motion == "finger_wave":
        curls = np.array(
            [0.5 + 0.5 * np.sin(angle - index * 0.5 * np.pi) for index in range(4)]
        )
        return curls, 0.15, 0.10
    if hand_motion == "thumb_opposition":
        sweep = 0.5 + 0.5 * np.sin(angle)
        return np.full(4, 0.05), sweep, 0.30 * sweep
    raise ValueError(
        f"Unknown hand motion '{hand_motion}'. Expected one of {HAND_MOTIONS}."
    )


# --------------------------------------------------------------------------- #
# Wrist trajectories
# --------------------------------------------------------------------------- #
def _smoothstep(value):
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


_REACH_AND_GRASP_KEYS = (
    # (phase, offset xyz, rotation vector, grip)
    (0.00, (0.00, 0.00, 0.00), (0.0, 0.00, 0.0), 0.0),
    (0.22, (0.16, 0.00, -0.12), (0.0, -0.50, 0.0), 0.0),
    (0.34, (0.16, 0.00, -0.12), (0.0, -0.50, 0.0), 1.0),
    (0.52, (0.16, 0.00, 0.08), (0.0, -0.30, 0.0), 1.0),
    (0.70, (0.02, 0.18, 0.08), (0.0, -0.30, 0.5), 1.0),
    (0.80, (0.02, 0.18, 0.08), (0.0, -0.30, 0.5), 0.0),
    (1.00, (0.00, 0.00, 0.00), (0.0, 0.00, 0.0), 0.0),
)

_HANDOVER_KEYS_RIGHT = (
    (0.00, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0), 0.0),
    (0.20, (0.14, 0.10, -0.04), (0.0, -0.3, 0.0), 1.0),
    (0.45, (0.16, 0.19, 0.02), (0.0, -0.3, 0.0), 1.0),
    (0.55, (0.16, 0.19, 0.02), (0.0, -0.3, 0.0), 0.0),
    (0.80, (0.06, 0.02, 0.00), (0.0, 0.0, 0.0), 0.0),
    (1.00, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0), 0.0),
)

_HANDOVER_KEYS_LEFT = (
    (0.00, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0), 0.0),
    (0.30, (0.16, -0.19, 0.02), (0.0, -0.3, 0.0), 0.0),
    (0.50, (0.16, -0.19, 0.02), (0.0, -0.3, 0.0), 1.0),
    (0.75, (0.10, -0.05, 0.06), (0.0, -0.2, 0.0), 1.0),
    (0.90, (0.02, 0.00, 0.00), (0.0, 0.0, 0.0), 0.0),
    (1.00, (0.00, 0.00, 0.00), (0.0, 0.0, 0.0), 0.0),
)


def _interpolate_keys(keys, phase):
    phase = float(phase) % 1.0
    previous = keys[0]
    for entry in keys[1:]:
        if phase <= entry[0]:
            span = entry[0] - previous[0]
            alpha = _smoothstep(0.0 if span <= 0.0 else (phase - previous[0]) / span)
            offset = (
                np.asarray(previous[1], dtype=np.float64) * (1.0 - alpha)
                + np.asarray(entry[1], dtype=np.float64) * alpha
            )
            rotation = (
                np.asarray(previous[2], dtype=np.float64) * (1.0 - alpha)
                + np.asarray(entry[2], dtype=np.float64) * alpha
            )
            grip = float(previous[3]) * (1.0 - alpha) + float(entry[3]) * alpha
            return offset, rotation, grip
        previous = entry
    return (
        np.asarray(keys[-1][1], dtype=np.float64),
        np.asarray(keys[-1][2], dtype=np.float64),
        float(keys[-1][3]),
    )


def wrist_trajectory(motion, elapsed, side="Right", period=8.0, amplitude=0.10):
    """VIVE tracker pose in the SteamVR world frame plus its grip request.

    Returns ``(transform, grip)`` where ``transform`` is a ``(4, 4)`` float64
    pose *before* the tracker mount rotation and ``grip`` is the hand aperture
    the motion wants in ``[0, 1]``.
    """
    if motion not in MOTIONS:
        raise ValueError(f"Unknown motion '{motion}'. Expected one of {MOTIONS}.")

    base = np.asarray(_WRIST_BASE_POSITION[side], dtype=np.float64)
    mirror = 1.0 if side == "Right" else -1.0
    phase = (float(elapsed) / float(period)) % 1.0
    angle = 2.0 * np.pi * phase

    offset = np.zeros(3, dtype=np.float64)
    rotation = np.eye(3, dtype=np.float64)
    grip = 0.0

    if motion == "hold":
        pass
    elif motion == "circle":
        offset = np.array(
            [amplitude * np.sin(angle), 0.0, amplitude * (np.cos(angle) - 1.0)]
        )
        rotation = _rot_x(np.deg2rad(20.0) * np.sin(angle))
    elif motion == "line":
        offset = np.array([amplitude * np.sin(angle), 0.0, 0.0])
        rotation = _rot_z(np.deg2rad(15.0) * np.sin(angle))
    elif motion == "wrist_roll_sweep":
        # Sweep one axis at a time so both reach a clean, unclamped +/-115 deg.
        # Full unclamped wrist rotation is a core requirement of this project.
        sweep = np.deg2rad(115.0)
        if phase < 0.5:
            rotation = _rot_x(sweep * np.sin(2.0 * angle))
        else:
            rotation = _rot_z(sweep * np.sin(2.0 * (angle - np.pi)))
    elif motion == "reach_and_grasp":
        offset, rotation_vector, grip = _interpolate_keys(_REACH_AND_GRASP_KEYS, phase)
        offset = offset * np.array([1.0, mirror, 1.0])
        rotation = Rotation.from_rotvec(rotation_vector).as_matrix()
    elif motion == "bimanual_handover":
        keys = _HANDOVER_KEYS_RIGHT if side == "Right" else _HANDOVER_KEYS_LEFT
        offset, rotation_vector, grip = _interpolate_keys(keys, phase)
        rotation = Rotation.from_rotvec(rotation_vector).as_matrix()

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = base + offset
    return transform, grip


# --------------------------------------------------------------------------- #
# The pseudo source
# --------------------------------------------------------------------------- #
class PseudoViveManusSource(ViveManusROSReceiver):
    """Hardware-like VIVE/MANUS signals with zero ROS.

    Implements the full :class:`ViveManusROSReceiver` contract: ``get_data``,
    ``get_state``, ``start``, ``stop``, ``end`` and ``is_error``, including the
    on-disk save layout and the staleness semantics.
    """

    def __init__(
        self,
        motion="circle",
        hand_motion="auto",
        left_hand_motion=None,
        hand_side="right",
        rate=100.0,
        seed=0,
        clock="virtual",
        max_age_s=0.25,
        period=8.0,
        amplitude=0.10,
        hand_period=2.0,
        position_noise_m=0.0,
        orientation_noise_deg=0.0,
        manus_position_noise_m=None,
        dropouts=False,
        dropout_probability=0.004,
        dropout_duration_s=0.40,
        dropout_sources=("vive_right", "manus_right"),
        pops=False,
        pop_probability=0.004,
        pop_translation_m=0.08,
        pop_rotation_deg=25.0,
        pop_sources=("vive_right",),
        timing_jitter_s=0.0,
        invalid_orientation_probability=0.0,
        pause_schedule=(),
        error_at_s=None,
        mirror_left=True,
        start_wall_time=0.0,
        vive_right_topic=_DEFAULT_VIVE_RIGHT_TOPIC,
        vive_left_topic=_DEFAULT_VIVE_LEFT_TOPIC,
        manus_topics=_DEFAULT_MANUS_TOPICS,
        vive_frame_id="world",
        manus_glove_ids=(0, 1),
    ):
        self.hand_side = str(hand_side).strip().lower()
        if self.hand_side not in ("right", "bimanual"):
            raise ValueError("VIVE teleop supports hand_side='right' or 'bimanual'.")
        if motion not in MOTIONS:
            raise ValueError(f"Unknown motion '{motion}'. Expected one of {MOTIONS}.")
        if hand_motion not in HAND_MOTIONS:
            raise ValueError(
                f"Unknown hand motion '{hand_motion}'. Expected one of {HAND_MOTIONS}."
            )
        clock = str(clock).strip().lower()
        if clock not in ("virtual", "wall"):
            raise ValueError("clock must be 'virtual' or 'wall'.")

        self.motion = motion
        self.hand_motion = hand_motion
        self.left_hand_motion = (
            hand_motion if left_hand_motion is None else str(left_hand_motion)
        )
        if self.left_hand_motion not in HAND_MOTIONS:
            raise ValueError(
                f"Unknown left hand motion '{self.left_hand_motion}'. "
                f"Expected one of {HAND_MOTIONS}."
            )
        self.clock = clock
        self.rate = float(rate)
        if not np.isfinite(self.rate) or self.rate <= 0.0:
            raise ValueError("rate must be a positive finite value.")
        self.period = float(period)
        self.amplitude = float(amplitude)
        self.hand_period = float(hand_period)
        self.seed = int(seed)
        self.mirror_left = bool(mirror_left)
        self.start_wall_time = float(start_wall_time)

        self.position_noise_m = float(position_noise_m)
        self.orientation_noise_deg = float(orientation_noise_deg)
        self.manus_position_noise_m = (
            0.4 * self.position_noise_m
            if manus_position_noise_m is None
            else float(manus_position_noise_m)
        )
        self.dropouts = bool(dropouts)
        self.dropout_probability = float(dropout_probability)
        self.dropout_duration_s = float(dropout_duration_s)
        self.dropout_sources = tuple(
            source for source in dropout_sources if source in DROPOUT_SOURCES
        )
        self.pops = bool(pops)
        self.pop_probability = float(pop_probability)
        self.pop_translation_m = float(pop_translation_m)
        self.pop_rotation_deg = float(pop_rotation_deg)
        self.pop_sources = tuple(
            source for source in pop_sources if source in POP_SOURCES
        )
        self.timing_jitter_s = float(timing_jitter_s)
        self.invalid_orientation_probability = float(invalid_orientation_probability)
        self.pause_schedule = tuple(
            (float(start), float(end)) for start, end in pause_schedule
        )
        self.error_at_s = None if error_at_s is None else float(error_at_s)

        # Receiver-compatible configuration / bookkeeping.
        self.vive_right_topic = str(vive_right_topic)
        self.vive_left_topic = str(vive_left_topic)
        self.manus_topics = tuple(str(topic) for topic in manus_topics)
        self.max_age_s = float(max_age_s)
        if not np.isfinite(self.max_age_s) or self.max_age_s <= 0:
            raise ValueError("max_age_s must be a positive finite value.")

        self.lock = Lock()
        self.save_event = Event()
        self.error_event = Event()
        self.exit_event = Event()
        self._vive_right = None
        self._vive_right_time = None
        self._vive_frame_id = str(vive_frame_id)
        self._vive_left = None
        self._vive_left_time = None
        self._vive_left_frame_id = str(vive_frame_id)
        self._manus_frames = {"Left": None, "Right": None}
        self._manus_ergonomics = {"Left": None, "Right": None}
        self._manus_times = {"Left": None, "Right": None}
        self._manus_glove_ids = {
            "Left": int(manus_glove_ids[0]),
            "Right": int(manus_glove_ids[1]),
        }
        self._pause_state = None
        self.save_path = None
        self.data = None

        self._rng = np.random.default_rng(self.seed)
        self._dropout_until = {source: -np.inf for source in DROPOUT_SOURCES}
        self._elapsed = 0.0
        self._virtual_mono = 0.0
        self._mono_epoch = 0.0 if self.clock == "virtual" else time.monotonic()
        self.stats = {
            "ticks": 0,
            "dropout_ticks": 0,
            "dropout_bursts": 0,
            "pop_count": 0,
            "stale_suppressions": 0,
            "nan_orientation_ticks": 0,
            "pause_ticks": 0,
        }

        self.tick_thread = None
        if self.clock == "wall":
            self.tick_thread = Thread(target=self._tick_loop, daemon=True)
            self.tick_thread.start()
            # Give the loop a chance to publish before the first get_data().
            time.sleep(min(0.05, 3.0 / self.rate))

        print(
            f"PseudoViveManusSource({self.hand_side}): motion={self.motion}, "
            f"hand={self.hand_motion}, rate={self.rate:.1f} Hz, clock={self.clock}, "
            f"seed={self.seed}"
        )

    # ------------------------------------------------------------------ #
    # Signal generation
    # ------------------------------------------------------------------ #
    def _is_paused(self, elapsed):
        return any(start <= elapsed < end for start, end in self.pause_schedule)

    def _hand_pose_for(self, side, elapsed, grip):
        motion = self.hand_motion if side == "Right" else self.left_hand_motion
        if side == "Left" and self._is_paused(elapsed):
            motion, grip = "fist", 1.0
        phase = (elapsed / self.hand_period) % 1.0 if self.hand_period > 0 else 0.0
        return hand_motion_pose(motion, phase, grip=grip)

    def _noisy_vive_transform(self, transform, source):
        transform = transform.copy()
        if self.position_noise_m > 0.0:
            transform[:3, 3] += self._rng.normal(0.0, self.position_noise_m, size=3)
        if self.orientation_noise_deg > 0.0:
            rotvec = self._rng.normal(
                0.0, np.deg2rad(self.orientation_noise_deg), size=3
            )
            transform[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix() @ transform[:3, :3]
        if self.pops and source in self.pop_sources:
            if self._rng.random() < self.pop_probability:
                direction = _unit(self._rng.normal(0.0, 1.0, size=3))
                axis = _unit(self._rng.normal(0.0, 1.0, size=3))
                transform[:3, 3] += direction * self.pop_translation_m
                transform[:3, :3] = (
                    Rotation.from_rotvec(
                        axis * np.deg2rad(self.pop_rotation_deg)
                    ).as_matrix()
                    @ transform[:3, :3]
                )
                self.stats["pop_count"] += 1
        return transform

    def _manus_message(self, side, elapsed, grip, invalid_orientations):
        curls, opposition, bend = self._hand_pose_for(side, elapsed, grip)
        positions = hand_joint_positions(
            curls,
            thumb_opposition=opposition,
            thumb_bend=bend,
            is_right=(side == "Right"),
            mirror=self.mirror_left,
        )
        rotation = Rotation.from_euler(
            "xyz", np.deg2rad(_MANUS_GLOBAL_ROTATION_DEG[side])
        ).as_matrix()
        translation = np.asarray(_MANUS_GLOBAL_OFFSET[side], dtype=np.float64)
        noisy = {}
        for name, position in positions.items():
            point = rotation @ position + translation
            if self.manus_position_noise_m > 0.0:
                point = point + self._rng.normal(0.0, self.manus_position_noise_m, size=3)
            noisy[name] = point
        return make_fake_manus_message(
            side=side,
            glove_id=self._manus_glove_ids[side],
            joint_positions=noisy,
            ergonomics=hand_ergonomics_values(curls, opposition, bend),
            invalid_orientations=invalid_orientations,
        )

    def _update_dropouts(self, elapsed):
        if not self.dropouts:
            return
        for source in self.dropout_sources:
            if elapsed < self._dropout_until[source]:
                continue
            if self._rng.random() < self.dropout_probability:
                self._dropout_until[source] = elapsed + self.dropout_duration_s
                self.stats["dropout_bursts"] += 1

    def _source_is_live(self, source, elapsed):
        return elapsed >= self._dropout_until[source]

    def _publish(self, elapsed, timestamp):
        """Generate one sample of every source and store it like the callbacks do."""
        self._update_dropouts(elapsed)
        invalid = (
            self.invalid_orientation_probability > 0.0
            and self._rng.random() < self.invalid_orientation_probability
        )
        if invalid:
            self.stats["nan_orientation_ticks"] += 1

        right_pose, right_grip = wrist_trajectory(
            self.motion, elapsed, "Right", self.period, self.amplitude
        )
        left_pose, left_grip = wrist_trajectory(
            self.motion, elapsed, "Left", self.period, self.amplitude
        )
        right_message = self._manus_message(
            "Right", elapsed, right_grip, invalid
        )
        left_message = self._manus_message("Left", elapsed, left_grip, invalid)

        live = {
            source: self._source_is_live(source, elapsed) for source in DROPOUT_SOURCES
        }
        dropped = not all(live.values())

        # Convert outside the lock, exactly like the real ROS callbacks do.
        vive_right = None
        if live["vive_right"]:
            message = make_fake_pose_stamped_from_matrix(
                self._noisy_vive_transform(right_pose, "vive_right"),
                frame_id=self._vive_frame_id,
                stamp=timestamp,
            )
            vive_right = (
                apply_vive_tracker_mount_rotation(pose_to_matrix(message.pose)),
                str(message.header.frame_id),
            )
        vive_left = None
        if self.hand_side == "bimanual" and live["vive_left"]:
            message = make_fake_pose_stamped_from_matrix(
                self._noisy_vive_transform(left_pose, "vive_left"),
                frame_id=self._vive_left_frame_id,
                stamp=timestamp,
            )
            vive_left = (
                apply_vive_tracker_mount_rotation(pose_to_matrix(message.pose)),
                str(message.header.frame_id),
            )
        manus = {}
        for side, message, source in (
            ("Right", right_message, "manus_right"),
            ("Left", left_message, "manus_left"),
        ):
            if live[source]:
                manus[side] = (
                    manus_message_to_frame(message),
                    manus_ergonomics_to_dict(message.ergonomics),
                    int(message.glove_id),
                    _pause_state_from_ergonomics(message.ergonomics),
                )

        with self.lock:
            if vive_right is not None:
                self._vive_right, self._vive_frame_id = vive_right
                self._vive_right_time = timestamp
            if vive_left is not None:
                self._vive_left, self._vive_left_frame_id = vive_left
                self._vive_left_time = timestamp
            for side, (frame, ergonomics, glove_id, pause_state) in manus.items():
                self._manus_frames[side] = frame
                self._manus_ergonomics[side] = ergonomics
                self._manus_times[side] = timestamp
                self._manus_glove_ids[side] = glove_id
                if side == "Left":
                    self._pause_state = pause_state
            if dropped:
                self.stats["dropout_ticks"] += 1
            if self._pause_state == 1:
                self.stats["pause_ticks"] += 1
            self.stats["ticks"] += 1

        if self.error_at_s is not None and elapsed >= self.error_at_s:
            self.error_event.set()

    def _next_dt(self):
        dt = 1.0 / self.rate
        if self.timing_jitter_s > 0.0:
            dt += self._rng.normal(0.0, self.timing_jitter_s)
        return float(max(dt, 1.0e-4))

    def _tick(self):
        """Advance the virtual clock by one sample and publish it."""
        if self.clock != "virtual":
            return
        elapsed = self._elapsed
        self._publish(elapsed, self._mono_epoch + elapsed)
        self._elapsed = elapsed + self._next_dt()
        self._virtual_mono = self._mono_epoch + elapsed

    def _tick_loop(self):
        while not self.exit_event.is_set():
            start = time.perf_counter()
            elapsed = time.monotonic() - self._mono_epoch
            self._elapsed = elapsed
            try:
                self._publish(elapsed, time.monotonic())
            except Exception as exc:  # pragma: no cover - defensive
                print(f"PseudoViveManusSource tick failed: {exc}")
                self.error_event.set()
                return
            time.sleep(max(0.0, self._next_dt() - (time.perf_counter() - start)))

    def _now(self):
        if self.clock == "virtual":
            return self._virtual_mono, self.start_wall_time + self._virtual_mono
        return time.monotonic(), time.time()

    # ------------------------------------------------------------------ #
    # Receiver contract
    # ------------------------------------------------------------------ #
    def get_data(self):
        self._tick()
        now_monotonic, now_wall = self._now()
        with self.lock:
            timestamps = [
                self._vive_right_time,
                self._manus_times["Right"],
                self._manus_times["Left"],
            ]
            if self.hand_side == "bimanual":
                timestamps.append(self._vive_left_time)
            ready = all(timestamp is not None for timestamp in timestamps)
            fresh = ready and all(
                now_monotonic - timestamp <= self.max_age_s for timestamp in timestamps
            )
            if not fresh:
                self.stats["stale_suppressions"] += 1
                return {"Left": None, "Right": None, "time": now_wall}

            vive_right = self._vive_right.copy()
            vive_left = (
                self._vive_left.copy() if self.hand_side == "bimanual" else None
            )
            right_manus = _copy_frame(self._manus_frames["Right"])
            left_manus = _copy_frame(self._manus_frames["Left"])
            ergonomics = {
                side: self._manus_ergonomics[side].copy()
                for side in ("Left", "Right")
            }
            source_times = {
                "vive_right": self._vive_right_time,
                "manus_right": self._manus_times["Right"],
                "manus_left": self._manus_times["Left"],
            }
            if self.hand_side == "bimanual":
                source_times["vive_left"] = self._vive_left_time

        right_frame = reparent_frame(right_manus, vive_right)
        left_frame = (
            reparent_frame(left_manus, vive_left)
            if self.hand_side == "bimanual"
            else left_manus
        )
        result = {
            "Left": left_frame,
            "Right": right_frame,
            "ergonomics": ergonomics,
            "time": now_wall,
        }

        if self.save_event.is_set():
            with self.lock:
                if self.data is not None:
                    self.data["time"].append(now_wall)
                    self.data["Left"].append(_copy_frame(left_frame))
                    self.data["Right"].append(_copy_frame(right_frame))
                    self.data["vive_right_time"].append(source_times["vive_right"])
                    self.data["manus_right_time"].append(source_times["manus_right"])
                    self.data["manus_left_time"].append(source_times["manus_left"])
                    if self.hand_side == "bimanual":
                        self.data["vive_left_time"].append(source_times["vive_left"])

        return result

    def end(self):
        if self.save_event.is_set():
            self.stop()
        self.exit_event.set()
        if self.tick_thread is not None:
            self.tick_thread.join(timeout=2.0)

    def inject_error(self):
        """Trip is_error(), mimicking a receiver that lost its transport."""
        self.error_event.set()

    def get_stats(self):
        """Counters describing what the generator actually injected."""
        with self.lock:
            stats = dict(self.stats)
        stats["elapsed_s"] = float(self._elapsed)
        stats["rate_hz"] = self.rate
        return stats
