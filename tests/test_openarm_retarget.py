"""OpenArm enablement of the existing VIVE/MANUS arm retargeting path.

The point of these tests is *conservation*: turning OpenArm on must not change
the arm math. In particular the rotation delta stays fully unclamped, the
translation delta stays 1:1 in metres, and the clutch (start/stop re-anchoring)
keeps producing zero-magnitude steps on re-engagement.
"""

import numpy as np
import pytest

from paradex.retargetor.unimanual import (
    _ARM_FRAME_ALIASES,
    _SUPPORTED_ARMS,
    Retargetor,
    _arm_frame_name,
)
from paradex.transforms.coordinate import DEVICE2GLOBAL, DEVICE2WRIST

OPENARM_NAMES = ("openarm", "openarm_v10")


def rotation_x(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])


def rotation_y(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


def rotation_z(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def make_pose(rotation=None, translation=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    if rotation is not None:
        pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def frame(**sides):
    """Build the receiver-shaped frame dict the retargetor consumes."""
    return {side: {"wrist": pose} for side, pose in sides.items()}


def rotation_angle(rotation):
    """Geodesic angle of a rotation matrix, in radians.

    Uses the atan2 form rather than arccos(trace): arccos has an infinite
    derivative at 1, so it turns a 1e-16 trace error into a ~1e-8 angle error
    and would make a genuinely exact round-trip look inexact.
    """
    cos_term = (np.trace(rotation) - 1.0) / 2.0
    sin_term = 0.5 * np.linalg.norm(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    return float(np.arctan2(sin_term, cos_term))


def random_rotations(count, seed):
    rng = np.random.default_rng(seed)
    rotations = []
    while len(rotations) < count:
        rotation = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        if np.linalg.det(rotation) < 0.0:
            rotation[:, 0] *= -1.0
        rotations.append(rotation)
    return rotations


# ---------------------------------------------------------------------------
# (a) coordinate tables
# ---------------------------------------------------------------------------


def test_openarm_device2wrist_keys_exist():
    for key in (
        "openarm_vive_Right",
        "openarm_vive_Left",
        "openarm_Right",
        "openarm_Left",
    ):
        assert key in DEVICE2WRIST, key
        assert DEVICE2WRIST[key].shape == (4, 4)
    np.testing.assert_array_equal(DEVICE2GLOBAL["openarm"], np.eye(4))


@pytest.mark.parametrize(
    "key, expected_det",
    [
        ("openarm_vive_Right", 1.0),
        ("openarm_vive_Left", -1.0),
        ("openarm_Right", 1.0),
        ("openarm_Left", -1.0),
    ],
)
def test_openarm_device2wrist_determinants(key, expected_det):
    """Right entries are proper rotations; left entries are deliberate mirrors.

    A future edit that silently makes the left entry proper (or the right entry
    improper) would break the conjugation identity, so pin both.
    """
    rotation = DEVICE2WRIST[key][:3, :3]
    assert np.linalg.det(rotation) == pytest.approx(expected_det)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)


def test_openarm_left_is_the_mirrored_counterpart_of_right():
    # VIVE path mirrors the palm-normal row, exactly as the xarm VIVE pair does.
    np.testing.assert_allclose(
        DEVICE2WRIST["openarm_vive_Left"][:3, :3],
        np.diag([1.0, 1.0, -1.0]) @ DEVICE2WRIST["openarm_vive_Right"][:3, :3],
    )
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_vive_Left"][:3, :3],
        np.diag([1.0, 1.0, -1.0]) @ DEVICE2WRIST["xarm_vive_Right"][:3, :3],
    )
    # XSens path mirrors the forward row, exactly as the xarm XSens pair does.
    np.testing.assert_allclose(
        DEVICE2WRIST["openarm_Left"][:3, :3],
        np.diag([1.0, -1.0, 1.0]) @ DEVICE2WRIST["openarm_Right"][:3, :3],
    )
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_Left"][:3, :3],
        np.diag([1.0, -1.0, 1.0]) @ DEVICE2WRIST["xarm_Right"][:3, :3],
    )


def test_openarm_vive_right_matches_the_documented_axis_correspondence():
    """Row i of D2W is device axis i written in robot wrist coordinates.

    Device frame: +X radial, +Y forward (fingertips), +Z palm-normal-out.
    hand_base_link frame: +X palm-normal-out, +Y radial, +Z forward.
    """
    rotation = DEVICE2WRIST["openarm_vive_Right"][:3, :3]
    np.testing.assert_allclose(rotation[0], [0.0, 1.0, 0.0])  # radial   -> +Y
    np.testing.assert_allclose(rotation[1], [0.0, 0.0, 1.0])  # forward  -> +Z
    np.testing.assert_allclose(rotation[2], [1.0, 0.0, 0.0])  # palm-out -> +X

    # Cross-check against the rig-validated xarm entry: the xarm tool frame is
    # the openarm hand frame rotated by -90 deg about the shared forward axis.
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_vive_Right"][:3, :3] @ rotation_z(-np.pi / 2.0),
        rotation,
        atol=1e-12,
    )


@pytest.mark.parametrize("key", ["openarm_vive_Right", "openarm_vive_Left",
                                 "openarm_Right", "openarm_Left"])
def test_openarm_conjugation_maps_so3_to_so3(key):
    device2wrist = DEVICE2WRIST[key][:3, :3]
    for rotation in random_rotations(16, seed=7):
        commanded = device2wrist.T @ rotation @ device2wrist
        assert np.linalg.det(commanded) == pytest.approx(1.0)
        np.testing.assert_allclose(commanded.T @ commanded, np.eye(3), atol=1e-12)


def test_openarm_device2wrist_translation_column_is_zero():
    """The translation column is inert on the arm path; keep it explicitly zero."""
    for key in ("openarm_vive_Right", "openarm_vive_Left",
                "openarm_Right", "openarm_Left"):
        np.testing.assert_array_equal(DEVICE2WRIST[key][:3, 3], np.zeros(3))
        np.testing.assert_array_equal(DEVICE2WRIST[key][3], [0.0, 0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# (b) retargetor enablement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm_name", OPENARM_NAMES)
@pytest.mark.parametrize("hand_side", ["Right", "Left", "Bimanual"])
def test_retargetor_constructs_for_openarm(arm_name, hand_side):
    retargetor = Retargetor(
        arm_name=arm_name,
        hand_name=None,
        hand_side=hand_side,
        teleop_name="vive",
    )

    assert retargetor.arm_name == arm_name
    assert retargetor.arm_frame_name == "openarm"
    if hand_side == "Bimanual":
        for side in ("Left", "Right"):
            np.testing.assert_array_equal(
                retargetor.device2wrist[side],
                DEVICE2WRIST[f"openarm_vive_{side}"],
            )
    else:
        np.testing.assert_array_equal(
            retargetor.device2wrist,
            DEVICE2WRIST[f"openarm_vive_{hand_side}"],
        )
    np.testing.assert_array_equal(retargetor.device2global, np.eye(4))


@pytest.mark.parametrize("arm_name", OPENARM_NAMES)
def test_retargetor_uses_xsens_keys_when_teleop_is_not_vive(arm_name):
    retargetor = Retargetor(
        arm_name=arm_name,
        hand_side="Bimanual",
        teleop_name="xsens",
    )
    for side in ("Left", "Right"):
        np.testing.assert_array_equal(
            retargetor.device2wrist[side],
            DEVICE2WRIST[f"openarm_{side}"],
        )


def test_openarm_v10_is_an_alias_for_openarm_frames():
    assert _ARM_FRAME_ALIASES["openarm_v10"] == "openarm"
    assert _arm_frame_name("openarm_v10") == "openarm"
    # Non-aliased names must pass through untouched.
    for name in (None, "xarm", "franka", "openarm"):
        assert _arm_frame_name(name) == name

    versioned = Retargetor(arm_name="openarm_v10", hand_side="Right", teleop_name="vive")
    plain = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    np.testing.assert_array_equal(versioned.device2wrist, plain.device2wrist)


def test_supported_arms_still_accepts_the_legacy_arms():
    assert set(_SUPPORTED_ARMS) == {None, "xarm", "franka", "openarm", "openarm_v10"}
    with pytest.raises(ValueError, match="Invalid arm name"):
        Retargetor(arm_name="openarm_v99", hand_side="Right", teleop_name="vive")


def test_xarm_frames_are_untouched_by_the_openarm_change():
    """Regression guard: enabling OpenArm must not perturb the xarm path."""
    retargetor = Retargetor(arm_name="xarm", hand_side="Bimanual", teleop_name="vive")
    np.testing.assert_array_equal(
        retargetor.device2wrist["Right"], DEVICE2WRIST["xarm_vive_Right"]
    )
    np.testing.assert_array_equal(
        retargetor.device2wrist["Left"], DEVICE2WRIST["xarm_vive_Left"]
    )
    np.testing.assert_array_equal(retargetor.device2global, DEVICE2GLOBAL["xarm"])


@pytest.mark.parametrize("hand_side", ["Right", "Bimanual"])
def test_openarm_runs_arm_only_with_hand_name_none(hand_side):
    """Unit 4 owns the OpenArm hand retargetor; arm-only teleop must work today."""
    retargetor = Retargetor(
        arm_name="openarm",
        hand_name=None,
        hand_side=hand_side,
        teleop_name="vive",
    )
    human = make_pose(rotation_z(0.3), (0.1, -0.2, 0.05))

    if hand_side == "Bimanual":
        assert retargetor.hand_retargetor == {"Left": None, "Right": None}
        retargetor.start({"Left": np.eye(4), "Right": np.eye(4)})
        arm_left, arm_right, hand_left, hand_right = retargetor.get_action(
            frame(Left=human, Right=human)
        )
        assert hand_left is None and hand_right is None
        assert arm_left.shape == (4, 4) and arm_right.shape == (4, 4)
    else:
        assert retargetor.hand_retargetor is None
        retargetor.start(np.eye(4))
        arm_action, hand_action = retargetor.get_action(frame(Right=human))
        assert hand_action is None
        assert arm_action.shape == (4, 4)


# ---------------------------------------------------------------------------
# clutch / anchoring behaviour
# ---------------------------------------------------------------------------


def test_anchor_is_lazy_start_does_not_capture_the_human_pose():
    retargetor = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    home = make_pose(rotation_y(0.2), (0.4, 0.0, 0.3))

    retargetor.start(home)
    assert retargetor.init_human_pose == {"Right": None}

    human = make_pose(rotation_x(1.1), (0.7, -0.3, 0.9))
    retargetor.get_action(frame(Right=human))
    np.testing.assert_array_equal(retargetor.init_human_pose["Right"], human)


def test_first_action_after_start_returns_the_home_pose_exactly():
    """Lazy anchoring means start-up latency can never create a jump."""
    retargetor = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    home = make_pose(rotation_z(-0.6), (0.35, 0.12, 0.44))
    retargetor.start(home)

    # The human is nowhere near the home pose; it still must not move.
    human = make_pose(rotation_x(2.0) @ rotation_y(-1.4), (5.0, -3.0, 2.0))
    arm_action, _ = retargetor.get_action(frame(Right=human))

    np.testing.assert_allclose(arm_action, home, atol=1e-12)


def test_stop_reanchors_to_last_arm_pose():
    retargetor = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    retargetor.start(np.eye(4))
    human_0 = make_pose(translation=(0.0, 0.0, 0.0))
    retargetor.get_action(frame(Right=human_0))
    moved = make_pose(rotation_y(0.9), (0.25, -0.1, 0.05))
    arm_action, _ = retargetor.get_action(frame(Right=moved))

    retargetor.stop()

    assert retargetor.init_human_pose == {"Right": None}
    np.testing.assert_array_equal(retargetor.init_robot_pose["Right"], arm_action)
    np.testing.assert_array_equal(retargetor.last_arm_pose["Right"], arm_action)


@pytest.mark.parametrize("hand_side", ["Right", "Left"])
def test_pause_resume_produces_zero_step(hand_side):
    """The clutch: re-engaging after a pause must not move the robot at all."""
    retargetor = Retargetor(
        arm_name="openarm", hand_side=hand_side, teleop_name="vive"
    )
    retargetor.start(make_pose(rotation_z(0.4), (0.3, 0.0, 0.5)))

    retargetor.get_action(frame(**{hand_side: make_pose(translation=(0.0, 0.0, 0.0))}))
    before, _ = retargetor.get_action(
        frame(**{hand_side: make_pose(rotation_x(1.2), (0.2, 0.3, -0.1))})
    )

    # Paused: capture.py calls stop() on every paused tick.
    for _ in range(5):
        retargetor.stop()

    # The human drifted a long way while paused; resuming must still be a
    # zero-magnitude step.
    drifted = make_pose(rotation_y(-2.5) @ rotation_z(1.9), (-4.0, 2.0, 6.0))
    after, _ = retargetor.get_action(frame(**{hand_side: drifted}))

    np.testing.assert_allclose(after, before, atol=1e-12)


def test_bimanual_pause_resume_produces_zero_step():
    retargetor = Retargetor(
        arm_name="openarm", hand_side="Bimanual", teleop_name="vive"
    )
    home = {
        "Left": make_pose(rotation_x(0.2), (0.0, 0.2, 0.4)),
        "Right": make_pose(rotation_x(-0.2), (0.0, -0.2, 0.4)),
    }
    retargetor.start(home)
    start_pose = make_pose()
    retargetor.get_action(frame(Left=start_pose, Right=start_pose))
    moved = make_pose(rotation_z(1.0), (0.1, 0.2, 0.3))
    left_before, right_before, _, _ = retargetor.get_action(
        frame(Left=moved, Right=moved)
    )

    retargetor.stop()

    drifted = make_pose(rotation_y(2.2), (9.0, -9.0, 9.0))
    left_after, right_after, _, _ = retargetor.get_action(
        frame(Left=drifted, Right=drifted)
    )

    np.testing.assert_allclose(left_after, left_before, atol=1e-12)
    np.testing.assert_allclose(right_after, right_before, atol=1e-12)


# ---------------------------------------------------------------------------
# the load-bearing property: nothing is clamped, scaled, or filtered
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hand_side", ["Right", "Left"])
@pytest.mark.parametrize(
    "rotation",
    [
        rotation_x(np.deg2rad(150.0)),
        rotation_y(np.deg2rad(-135.0)),
        rotation_z(np.deg2rad(179.0)),
        rotation_x(np.deg2rad(120.0)) @ rotation_y(np.deg2rad(-110.0)),
        rotation_z(np.deg2rad(95.0)) @ rotation_x(np.deg2rad(-170.0)),
    ],
)
def test_large_rotation_is_reproduced_exactly(hand_side, rotation):
    """An arbitrary large rotation round-trips through the conjugation.

    Undoing the D2W conjugation on the commanded delta must recover the input
    delta bit-for-bit. Any clamp, projection, slerp or dead-band would show up
    here as a non-zero residual angle.
    """
    retargetor = Retargetor(
        arm_name="openarm", hand_side=hand_side, teleop_name="vive"
    )
    home = make_pose(rotation_z(0.7), (0.3, 0.1, 0.5))
    retargetor.start(home)

    anchor = make_pose(rotation_y(0.35), (0.1, 0.2, 0.3))
    retargetor.get_action(frame(**{hand_side: anchor}))

    human = make_pose(anchor[:3, :3] @ rotation, (0.1, 0.2, 0.3))
    commanded, _ = retargetor.get_action(frame(**{hand_side: human}))

    device2wrist = retargetor.device2wrist[:3, :3]
    commanded_delta = np.linalg.inv(home[:3, :3]) @ commanded[:3, :3]
    recovered = device2wrist @ commanded_delta @ device2wrist.T

    np.testing.assert_allclose(recovered, rotation, atol=1e-12)
    residual = rotation_angle(recovered.T @ rotation)
    assert residual == pytest.approx(0.0, abs=1e-9)
    # The commanded rotation is a proper rotation on both sides, mirror or not.
    assert np.linalg.det(commanded[:3, :3]) == pytest.approx(1.0)
    # And the magnitude is preserved: nothing scaled the rotation down.
    assert rotation_angle(commanded_delta) == pytest.approx(
        rotation_angle(rotation), abs=1e-9
    )


@pytest.mark.parametrize("hand_side", ["Right", "Left"])
def test_random_rotations_are_never_clamped(hand_side):
    retargetor = Retargetor(
        arm_name="openarm", hand_side=hand_side, teleop_name="vive"
    )
    home = np.eye(4)
    retargetor.start(home)
    anchor = make_pose()
    retargetor.get_action(frame(**{hand_side: anchor}))

    device2wrist = retargetor.device2wrist[:3, :3]
    for rotation in random_rotations(32, seed=11):
        commanded, _ = retargetor.get_action(
            frame(**{hand_side: make_pose(rotation)})
        )
        recovered = device2wrist @ commanded[:3, :3] @ device2wrist.T
        np.testing.assert_allclose(recovered, rotation, atol=1e-12)
        assert np.isfinite(commanded).all()


@pytest.mark.parametrize("hand_side", ["Right", "Left"])
def test_translation_is_one_to_one_and_unscaled(hand_side):
    # hand_scale must never reach the arm path.
    retargetor = Retargetor(
        arm_name="openarm",
        hand_side=hand_side,
        teleop_name="vive",
        hand_scale=3.5,
    )
    home = make_pose(rotation_x(0.4), (0.31, -0.12, 0.55))
    retargetor.start(home)

    anchor_t = np.array([0.07, -0.03, 0.21])
    retargetor.get_action(frame(**{hand_side: make_pose(translation=anchor_t)}))

    for offset in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.001, -0.002, 0.003]),
        np.array([1.5, -2.25, 0.75]),
    ):
        commanded, _ = retargetor.get_action(
            frame(**{hand_side: make_pose(translation=anchor_t + offset)})
        )
        np.testing.assert_allclose(
            commanded[:3, 3], home[:3, 3] + offset, atol=1e-12
        )


def test_translation_is_independent_of_rotation():
    """Translation is a plain difference: no rotation ever enters it."""
    retargetor = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    home = make_pose(rotation_y(-0.9), (0.2, 0.2, 0.2))
    retargetor.start(home)
    retargetor.get_action(frame(Right=make_pose()))

    offset = np.array([0.4, -0.3, 0.2])
    flat, _ = retargetor.get_action(frame(Right=make_pose(translation=offset)))
    spun, _ = retargetor.get_action(
        frame(Right=make_pose(rotation_x(2.7) @ rotation_z(-1.8), offset))
    )

    np.testing.assert_allclose(flat[:3, 3], spun[:3, 3], atol=1e-12)
    np.testing.assert_allclose(flat[:3, 3], home[:3, 3] + offset, atol=1e-12)


def test_left_and_right_commanded_rotations_are_mirror_images():
    """Same human input, both sides: the left command mirrors the right one."""
    right = Retargetor(arm_name="openarm", hand_side="Right", teleop_name="vive")
    left = Retargetor(arm_name="openarm", hand_side="Left", teleop_name="vive")
    for retargetor in (right, left):
        retargetor.start(np.eye(4))

    anchor = make_pose()
    right.get_action(frame(Right=anchor))
    left.get_action(frame(Left=anchor))

    human = rotation_x(np.deg2rad(140.0)) @ rotation_z(np.deg2rad(-100.0))
    right_action, _ = right.get_action(frame(Right=make_pose(human)))
    left_action, _ = left.get_action(frame(Left=make_pose(human)))

    np.testing.assert_allclose(
        left_action[:3, :3],
        DEVICE2WRIST["openarm_vive_Left"][:3, :3].T
        @ human
        @ DEVICE2WRIST["openarm_vive_Left"][:3, :3],
        atol=1e-12,
    )
    # Both commands rotate by the same angle; only the sense differs.
    assert rotation_angle(left_action[:3, :3]) == pytest.approx(
        rotation_angle(right_action[:3, :3]), abs=1e-9
    )
    assert np.linalg.det(left_action[:3, :3]) == pytest.approx(1.0)
    assert not np.allclose(left_action[:3, :3], right_action[:3, :3])


def test_long_trajectory_has_no_drift_nan_or_denormalisation():
    """Streaming many frames must not accumulate error or produce NaN."""
    retargetor = Retargetor(
        arm_name="openarm", hand_side="Bimanual", teleop_name="vive"
    )
    retargetor.start({"Left": np.eye(4), "Right": np.eye(4)})

    for step in range(400):
        angle = np.deg2rad(180.0) * np.sin(step / 40.0)
        pose = make_pose(
            rotation_x(angle) @ rotation_z(angle / 2.0),
            (0.3 * np.sin(step / 25.0), 0.2 * np.cos(step / 30.0), 0.01 * step),
        )
        left, right, _, _ = retargetor.get_action(frame(Left=pose, Right=pose))
        for action in (left, right):
            assert np.isfinite(action).all()
            assert np.linalg.det(action[:3, :3]) == pytest.approx(1.0, abs=1e-9)
            np.testing.assert_allclose(
                action[:3, :3].T @ action[:3, :3], np.eye(3), atol=1e-9
            )
            np.testing.assert_array_equal(action[3], [0.0, 0.0, 0.0, 1.0])
