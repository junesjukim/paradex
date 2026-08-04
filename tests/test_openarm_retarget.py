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
    _ERGONOMICS_HANDS,
    _HAND_RETARGETORS,
    _SUPPORTED_ARMS,
    Retargetor,
    _arm_frame_name,
    _resolve_hand,
)
from paradex.transforms.coordinate import (
    DEVICE2GLOBAL,
    DEVICE2WRIST,
    _DEVICE_AXES,
    _axes,
    _build_device2wrist,
)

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


def axis_angle_rotation(axis, angle):
    """Rodrigues: rotation by `angle` about a unit `axis`, right-hand rule."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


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
    "key",
    ["openarm_vive_Right", "openarm_vive_Left", "openarm_Right", "openarm_Left"],
)
def test_openarm_device2wrist_are_all_proper_rotations(key):
    """All four OpenArm entries must have det = +1.

    det(D2W) = handedness(device triad) * handedness(robot triad). OpenArm's
    left hand_base_link frame is itself anatomically mirrored (+Y is ulnar on
    the left, radial on the right), so the robot-side flip cancels the human-side
    one. Copying xarm's det = -1 here would double-count the chirality flip and
    invert two of the three left-wrist rotation axes.
    """
    rotation = DEVICE2WRIST[key][:3, :3]
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)


def test_xarm_entries_keep_their_deliberate_mirror():
    """Regression guard: xarm is NOT openarm.

    Both xarm arms are identical robots, so the left tool frame uses the same
    convention as the right (defined off a right hand). Asking a left hand to
    match it needs a genuine reflection, hence det = -1. That is correct and
    rig-validated; this test exists so the openarm fix is never "helpfully"
    propagated onto xarm.
    """
    assert np.linalg.det(DEVICE2WRIST["xarm_vive_Right"][:3, :3]) == pytest.approx(1.0)
    assert np.linalg.det(DEVICE2WRIST["xarm_vive_Left"][:3, :3]) == pytest.approx(-1.0)
    assert np.linalg.det(DEVICE2WRIST["xarm_Right"][:3, :3]) == pytest.approx(1.0)
    assert np.linalg.det(DEVICE2WRIST["xarm_Left"][:3, :3]) == pytest.approx(-1.0)
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_vive_Left"][:3, :3],
        np.diag([1.0, 1.0, -1.0]) @ DEVICE2WRIST["xarm_vive_Right"][:3, :3],
    )
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_Left"][:3, :3],
        np.diag([1.0, -1.0, 1.0]) @ DEVICE2WRIST["xarm_Right"][:3, :3],
    )


@pytest.mark.parametrize(
    "key, expected",
    [
        # Row i = device axis i expressed in robot wrist coordinates.
        # Device (VIVE): +X radial, +Y forward, +Z palm-out (right) / palm-in (left).
        # hand_base_link: +X palm-out, +Y radial (right) / ulnar (left), +Z forward.
        ("openarm_vive_Right", [[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),
        ("openarm_vive_Left", [[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
        # Device (XSens): its left segment frame mirrors in forward, not palm.
        ("openarm_Right", [[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),
        ("openarm_Left", [[0.0, -1, 0], [0, 0, -1], [1, 0, 0]]),
    ],
)
def test_openarm_device2wrist_matches_the_documented_axis_correspondence(key, expected):
    np.testing.assert_allclose(DEVICE2WRIST[key][:3, :3], expected, atol=1e-12)


def test_openarm_vive_right_cross_checks_against_xarm():
    """The xarm tool frame is the openarm hand frame spun -90 deg about forward."""
    np.testing.assert_allclose(
        DEVICE2WRIST["xarm_vive_Right"][:3, :3] @ rotation_z(-np.pi / 2.0),
        DEVICE2WRIST["openarm_vive_Right"][:3, :3],
        atol=1e-12,
    )


def test_derivation_machinery_reproduces_the_rig_validated_xarm_entries():
    """The strongest check available without hardware.

    Feed the *xarm* tool axes through the same _build_device2wrist derivation
    used for OpenArm. If the device-frame convention in coordinate.py is right,
    this must reproduce the committed, rig-validated xarm entries exactly --
    det = -1 included, which we never asked for anywhere.
    """
    xarm_axes = {
        # xarm tool convention, defined off a right hand:
        # +X radial, +Y palm-in, +Z forward. Both arms use it, unmirrored.
        side: _axes(side, "radial", "-palm_out", "forward")
        for side in ("Right", "Left")
    }
    for key, device_axes in _DEVICE_AXES.items():
        side = "Left" if key.endswith("Left") else "Right"
        derived = _build_device2wrist(device_axes, xarm_axes[side])
        np.testing.assert_allclose(
            derived[:3, :3],
            DEVICE2WRIST[f"xarm_{key}"][:3, :3],
            atol=1e-12,
            err_msg=f"derivation disagrees with committed xarm_{key}",
        )


def test_both_hands_map_every_device_axis_to_the_same_physical_direction():
    """True mimicry, not mirroring: this is what det = +1 buys us.

    Device X is the radial direction on both hands, so it must land on the
    robot's radial axis on both hands (+Y on the right, -Y on the left, because
    the left hand_base_link +Y is ulnar). Likewise forward -> +Z on both.
    """
    for key in ("openarm_vive_Right", "openarm_vive_Left"):
        rotation = DEVICE2WRIST[key][:3, :3]
        radial_sign = 1.0 if key.endswith("Right") else -1.0
        np.testing.assert_allclose(rotation[0], [0.0, radial_sign, 0.0], atol=1e-12)
        np.testing.assert_allclose(rotation[1], [0.0, 0.0, 1.0], atol=1e-12)
        # Device Z is palm-out on the right and palm-in on the left, and the
        # robot +X is palm-out on both, so the sign flips here too.
        np.testing.assert_allclose(rotation[2], [radial_sign, 0.0, 0.0], atol=1e-12)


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


def test_openarm_hand_retargetor_integration_points():
    """The wiring the OpenArm hand retargetor needs from this module.

    Its own module ships separately, so registration is a defensive import; the
    module must import cleanly whether or not it is present. What is pinned here
    is the wiring that does not depend on it existing.
    """
    # It consumes the MANUS ergonomics dict (name -> degrees), like inspire.
    assert "openarm_rh56f1" in _ERGONOMICS_HANDS
    assert "inspire" in _ERGONOMICS_HANDS and "inspire_dftp" in _ERGONOMICS_HANDS
    # It is chirality-aware, so _resolve_hand must bind is_right.
    if "openarm_rh56f1" in _HAND_RETARGETORS:
        left = _resolve_hand("openarm_rh56f1", is_right=False)
        right = _resolve_hand("openarm_rh56f1", is_right=True)
        assert left.keywords["is_right"] is False
        assert right.keywords["is_right"] is True
    else:
        # Not merged yet: the name must still be rejected cleanly, not crash.
        with pytest.raises(ValueError, match="Invalid hand name"):
            _resolve_hand("openarm_rh56f1")


def test_inspire_thumb_lock_is_not_applied_to_openarm_rh56f1():
    """The lock uses Inspire's raw 0-1000 register units.

    The OpenArm hand retargetor emits radians, so extending the lock to it would
    corrupt the command. Guard the source directly, since the retargetor module
    may not be present to exercise it end to end.
    """
    import inspect

    from paradex.retargetor import unimanual

    source = inspect.getsource(unimanual.Retargetor.get_action)
    for line in source.splitlines():
        if ">= 600.0" in line or "[4] = 1000.0" in line:
            assert "openarm" not in line, line
    # And the gate itself is still the literal Inspire-only tuple.
    assert source.count('("inspire", "inspire_dftp")') == 2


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


@pytest.mark.parametrize(
    "device_axis, expected_robot_axis",
    [
        # Human rolls about the fingertip (forward) axis -> the robot wrist rolls
        # about its own forward axis (+Z_hand), same angle, same sense, both sides.
        ((0.0, 1.0, 0.0), {"Right": (0.0, 0.0, 1.0), "Left": (0.0, 0.0, 1.0)}),
        # Human rotates about the radial axis -> robot rotates about its own
        # radial axis: +Y_hand on the right, -Y_hand on the left (left +Y is ulnar).
        ((1.0, 0.0, 0.0), {"Right": (0.0, 1.0, 0.0), "Left": (0.0, -1.0, 0.0)}),
    ],
)
@pytest.mark.parametrize("hand_side", ["Right", "Left"])
def test_named_physical_axis_rotations_land_on_the_matching_robot_axis(
    hand_side, device_axis, expected_robot_axis
):
    """The physical invariant the D2W entries exist to guarantee.

    This is the test that actually catches a wrong left-hand entry: it is
    derived from the *physical* axis correspondence, not re-derived from the
    same table it is checking.
    """
    retargetor = Retargetor(
        arm_name="openarm", hand_side=hand_side, teleop_name="vive"
    )
    retargetor.start(np.eye(4))
    retargetor.get_action(frame(**{hand_side: make_pose()}))

    angle = np.deg2rad(75.0)
    axis = np.array(device_axis)
    human = axis_angle_rotation(axis, angle)
    action, _ = retargetor.get_action(frame(**{hand_side: make_pose(human)}))

    expected = axis_angle_rotation(
        np.array(expected_robot_axis[hand_side]), angle
    )
    np.testing.assert_allclose(action[:3, :3], expected, atol=1e-12)
    assert rotation_angle(action[:3, :3]) == pytest.approx(angle, abs=1e-9)


def test_long_trajectory_reproduces_every_frame_exactly():
    """Streaming: every single frame must round-trip exactly.

    The per-frame round-trip is what catches a dead-band / hysteresis / rate
    limiter, which a "large rotation from the anchor" test cannot see: the
    increments here are small, so a 2 deg dead-band would silently hold the
    previous command and every det/orthonormality/NaN check would still pass.
    """
    retargetor = Retargetor(
        arm_name="openarm", hand_side="Bimanual", teleop_name="vive"
    )
    retargetor.start({"Left": np.eye(4), "Right": np.eye(4)})
    anchor = None

    for step in range(400):
        angle = np.deg2rad(180.0) * np.sin(step / 40.0)
        pose = make_pose(
            rotation_x(angle) @ rotation_z(angle / 2.0),
            (0.3 * np.sin(step / 25.0), 0.2 * np.cos(step / 30.0), 0.01 * step),
        )
        if anchor is None:
            anchor = pose.copy()
        left, right, _, _ = retargetor.get_action(frame(Left=pose, Right=pose))
        for side, action in (("Left", left), ("Right", right)):
            assert np.isfinite(action).all()
            assert np.linalg.det(action[:3, :3]) == pytest.approx(1.0, abs=1e-9)
            np.testing.assert_allclose(
                action[:3, :3].T @ action[:3, :3], np.eye(3), atol=1e-9
            )
            np.testing.assert_array_equal(action[3], [0.0, 0.0, 0.0, 1.0])

            # Exact per-frame pass-through, rotation and translation.
            device2wrist = retargetor.device2wrist[side][:3, :3]
            recovered = device2wrist @ action[:3, :3] @ device2wrist.T
            np.testing.assert_allclose(
                recovered,
                np.linalg.inv(anchor[:3, :3]) @ pose[:3, :3],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                action[:3, 3], pose[:3, 3] - anchor[:3, 3], atol=1e-12
            )
