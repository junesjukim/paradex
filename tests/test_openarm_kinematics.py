import numpy as np
import pytest

from paradex.robot.openarm.kinematics import (
    ARM_JOINT_NAMES,
    ARM_VELOCITY_LIMIT,
    BIMANUAL_ARM_JOINT_NAMES,
    HAND_MIMIC,
    READY_ARM_POSE,
    OpenArmKinematics,
    normalize_side,
    pose_error,
)


@pytest.fixture(scope="module")
def kin():
    return OpenArmKinematics()


# --------------------------------------------------------------------------- #
# model constants
# --------------------------------------------------------------------------- #


def test_bimanual_joint_order_is_left_then_right():
    assert len(BIMANUAL_ARM_JOINT_NAMES) == 14
    assert BIMANUAL_ARM_JOINT_NAMES[:7] == ARM_JOINT_NAMES["left"]
    assert BIMANUAL_ARM_JOINT_NAMES[7:] == ARM_JOINT_NAMES["right"]


def test_normalize_side():
    assert normalize_side("Left") == "left"
    assert normalize_side("RIGHT") == "right"
    with pytest.raises(ValueError):
        normalize_side("middle")
    with pytest.raises(ValueError):
        normalize_side(None)


def test_model_has_40_dof_because_mimic_joints_are_ignored(kin):
    # pinocchio silently drops the 12 <mimic> tags, so nq is 28 + 12 = 40.
    assert kin.nq == 40
    assert len(HAND_MIMIC) == 12


# --------------------------------------------------------------------------- #
# forward kinematics
# --------------------------------------------------------------------------- #


def test_fk_zero_pose_matches_verified_values(kin):
    left = kin.fk(np.zeros(7), "left")
    right = kin.fk(np.zeros(7), "right")
    np.testing.assert_allclose(left[:3, 3], [0.0, 0.1535, 0.2065], atol=1e-4)
    np.testing.assert_allclose(right[:3, 3], [0.0, -0.1535, 0.2065], atol=1e-4)
    for pose in (left, right):
        assert pose.shape == (4, 4)
        np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-9)


def test_fk_link7_zero_pose_matches_verified_values(kin):
    left = kin.fk_link(np.zeros(7), "left", "openarm_left_link7")
    right = kin.fk_link(np.zeros(7), "right", "openarm_right_link7")
    np.testing.assert_allclose(left[:3, 3], [0.0, 0.1535, 0.2620], atol=1e-4)
    np.testing.assert_allclose(right[:3, 3], [0.0, -0.1535, 0.2620], atol=1e-4)


def test_fk_rejects_bad_input(kin):
    with pytest.raises(ValueError):
        kin.fk(np.zeros(6), "left")
    with pytest.raises(ValueError):
        kin.fk(np.full(7, np.nan), "left")


def test_arms_are_kinematically_independent(kin):
    """Fixed torso: moving the right arm must not move the left wrist."""
    base = kin.build_full_q(arm_q={"right": np.full(7, 0.4)})
    left_alone = kin.fk(np.zeros(7), "left")
    left_with_right_moved = kin.fk(np.zeros(7), "left", q_full=base)
    np.testing.assert_allclose(left_alone, left_with_right_moved, atol=1e-12)


def test_hand_mimic_couplings_are_applied(kin):
    index = kin.joint_index_map()
    q = kin.build_full_q(hand_q={"left": [0.5, 0.3, 0.7, 0.0, 0.0, 0.0]})
    # HAND_ACTUATED order is thumb_1, thumb_2, index_1, middle_1, ring_1, little_1
    thumb_2 = q[index["left_hand_thumb_2_joint"]]
    thumb_3 = q[index["left_hand_thumb_3_joint"]]
    thumb_4 = q[index["left_hand_thumb_4_joint"]]
    assert thumb_2 == pytest.approx(0.3)
    assert thumb_3 == pytest.approx(1.2953 * 0.3)
    # chained: thumb_4 follows thumb_3, not thumb_2
    assert thumb_4 == pytest.approx(0.8962 * 1.2953 * 0.3)
    assert q[index["left_hand_index_2_joint"]] == pytest.approx(1.1545 * 0.7)


# --------------------------------------------------------------------------- #
# jacobian
# --------------------------------------------------------------------------- #


def test_jacobian_matches_finite_differences(kin):
    side = "left"
    q = np.array([0.1, -0.4, 0.2, 1.3, 0.6, -0.2, 0.3])
    jac = kin.jacobian(q, side)
    assert jac.shape == (6, 7)
    eps = 1e-6
    base = kin.fk(q, side)
    for j in range(7):
        perturbed = q.copy()
        perturbed[j] += eps
        moved = kin.fk(perturbed, side)
        np.testing.assert_allclose(
            (moved[:3, 3] - base[:3, 3]) / eps, jac[:3, j], atol=1e-5
        )


# --------------------------------------------------------------------------- #
# inverse kinematics
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("side", ["left", "right"])
def test_fk_ik_roundtrip_from_perturbed_seed(kin, side):
    rng = np.random.default_rng(7)
    lower, upper = kin.joint_limits(side, margin=0.05)
    posture = np.clip(READY_ARM_POSE[side], lower, upper)
    failures = 0
    for _ in range(25):
        q_true = np.clip(posture + rng.uniform(-0.3, 0.3, 7), lower, upper)
        target = kin.fk(q_true, side)
        seed = np.clip(q_true + rng.uniform(-0.2, 0.2, 7), lower, upper)
        q_sol, info = kin.ik(target, seed, side)
        assert np.all(np.isfinite(q_sol))
        if not info["converged"]:
            failures += 1
            continue
        pos_err, rot_err = pose_error(kin.fk(q_sol, side), target)
        assert pos_err < 1e-3
        assert rot_err < 5e-3
    assert failures <= 2


def test_ik_respects_joint_limits_with_margin(kin):
    side = "left"
    margin = 0.1
    lower, upper = kin.joint_limits(side, margin=margin)
    raw_lower, raw_upper = kin.joint_limits(side)
    np.testing.assert_allclose(lower, raw_lower + margin)
    np.testing.assert_allclose(upper, raw_upper - margin)

    # A far-away, unreachable target drives the solver hard into the limits.
    target = kin.fk(np.zeros(7), side).copy()
    target[:3, 3] += np.array([2.0, 2.0, 2.0])
    q_sol, info = kin.ik(target, kin.ready_pose(side), side, joint_limit_margin=margin)
    assert np.all(q_sol >= lower - 1e-9)
    assert np.all(q_sol <= upper + 1e-9)
    assert info["clipped"] >= 1
    assert not info["converged"]


def test_ik_nullspace_keeps_posture_bounded(kin):
    """The redundancy resolution must pull the elbow back toward the posture."""
    side = "left"
    lower, upper = kin.joint_limits(side, margin=0.05)
    posture = np.clip(READY_ARM_POSE[side], lower, upper)
    rng = np.random.default_rng(11)

    with_nullspace = []
    without_nullspace = []
    for _ in range(20):
        q_true = np.clip(posture + rng.uniform(-0.3, 0.3, 7), lower, upper)
        target = kin.fk(q_true, side)
        seed = np.clip(posture + rng.uniform(-1.0, 1.0, 7), lower, upper)

        q_on, _ = kin.ik(target, seed, side, posture_gain=0.5)
        q_off, _ = kin.ik(target, seed, side, posture_gain=0.0)
        with_nullspace.append(np.linalg.norm(q_on - posture))
        without_nullspace.append(np.linalg.norm(q_off - posture))
        # the posture term must never run away
        assert np.all(np.isfinite(q_on))
        assert np.linalg.norm(q_on - posture) < np.linalg.norm(upper - lower)

    assert np.mean(with_nullspace) < np.mean(without_nullspace)
    assert np.max(with_nullspace) < np.max(without_nullspace)


def test_ik_never_returns_nan_on_bad_target(kin):
    seed = kin.ready_pose("left")
    for bad in (np.full((4, 4), np.nan), np.full((4, 4), np.inf), np.zeros((3, 3))):
        q_sol, info = kin.ik(bad, seed, "left")
        assert np.all(np.isfinite(q_sol))
        assert info["failed"] is True
        assert info["converged"] is False


def test_ik_raises_on_non_finite_seed(kin):
    target = kin.fk(np.zeros(7), "left")
    with pytest.raises(ValueError):
        kin.ik(target, np.full(7, np.nan), "left")
    with pytest.raises(ValueError):
        kin.ik(target, np.zeros(6), "left")


def test_ik_seed_is_integrated_not_reset(kin):
    """A tiny target delta from a good seed must converge in very few iterations.

    This is the property that makes seeding from the previous *command* (rather
    than the sensed state) worthwhile.
    """
    side = "right"
    seed = np.clip(kin.ready_pose(side), *kin.joint_limits(side, margin=0.05))
    target = kin.fk(seed, side).copy()
    target[0, 3] += 0.002
    q_sol, info = kin.ik(target, seed, side)
    assert info["converged"]
    assert info["iterations"] <= 15
    assert np.linalg.norm(q_sol - seed) < 0.2


def test_ik_bimanual_solves_both_sides(kin):
    targets = {}
    seeds = {}
    truth = {}
    for side, key in (("left", "Left"), ("right", "Right")):
        lower, upper = kin.joint_limits(side, margin=0.05)
        q_true = np.clip(kin.ready_pose(side) + 0.15, lower, upper)
        truth[side] = q_true
        targets[key] = kin.fk(q_true, side)
        seeds[key] = np.clip(kin.ready_pose(side), lower, upper)

    solutions, infos = kin.ik_bimanual(targets, seeds)
    assert set(solutions) == {"left", "right"}
    for side in ("left", "right"):
        assert infos[side]["converged"]
        pos_err, rot_err = pose_error(kin.fk(solutions[side], side), targets[side.capitalize()])
        assert pos_err < 1e-3
        assert rot_err < 5e-3


def test_ik_tracks_a_cartesian_trajectory_with_rotation(kin):
    """Circle + wrist roll, re-seeded from the previous solution each step."""

    def rot_z(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    side = "left"
    start = np.array([0.0, -0.6, 0.0, 1.6, 1.2, 0.0, 0.0])
    home = kin.fk(start, side)
    seed = start.copy()
    worst_pos = 0.0
    worst_rot = 0.0
    for step in range(120):
        phase = 2.0 * np.pi * step / 120.0
        target = home.copy()
        target[0, 3] += 0.08 * np.sin(phase)
        target[2, 3] += 0.08 * (1.0 - np.cos(phase))
        target[:3, :3] = home[:3, :3] @ rot_z(0.9 * np.sin(phase))
        seed, info = kin.ik(target, seed, side, q_posture=start)
        assert not info["failed"]
        assert np.all(np.isfinite(seed))
        worst_pos = max(worst_pos, info["pos_err"])
        worst_rot = max(worst_rot, info["rot_err"])
    assert worst_pos < 5e-3
    assert worst_rot < 5e-2


def test_velocity_limits_match_the_urdf(kin):
    np.testing.assert_allclose(
        kin.velocity_limits("left"),
        [16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946],
    )
    np.testing.assert_allclose(kin.velocity_limits("right"), ARM_VELOCITY_LIMIT)


def test_pose_error_is_zero_for_identical_poses(kin):
    pose = kin.fk(kin.ready_pose("left"), "left")
    pos_err, rot_err = pose_error(pose, pose)
    assert pos_err == pytest.approx(0.0, abs=1e-12)
    assert rot_err == pytest.approx(0.0, abs=1e-9)
