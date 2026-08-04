import os
import time

import numpy as np
import pytest

from paradex.io.robot_controller.openarm_arm_controller import (
    BIMANUAL_ARM_JOINT_NAMES,
    OBSERVED_JOINT_STATE_ORDER,
    FakeRosBackend,
    OpenArmArmController,
    reorder_joint_state,
)
from paradex.robot.openarm.kinematics import HEAD_JOINT_NAMES, READY_ARM_POSE, pose_error

CONTROL_FPS = 200.0
TICK = 1.0 / CONTROL_FPS


def wait_for(predicate, timeout=3.0, interval=0.005):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def make_controller(**kwargs):
    backend = kwargs.pop("backend", None) or FakeRosBackend(echo=True, echo_alpha=0.4)
    kwargs.setdefault("fps", CONTROL_FPS)
    kwargs.setdefault("record_fps", 270.0)
    controller = OpenArmArmController(backend=backend, shared=False, **kwargs)
    return controller, backend


@pytest.fixture
def bimanual():
    controller, backend = make_controller(side=None)
    try:
        yield controller, backend
    finally:
        controller.end()


# --------------------------------------------------------------------------- #
# joint state reordering
# --------------------------------------------------------------------------- #


def test_reorder_joint_state_is_name_based():
    names = list(OBSERVED_JOINT_STATE_ORDER)
    values = np.arange(len(names), dtype=np.float64)
    picked = reorder_joint_state(names, values, ["openarm_left_joint1", "openarm_right_joint7"])
    assert picked[0] == pytest.approx(values[names.index("openarm_left_joint1")])
    assert picked[1] == pytest.approx(values[names.index("openarm_right_joint7")])
    # ...and definitely not positional
    assert picked[0] != pytest.approx(values[0])


def test_reorder_joint_state_survives_a_shuffled_message():
    names = list(OBSERVED_JOINT_STATE_ORDER)
    truth = {name: float(i) * 0.01 for i, name in enumerate(sorted(names))}
    rng = np.random.default_rng(3)
    shuffled = list(names)
    rng.shuffle(shuffled)
    values = [truth[n] for n in shuffled]
    picked = reorder_joint_state(shuffled, values, BIMANUAL_ARM_JOINT_NAMES)
    np.testing.assert_allclose(picked, [truth[n] for n in BIMANUAL_ARM_JOINT_NAMES])


def test_reorder_joint_state_raises_on_missing_joint():
    names = [n for n in OBSERVED_JOINT_STATE_ORDER if n != "openarm_left_joint4"]
    values = np.zeros(len(names))
    with pytest.raises(KeyError) as excinfo:
        reorder_joint_state(names, values, BIMANUAL_ARM_JOINT_NAMES)
    assert "openarm_left_joint4" in str(excinfo.value)


def test_reorder_joint_state_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        reorder_joint_state(["a", "b"], [1.0], ["a"])


def test_reorder_joint_state_raises_on_duplicate_names():
    names = list(OBSERVED_JOINT_STATE_ORDER) + ["openarm_left_joint1"]
    values = np.zeros(len(names))
    with pytest.raises(ValueError):
        reorder_joint_state(names, values, BIMANUAL_ARM_JOINT_NAMES)


def sensed_state(q14):
    """Build a scrambled joint-state message carrying the given 14 arm joints."""
    by_name = dict(zip(BIMANUAL_ARM_JOINT_NAMES, np.asarray(q14, dtype=np.float64)))
    for name in HEAD_JOINT_NAMES:
        by_name[name] = 0.0
    order = list(OBSERVED_JOINT_STATE_ORDER)
    return order, np.array([by_name[n] for n in order], dtype=np.float64)


# --------------------------------------------------------------------------- #
# device contract
# --------------------------------------------------------------------------- #


def test_controller_exposes_the_duck_typed_device_contract(bimanual):
    controller, _ = bimanual
    for name in ("start", "stop", "end", "move", "get_data", "is_error", "reset"):
        assert callable(getattr(controller, name))
    assert controller.is_error() is False


def test_move_is_non_blocking(bimanual):
    controller, _ = bimanual
    pose = controller.get_data(side="left")["position"].copy()
    pose[0, 3] += 0.05

    worst = 0.0
    for _ in range(200):
        start = time.perf_counter()
        controller.move(pose, side="left")
        worst = max(worst, time.perf_counter() - start)
    # move() must only take a lock and copy; IK happens in the control thread.
    assert worst < 0.002, f"move() blocked for {worst * 1000:.3f} ms"


def test_get_data_position_is_a_real_pose_not_identity(bimanual):
    controller, _ = bimanual
    controller.reset()
    assert wait_for(lambda: controller.stats["publishes"] > 5)

    data = controller.get_data(side="left")
    pose = data["position"]
    assert pose.shape == (4, 4)
    assert not np.allclose(pose, np.eye(4))
    np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-9)
    assert np.linalg.norm(pose[:3, 3]) > 0.05
    assert data["qpos"].shape == (7,)
    assert np.isfinite(data["time"])

    both = controller.get_data()
    assert set(both["position"]) == {"Left", "Right"}
    assert both["qpos"].shape == (14,)
    assert not np.allclose(both["position"]["Right"], np.eye(4))


def test_get_data_position_follows_the_sensed_joints(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: controller.stats["publishes"] > 20)
    before = controller.get_data(side="left")["position"].copy()

    target = before.copy()
    target[0, 3] += 0.06
    controller.move(target, side="left")
    assert wait_for(
        lambda: pose_error(controller.get_data(side="left")["position"], target)[0] < 5e-3,
        timeout=5.0,
    )
    after = controller.get_data(side="left")["position"]
    assert np.linalg.norm(after[:3, 3] - before[:3, 3]) > 0.03


# --------------------------------------------------------------------------- #
# publishing
# --------------------------------------------------------------------------- #


def test_trajectory_horizon_is_short(bimanual):
    controller, backend = bimanual
    assert controller.time_from_start == pytest.approx(2.0 / CONTROL_FPS)
    controller.reset()
    assert wait_for(lambda: len(backend.published) > 3)
    for record in backend.published[:20]:
        # The old standalone teleop used 1 s here on a 50 Hz stream, which made
        # the JointTrajectoryController execute ~2% of every ramp.
        assert record["time_from_start"] < 0.1
        assert record["time_from_start"] > 0.0


def test_publishes_all_fourteen_joints_in_one_message(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: len(backend.published) > 3)
    record = backend.published[-1]
    assert record["joint_names"] == BIMANUAL_ARM_JOINT_NAMES
    assert record["positions"].shape == (14,)
    assert np.all(np.isfinite(record["positions"]))


def test_nothing_is_published_before_the_first_command():
    controller, backend = make_controller(side=None)
    try:
        time.sleep(10 * TICK)
        assert backend.published == []
        controller.reset()
        assert wait_for(lambda: len(backend.published) > 0)
    finally:
        controller.end()


def test_reset_commands_the_ready_pose(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: len(backend.published) > 40)
    positions = backend.published[-1]["positions"]
    lower_l, upper_l = controller.kin.joint_limits("left", margin=0.05)
    lower_r, upper_r = controller.kin.joint_limits("right", margin=0.05)
    np.testing.assert_allclose(
        positions[:7], np.clip(READY_ARM_POSE["left"], lower_l, upper_l), atol=1e-6
    )
    np.testing.assert_allclose(
        positions[7:], np.clip(READY_ARM_POSE["right"], lower_r, upper_r), atol=1e-6
    )


def test_velocity_limits_are_enforced(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: len(backend.published) > 20)
    # A big joint jump must be spread over several ticks, not published raw.
    jump = np.clip(READY_ARM_POSE["left"], *controller.kin.joint_limits("left", margin=0.05))
    jump = jump + np.array([1.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    jump = np.clip(jump, *controller.kin.joint_limits("left", margin=0.05))
    baseline = len(backend.published)
    controller.move(jump, side="left")
    assert wait_for(lambda: len(backend.published) > baseline + 2)

    limits = controller.kin.velocity_limits("left") / CONTROL_FPS
    records = backend.published[baseline : baseline + 25]
    for previous, current in zip(records, records[1:]):
        delta = np.abs(current["positions"][:7] - previous["positions"][:7])
        assert np.all(delta <= limits + 1e-9)
    assert controller.stats["velocity_clamps"] > 0


def test_non_finite_commands_are_rejected(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: len(backend.published) > 5)
    bad = np.full((4, 4), np.nan)
    controller.move(bad, side="right")
    time.sleep(30 * TICK)
    for record in backend.published:
        assert np.all(np.isfinite(record["positions"]))
    # a non-finite target is an IK failure, not a NaN command
    assert controller.stats["ik_failures"] > 0
    assert controller.stats["nan_rejects"] == 0


def test_ik_runs_inside_the_control_loop_seeded_from_the_command(bimanual):
    controller, backend = bimanual
    controller.reset()
    assert wait_for(lambda: controller.stats["publishes"] > 20)
    pose = controller.get_data(side="left")["position"].copy()
    pose[2, 3] += 0.04
    controller.move(pose, side="left")
    assert wait_for(lambda: controller.stats["ik_solves"] > 5)
    assert wait_for(
        lambda: pose_error(
            controller.kin.fk(controller.commanded_joints("left"), "left"), pose
        )[0]
        < 1e-3,
        timeout=5.0,
    )
    assert controller.stats["ik_failures"] == 0


# --------------------------------------------------------------------------- #
# facades / sharing
# --------------------------------------------------------------------------- #


def test_two_side_facades_share_one_core_and_one_message():
    backend = FakeRosBackend(echo=True, echo_alpha=0.5)
    left = OpenArmArmController(namespace="left", backend=backend, fps=CONTROL_FPS)
    right = OpenArmArmController(namespace="right", backend=backend, fps=CONTROL_FPS)
    try:
        assert left._core is right._core
        assert left.sides == ("left",)
        assert right.sides == ("right",)

        left_pose = left.get_data()["position"].copy()
        right_pose = right.get_data()["position"].copy()
        assert left_pose.shape == (4, 4)
        left_pose[0, 3] += 0.03
        right_pose[0, 3] += 0.03
        left.move(left_pose)
        right.move(right_pose)
        assert wait_for(lambda: len(backend.published) > 20)
        # one publisher, 14 joints, both arms in the same message
        assert backend.published[-1]["positions"].shape == (14,)
    finally:
        left.end()
        right.end()


def test_side_facade_rejects_the_other_arm():
    backend = FakeRosBackend()
    left = OpenArmArmController(side="left", backend=backend, fps=CONTROL_FPS, shared=False)
    try:
        with pytest.raises(ValueError):
            left.move(np.eye(4), side="right")
    finally:
        left.end()


def test_bimanual_move_accepts_dicts_and_fourteen_vectors(bimanual):
    controller, backend = bimanual
    poses = controller.get_data()["position"]
    controller.move({"Left": poses["Left"], "Right": poses["Right"]})
    assert wait_for(lambda: controller.stats["ik_solves"] > 2)

    q14 = np.concatenate(
        [
            np.clip(READY_ARM_POSE["left"], *controller.kin.joint_limits("left", margin=0.05)),
            np.clip(READY_ARM_POSE["right"], *controller.kin.joint_limits("right", margin=0.05)),
        ]
    )
    controller.move(q14)
    assert wait_for(
        lambda: np.allclose(controller.commanded_joints(), q14, atol=1e-6), timeout=5.0
    )

    with pytest.raises(ValueError):
        controller.move(np.eye(4))  # bimanual controller, no side given
    with pytest.raises(ValueError):
        controller.move(np.zeros(5), side="left")


# --------------------------------------------------------------------------- #
# recording
# --------------------------------------------------------------------------- #


def test_start_stop_writes_npy_files(tmp_path, bimanual):
    controller, _ = bimanual
    controller.reset()
    save_path = os.path.join(str(tmp_path), "arm")
    controller.start(save_path)
    time.sleep(0.4)
    controller.stop()

    for name in ("time", "position", "velocity", "torque", "action", "action_qpos"):
        path = os.path.join(save_path, f"{name}.npy")
        assert os.path.isfile(path), path
        values = np.load(path, allow_pickle=True)
        assert len(values) > 0
    positions = np.load(os.path.join(save_path, "position.npy"), allow_pickle=True)
    assert np.asarray(positions[0]).shape == (14,)
    action_qpos = np.load(os.path.join(save_path, "action_qpos.npy"), allow_pickle=True)
    assert np.asarray(action_qpos[0]).shape == (14,)


def test_side_facade_records_only_its_own_seven_joints(tmp_path):
    backend = FakeRosBackend(echo=True, echo_alpha=0.5)
    left = OpenArmArmController(side="left", backend=backend, fps=CONTROL_FPS, shared=False)
    try:
        left.reset()
        save_path = os.path.join(str(tmp_path), "arm_left")
        left.start(save_path)
        time.sleep(0.4)
        left.stop()
        positions = np.load(
            os.path.join(save_path, "position.npy"), allow_pickle=True
        )
        assert np.asarray(positions[0]).shape == (7,)
    finally:
        left.end()


# --------------------------------------------------------------------------- #
# errors / lifecycle
# --------------------------------------------------------------------------- #


def test_malformed_joint_state_sets_the_error_flag():
    backend = FakeRosBackend()
    backend.set_joint_state(HEAD_JOINT_NAMES, np.zeros(2))  # arms missing
    controller = OpenArmArmController(side=None, backend=backend, fps=CONTROL_FPS, shared=False)
    try:
        assert wait_for(lambda: controller.is_error())
        assert controller.stats["state_errors"] > 0
    finally:
        controller.end()


def test_end_is_idempotent_and_shuts_the_backend_down():
    backend = FakeRosBackend()
    controller = OpenArmArmController(side=None, backend=backend, fps=CONTROL_FPS, shared=False)
    controller.end()
    controller.end()
    assert backend.shutdown_called >= 1
    assert controller._core.exit_event.is_set()


def test_command_is_anchored_on_the_sensed_state_not_the_ready_pose():
    """The first command must ramp from where the robot is, not from ready."""
    parked = np.concatenate(
        [
            np.array([0.0, -0.6, 0.0, 1.6, 1.2, 0.0, 0.0]),
            np.array([0.0, 0.6, 0.0, 1.6, -1.2, 0.0, 0.0]),
        ]
    )
    backend = FakeRosBackend()
    backend.set_joint_state(*sensed_state(parked))
    controller = OpenArmArmController(
        side=None, backend=backend, fps=CONTROL_FPS, shared=False
    )
    try:
        assert wait_for(lambda: np.allclose(controller.commanded_joints(), parked, atol=1e-9))
        # Now command the pose the robot is already holding: the published
        # command must stay put rather than jumping toward READY_ARM_POSE.
        pose = controller.get_data(side="left")["position"].copy()
        controller.move(pose, side="left")
        assert wait_for(lambda: len(backend.published) > 5)
        for record in backend.published[:10]:
            np.testing.assert_allclose(record["positions"], parked, atol=5e-3)
        assert not np.allclose(parked[:7], READY_ARM_POSE["left"], atol=0.1)
    finally:
        controller.end()


def test_uncommanded_arm_holds_without_an_unbounded_step():
    """The idle arm's hold value must go through the velocity clamp too."""
    parked = np.concatenate(
        [
            np.array([0.0, -0.6, 0.0, 1.6, 1.2, 0.0, 0.0]),
            np.array([0.0, 0.6, 0.0, 1.6, -1.2, 0.0, 0.0]),
        ]
    )
    backend = FakeRosBackend()
    backend.set_joint_state(*sensed_state(parked))
    controller = OpenArmArmController(
        side=None, backend=backend, fps=CONTROL_FPS, shared=False
    )
    try:
        # Only the left arm is ever commanded.
        pose = controller.get_data(side="left")["position"].copy()
        pose[2, 3] += 0.03
        controller.move(pose, side="left")
        assert wait_for(lambda: len(backend.published) > 15)
        limits = controller.kin.velocity_limits("right") / CONTROL_FPS
        records = backend.published[:15]
        for previous, current in zip(records, records[1:]):
            delta = np.abs(current["positions"][7:] - previous["positions"][7:])
            assert np.all(delta <= limits + 1e-9)
        # the idle arm stayed where it was sensed
        np.testing.assert_allclose(backend.published[-1]["positions"][7:], parked[7:], atol=1e-6)
    finally:
        controller.end()


def test_non_finite_joint_action_is_rejected_at_the_api(bimanual):
    controller, _ = bimanual
    with pytest.raises(ValueError):
        controller.move(np.full(7, np.nan), side="left")
    with pytest.raises(ValueError):
        controller.move(np.full(14, np.inf))


def test_calls_after_end_raise_instead_of_silently_doing_nothing():
    controller, _ = make_controller(side=None)
    controller.end()
    with pytest.raises(RuntimeError):
        controller.move(np.eye(4), side="left")
    with pytest.raises(RuntimeError):
        controller.reset()
    with pytest.raises(RuntimeError):
        controller.start("/tmp/should-not-be-created")
    with pytest.raises(RuntimeError):
        controller.stop()


def test_shared_core_is_keyed_on_behavioural_parameters():
    """Two controllers with different postures must not silently share a core."""
    backend = FakeRosBackend()
    posture_a = {"left": np.zeros(7), "right": np.zeros(7)}
    posture_b = {"left": np.full(7, 0.2), "right": np.full(7, 0.2)}
    first = OpenArmArmController(side=None, backend=backend, fps=CONTROL_FPS, posture=posture_a)
    second = OpenArmArmController(side=None, backend=backend, fps=CONTROL_FPS, posture=posture_b)
    same = OpenArmArmController(side=None, backend=backend, fps=CONTROL_FPS, posture=posture_a)
    try:
        assert first._core is not second._core
        assert first._core is same._core
    finally:
        for controller in (first, second, same):
            controller.end()


def test_recording_survives_a_control_loop_hiccup(tmp_path, bimanual):
    """A pose action is recorded without the record thread touching kinematics."""
    controller, _ = bimanual
    pose = controller.get_data(side="left")["position"].copy()
    pose[0, 3] += 0.02
    controller.move(pose, side="left")
    save_path = os.path.join(str(tmp_path), "arm")
    controller.start(save_path)
    time.sleep(0.4)
    controller.stop()

    actions = np.load(os.path.join(save_path, "action.npy"), allow_pickle=True)
    assert len(actions) > 0
    stacked = np.asarray(actions[-1], dtype=np.float64)
    assert stacked.shape == (2, 4, 4)
    np.testing.assert_allclose(stacked[0], pose, atol=1e-9)
    assert controller.stats["record_errors"] == 0
    assert controller.stats["solve_errors"] == 0


def test_control_loop_keeps_its_rate(bimanual):
    controller, _ = bimanual
    controller.reset()
    time.sleep(0.6)
    rate = controller.command_rate_hz()
    assert rate > 0.6 * CONTROL_FPS, rate
    assert rate < 1.2 * CONTROL_FPS, rate
