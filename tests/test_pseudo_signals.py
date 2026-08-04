import json
import time
from threading import Event, Lock

import numpy as np
import pytest

from paradex.io.robot_controller.pseudo_openarm import (
    ACTUATED_JOINT_NAMES,
    ACTUATED_LOWER,
    ACTUATED_UPPER,
    ARM_JOINT_NAMES,
    HAND_JOINT_NAMES,
    HOME_QPOS,
    JOINT_STATE_NAME_ORDER,
    MIMIC_JOINTS,
    FakeJointStatePublisher,
    PseudoOpenArmController,
    actuated_to_dict,
    apply_mimic,
    reorder_joint_state,
)
from paradex.io.teleop.vive.pseudo import (
    HAND_MOTIONS,
    MOTIONS,
    PseudoViveManusSource,
    hand_joint_positions,
    hand_motion_pose,
    make_fake_manus_message,
    make_fake_pose,
    make_fake_pose_stamped,
    wrist_trajectory,
)
from paradex.io.teleop.vive.receiver import (
    ViveManusROSReceiver,
    manus_ergonomics_to_dict,
    manus_message_to_frame,
    pose_to_matrix,
    reparent_frame,
)
from paradex.retargetor.hand_regargetor import inspire_f1, inspire_from_manus_ergonomics


_FINGER_NAMES = ("index", "middle", "ring", "pinky")
_EXPECTED_FRAME_KEYS = (
    {"wrist"}
    | {f"thumb_{joint}" for joint in ("metacarpal", "proximal", "distal", "tip")}
    | {
        f"{finger}_{joint}"
        for finger in _FINGER_NAMES
        for joint in ("metacarpal", "proximal", "intermediate", "distal", "tip")
    }
)


def make_source(**kwargs):
    kwargs.setdefault("motion", "circle")
    kwargs.setdefault("rate", 100.0)
    kwargs.setdefault("seed", 0)
    return PseudoViveManusSource(**kwargs)


# --------------------------------------------------------------------------- #
# Fake ROS message builders
# --------------------------------------------------------------------------- #
def test_fake_pose_builders_feed_the_real_pose_conversion():
    transform = pose_to_matrix(
        make_fake_pose(position=(1.0, 2.0, 3.0), quaternion=(0.0, 0.0, 0.0, 2.0))
    )
    np.testing.assert_allclose(transform[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(transform[:3, :3], np.eye(3))

    stamped = make_fake_pose_stamped(position=(0.1, 0.2, 0.3), frame_id="world", stamp=1.5)
    assert stamped.header.frame_id == "world"
    assert stamped.header.stamp.sec == 1
    assert stamped.header.stamp.nanosec == 500000000
    np.testing.assert_allclose(pose_to_matrix(stamped.pose)[:3, 3], [0.1, 0.2, 0.3])


def test_fake_manus_message_feeds_the_real_receiver_conversion():
    frame = manus_message_to_frame(make_fake_manus_message("Right"))
    assert set(frame) == _EXPECTED_FRAME_KEYS
    for transform in frame.values():
        assert transform.shape == (4, 4)
        assert transform.dtype == np.float64


def test_fake_manus_message_nan_quaternions_are_reconstructed():
    frame = manus_message_to_frame(
        make_fake_manus_message("Right", invalid_orientations=True)
    )
    for transform in frame.values():
        assert np.all(np.isfinite(transform))
        np.testing.assert_allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1.0e-6
        )


def test_fake_manus_ergonomics_cover_every_inspire_input():
    message = make_fake_manus_message("Right", flex=52.5)
    values = manus_ergonomics_to_dict(message.ergonomics)
    command = inspire_from_manus_ergonomics(values)
    assert command.shape == (6,)
    assert np.all(np.isfinite(command))


# --------------------------------------------------------------------------- #
# Hand and wrist generators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("hand_motion", HAND_MOTIONS)
def test_every_hand_motion_produces_a_valid_frame(hand_motion):
    curls, opposition, bend = hand_motion_pose(hand_motion, 0.3, grip=0.6)
    positions = hand_joint_positions(curls, opposition, bend, is_right=True)
    frame = manus_message_to_frame(
        make_fake_manus_message("Right", joint_positions=positions)
    )
    assert set(frame) == _EXPECTED_FRAME_KEYS
    action = inspire_f1(frame, is_right=True)
    assert action is not None and action.shape == (6,)


@pytest.mark.parametrize("motion", MOTIONS)
def test_every_wrist_motion_is_finite_and_orthonormal(motion):
    for step in range(40):
        transform, grip = wrist_trajectory(motion, step * 0.25, "Right", period=8.0)
        assert transform.shape == (4, 4)
        assert np.all(np.isfinite(transform))
        np.testing.assert_allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1.0e-9
        )
        assert 0.0 <= grip <= 1.0


def test_wrist_roll_sweep_exceeds_ninety_degrees_about_two_axes():
    from scipy.spatial.transform import Rotation

    rotations = [
        wrist_trajectory("wrist_roll_sweep", step * 0.02, "Right", period=8.0)[0][:3, :3]
        for step in range(400)
    ]
    rotvecs = np.degrees(Rotation.from_matrix(np.stack(rotations)).as_rotvec())
    # Full unclamped wrist rotation is a hard requirement for this project.
    assert np.abs(rotvecs[:, 0]).max() > 90.0
    assert np.abs(rotvecs[:, 2]).max() > 90.0


def test_hand_motions_span_the_inspire_command_range():
    openings = []
    for hand_motion in ("open", "fist"):
        curls, opposition, bend = hand_motion_pose(hand_motion, 0.0)
        frame = manus_message_to_frame(
            make_fake_manus_message(
                "Right",
                joint_positions=hand_joint_positions(curls, opposition, bend),
            )
        )
        openings.append(inspire_f1(frame, is_right=True))
    assert np.all(openings[0][:4] > openings[1][:4])


# --------------------------------------------------------------------------- #
# The receiver contract
# --------------------------------------------------------------------------- #
def test_pseudo_source_satisfies_the_receiver_contract():
    source = make_source()
    for method in ("get_data", "get_state", "start", "stop", "end", "is_error"):
        assert callable(getattr(source, method))

    data = source.get_data()
    assert set(data) == {"Left", "Right", "ergonomics", "time"}
    assert isinstance(data["time"], float)
    for side in ("Left", "Right"):
        frame = data[side]
        assert set(frame) == _EXPECTED_FRAME_KEYS
        for transform in frame.values():
            assert transform.shape == (4, 4)
            assert transform.dtype == np.float64
            assert np.all(np.isfinite(transform))
    assert set(data["ergonomics"]) == {"Left", "Right"}
    assert source.get_state() in (0, 1, None)
    assert source.is_error() is False
    source.end()


def test_stale_branch_omits_ergonomics_exactly_like_the_real_receiver():
    source = make_source(
        dropouts=True,
        dropout_probability=1.0,
        dropout_duration_s=5.0,
        dropout_sources=("vive_right",),
    )
    data = source.get_data()
    for _ in range(200):
        data = source.get_data()
        if data["Right"] is None:
            break
    assert data["Left"] is None
    assert data["Right"] is None
    assert set(data) == {"Left", "Right", "time"}
    assert "ergonomics" not in data
    source.end()


def make_real_receiver_with(source_state):
    """Real ViveManusROSReceiver holding the pseudo source's internal state."""
    receiver = ViveManusROSReceiver.__new__(ViveManusROSReceiver)
    receiver.hand_side = source_state["hand_side"]
    receiver.lock = Lock()
    receiver.save_event = Event()
    receiver.data = None
    receiver.save_path = None
    receiver.max_age_s = source_state["max_age_s"]
    receiver._vive_right = source_state["vive_right"]
    receiver._vive_left = source_state["vive_left"]
    receiver._manus_frames = source_state["manus_frames"]
    receiver._manus_ergonomics = source_state["manus_ergonomics"]
    timestamp = time.monotonic()
    receiver._vive_right_time = timestamp
    receiver._vive_left_time = timestamp
    receiver._manus_times = {"Left": timestamp, "Right": timestamp}
    return receiver


@pytest.mark.parametrize("hand_side", ("right", "bimanual"))
def test_pseudo_get_data_matches_the_real_receiver_on_identical_state(hand_side):
    source = make_source(hand_side=hand_side, motion="reach_and_grasp")
    for _ in range(37):
        pseudo_data = source.get_data()

    receiver = make_real_receiver_with(
        {
            "hand_side": hand_side,
            "max_age_s": source.max_age_s,
            "vive_right": source._vive_right.copy(),
            "vive_left": None if source._vive_left is None else source._vive_left.copy(),
            "manus_frames": {
                side: {
                    name: transform.copy()
                    for name, transform in source._manus_frames[side].items()
                }
                for side in ("Left", "Right")
            },
            "manus_ergonomics": {
                side: dict(source._manus_ergonomics[side]) for side in ("Left", "Right")
            },
        }
    )
    real_data = receiver.get_data()

    assert set(real_data) == set(pseudo_data)
    for side in ("Left", "Right"):
        assert set(real_data[side]) == set(pseudo_data[side])
        for name in real_data[side]:
            np.testing.assert_allclose(real_data[side][name], pseudo_data[side][name])
    assert real_data["ergonomics"] == pseudo_data["ergonomics"]
    source.end()


def test_reparenting_preserves_wrist_relative_finger_geometry():
    source = make_source(hand_side="bimanual", motion="bimanual_handover")
    for _ in range(11):
        data = source.get_data()

    for side in ("Left", "Right"):
        manus = source._manus_frames[side]
        for name in ("index_distal", "thumb_tip", "pinky_metacarpal"):
            expected = np.linalg.inv(manus["wrist"]) @ manus[name]
            actual = np.linalg.inv(data[side]["wrist"]) @ data[side][name]
            np.testing.assert_allclose(actual, expected, atol=1.0e-9)
    np.testing.assert_allclose(data["Right"]["wrist"], source._vive_right)
    np.testing.assert_allclose(data["Left"]["wrist"], source._vive_left)
    source.end()


def test_bone_direction_is_the_local_y_axis_of_every_joint_frame():
    source = make_source(motion="circle", hand_motion="pinch")
    data = source.get_data()
    frame = data["Right"]
    chains = [("thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip")]
    chains += [
        (
            f"{finger}_metacarpal",
            f"{finger}_proximal",
            f"{finger}_intermediate",
            f"{finger}_distal",
            f"{finger}_tip",
        )
        for finger in _FINGER_NAMES
    ]
    for chain in chains:
        for index in range(len(chain) - 1):
            bone = frame[chain[index + 1]][:3, 3] - frame[chain[index]][:3, 3]
            length = np.linalg.norm(bone)
            assert length > 1.0e-6
            np.testing.assert_allclose(
                frame[chain[index]][:3, 1], bone / length, atol=1.0e-8
            )
    source.end()


def test_save_round_trips_with_allow_pickle_at_the_documented_shapes(tmp_path):
    source = make_source(hand_side="bimanual")
    save_path = tmp_path / "teleop"
    source.start(str(save_path))
    for _ in range(25):
        source.get_data()
    source.stop()

    times = np.load(save_path / "time.npy")
    assert times.shape == (25,) and times.dtype == np.float64
    for name in ("left", "right"):
        array = np.load(save_path / f"{name}.npy", allow_pickle=True)
        assert array.shape == (25,)
        assert array.dtype == object
        assert set(array[0]) == _EXPECTED_FRAME_KEYS
        assert array[0]["wrist"].shape == (4, 4)
    for name in (
        "vive_right_time",
        "vive_left_time",
        "manus_right_time",
        "manus_left_time",
    ):
        assert np.load(save_path / f"{name}.npy").shape == (25,)
    with open(save_path / "metadata.json") as stream:
        metadata = json.load(stream)
    assert metadata["mode"] == "vive_manus_bimanual"
    assert metadata["max_age_s"] == source.max_age_s
    assert metadata["vive_frame_id"] == "world"
    assert set(metadata["manus_glove_ids"]) == {"Left", "Right"}
    source.end()


def test_unimanual_save_uses_the_unimanual_mode_and_omits_the_left_tracker(tmp_path):
    source = make_source(hand_side="right")
    save_path = tmp_path / "teleop"
    source.start(str(save_path))
    for _ in range(5):
        source.get_data()
    source.stop()

    assert not (save_path / "vive_left_time.npy").exists()
    with open(save_path / "metadata.json") as stream:
        assert json.load(stream)["mode"] == "vive_manus_unimanual_right"
    source.end()


def test_samples_are_appended_at_the_control_loop_rate_not_the_source_rate(tmp_path):
    source = make_source()
    save_path = tmp_path / "teleop"
    source.start(str(save_path))
    for _ in range(9):
        source.get_data()
    source.stop()
    # One row per get_data() call, so the log stays aligned with the commands.
    assert np.load(save_path / "time.npy").shape == (9,)
    source.end()


# --------------------------------------------------------------------------- #
# Injected imperfections
# --------------------------------------------------------------------------- #
def test_dropouts_actually_produce_none_frames():
    source = make_source(
        dropouts=True, dropout_probability=0.05, dropout_duration_s=0.4, seed=3
    )
    frames = [source.get_data() for _ in range(1200)]
    missing = [frame for frame in frames if frame["Right"] is None]
    assert len(missing) > 0
    assert source.get_stats()["dropout_bursts"] > 0
    assert source.get_stats()["stale_suppressions"] == len(missing)
    source.end()


def test_dropouts_can_be_turned_off_independently():
    source = make_source(dropouts=False, position_noise_m=0.002, pops=False)
    frames = [source.get_data() for _ in range(500)]
    assert all(frame["Right"] is not None for frame in frames)
    assert source.get_stats()["dropout_bursts"] == 0
    assert source.get_stats()["pop_count"] == 0
    source.end()


def test_injected_pops_exceed_the_pose_command_limiter_thresholds():
    from paradex.dataset_acqusition import capture as capture_module

    source = make_source(pops=True, pop_probability=0.02, seed=5)
    limiter = None
    rejected = 0
    translations = []
    rotations = []
    for _ in range(1500):
        data = source.get_data()
        if data["Right"] is None:
            continue
        wrist = data["Right"]["wrist"]
        if limiter is None:
            limiter = capture_module._PoseCommandLimiter(wrist, data["time"])
            continue
        filtered, translation, rotation = limiter.filter(wrist, data["time"])
        translations.append(translation)
        rotations.append(rotation)
        if filtered is None:
            rejected += 1
    assert source.get_stats()["pop_count"] > 0
    assert rejected >= source.get_stats()["pop_count"]
    # The most permissive limit the limiter can ever apply: dt is capped at
    # _VIVE_MAX_COMMAND_DT_S, so 0.70*0.05 + 0.003 m and 240*0.05 + 1.5 deg.
    most_permissive_translation = (
        capture_module._VIVE_MAX_LINEAR_SPEED_M_S
        * capture_module._VIVE_MAX_COMMAND_DT_S
        + capture_module._VIVE_POSITION_MARGIN_M
    )
    most_permissive_rotation = (
        capture_module._VIVE_MAX_ANGULAR_SPEED_DEG_S
        * capture_module._VIVE_MAX_COMMAND_DT_S
        + capture_module._VIVE_ROTATION_MARGIN_DEG
    )
    assert max(translations) > most_permissive_translation
    assert max(rotations) > most_permissive_rotation
    source.end()


def test_clean_motion_is_never_rejected_by_the_pose_command_limiter():
    from paradex.dataset_acqusition import capture as capture_module

    source = make_source(motion="reach_and_grasp", period=10.0)
    limiter = None
    rejected = 0
    for _ in range(1000):
        data = source.get_data()
        wrist = data["Right"]["wrist"]
        if limiter is None:
            limiter = capture_module._PoseCommandLimiter(wrist, data["time"])
            continue
        if limiter.filter(wrist, data["time"])[0] is None:
            rejected += 1
    assert rejected == 0
    source.end()


def test_timing_jitter_makes_the_sample_rate_non_uniform():
    steady = make_source(timing_jitter_s=0.0)
    jittered = make_source(timing_jitter_s=0.001)
    steady_times = np.array([steady.get_data()["time"] for _ in range(300)])
    jittered_times = np.array([jittered.get_data()["time"] for _ in range(300)])
    assert np.std(np.diff(steady_times)) < 1.0e-12
    assert np.std(np.diff(jittered_times)) > 1.0e-4
    steady.end()
    jittered.end()


def test_invalid_orientations_are_injected_and_survive_the_conversion():
    source = make_source(invalid_orientation_probability=1.0)
    data = source.get_data()
    assert source.get_stats()["nan_orientation_ticks"] > 0
    for transform in data["Right"].values():
        assert np.all(np.isfinite(transform))
    source.end()


def test_gaussian_noise_perturbs_the_wrist_by_the_requested_sigma():
    clean = make_source(motion="hold", position_noise_m=0.0)
    noisy = make_source(motion="hold", position_noise_m=0.005)
    clean_positions = np.array(
        [clean.get_data()["Right"]["wrist"][:3, 3] for _ in range(400)]
    )
    noisy_positions = np.array(
        [noisy.get_data()["Right"]["wrist"][:3, 3] for _ in range(400)]
    )
    assert np.std(clean_positions, axis=0).max() < 1.0e-12
    assert 0.002 < np.std(noisy_positions, axis=0).mean() < 0.010
    clean.end()
    noisy.end()


def test_pause_schedule_drives_get_state_through_the_left_glove_ergonomics():
    source = make_source(
        motion="hold", hand_motion="open", pause_schedule=[(1.0, 2.0)], rate=100.0
    )
    states = []
    for _ in range(300):
        source.get_data()
        states.append(source.get_state())
    assert states[50] == 0
    assert states[150] == 1
    assert states[250] == 0
    assert source.get_stats()["pause_ticks"] > 0
    source.end()


def test_error_injection_trips_is_error():
    source = make_source(error_at_s=0.05, rate=100.0)
    assert source.is_error() is False
    for _ in range(20):
        source.get_data()
    assert source.is_error() is True
    source.end()


def test_the_same_seed_reproduces_byte_identical_output(tmp_path):
    paths = []
    for run in range(2):
        source = PseudoViveManusSource(
            motion="reach_and_grasp",
            hand_side="bimanual",
            rate=100.0,
            seed=7,
            position_noise_m=0.002,
            orientation_noise_deg=0.2,
            dropouts=True,
            pops=True,
            timing_jitter_s=0.0005,
            invalid_orientation_probability=0.02,
            pause_schedule=[(1.0, 2.0)],
        )
        save_path = tmp_path / f"run{run}"
        source.start(str(save_path))
        for _ in range(400):
            source.get_data()
        source.stop()
        source.end()
        paths.append(save_path)

    for name in ("time", "vive_right_time", "manus_left_time"):
        first = np.load(paths[0] / f"{name}.npy")
        second = np.load(paths[1] / f"{name}.npy")
        assert first.tobytes() == second.tobytes()
    for name in ("left", "right"):
        first = np.load(paths[0] / f"{name}.npy", allow_pickle=True)
        second = np.load(paths[1] / f"{name}.npy", allow_pickle=True)
        assert first.shape == second.shape
        for left_frame, right_frame in zip(first, second):
            for key in left_frame:
                assert left_frame[key].tobytes() == right_frame[key].tobytes()


def test_different_seeds_produce_different_noise():
    first = make_source(motion="hold", position_noise_m=0.003, seed=1)
    second = make_source(motion="hold", position_noise_m=0.003, seed=2)
    first_positions = np.array(
        [first.get_data()["Right"]["wrist"][:3, 3] for _ in range(50)]
    )
    second_positions = np.array(
        [second.get_data()["Right"]["wrist"][:3, 3] for _ in range(50)]
    )
    assert not np.allclose(first_positions, second_positions)
    first.end()
    second.end()


def test_unimanual_right_reports_the_raw_left_manus_frame():
    source = make_source(hand_side="right")
    data = source.get_data()
    # In hand_side='right' the left hand is *not* re-parented onto a tracker.
    np.testing.assert_allclose(data["Left"]["wrist"], source._manus_frames["Left"]["wrist"])
    source.end()


def test_wall_clock_mode_publishes_from_a_background_thread():
    source = make_source(clock="wall", rate=200.0)
    deadline = time.monotonic() + 2.0
    data = source.get_data()
    while data["Right"] is None and time.monotonic() < deadline:
        time.sleep(0.005)
        data = source.get_data()
    assert data["Right"] is not None
    assert source.get_stats()["ticks"] > 1
    source.end()


# --------------------------------------------------------------------------- #
# Pseudo OpenArm controller
# --------------------------------------------------------------------------- #
def test_actuated_joint_table_matches_the_openarm_layout():
    assert len(ACTUATED_JOINT_NAMES) == 28
    assert len(set(ACTUATED_JOINT_NAMES)) == 28
    assert len(MIMIC_JOINTS) == 12
    for side in ("left", "right"):
        assert len(ARM_JOINT_NAMES[side]) == 7
        assert len(HAND_JOINT_NAMES[side]) == 6


def test_apply_mimic_expands_all_forty_joints_and_chains_the_thumb():
    values = actuated_to_dict(HOME_QPOS)
    values["right_hand_thumb_2_joint"] = 0.4
    values["right_hand_index_1_joint"] = 0.5
    expanded = apply_mimic(values)
    assert len(expanded) == 40
    assert expanded["right_hand_thumb_3_joint"] == pytest.approx(1.2953 * 0.4)
    assert expanded["right_hand_thumb_4_joint"] == pytest.approx(
        0.8962 * 1.2953 * 0.4
    )
    assert expanded["right_hand_index_2_joint"] == pytest.approx(1.1545 * 0.5)


def test_home_pose_forward_kinematics_matches_the_urdf_zero_pose():
    controller = PseudoOpenArmController(
        side="right", clock="virtual", initial_qpos=np.zeros(28)
    )
    np.testing.assert_allclose(
        controller.get_data()["position"][:3, 3], [0.0, -0.1535, 0.2620], atol=1.0e-5
    )
    left = PseudoOpenArmController(
        side="left",
        clock="virtual",
        initial_qpos=np.zeros(28),
        wrist_frame="left_hand_base_link",
    )
    np.testing.assert_allclose(
        left.get_data()["position"][:3, 3], [0.0, 0.1535, 0.2065], atol=1.0e-5
    )
    controller.end()
    left.end()


def test_controller_satisfies_the_robot_controller_contract(tmp_path):
    controller = PseudoOpenArmController(side="right", clock="virtual")
    for method in ("start", "stop", "end", "move", "get_data", "is_error"):
        assert callable(getattr(controller, method))

    data = controller.get_data()
    assert set(data) >= {"qpos", "position", "time"}
    assert data["qpos"].shape == (7,)
    assert data["position"].shape == (4, 4)
    assert isinstance(data["time"], float)
    # Not the identity: a real wrist pose in metres is the whole point.
    assert not np.allclose(data["position"], np.eye(4))
    assert np.linalg.norm(data["position"][:3, 3]) > 0.1
    assert controller.is_error() is False

    save_path = tmp_path / "arm"
    controller.start(str(save_path))
    for _ in range(20):
        controller.step()
    controller.stop()
    assert np.load(save_path / "time.npy").shape == (20,)
    assert np.load(save_path / "position.npy").shape == (20, 7)
    assert np.load(save_path / "full_position.npy").shape == (20, 28)
    assert np.load(save_path / "action.npy").shape == (20, 4, 4)
    controller.end()


def test_move_returns_immediately_and_only_writes_a_setpoint():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    before = controller.get_data()["qpos"].copy()
    target = controller.get_data()["position"].copy()
    target[:3, 3] += [0.05, 0.0, 0.05]
    controller.move(target)
    np.testing.assert_allclose(controller.get_data()["qpos"], before)
    for _ in range(300):
        controller.step()
    np.testing.assert_allclose(
        controller.get_data()["position"][:3, 3], target[:3, 3], atol=2.0e-3
    )
    controller.end()


def test_sensed_state_lags_the_command():
    controller = PseudoOpenArmController(
        side="right", clock="virtual", tracking_time_constant=0.20
    )
    command = controller.get_data()["qpos"].copy()
    command[0] += 0.5
    controller.move(command)
    lags = []
    for _ in range(10):
        controller.step()
        data = controller.get_data()
        lags.append(float(np.abs(data["command_qpos"] - data["qpos"]).max()))
    # Sensed q must trail the command, which is why IK has to integrate from the
    # previous *command* and not from the sensor.
    assert max(lags) > 1.0e-3
    for _ in range(500):
        controller.step()
    data = controller.get_data()
    assert float(np.abs(data["command_qpos"] - data["qpos"]).max()) < 1.0e-3
    controller.end()


def test_velocity_limiting_and_joint_limit_clamping_are_enforced_and_counted():
    controller = PseudoOpenArmController(side="right", clock="virtual", rate=100.0)
    huge = np.full(7, 10.0)
    controller.move(huge)
    previous = controller.get_data()["command_qpos"].copy()
    controller.step()
    step_delta = np.abs(controller.get_data()["command_qpos"] - previous)
    from paradex.io.robot_controller.pseudo_openarm import ACTUATED_VELOCITY

    arm_limits = ACTUATED_VELOCITY[controller.arm_slots] * controller.dt
    assert np.all(step_delta <= arm_limits + 1.0e-9)
    for _ in range(600):
        controller.step()
    command = controller.get_data()["command_qpos"]
    upper = ACTUATED_UPPER[controller.arm_slots]
    lower = ACTUATED_LOWER[controller.arm_slots]
    assert np.all(command <= upper + 1.0e-9)
    assert np.all(command >= lower - 1.0e-9)
    stats = controller.get_stats()
    assert stats["velocity_clamps"] > 0
    assert stats["joint_limit_clips"] > 0
    controller.end()


def test_move_rejects_unsupported_action_shapes():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    with pytest.raises(ValueError, match="accepts a"):
        controller.move(np.zeros(5))
    controller.end()


def test_injected_fault_trips_is_error():
    controller = PseudoOpenArmController(
        side="right", clock="virtual", rate=100.0, fault_after_s=0.05
    )
    assert controller.is_error() is False
    for _ in range(20):
        controller.step()
    assert controller.is_error() is True
    controller.end()


def test_nan_command_is_rejected_and_counted():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    command = controller.get_data()["qpos"].copy()
    command[2] = np.nan
    controller.move(command)
    controller.step()
    assert controller.get_stats()["nan_commands"] == 1
    assert np.all(np.isfinite(controller.get_data()["qpos"]))
    controller.end()


def test_nan_pose_command_is_rejected_without_poisoning_the_state():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    before = controller.get_data()["qpos"].copy()
    bad = np.eye(4)
    bad[0, 3] = np.nan
    controller.move(bad)
    controller.step()
    assert controller.get_stats()["nan_commands"] == 1
    assert np.all(np.isfinite(controller.get_data()["qpos"]))
    np.testing.assert_allclose(controller.get_data()["command_qpos"], before)
    controller.end()


def test_fake_joint_state_publisher_uses_a_scrambled_name_order():
    publisher = FakeJointStatePublisher()
    ordered = tuple(sorted(JOINT_STATE_NAME_ORDER))
    assert publisher.name_order != ordered
    assert set(publisher.name_order) == set(ordered)
    message = publisher.message(actuated_to_dict(HOME_QPOS))
    assert len(message.name) == 16
    assert len(message.position) == 16
    assert message.name[2] == "openarm_right_joint1"


def test_scrambled_joint_state_is_reordered_by_name_not_by_position():
    values = actuated_to_dict(HOME_QPOS)
    for index, name in enumerate(ARM_JOINT_NAMES["right"]):
        values[name] = 0.1 * (index + 1)
    message = FakeJointStatePublisher().message(values)

    reordered = reorder_joint_state(message, ARM_JOINT_NAMES["right"])
    np.testing.assert_allclose(reordered, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    # Positional indexing of the raw message would be wrong, which is the bug
    # this scrambled order exists to catch.
    assert not np.allclose(np.asarray(message.position[:7]), reordered)
    assert reorder_joint_state(message, ("nonexistent_joint",)) is None


def test_controller_ingests_a_scrambled_joint_state_by_name():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    values = actuated_to_dict(HOME_QPOS)
    for index, name in enumerate(ARM_JOINT_NAMES["right"]):
        values[name] = 0.05 * (index + 1)
    message = FakeJointStatePublisher(seed=11).message(values)

    assert controller.ingest_joint_state(message) is True
    np.testing.assert_allclose(
        controller.get_data()["qpos"], [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    )
    controller.end()


def test_controller_round_trips_its_own_published_joint_state():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    target = controller.get_data()["position"].copy()
    target[:3, 3] += [0.04, 0.02, 0.03]
    controller.move(target)
    for _ in range(120):
        controller.step()
    expected = controller.get_data()["qpos"].copy()
    assert controller.ingest_joint_state(controller.publish_joint_state()) is True
    np.testing.assert_allclose(controller.get_data()["qpos"], expected)
    controller.end()


def test_controller_wall_clock_mode_steps_from_a_background_thread():
    controller = PseudoOpenArmController(side="right", clock="wall", rate=200.0)
    target = controller.get_data()["position"].copy()
    target[:3, 3] += [0.03, 0.0, 0.03]
    controller.move(target)
    deadline = time.monotonic() + 3.0
    while controller.get_stats()["steps"] < 50 and time.monotonic() < deadline:
        time.sleep(0.01)
    data = controller.get_data()
    assert controller.get_stats()["steps"] >= 50
    assert np.all(np.isfinite(data["position"]))
    assert isinstance(data["time"], float)
    controller.end()
    assert controller.control_thread is not None
    assert not controller.control_thread.is_alive()


def test_stop_while_the_control_loop_is_running_does_not_crash(tmp_path):
    controller = PseudoOpenArmController(side="right", clock="wall", rate=500.0)
    save_path = tmp_path / "arm"
    controller.start(str(save_path))
    time.sleep(0.15)
    controller.stop()
    time.sleep(0.05)
    assert controller.is_error() is False
    assert np.load(save_path / "position.npy").shape[1] == 7
    controller.end()


def test_full_joint_values_apply_the_mimic_law_for_rendering():
    controller = PseudoOpenArmController(side="right", clock="virtual")
    controller.move_hand(np.array([1.0, 0.4, 1.0, 1.0, 1.0, 1.0]))
    for _ in range(200):
        controller.step()
    values = controller.full_joint_values()
    assert len(values) == 40
    assert values["right_hand_index_2_joint"] == pytest.approx(
        1.1545 * values["right_hand_index_1_joint"]
    )
    controller.end()


# --------------------------------------------------------------------------- #
# End-to-end glue
# --------------------------------------------------------------------------- #
def test_pseudo_source_drives_the_pseudo_controller_end_to_end(tmp_path):
    from tools.openarm.pseudo_signal_demo import inspire_f1_to_openarm_hand

    from paradex.dataset_acqusition import capture as capture_module

    source = make_source(motion="reach_and_grasp", period=6.0, hand_motion="auto")
    controller = PseudoOpenArmController(side="right", clock="virtual", rate=100.0)
    limiter = capture_module._PoseCommandLimiter(
        controller.get_data()["position"], 0.0
    )

    poses = []
    for _ in range(600):
        data = source.get_data()
        if data["Right"] is None or source.get_state() != 0:
            controller.step()
            continue
        filtered, _translation, _rotation = limiter.filter(
            data["Right"]["wrist"], data["time"]
        )
        if filtered is not None:
            controller.move(filtered)
        hand_action = inspire_f1(data["Right"], is_right=True)
        assert hand_action is not None
        controller.move_hand(inspire_f1_to_openarm_hand(hand_action))
        controller.step()
        poses.append(controller.get_data()["position"][:3, 3].copy())

    poses = np.asarray(poses)
    assert np.all(np.isfinite(poses))
    assert np.ptp(poses, axis=0).max() > 0.05
    assert controller.get_stats()["nan_commands"] == 0
    source.end()
    controller.end()


def test_inspire_f1_to_openarm_hand_stays_inside_the_joint_limits():
    from tools.openarm.pseudo_signal_demo import inspire_f1_to_openarm_hand

    from paradex.io.robot_controller.pseudo_openarm import HAND_JOINT_NAMES

    slots = [ACTUATED_JOINT_NAMES.index(name) for name in HAND_JOINT_NAMES["right"]]
    for raw in (
        np.array([900, 900, 900, 900, 1100, 600]),
        np.array([1740, 1740, 1740, 1740, 1350, 1800]),
        np.array([1300, 1200, 1500, 1000, 1200, 1400]),
    ):
        angles = inspire_f1_to_openarm_hand(raw)
        assert angles.shape == (6,)
        assert np.all(angles >= ACTUATED_LOWER[slots] - 1.0e-9)
        assert np.all(angles <= ACTUATED_UPPER[slots] + 1.0e-9)
