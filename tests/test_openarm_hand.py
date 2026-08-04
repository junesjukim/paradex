"""Tests for the MANUS -> Inspire RH56F1 mapping and the OpenArm hand controller."""

import os
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

from paradex.io.robot_controller.openarm_hand_controller import (
    DEFAULT_COMMAND_TOPIC_TEMPLATE,
    DEFAULT_JOINT_STATE_TOPIC_TEMPLATE,
    FakeRosBackend,
    OpenArmHandController,
)
from paradex.io.teleop.vive.receiver import manus_ergonomics_to_dict
from paradex.retargetor.openarm_hand import (
    ACTUATED_JOINTS,
    COMMAND_ORDER,
    JOINT_AXIS_SIGN,
    JOINT_LIMITS,
    LEGACY_XSENS_ORDER,
    MANUS_ERGONOMICS_VECTOR_NAMES,
    MAX_JOINT_VELOCITY,
    MIMIC_JOINTS,
    MODEL_JOINTS,
    HandMapConfig,
    calibrate_hand_config,
    clip_to_limits,
    command_from_q6,
    contract_rh56f1,
    default_config,
    default_config_path,
    ergonomics_to_dict,
    expand_rh56f1,
    limit_clip_mask,
    manus_to_rh56f1,
    mimic_residual,
    model_joint_names,
    OpenArmHandRetargetor,
    openarm_rh56f1,
    save_hand_config,
)

FINGERS = ("Index", "Middle", "Ring", "Pinky")
FLEXION_JOINTS = ("MCP", "PIP", "DIP")

# Full-scale operator readings (degrees) that should drive the hand to its limit.
CLOSED_FINGER_DEG = (176.7 - 19.0) / 3.0
CLOSED_THUMB_BEND_DEG = 53.6 - (-13.0)
CLOSED_THUMB_SPREAD_DEG = 165.0 - 90.0


def make_ergonomics(finger_deg=0.0, thumb_bend_deg=0.0, thumb_spread_deg=0.0,
                    only_fingers=None):
    """A name -> degrees dict shaped exactly like the receiver's output."""
    values = {}
    for finger in FINGERS:
        deg = finger_deg
        if only_fingers is not None and finger not in only_fingers:
            deg = 0.0
        for joint in FLEXION_JOINTS:
            values[f"{finger}{joint}Stretch"] = float(deg)
    values["ThumbMCPStretch"] = float(thumb_bend_deg)
    values["ThumbMCPSpread"] = float(thumb_spread_deg)
    return values


def open_hand():
    return make_ergonomics()


def closed_hand():
    return make_ergonomics(
        finger_deg=CLOSED_FINGER_DEG,
        thumb_bend_deg=CLOSED_THUMB_BEND_DEG,
        thumb_spread_deg=CLOSED_THUMB_SPREAD_DEG,
    )


# --------------------------------------------------------------------------
# Input schema: what the receiver actually emits
# --------------------------------------------------------------------------


def test_documented_schema_matches_what_the_receiver_emits():
    """The receiver emits a name -> float (degrees) dict, not an array."""
    message_ergonomics = []
    for finger in FINGERS:
        for joint in FLEXION_JOINTS:
            message_ergonomics.append(
                SimpleNamespace(type=f"{finger}{joint}Stretch", value=12.5)
            )
    message_ergonomics.append(SimpleNamespace(type="ThumbMCPStretch", value=3.0))
    message_ergonomics.append(SimpleNamespace(type="ThumbMCPSpread", value=4.0))
    # Non-finite readings are dropped by the receiver.
    message_ergonomics.append(SimpleNamespace(type="IndexMCPSpread", value=float("nan")))

    emitted = manus_ergonomics_to_dict(message_ergonomics)

    assert isinstance(emitted, dict)
    assert all(isinstance(key, str) for key in emitted)
    assert all(isinstance(value, float) for value in emitted.values())
    assert "IndexMCPSpread" not in emitted
    assert emitted["IndexMCPStretch"] == pytest.approx(12.5)

    # Every source our default config reads must exist in that vocabulary.
    for side in ("left", "right"):
        for name in ACTUATED_JOINTS:
            for source in default_config(side).joints[name].source:
                assert source in emitted, f"{source} missing from receiver output"

    # And the mapping consumes the receiver's dict unchanged.
    q6 = manus_to_rh56f1(emitted, side="right")
    assert q6.shape == (len(ACTUATED_JOINTS),)
    assert np.all(np.isfinite(q6))


def test_degrees_not_radians():
    """A 90 deg reading must not be read as 90 rad: it stays inside the limits."""
    values = make_ergonomics(finger_deg=90.0, thumb_bend_deg=45.0, thumb_spread_deg=45.0)
    q6 = manus_to_rh56f1(values, side="right")
    # 90 deg of finger flexion is beyond full scale, so index_1 saturates; if the
    # units were radians the thumb spread would saturate too, which it must not.
    assert q6[0] < JOINT_LIMITS["thumb_1"][1] * 0.9
    assert q6[0] > 0.5


def test_optional_raw_twenty_vector_is_accepted():
    assert len(MANUS_ERGONOMICS_VECTOR_NAMES) == 20
    vector = np.zeros(20, dtype=np.float64)
    named = dict.fromkeys(MANUS_ERGONOMICS_VECTOR_NAMES, 0.0)
    for index, name in enumerate(MANUS_ERGONOMICS_VECTOR_NAMES):
        if name.endswith("Stretch") or name == "ThumbMCPSpread":
            vector[index] = 20.0
            named[name] = 20.0
    np.testing.assert_allclose(
        manus_to_rh56f1(vector, side="left"),
        manus_to_rh56f1(named, side="left"),
    )
    with pytest.raises(ValueError):
        ergonomics_to_dict(np.zeros(19))


def test_manus_pinky_drives_the_robot_little_finger():
    values = make_ergonomics(finger_deg=CLOSED_FINGER_DEG, only_fingers=("Pinky",))
    q6 = manus_to_rh56f1(values, side="right")
    little = ACTUATED_JOINTS.index("little_1")
    assert q6[little] > 1.0
    for name in ("index_1", "middle_1", "ring_1"):
        assert q6[ACTUATED_JOINTS.index(name)] < 0.05


# --------------------------------------------------------------------------
# Mapping behaviour
# --------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["left", "right"])
def test_open_hand_is_near_zero(side):
    config = default_config(side)
    q6, status = manus_to_rh56f1(
        open_hand(), side=side, config=config, return_status=True
    )
    # The margin applies to the upper bound only, so the fully-open pose is
    # exactly 0 and must NOT be reported as saturated.
    np.testing.assert_allclose(q6, np.zeros(len(ACTUATED_JOINTS)), atol=1e-12)
    assert status["ok"]
    assert status["clipped"] == ()


@pytest.mark.parametrize("side", ["left", "right"])
def test_closed_hand_reaches_the_limits(side):
    config = default_config(side)
    q6 = manus_to_rh56f1(closed_hand(), side=side, config=config)
    for index, name in enumerate(ACTUATED_JOINTS):
        upper = JOINT_LIMITS[name][1] - config.joint_limit_margin
        assert q6[index] == pytest.approx(upper, abs=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_every_output_is_inside_the_limits_with_margin(side):
    config = default_config(side)
    rng = np.random.default_rng(0)
    for _ in range(50):
        values = make_ergonomics(
            finger_deg=float(rng.uniform(-40.0, 200.0)),
            thumb_bend_deg=float(rng.uniform(-40.0, 200.0)),
            thumb_spread_deg=float(rng.uniform(-40.0, 200.0)),
        )
        q6 = manus_to_rh56f1(values, side=side, config=config)
        assert np.all(np.isfinite(q6))
        for index, name in enumerate(ACTUATED_JOINTS):
            lower, upper = JOINT_LIMITS[name]
            assert q6[index] >= lower - 1e-12
            assert q6[index] <= upper - config.joint_limit_margin + 1e-12


def test_clip_mask_only_reports_genuine_saturation():
    """A resting hand must not report every joint as clipped."""
    config = default_config("right")
    np.testing.assert_array_equal(
        limit_clip_mask(np.zeros(len(ACTUATED_JOINTS)), config),
        np.zeros(len(ACTUATED_JOINTS), dtype=bool),
    )
    over = np.array([JOINT_LIMITS[name][1] + 1.0 for name in ACTUATED_JOINTS])
    assert limit_clip_mask(over, config).all()
    under = np.full(len(ACTUATED_JOINTS), -1.0)
    assert limit_clip_mask(under, config).all()
    # And a whole open->fist->open sweep saturates only where it really does.
    flagged = 0
    frames = 0
    for alpha in np.linspace(0.0, 1.0, 40):
        values = make_ergonomics(
            finger_deg=CLOSED_FINGER_DEG * alpha,
            thumb_bend_deg=CLOSED_THUMB_BEND_DEG * alpha,
            thumb_spread_deg=CLOSED_THUMB_SPREAD_DEG * alpha,
        )
        _, status = manus_to_rh56f1(
            values, side="right", config=config, return_status=True
        )
        flagged += len(status["clipped"])
        frames += len(ACTUATED_JOINTS)
    assert flagged < 0.25 * frames, f"{flagged}/{frames} joint-frames flagged"


def test_left_and_right_are_mirrored_by_the_urdf_axis_signs():
    # Same operator pose -> same command magnitude on both hands ...
    values = make_ergonomics(finger_deg=30.0, thumb_bend_deg=20.0, thumb_spread_deg=25.0)
    np.testing.assert_allclose(
        manus_to_rh56f1(values, side="left"),
        manus_to_rh56f1(values, side="right"),
    )
    # ... and the mirroring lives in the axis signs of the thumb joints.
    for name in ("thumb_1", "thumb_2", "thumb_3", "thumb_4"):
        assert JOINT_AXIS_SIGN["left"][name] == -JOINT_AXIS_SIGN["right"][name]
    for finger in ("index", "middle", "ring", "little"):
        for suffix in ("1", "2"):
            name = f"{finger}_{suffix}"
            assert JOINT_AXIS_SIGN["left"][name] == JOINT_AXIS_SIGN["right"][name]


def test_direction_flip_reverses_a_joint():
    config = default_config("right")
    config.joints["index_1"].direction = -1.0
    config.joints["index_1"].offset = CLOSED_FINGER_DEG
    q6_open = manus_to_rh56f1(open_hand(), side="right", config=config)
    q6_closed = manus_to_rh56f1(closed_hand(), side="right", config=config)
    index = ACTUATED_JOINTS.index("index_1")
    assert q6_open[index] > q6_closed[index]


def test_scale_controls_saturation():
    slow = default_config("right")
    slow.joints["middle_1"].scale *= 0.5
    half = manus_to_rh56f1(closed_hand(), side="right", config=slow)
    full = manus_to_rh56f1(closed_hand(), side="right", config=default_config("right"))
    index = ACTUATED_JOINTS.index("middle_1")
    assert half[index] < full[index]


def test_combine_weights_absorb_the_mcp_pip_dip_triple():
    config = default_config("right")
    weights = config.joints["index_1"].weights
    assert len(weights) == 3
    assert sum(weights) == pytest.approx(1.0)
    only_mcp = make_ergonomics()
    only_mcp["IndexMCPStretch"] = 90.0
    only_dip = make_ergonomics()
    only_dip["IndexDIPStretch"] = 90.0
    index = ACTUATED_JOINTS.index("index_1")
    mcp_out = manus_to_rh56f1(only_mcp, side="right", config=config)[index]
    dip_out = manus_to_rh56f1(only_dip, side="right", config=config)[index]
    assert mcp_out > dip_out  # MCP weighs 0.4, DIP weighs 0.2


# --------------------------------------------------------------------------
# Mimic expansion
# --------------------------------------------------------------------------


def test_expand_resolves_the_chained_thumb_four_mimic():
    q6 = np.zeros(6)
    q6[ACTUATED_JOINTS.index("thumb_2")] = 0.4
    q12 = expand_rh56f1(q6)
    assert q12.shape == (12,)
    thumb_2 = q12[MODEL_JOINTS.index("thumb_2")]
    thumb_3 = q12[MODEL_JOINTS.index("thumb_3")]
    thumb_4 = q12[MODEL_JOINTS.index("thumb_4")]
    assert thumb_2 == pytest.approx(0.4)
    assert thumb_3 == pytest.approx(0.4 * 1.2953)
    # The classic bug leaves thumb_4 at exactly 0 because thumb_3 was still 0.
    assert thumb_4 != 0.0
    assert thumb_4 == pytest.approx(0.4 * 1.2953 * 0.8962)


def test_expand_matches_the_full_mimic_law():
    q6 = np.array([0.3, 0.2, 0.7, 0.8, 0.9, 1.0])
    q12 = expand_rh56f1(q6)
    for name, (parent, ratio) in MIMIC_JOINTS.items():
        assert q12[MODEL_JOINTS.index(name)] == pytest.approx(
            ratio * q12[MODEL_JOINTS.index(parent)]
        )
    residual = mimic_residual(q12)
    for values in residual.values():
        np.testing.assert_allclose(values, 0.0, atol=1e-12)


def test_expand_and_contract_round_trip():
    q6 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    np.testing.assert_allclose(contract_rh56f1(expand_rh56f1(q6)), q6)
    batch = np.stack([q6, q6 * 0.5])
    assert expand_rh56f1(batch).shape == (2, 12)
    np.testing.assert_allclose(contract_rh56f1(expand_rh56f1(batch)), batch)


def test_model_joint_names_follow_the_urdf():
    assert model_joint_names("left")[0] == "left_hand_thumb_1_joint"
    assert model_joint_names("right")[-1] == "right_hand_little_2_joint"
    assert len(model_joint_names("right")) == 12


# --------------------------------------------------------------------------
# Graceful degradation
# --------------------------------------------------------------------------


def _drop_one_source():
    values = make_ergonomics()
    del values["IndexPIPStretch"]
    return values


@pytest.mark.parametrize(
    "bad",
    [None, {}, _drop_one_source()],
    ids=["none", "empty", "missing_source"],
)
def test_missing_ergonomics_degrades_without_nan(bad):
    previous = np.array([0.5, 0.2, 0.6, 0.6, 0.6, 0.6])
    q6, status = manus_to_rh56f1(
        bad, side="right", previous=previous, return_status=True
    )
    assert np.all(np.isfinite(q6))
    assert not status["ok"]
    np.testing.assert_allclose(q6, previous)


def test_non_finite_ergonomics_degrades_without_nan():
    values = make_ergonomics(finger_deg=30.0)
    values["MiddlePIPStretch"] = float("nan")
    q6, status = manus_to_rh56f1(values, side="right", return_status=True)
    assert np.all(np.isfinite(q6))
    assert not status["ok"]
    assert "MiddlePIPStretch" in status["missing"]


def test_renormalize_policy_survives_a_missing_source():
    config = default_config("right")
    config.missing_source_policy = "renormalize"
    values = make_ergonomics(finger_deg=CLOSED_FINGER_DEG)
    del values["IndexDIPStretch"]
    q6, status = manus_to_rh56f1(values, side="right", config=config, return_status=True)
    assert status["ok"]
    assert np.all(np.isfinite(q6))
    index = ACTUATED_JOINTS.index("index_1")
    assert q6[index] == pytest.approx(
        JOINT_LIMITS["index_1"][1] - config.joint_limit_margin, abs=1e-6
    )


def test_retargetor_holds_the_last_good_command():
    retargetor = OpenArmHandRetargetor(side="right")
    good = retargetor(ergonomics=make_ergonomics(finger_deg=40.0))
    assert not retargetor.degraded
    held = retargetor(ergonomics=None)
    assert retargetor.degraded
    np.testing.assert_allclose(held, good)
    assert np.all(np.isfinite(retargetor.get_qpos()))


def test_stateless_entry_point_falls_back_to_rest_pose():
    q6 = openarm_rh56f1(None, is_right=False, ergonomics=None)
    config = default_config("left")
    np.testing.assert_allclose(q6, config.rest_pose_array())
    assert np.all(np.isfinite(q6))


# --------------------------------------------------------------------------
# Config plumbing
# --------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["left", "right"])
def test_shipped_yaml_matches_the_defaults(side):
    path = default_config_path(side)
    assert os.path.exists(path), f"missing shipped config {path}"
    assert HandMapConfig.load(path).to_dict() == default_config(side).to_dict()


def test_config_round_trips_through_yaml():
    config = default_config("left")
    config.joints["ring_1"].scale = 0.0123
    config.joint_limit_margin = 0.05
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "hand.yaml")
        save_hand_config(config, path)
        reloaded = HandMapConfig.load(path)
    assert reloaded.to_dict() == config.to_dict()
    assert reloaded.joints["ring_1"].scale == pytest.approx(0.0123)


def test_config_rejects_bad_input():
    with pytest.raises(ValueError):
        HandMapConfig.from_dict({"side": "right", "joints": {}})
    with pytest.raises(ValueError):
        default_config("middle")


def test_yaml_limits_may_only_tighten_the_urdf_limits():
    """`upper` is the knob the tuning guide tells operators to edit."""
    data = default_config("right").to_dict()
    data["joints"]["thumb_2"]["upper"] = 5.0  # URDF max is 0.474555024
    config = HandMapConfig.from_dict(data)
    assert config.joints["thumb_2"].upper == pytest.approx(JOINT_LIMITS["thumb_2"][1])
    q6 = manus_to_rh56f1(closed_hand(), side="right", config=config)
    assert q6[ACTUATED_JOINTS.index("thumb_2")] <= JOINT_LIMITS["thumb_2"][1]

    data = default_config("right").to_dict()
    data["joints"]["index_1"]["lower"] = -3.0
    assert HandMapConfig.from_dict(data).joints["index_1"].lower == pytest.approx(0.0)

    # Tightening still works -- that is the documented free-space teleop knob.
    data = default_config("right").to_dict()
    data["joints"]["thumb_2"]["upper"] = 0.16
    assert HandMapConfig.from_dict(data).joints["thumb_2"].upper == pytest.approx(0.16)

    # A range entirely outside the URDF limits is an error, not a silent clamp.
    data = default_config("right").to_dict()
    data["joints"]["thumb_2"]["lower"] = 2.0
    data["joints"]["thumb_2"]["upper"] = 3.0
    with pytest.raises(ValueError, match="does not overlap"):
        HandMapConfig.from_dict(data)


def test_config_rejects_unknown_joint_keys():
    data = default_config("right").to_dict()
    data["joints"]["pinky_1"] = data["joints"]["little_1"]
    with pytest.raises(ValueError, match="unknown joint"):
        HandMapConfig.from_dict(data)


def test_config_rejects_a_margin_that_collapses_a_joint():
    data = default_config("right").to_dict()
    data["joint_limit_margin"] = 1.0  # thumb_2's whole range is 0.4746
    with pytest.raises(ValueError, match="collapses the range"):
        HandMapConfig.from_dict(data)


def test_config_rejects_non_finite_rest_pose():
    data = default_config("right").to_dict()
    data["rest_pose"] = [float("nan")] * len(ACTUATED_JOINTS)
    with pytest.raises(ValueError, match="rest_pose must be finite"):
        HandMapConfig.from_dict(data)


def test_non_finite_previous_cannot_poison_the_output():
    q6 = manus_to_rh56f1(
        None, side="right", previous=np.full(len(ACTUATED_JOINTS), np.nan)
    )
    assert np.all(np.isfinite(q6))
    np.testing.assert_allclose(q6, default_config("right").rest_pose_array())


def test_clip_to_limits_is_nan_safe():
    config = default_config("right")
    out = clip_to_limits(np.full(len(ACTUATED_JOINTS), np.nan), config)
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------
# Calibration helper
# --------------------------------------------------------------------------


def _synthesise_records(offsets, spans, count=5, noise=0.0, seed=0):
    """Open/closed ergonomics recordings for known offset/span per finger."""
    rng = np.random.default_rng(seed)
    open_records = []
    closed_records = []
    for _ in range(count):
        record_open = {}
        record_closed = {}
        for finger in FINGERS:
            for joint in FLEXION_JOINTS:
                key = f"{finger}{joint}Stretch"
                record_open[key] = offsets[finger] + rng.normal(0.0, noise)
                record_closed[key] = (
                    offsets[finger] + spans[finger] + rng.normal(0.0, noise)
                )
        record_open["ThumbMCPStretch"] = offsets["ThumbBend"]
        record_closed["ThumbMCPStretch"] = offsets["ThumbBend"] + spans["ThumbBend"]
        record_open["ThumbMCPSpread"] = offsets["ThumbSpread"]
        record_closed["ThumbMCPSpread"] = offsets["ThumbSpread"] + spans["ThumbSpread"]
        open_records.append(record_open)
        closed_records.append(record_closed)
    return open_records, closed_records


def test_calibration_recovers_known_offset_and_scale():
    offsets = {"Index": 5.0, "Middle": 7.0, "Ring": 3.0, "Pinky": 9.0,
               "ThumbBend": 2.0, "ThumbSpread": 11.0}
    spans = {"Index": 60.0, "Middle": 55.0, "Ring": 50.0, "Pinky": 45.0,
             "ThumbBend": 30.0, "ThumbSpread": 70.0}
    open_records, closed_records = _synthesise_records(offsets, spans)

    calibrated, report = calibrate_hand_config(open_records, closed_records, side="right")

    finger_offset = {"index_1": "Index", "middle_1": "Middle",
                     "ring_1": "Ring", "little_1": "Pinky",
                     "thumb_2": "ThumbBend", "thumb_1": "ThumbSpread"}
    margin = calibrated.joint_limit_margin
    for joint_name_, key in finger_offset.items():
        joint = calibrated.joints[joint_name_]
        usable = JOINT_LIMITS[joint_name_][1] - margin
        assert joint.offset == pytest.approx(offsets[key])
        assert joint.scale == pytest.approx(usable / spans[key])
        assert joint.direction == pytest.approx(1.0)
        assert not report[joint_name_]["skipped"]

    # The calibration maps the recordings onto the whole usable range, with
    # neither a dead zone at the closed end nor a permanently saturated frame.
    q_open, open_status = manus_to_rh56f1(
        open_records[0], side="right", config=calibrated, return_status=True
    )
    q_closed, closed_status = manus_to_rh56f1(
        closed_records[0], side="right", config=calibrated, return_status=True
    )
    assert open_status["clipped"] == ()
    assert closed_status["clipped"] == ()
    for index, name in enumerate(ACTUATED_JOINTS):
        assert q_open[index] == pytest.approx(0.0, abs=1e-6)
        assert q_closed[index] == pytest.approx(
            JOINT_LIMITS[name][1] - margin, abs=1e-6
        )


def test_calibration_detects_an_inverted_operator_signal():
    offsets = {"Index": 5.0, "Middle": 7.0, "Ring": 3.0, "Pinky": 9.0,
               "ThumbBend": 2.0, "ThumbSpread": 11.0}
    spans = {key: -40.0 for key in offsets}
    open_records, closed_records = _synthesise_records(offsets, spans)
    calibrated, _ = calibrate_hand_config(open_records, closed_records, side="left")
    for name in ACTUATED_JOINTS:
        assert calibrated.joints[name].direction == pytest.approx(-1.0)
    q_closed = manus_to_rh56f1(closed_records[0], side="left", config=calibrated)
    for index, name in enumerate(ACTUATED_JOINTS):
        assert q_closed[index] == pytest.approx(
            JOINT_LIMITS[name][1] - calibrated.joint_limit_margin, abs=1e-6
        )


def test_calibration_skips_a_dead_channel():
    offsets = {"Index": 5.0, "Middle": 7.0, "Ring": 3.0, "Pinky": 9.0,
               "ThumbBend": 2.0, "ThumbSpread": 11.0}
    spans = {"Index": 60.0, "Middle": 55.0, "Ring": 50.0, "Pinky": 0.0,
             "ThumbBend": 30.0, "ThumbSpread": 70.0}
    open_records, closed_records = _synthesise_records(offsets, spans)
    base = default_config("right")
    calibrated, report = calibrate_hand_config(
        open_records, closed_records, side="right", config=base
    )
    assert report["little_1"]["skipped"]
    assert calibrated.joints["little_1"].scale == pytest.approx(
        base.joints["little_1"].scale
    )


def test_calibration_needs_samples():
    with pytest.raises(ValueError):
        calibrate_hand_config([], [], side="right")


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------


def make_controller(hand_side="both", **kwargs):
    backend = FakeRosBackend()
    controller = OpenArmHandController(
        hand_side=hand_side, backend=backend, auto_start=False, **kwargs
    )
    controller.connect()
    controller.exit_event.set()  # stop the daemon; tests drive publish_once()
    if controller.publish_thread is not None:
        controller.publish_thread.join(timeout=2.0)
    return controller, backend


def test_controller_publishes_thumb_first_ordering():
    controller, backend = make_controller("right")
    try:
        q6 = np.array([0.9, 0.3, 0.11, 0.22, 0.33, 0.44])  # canonical order
        controller.move(q6)
        controller.publish_once(dt=10.0)  # generous dt: no velocity clamping
        topic = DEFAULT_COMMAND_TOPIC_TEMPLATE.format(side="right")
        assert topic == "/right_hand/position_controller/commands"
        message = backend.last_message(topic)
        assert message is not None
        assert COMMAND_ORDER == (
            "thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1"
        )
        np.testing.assert_allclose(message.data, q6)
    finally:
        controller.end()


def test_controller_accepts_the_legacy_input_ordering():
    controller, backend = make_controller("left", input_order=LEGACY_XSENS_ORDER)
    try:
        # legacy order is [little, ring, middle, index, thumb_1, thumb_2]
        legacy = np.array([0.44, 0.33, 0.22, 0.11, 0.9, 0.3])
        controller.move(legacy)
        controller.publish_once(dt=10.0)
        message = backend.last_message(
            DEFAULT_COMMAND_TOPIC_TEMPLATE.format(side="left")
        )
        np.testing.assert_allclose(
            message.data, [0.9, 0.3, 0.11, 0.22, 0.33, 0.44]
        )
    finally:
        controller.end()


def test_controller_topics_are_configurable():
    controller, backend = make_controller(
        "right",
        command_topic_template="/{side}/position_controller/commands",
        joint_state_topic_template="/{side}/joint_states",
    )
    try:
        controller.move(np.zeros(6))
        controller.publish_once(dt=10.0)
        assert "/right/position_controller/commands" in backend.published
    finally:
        controller.end()


@pytest.mark.parametrize("input_order", [COMMAND_ORDER, LEGACY_XSENS_ORDER])
def test_controller_accepts_a_twelve_vector(input_order):
    """A 12-vector is always in MODEL_JOINTS order, whatever input_order says."""
    controller, backend = make_controller("right", input_order=input_order)
    try:
        q6 = np.array([0.5, 0.2, 0.3, 0.4, 0.5, 0.6])
        controller.move(expand_rh56f1(q6))
        controller.publish_once(dt=10.0)
        message = backend.last_message(
            DEFAULT_COMMAND_TOPIC_TEMPLATE.format(side="right")
        )
        np.testing.assert_allclose(message.data, q6)
    finally:
        controller.end()


def test_controller_rate_limits_to_the_joint_velocity_limit():
    controller, backend = make_controller("right")
    try:
        controller.move(np.full(6, 1.0))
        controller.publish_once(dt=0.02)
        message = backend.last_message(
            DEFAULT_COMMAND_TOPIC_TEMPLATE.format(side="right")
        )
        step = MAX_JOINT_VELOCITY * 0.02
        np.testing.assert_allclose(message.data, np.full(6, step), atol=1e-12)
        assert controller.velocity_clamp_count == 6
    finally:
        controller.end()


def test_max_joint_velocity_is_the_conservative_of_the_two_urdfs():
    """Bundle URDF says velocity=3, in-repo openarm_rh56f1.urdf says 2."""
    assert MAX_JOINT_VELOCITY == 2.0


def test_controller_rejects_a_non_positive_velocity_limit():
    # A negative limit inverts np.clip's bounds and steps away from the target.
    for bad in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_joint_velocity"):
            OpenArmHandController(
                hand_side="right",
                backend=FakeRosBackend(),
                auto_start=False,
                max_joint_velocity=bad,
            )


def test_controller_never_publishes_outside_the_joint_limits():
    """move() is public; nothing downstream of it clips, so publish_once must."""
    controller, backend = make_controller("right")
    try:
        over = np.array([JOINT_LIMITS[name][1] + 5.0 for name in COMMAND_ORDER])
        controller.move(over)
        topic = DEFAULT_COMMAND_TOPIC_TEMPLATE.format(side="right")
        for _ in range(200):
            controller.publish_once(dt=0.05)
            data = backend.last_message(topic).data
            for index, name in enumerate(COMMAND_ORDER):
                lower, upper = JOINT_LIMITS[name]
                assert lower - 1e-12 <= data[index] <= upper + 1e-12
        # It should settle exactly on the upper limits, not overshoot them.
        np.testing.assert_allclose(
            backend.last_message(topic).data,
            [JOINT_LIMITS[name][1] for name in COMMAND_ORDER],
        )
        assert controller.limit_clamp_count > 0

        controller.move(np.array([-3.0] * 6))
        for _ in range(200):
            controller.publish_once(dt=0.05)
        np.testing.assert_allclose(
            backend.last_message(topic).data,
            [JOINT_LIMITS[name][0] for name in COMMAND_ORDER],
        )
    finally:
        controller.end()


def test_controller_reorders_joint_states_by_name():
    controller, backend = make_controller("right")
    try:
        names = list(model_joint_names("right"))
        positions = [0.01 * (index + 1) for index in range(len(names))]
        shuffled = list(zip(names, positions))
        shuffled.reverse()
        shuffled.insert(0, ("openarm_right_joint1", 9.9))  # a foreign joint
        backend.feed_joint_state(
            DEFAULT_JOINT_STATE_TOPIC_TEMPLATE.format(side="right"),
            [item[0] for item in shuffled],
            [item[1] for item in shuffled],
        )
        data = controller.get_data("right")
        np.testing.assert_allclose(data["qpos"], positions)
        assert data["time"] is not None
    finally:
        controller.end()


def test_controller_move_rejects_non_finite():
    controller, _ = make_controller("right")
    try:
        with pytest.raises(ValueError):
            controller.move(np.full(6, np.nan))
        with pytest.raises(ValueError):
            controller.move(np.zeros(5))
    finally:
        controller.end()


def test_controller_rejects_a_two_row_action_on_a_single_hand():
    """A (2, 6) must never be flattened into a 12-joint model command."""
    controller, _ = make_controller("right")
    try:
        with pytest.raises(ValueError, match="one row per hand"):
            controller.move(np.zeros((2, 6)))
        with pytest.raises(ValueError):
            controller.move(np.zeros((2, 2, 6)))
    finally:
        controller.end()


def test_controller_rejects_an_ambiguous_flat_twelve_vector_on_both():
    """np.concatenate([left6, right6]) must not be read as one model pose."""
    controller, backend = make_controller("both")
    try:
        left = np.array([0.1, 0.02, 0.03, 0.04, 0.05, 0.06])
        right = np.array([0.6, 0.05, 0.04, 0.03, 0.02, 0.01])
        with pytest.raises(ValueError, match="ambiguous"):
            controller.move(np.concatenate([left, right]))
        # Nothing may have been published from the rejected call.
        controller.publish_once(dt=10.0)
        np.testing.assert_allclose(
            backend.last_message("/left_hand/position_controller/commands").data,
            np.zeros(6),
        )
        # The unambiguous forms still work.
        controller.move(np.stack([left, right]))
        controller.publish_once(dt=10.0)
        np.testing.assert_allclose(
            backend.last_message("/left_hand/position_controller/commands").data, left
        )
        controller.move(expand_rh56f1(right), side="right")
        controller.publish_once(dt=10.0)
        np.testing.assert_allclose(
            backend.last_message("/right_hand/position_controller/commands").data,
            right,
        )
    finally:
        controller.end()


def test_get_data_time_advances_without_joint_states():
    """A watchdog must not see a permanently stale device while we command it."""
    controller, _ = make_controller("right")
    try:
        controller.move(np.zeros(6))
        controller.publish_once(dt=0.02)
        first = controller.get_data("right")
        time.sleep(0.02)
        controller.publish_once(dt=0.02)
        second = controller.get_data("right")
        assert second["time"] > first["time"]
        assert second["command_time"] == second["time"]
        assert second["state_time"] is None
    finally:
        controller.end()


def test_controller_can_reconnect_after_end():
    backend = FakeRosBackend()
    controller = OpenArmHandController(
        hand_side="right", backend=backend, auto_start=False
    )
    controller.connect()
    controller.end()
    assert controller.exit_event.is_set()
    controller.connect()
    try:
        assert not controller.exit_event.is_set()
        assert controller.publish_thread is not None
        assert controller.publish_thread.is_alive()
    finally:
        controller.end()


def test_controller_drives_both_hands_independently():
    controller, backend = make_controller("both")
    try:
        left = np.array([0.1, 0.02, 0.03, 0.04, 0.05, 0.06])
        right = np.array([0.6, 0.05, 0.04, 0.03, 0.02, 0.01])
        controller.move(np.stack([left, right]))
        controller.publish_once(dt=10.0)
        np.testing.assert_allclose(
            backend.last_message("/left_hand/position_controller/commands").data, left
        )
        np.testing.assert_allclose(
            backend.last_message("/right_hand/position_controller/commands").data, right
        )
    finally:
        controller.end()


def test_controller_logs_and_saves_npy():
    controller, backend = make_controller("right")
    try:
        with tempfile.TemporaryDirectory() as directory:
            controller.start(directory)
            controller.move(np.full(6, 0.2))
            controller.publish_once(dt=10.0)
            backend.feed_joint_state(
                DEFAULT_JOINT_STATE_TOPIC_TEMPLATE.format(side="right"),
                list(model_joint_names("right")),
                [0.05] * 12,
            )
            controller.stop()
            command = np.load(os.path.join(directory, "right_command.npy"))
            qpos = np.load(os.path.join(directory, "right_qpos.npy"))
            assert command.shape == (1, 6)
            assert qpos.shape == (1, 12)
    finally:
        controller.end()


def test_controller_contract_and_shutdown():
    controller, backend = make_controller("both")
    assert not controller.is_error()
    for method in ("start", "stop", "end", "move", "get_data", "is_error"):
        assert callable(getattr(controller, method))
    controller.end()
    assert backend.shutdown_called


def test_controller_rejects_bad_hand_side():
    with pytest.raises(ValueError):
        OpenArmHandController(hand_side="middle", backend=FakeRosBackend(),
                              auto_start=False)


def test_command_from_q6_validates_orders():
    q6 = np.arange(6, dtype=np.float64)
    np.testing.assert_allclose(command_from_q6(q6), q6)
    with pytest.raises(ValueError):
        command_from_q6(q6, input_order=("a", "b", "c", "d", "e", "f"))
