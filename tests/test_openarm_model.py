"""Contract tests for the vendored OpenArm v10 asset and paradex.robot.openarm.model."""

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from paradex.robot.openarm import model as m
from paradex.robot.utils import get_robot_urdf_path


# --------------------------------------------------------------------------- #
# (a) vendored asset integrity
# --------------------------------------------------------------------------- #

KEPT_URDFS = ["v10_complete_mujoco.urdf", "v10_complete_relative.urdf"]


def _urdf_paths():
    robot_dir = os.path.join(m.ASSET_DIR, "urdf", "robot")
    return [os.path.join(robot_dir, name) for name in KEPT_URDFS]


def test_asset_dir_exists():
    assert os.path.isdir(m.ASSET_DIR), m.ASSET_DIR
    assert os.path.isfile(m.URDF_PATH)
    assert os.path.isfile(m.URDF_PATH_PLAIN)


@pytest.mark.parametrize("urdf_path", _urdf_paths(), ids=KEPT_URDFS)
def test_every_referenced_mesh_exists(urdf_path):
    """Every mesh path of every kept URDF must resolve to a file on disk."""
    root = ET.parse(urdf_path).getroot()
    base = os.path.dirname(urdf_path)
    filenames = sorted({mesh.get("filename") for mesh in root.iter("mesh")})
    assert filenames, "URDF references no meshes at all"
    missing = []
    for filename in filenames:
        assert not filename.startswith("package://"), (
            f"{os.path.basename(urdf_path)} still uses a package:// path: {filename}"
        )
        assert not os.path.isabs(filename), f"absolute mesh path: {filename}"
        if not os.path.isfile(os.path.normpath(os.path.join(base, filename))):
            missing.append(filename)
    assert missing == [], f"{os.path.basename(urdf_path)} references missing meshes: {missing}"


@pytest.mark.parametrize("urdf_path", _urdf_paths(), ids=KEPT_URDFS)
def test_vendored_asset_is_stl_only(urdf_path):
    """The .dae files were dropped; nothing may still reference them."""
    root = ET.parse(urdf_path).getroot()
    dae = [f for f in {mesh.get("filename") for mesh in root.iter("mesh")} if f.lower().endswith(".dae")]
    assert dae == [], f"COLLADA references survive in {os.path.basename(urdf_path)}: {dae}"


def test_no_dae_anywhere_in_asset():
    found = []
    for root_dir, _, files in os.walk(m.ASSET_DIR):
        found += [f for f in files if f.lower().endswith(".dae")]
    assert found == [], f"unexpected COLLADA files vendored: {found}"


def test_xacro_sources_are_present_and_stl_only():
    """The model must stay regenerable, and regeneration must not need .dae."""
    urdf_dir = os.path.join(m.ASSET_DIR, "urdf")
    for sub in ("arm", "body", "ee", "head", "robot", "ros2_control", "sensor"):
        assert os.path.isdir(os.path.join(urdf_dir, sub)), sub
    for root_dir, _, files in os.walk(urdf_dir):
        for name in files:
            if not name.endswith(".xacro"):
                continue
            text = open(os.path.join(root_dir, name), encoding="utf-8").read()
            assert ".dae" not in text, f"{name} still refers to a COLLADA mesh"


def test_get_robot_urdf_path_resolves_openarm_v10():
    for hand in (None, "inspire_f1", "rh56f1"):
        path = get_robot_urdf_path("openarm_v10", hand)
        assert os.path.isfile(path), path
        assert os.path.samefile(path, m.URDF_PATH)
    with pytest.raises(ValueError):
        get_robot_urdf_path("openarm_v10", "allegro")


def test_get_robot_urdf_path_preserves_existing_branches():
    assert get_robot_urdf_path("openarm").endswith(os.path.join("openarm", "openarm_bimanual.urdf"))
    assert get_robot_urdf_path("openarm", "inspire_f1").endswith(
        os.path.join("openarm", "openarm_rh56f1.urdf")
    )
    assert get_robot_urdf_path(None, "inspire").endswith("inspire_float.urdf")
    assert get_robot_urdf_path("xarm").endswith(os.path.join("xarm", "xarm_new.urdf"))
    assert get_robot_urdf_path("xarm", "inspire_f1").endswith("xarm_inspire_f1_right.urdf")
    assert get_robot_urdf_path("xarm", "allegro").endswith("xarm_allegro.urdf")


# --------------------------------------------------------------------------- #
# (b) canonical ordering
# --------------------------------------------------------------------------- #


def test_canonical_orderings():
    assert m.N_ACTUATED == 28
    assert m.N_FULL == 40
    assert len(set(m.ACTUATED_JOINTS)) == 28
    assert len(set(m.FULL_JOINTS)) == 40
    assert set(m.ACTUATED_JOINTS) < set(m.FULL_JOINTS)
    assert set(m.FULL_JOINTS) - set(m.ACTUATED_JOINTS) == set(m.MIMIC_JOINTS)
    assert len(m.MIMIC_JOINTS) == 12

    assert m.HEAD_JOINTS == ["openarm_head_pitch", "openarm_head_yaw"]
    assert m.ARM_JOINTS_LEFT == [f"openarm_left_joint{i}" for i in range(1, 8)]
    assert m.ARM_JOINTS_RIGHT == [f"openarm_right_joint{i}" for i in range(1, 8)]
    for side in ("left", "right"):
        assert m.HAND_JOINTS_ACTUATED[side] == [
            f"{side}_hand_{n}_joint"
            for n in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
        ]

    # Frozen layout: downstream units index against these offsets.
    assert m.ACTUATED_JOINTS[m.IDX_HEAD] == m.HEAD_JOINTS
    assert m.ACTUATED_JOINTS[m.IDX_ARM["left"]] == m.ARM_JOINTS_LEFT
    assert m.ACTUATED_JOINTS[m.IDX_ARM["right"]] == m.ARM_JOINTS_RIGHT
    assert m.ACTUATED_JOINTS[m.IDX_HAND["left"]] == m.HAND_JOINTS_ACTUATED["left"]
    assert m.ACTUATED_JOINTS[m.IDX_HAND["right"]] == m.HAND_JOINTS_ACTUATED["right"]
    assert m.FULL_JOINTS[m.IDX_FULL_HAND["left"]] == m.HAND_JOINTS_FULL["left"]
    assert m.FULL_JOINTS[m.IDX_FULL_HAND["right"]] == m.HAND_JOINTS_FULL["right"]
    assert m.ARM_AND_HEAD_JOINTS == m.ACTUATED_JOINTS[:16]


def test_urdf_joint_set_matches_full_joints():
    root = ET.parse(m.URDF_PATH).getroot()
    revolute = {j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"}
    assert revolute == set(m.FULL_JOINTS)


# --------------------------------------------------------------------------- #
# joint limits, asserted against the values measured on the real URDF
# --------------------------------------------------------------------------- #

ARM_LIMITS_RIGHT = {
    1: (-1.396263, 3.490659, 40.0, 16.754666),
    2: (-0.1745327, 3.3161253, 40.0, 16.754666),
    3: (-1.570796, 1.570796, 27.0, 5.445426),
    4: (0.0, 2.443461, 27.0, 5.445426),
    5: (-1.570796, 1.570796, 7.0, 20.943946),
    6: (-0.785398, 0.785398, 7.0, 20.943946),
    7: (-1.570796, 1.570796, 7.0, 20.943946),
}


def test_arm_joint_limits_match_spec():
    for index, (lower, upper, effort, velocity) in ARM_LIMITS_RIGHT.items():
        right = m.JOINT_LIMITS[f"openarm_right_joint{index}"]
        assert right.lower == pytest.approx(lower, abs=1e-6)
        assert right.upper == pytest.approx(upper, abs=1e-6)
        assert right.effort == pytest.approx(effort)
        assert right.velocity == pytest.approx(velocity)

        # The left arm mirrors joints 1 and 2 and matches the right elsewhere.
        left = m.JOINT_LIMITS[f"openarm_left_joint{index}"]
        if index in (1, 2):
            assert left.lower == pytest.approx(-upper, abs=1e-6)
            assert left.upper == pytest.approx(-lower, abs=1e-6)
        else:
            assert left.lower == pytest.approx(lower, abs=1e-6)
            assert left.upper == pytest.approx(upper, abs=1e-6)
        assert left.effort == pytest.approx(effort)
        assert left.velocity == pytest.approx(velocity)


def test_head_and_hand_joint_limits_match_spec():
    pitch = m.JOINT_LIMITS["openarm_head_pitch"]
    assert (pitch.lower, pitch.upper) == pytest.approx((0.0, 1.5708), abs=1e-6)
    yaw = m.JOINT_LIMITS["openarm_head_yaw"]
    assert (yaw.lower, yaw.upper) == pytest.approx((-1.5708, 1.5708), abs=1e-6)

    for side in ("left", "right"):
        for name in m.HAND_JOINTS_ACTUATED[side]:
            limit = m.JOINT_LIMITS[name]
            assert limit.effort == pytest.approx(10.0)
            assert limit.velocity == pytest.approx(3.0)
            assert limit.lower == pytest.approx(0.0)
            assert limit.upper > 0.0


def test_joint_limits_array_and_clipping():
    lower, upper = m.joint_limits_array()
    assert lower.shape == (28,) and upper.shape == (28,)
    assert np.all(lower < upper)
    assert m.is_within_limits(m.clip_to_limits(np.full(28, 100.0)))
    assert not m.is_within_limits(np.full(28, 100.0))


# --------------------------------------------------------------------------- #
# mimic couplings
# --------------------------------------------------------------------------- #


def test_mimic_table_matches_spec():
    for side in ("left", "right"):
        raw = m.MIMIC_RAW
        assert raw[f"{side}_hand_thumb_3_joint"] == m.MimicSpec(
            f"{side}_hand_thumb_2_joint", 1.2953, 0.0
        )
        # Chained: thumb_4 mimics thumb_3, which is itself a mimic joint.
        assert raw[f"{side}_hand_thumb_4_joint"] == m.MimicSpec(
            f"{side}_hand_thumb_3_joint", 0.8962, 0.0
        )
        for finger in ("index", "middle", "ring", "little"):
            assert raw[f"{side}_hand_{finger}_2_joint"] == m.MimicSpec(
                f"{side}_hand_{finger}_1_joint", 1.1545, 0.0
            )
    assert len(m.MIMIC_RAW) == 12
    assert all(spec.offset == 0.0 for spec in m.MIMIC_RAW.values())


def test_mimic_chain_is_resolved_to_an_actuated_driver():
    actuated = set(m.ACTUATED_JOINTS)
    for name, spec in m.MIMIC_RESOLVED.items():
        assert spec.joint in actuated, f"{name} still resolves to non-actuated {spec.joint}"
    for side in ("left", "right"):
        thumb4 = m.MIMIC_RESOLVED[f"{side}_hand_thumb_4_joint"]
        assert thumb4.joint == f"{side}_hand_thumb_2_joint"
        assert thumb4.multiplier == pytest.approx(0.8962 * 1.2953)
        assert thumb4.offset == pytest.approx(0.0)


def test_expand_mimic_drives_the_chained_thumb_joint():
    q = np.zeros(28)
    idx = m.ACTUATED_JOINTS.index("left_hand_thumb_2_joint")
    q[idx] = 0.4
    full = m.expand_mimic(q)
    assert full.shape == (40,)

    thumb2 = full[m.FULL_JOINTS.index("left_hand_thumb_2_joint")]
    thumb3 = full[m.FULL_JOINTS.index("left_hand_thumb_3_joint")]
    thumb4 = full[m.FULL_JOINTS.index("left_hand_thumb_4_joint")]
    assert thumb2 == pytest.approx(0.4)
    assert thumb3 == pytest.approx(0.4 * 1.2953)
    # The regression this guards: a one-pass expansion leaves thumb_4 at zero.
    assert thumb4 != pytest.approx(0.0)
    assert thumb4 == pytest.approx(thumb3 * 0.8962)


def test_expand_mimic_finger_couplings():
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.2, 0.2, size=28)
    full = m.expand_mimic(q)
    for side in ("left", "right"):
        for finger in ("index", "middle", "ring", "little"):
            driver = full[m.FULL_JOINTS.index(f"{side}_hand_{finger}_1_joint")]
            driven = full[m.FULL_JOINTS.index(f"{side}_hand_{finger}_2_joint")]
            assert driven == pytest.approx(driver * 1.1545)


def test_expand_reduce_roundtrip_and_residual():
    rng = np.random.default_rng(1)
    q = rng.uniform(-0.3, 0.3, size=(5, 28))
    full = m.expand_mimic(q)
    assert full.shape == (5, 40)
    np.testing.assert_allclose(m.reduce_to_actuated(full), q)
    np.testing.assert_allclose(m.mimic_residual(full), 0.0, atol=1e-12)
    assert not np.isnan(full).any()


def test_mimic_residual_detects_a_broken_configuration():
    full = m.expand_mimic(np.zeros(28))
    full[m.FULL_JOINTS.index("right_hand_index_2_joint")] = 0.5
    residual = m.mimic_residual(full)
    assert residual.shape == (12,)
    assert np.max(np.abs(residual)) == pytest.approx(0.5)


def test_expand_mimic_rejects_wrong_shape():
    with pytest.raises(ValueError):
        m.expand_mimic(np.zeros(27))
    with pytest.raises(ValueError):
        m.reduce_to_actuated(np.zeros(28))


# --------------------------------------------------------------------------- #
# joint state reordering
# --------------------------------------------------------------------------- #

# The scrambled order observed on the real robot's /joint_states publisher.
OBSERVED_PUBLISH_ORDER = [
    "openarm_head_pitch",
    "openarm_head_yaw",
    "openarm_right_joint1",
    "openarm_right_joint4",
    "openarm_left_joint6",
    "openarm_left_joint5",
    "openarm_left_joint2",
    "openarm_left_joint7",
    "openarm_left_joint4",
    "openarm_right_joint5",
    "openarm_left_joint1",
    "openarm_right_joint6",
    "openarm_right_joint3",
    "openarm_left_joint3",
    "openarm_right_joint7",
    "openarm_right_joint2",
]


def test_joint_states_to_canonical_reorders_by_name():
    assert sorted(OBSERVED_PUBLISH_ORDER) == sorted(m.ARM_AND_HEAD_JOINTS)
    positions = [float(i) for i in range(len(OBSERVED_PUBLISH_ORDER))]
    q = m.joint_states_to_canonical(OBSERVED_PUBLISH_ORDER, positions, m.ARM_AND_HEAD_JOINTS)
    assert q.shape == (16,)
    for name, value in zip(OBSERVED_PUBLISH_ORDER, positions):
        assert q[m.ARM_AND_HEAD_JOINTS.index(name)] == value


def test_joint_states_to_canonical_ignores_extra_names():
    names = list(m.ACTUATED_JOINTS) + ["some_gripper_joint", "openarm_head_pitch_mimic"]
    positions = list(np.arange(28.0)) + [99.0, 99.0]
    q = m.joint_states_to_canonical(names, positions)
    np.testing.assert_allclose(q, np.arange(28.0))


def test_joint_states_to_canonical_raises_on_missing():
    names = list(m.ARM_AND_HEAD_JOINTS)
    positions = list(np.zeros(16))
    with pytest.raises(KeyError) as excinfo:
        m.joint_states_to_canonical(names, positions)  # default order needs 28
    message = str(excinfo.value)
    assert "left_hand_thumb_1_joint" in message

    # ...unless a default is supplied.
    q = m.joint_states_to_canonical(names, positions, default=0.0)
    assert q.shape == (28,)


def test_joint_states_to_canonical_length_mismatch():
    with pytest.raises(ValueError):
        m.joint_states_to_canonical(["openarm_head_pitch"], [0.0, 1.0])


def test_canonical_to_joint_states_roundtrip():
    q = m.home_pose()
    names, positions = m.canonical_to_joint_states(q)
    np.testing.assert_allclose(m.joint_states_to_canonical(names, positions), q)
    # The caller gets its own list; mutating it must not corrupt the constant.
    names.reverse()
    assert m.ACTUATED_JOINTS[0] == "openarm_head_pitch"


# --------------------------------------------------------------------------- #
# named poses
# --------------------------------------------------------------------------- #


def test_home_pose_is_inside_limits():
    q = m.home_pose()
    assert q.shape == (28,)
    assert m.is_within_limits(q), "home_pose() violates the URDF joint limits"
    assert m.ready_pose is m.home_pose
    assert q[m.ACTUATED_JOINTS.index("openarm_left_joint4")] == pytest.approx(1.57)
    assert q[m.ACTUATED_JOINTS.index("openarm_right_joint4")] == pytest.approx(1.57)
    assert q[m.ACTUATED_JOINTS.index("openarm_left_joint5")] == pytest.approx(1.57)
    assert q[m.ACTUATED_JOINTS.index("openarm_right_joint5")] == pytest.approx(-1.57)
    zeroed = [
        i
        for i, name in enumerate(m.ACTUATED_JOINTS)
        if name not in ("openarm_left_joint4", "openarm_right_joint4", "openarm_left_joint5", "openarm_right_joint5")
    ]
    np.testing.assert_allclose(q[zeroed], 0.0)
    assert m.is_within_limits(m.zero_pose())


# --------------------------------------------------------------------------- #
# frames
# --------------------------------------------------------------------------- #


def test_frame_names_exist_in_the_urdf():
    links = set(m.LINK_NAMES)
    assert m.WORLD_FRAME in links
    assert m.TORSO_FRAME in links
    assert m.HEAD_CAMERA_FRAME in links
    for side in ("left", "right"):
        assert m.ARM_BASE_FRAME[side] in links
        assert m.WRIST_FRAME[side] in links
        assert m.HAND_MOUNT_FRAME[side] in links
        assert m.HAND_BASE_FRAME[side] in links
        assert m.WRIST_CAMERA_FRAME[side] in links
        for frame in m.FINGERTIP_FRAMES[side]:
            assert frame in links, frame
        for frame in m.FORCE_SENSOR_FRAMES[side]:
            assert frame in links, frame


def test_world_is_the_root_link():
    root = ET.parse(m.URDF_PATH).getroot()
    children = {j.find("child").get("link") for j in root.findall("joint")}
    roots = [name for name in m.LINK_NAMES if name not in children]
    assert roots == [m.WORLD_FRAME]


def test_known_left_right_asymmetry():
    """right_hand_index_force_sensor genuinely does not exist."""
    links = set(m.LINK_NAMES)
    assert "left_hand_index_force_sensor" in links
    for name in m.MISSING_FRAMES:
        assert name not in links
    assert "right_hand_index_force_sensor" in m.MISSING_FRAMES
    assert len(m.FORCE_SENSOR_FRAMES["left"]) == len(m.FORCE_SENSOR_FRAMES["right"]) + 1


def test_arm_base_mounting_transform():
    for side, y_sign, roll_sign in (("left", 1.0, -1.0), ("right", -1.0, 1.0)):
        transform = m.ARM_BASE_IN_TORSO[side]
        np.testing.assert_allclose(transform[:3, 3], [0.0, y_sign * 0.031, 0.698], atol=1e-9)
        expected = m._rpy_to_matrix(np.array([roll_sign * 1.5708, 0.0, 0.0]))
        np.testing.assert_allclose(transform[:3, :3], expected, atol=1e-9)


def test_hand_base_retarget_frame_transform():
    for side, sign in (("left", 1.0), ("right", -1.0)):
        transform = m.HAND_BASE_IN_WRIST[side]
        np.testing.assert_allclose(transform[:3, 3], [0.0, 0.0, 0.0555], atol=1e-9)
        expected = m._rpy_to_matrix(np.array([0.0, 0.0, sign * np.pi / 2]))
        np.testing.assert_allclose(transform[:3, :3], expected, atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(transform[:3, :3]), 1.0, atol=1e-12)


def test_wrist_camera_is_mounted_on_link7():
    for side in ("left", "right"):
        transform = m.WRIST_CAMERA_IN_WRIST[side]
        assert np.linalg.norm(transform[:3, 3]) < 0.30, "wrist camera implausibly far from link7"
        np.testing.assert_allclose(np.linalg.det(transform[:3, :3]), 1.0, atol=1e-9)


def test_fixed_transform_rejects_a_moving_chain():
    # link7 hangs off the torso through 7 revolute joints, so there is no
    # constant transform between them -- this must raise, not silently return
    # the zero-configuration pose.
    with pytest.raises(ValueError, match="not rigidly attached"):
        m.fixed_transform(m.TORSO_FRAME, m.WRIST_FRAME["left"])


def test_fixed_transform_rejects_a_reversed_or_unknown_chain():
    with pytest.raises(ValueError, match="not a descendant"):
        m.fixed_transform(m.WRIST_FRAME["left"], m.TORSO_FRAME)
    with pytest.raises(KeyError):
        m.fixed_transform(m.TORSO_FRAME, "no_such_link")


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #


def test_pinocchio_loads_model_and_geometry():
    pytest.importorskip("pinocchio")
    model, visual, collision = m.load_pinocchio(with_geometry=True)
    assert model.nq == 40 and model.nv == 40
    assert len(visual.geometryObjects) > 0
    assert len(collision.geometryObjects) > 0
    names = {model.names[i] for i in range(1, model.njoints)}
    assert names == set(m.FULL_JOINTS)


def test_mujoco_loads_and_mimic_is_not_enforced_by_the_simulator():
    pytest.importorskip("mujoco")
    mj_model = m.load_mujoco()
    assert mj_model.nq == 40
    assert mj_model.njnt == 40
    # If this ever becomes non-zero MuJoCo grew <mimic> support and expand_mimic
    # would start double-applying the coupling.
    assert mj_model.neq == 0

    addresses = m.mujoco_qpos_indices(mj_model)
    assert addresses.shape == (40,)
    assert sorted(addresses.tolist()) == list(range(40))


def test_left_arm_meshes_use_negative_y_scale():
    """The left arm reuses the right arm's meshes X-mirrored; keep that visible."""
    root = ET.parse(m.URDF_PATH).getroot()
    negative = 0
    for link in root.findall("link"):
        name = link.get("name")
        for mesh in link.iter("mesh"):
            scale = mesh.get("scale")
            if scale is None:
                continue
            values = [float(v) for v in scale.split()]
            if any(v < 0 for v in values):
                negative += 1
                assert "left" in name, f"unexpected mirrored mesh on {name}"
    assert negative == 14
