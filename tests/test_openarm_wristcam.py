"""Regression tests for the OpenArm wrist-camera geometry.

The module under test parses everything out of the URDF at load time; these
tests pin the parsed values against numbers that were verified independently
(pinocchio *and* MuJoCo FK, plus the bundle's own README).  If the URDF changes,
the code follows and these tests are what tells you.
"""

import math
import warnings

import numpy as np
import pytest

import paradex.robot.openarm.wristcam as wc


# --------------------------------------------------------------------------- #
# Verified fixtures
# --------------------------------------------------------------------------- #

# Raw URDF joint origins, transcribed from the bundle.
VERIFIED_JOINT_ORIGINS = {
    "left_wrist_camera_mount_joint": (
        (-0.032023, 0.079987, 0.034948),
        (0.0, 0.0, 4.712388980384690),
    ),
    "left_wrist_camera_joint": (
        (0.079908, 0.121130, 0.018064),
        (0.0, -1.2217304763960306, -1.5707963267948966),
    ),
    "left_wrist_camera_link_joint": ((0.01085, 0.009, 0.021), (0.0, 0.0, 0.0)),
    "right_wrist_camera_mount_joint": (
        (-0.031907, 0.034564, 0.037151),
        (0.0, 0.0, 4.712388980384690),
    ),
    "right_wrist_camera_joint": (
        (0.034650, 0.121015, 0.015861),
        (0.0, -1.2217304763960306, -1.5707963267948966),
    ),
    "right_wrist_camera_link_joint": ((0.01085, 0.009, 0.021), (0.0, 0.0, 0.0)),
}

# Composed *_wrist_camera_link pose in its own openarm_<side>_link7 frame.
VERIFIED_LINK7_FROM_CAM = {
    "left": ((0.105130, -0.008921, 0.070390), (0.0, -1.221730, math.pi)),
    "right": ((0.105131, -0.009086, 0.070390), (0.0, -1.221730, math.pi)),
}

# Zero-pose forward kinematics, world (== URDF root) frame.
VERIFIED_ZERO_POSE_WORLD = {
    "left_wrist_camera_link": (0.1051, 0.1624, 0.1916),
    "right_wrist_camera_link": (0.1051, -0.1444, 0.1916),
    "openarm_left_link7": (0.0, 0.1535, 0.2620),
    "openarm_right_link7": (0.0, -0.1535, 0.2620),
    "left_hand_base_link": (0.0, 0.1535, 0.2065),
}

VERIFIED_FORWARD_AXIS_IN_LINK7 = (-0.34202, 0.0, 0.93969)
VERIFIED_TILT_DEG = 20.00


@pytest.fixture(scope="module")
def urdf_path():
    return wc.default_urdf_path()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def assert_rigid(T, name="T", tol=1e-12):
    T = np.asarray(T)
    assert T.shape == (4, 4), f"{name}: shape {T.shape}"
    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=tol, err_msg=f"{name}: R'R != I")
    assert abs(np.linalg.det(R) - 1.0) < tol, f"{name}: det(R) = {np.linalg.det(R)}"
    np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=tol, err_msg=f"{name}: bottom row")
    assert wc.is_rigid(T), f"{name}: is_rigid() disagrees"


def rot_angle_deg(R):
    c = (np.trace(np.asarray(R)[:3, :3]) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def _clear_wristcam_caches():
    """Drop every lru_cache in the module (they key on a possibly-None urdf_path)."""
    for fn in (
        wc.load_wristcam_chain,
        wc._parse_urdf_joints,
        wc.joint_order,
        wc._pin_model,
    ):
        fn.cache_clear()


# --------------------------------------------------------------------------- #
# URDF discovery / parsing
# --------------------------------------------------------------------------- #


def test_default_urdf_path_exists_and_has_wristcams(urdf_path):
    import os

    assert os.path.isfile(urdf_path), urdf_path
    assert wc._urdf_has_wristcam(urdf_path)


def test_urdf_discovery_prefers_vendored_and_rejects_one_without_wristcams(
    tmp_path, monkeypatch, urdf_path
):
    """Unit 1 vendors a copy into rsc/robot/ in parallel; it must win over the bundle.

    A candidate that does not actually carry the wrist-camera joints must be
    skipped rather than silently accepted -- a partial vendoring should not be
    able to quietly change every number this module produces.
    """
    import shutil

    # load_wristcam_chain / _parse_urdf_joints are cached on (side, urdf_path),
    # and a urdf_path of None resolves through default_urdf_path() *inside* the
    # cached call. Clear them so this test cannot poison, or be poisoned by,
    # anything that resolved the default while it was monkeypatched.
    _clear_wristcam_caches()

    fake_rsc = tmp_path / "rsc"
    vendored_dir = fake_rsc / "robot" / "openarm_v10"
    vendored_dir.mkdir(parents=True)
    monkeypatch.setattr(wc, "_repo_rsc_robot_dir", lambda: str(fake_rsc / "robot"))
    monkeypatch.delenv(wc.URDF_ENV_VAR, raising=False)

    # Nothing vendored yet -> the absolute bundle path.
    assert wc.default_urdf_path() == wc.BUNDLE_URDF_PATH

    # A URDF without the wrist cameras must not be accepted, even though it
    # sorts first alphabetically and lives in the preferred directory.
    bogus = vendored_dir / "aaa_bogus.urdf"
    bogus.write_text('<?xml version="1.0"?><robot name="bogus"/>')
    assert wc.default_urdf_path() == wc.BUNDLE_URDF_PATH

    # A real vendored copy wins.
    vendored = vendored_dir / "v10_complete_mujoco.urdf"
    shutil.copy(urdf_path, vendored)
    assert wc.default_urdf_path() == str(vendored)

    # ... and the environment override beats even that.
    monkeypatch.setenv(wc.URDF_ENV_VAR, urdf_path)
    assert wc.default_urdf_path() == urdf_path

    _clear_wristcam_caches()


def test_urdf_discovery_raises_when_nothing_usable(tmp_path, monkeypatch):
    _clear_wristcam_caches()
    monkeypatch.setattr(wc, "_repo_rsc_robot_dir", lambda: str(tmp_path / "nope"))
    monkeypatch.setattr(wc, "BUNDLE_URDF_PATH", str(tmp_path / "also_nope.urdf"))
    monkeypatch.delenv(wc.URDF_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError):
        wc.default_urdf_path()
    _clear_wristcam_caches()


@pytest.mark.parametrize("side", wc.SIDES)
def test_parsed_joint_origins_match_verified(side, urdf_path):
    """Every raw joint origin the module parsed matches the verified table."""
    chain = wc.load_wristcam_chain(side, urdf_path)
    origins = chain.origins
    assert list(origins.keys()) == list(wc.chain_joint_names(side))

    for name, T in origins.items():
        assert_rigid(T, name)
        xyz, rpy = VERIFIED_JOINT_ORIGINS[name]
        np.testing.assert_allclose(T[:3, 3], xyz, atol=1e-6, err_msg=f"{name} xyz")
        np.testing.assert_allclose(
            T[:3, :3], wc.rpy_to_matrix(rpy), atol=1e-9, err_msg=f"{name} rotation"
        )


@pytest.mark.parametrize("side", wc.SIDES)
def test_composed_link7_from_camera_link(side, urdf_path):
    """The headline number: composed link7 -> camera_link pose, to ~1e-6."""
    T = wc.wrist_camera_pose_in_link7(side, urdf_path=urdf_path)
    assert_rigid(T, f"{side} link7_from_camera_link")

    xyz, rpy = VERIFIED_LINK7_FROM_CAM[side]
    np.testing.assert_allclose(T[:3, 3], xyz, atol=1e-6)
    np.testing.assert_allclose(wc.matrix_to_rpy(T[:3, :3]), rpy, atol=1e-6)
    # ... and the rotation itself, not just its rpy parameterisation.
    np.testing.assert_allclose(T[:3, :3], wc.rpy_to_matrix(rpy), atol=1e-6)


@pytest.mark.parametrize("side", wc.SIDES)
def test_camera_link_x_axis_in_link7(side, urdf_path):
    """camera_link +X (the optical axis) expressed in link7 coordinates."""
    T = wc.wrist_camera_pose_in_link7(side, urdf_path=urdf_path)
    np.testing.assert_allclose(T[:3, 0], VERIFIED_FORWARD_AXIS_IN_LINK7, atol=1e-5)


@pytest.mark.parametrize("side", wc.SIDES)
def test_optical_axis_tilt_is_exactly_20_degrees(side, urdf_path):
    """The optical axis is exactly 20.00 deg off link7 +Z, both frames agreeing."""
    chain = wc.load_wristcam_chain(side, urdf_path)
    assert chain.tilt_deg == pytest.approx(VERIFIED_TILT_DEG, abs=1e-6)
    assert wc.NOMINAL_TILT_DEG == VERIFIED_TILT_DEG

    # The optical frame's view axis is its +Z, and must give the same 20 deg.
    T_opt = wc.wrist_camera_optical_in_link7(side, urdf_path=urdf_path)
    view = T_opt[:3, 2]
    np.testing.assert_allclose(view, VERIFIED_FORWARD_AXIS_IN_LINK7, atol=1e-5)
    tilt = math.degrees(math.acos(float(np.clip(view[2] / np.linalg.norm(view), -1, 1))))
    assert tilt == pytest.approx(VERIFIED_TILT_DEG, abs=1e-6)


def test_left_right_symmetric_in_own_link7_frames(urdf_path):
    """Both arms are the same rig in their own link7 frames, to under 0.2 mm."""
    L = wc.wrist_camera_pose_in_link7("left", urdf_path=urdf_path)
    R = wc.wrist_camera_pose_in_link7("right", urdf_path=urdf_path)
    delta_mm = np.abs(L[:3, 3] - R[:3, 3]) * 1000.0
    assert delta_mm.max() < 0.2, f"left/right differ by {delta_mm} mm"
    np.testing.assert_allclose(L[:3, :3], R[:3, :3], atol=1e-9)


# --------------------------------------------------------------------------- #
# Optical frame convention
# --------------------------------------------------------------------------- #


def test_optical_rotation_is_exactly_rpy_minus_half_pi_0_minus_half_pi():
    np.testing.assert_allclose(wc.OPTICAL_RPY, (-math.pi / 2, 0.0, -math.pi / 2), atol=0)
    np.testing.assert_allclose(
        wc.R_LINK_FROM_OPTICAL, wc.rpy_to_matrix((-math.pi / 2, 0.0, -math.pi / 2)), atol=0
    )
    assert_rigid(wc.T_LINK_FROM_OPTICAL, "T_LINK_FROM_OPTICAL")

    # Explicit axis mapping: optical +X -> link -Y, +Y -> link -Z, +Z -> link +X.
    M = wc.R_LINK_FROM_OPTICAL
    np.testing.assert_allclose(M @ [1, 0, 0], [0, -1, 0], atol=1e-15)
    np.testing.assert_allclose(M @ [0, 1, 0], [0, 0, -1], atol=1e-15)
    np.testing.assert_allclose(M @ [0, 0, 1], [1, 0, 0], atol=1e-15)


@pytest.mark.parametrize("side", wc.SIDES)
def test_optical_is_exactly_the_optical_rotation_from_the_link_frame(side, urdf_path):
    """optical == camera_link @ rpy(-pi/2, 0, -pi/2), for every subframe."""
    for sub in wc.D405_SUBFRAMES:
        link = wc.wrist_camera_pose_in_link7(side, subframe=sub, urdf_path=urdf_path)
        opt = wc.wrist_camera_pose_in_link7(
            side, subframe=sub, optical=True, urdf_path=urdf_path
        )
        rel = wc.invert_transform(link) @ opt
        np.testing.assert_allclose(rel[:3, 3], 0.0, atol=1e-15)
        np.testing.assert_allclose(wc.matrix_to_rpy(rel[:3, :3]), wc.OPTICAL_RPY, atol=1e-12)


@pytest.mark.parametrize("side", wc.SIDES)
def test_nominal_optical_rpy_in_link7(side, urdf_path):
    """Documented nominal optical frame in link7: rpy ~ (-0.349066, 0, 1.570796)."""
    T = wc.wrist_camera_optical_in_link7(side, urdf_path=urdf_path)
    np.testing.assert_allclose(
        wc.matrix_to_rpy(T[:3, :3]), (-0.349066, 0.0, 1.570796), atol=1e-5
    )


# --------------------------------------------------------------------------- #
# Sub-frames
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("side", wc.SIDES)
def test_d405_color_depth_infra1_are_identical(side, urdf_path):
    base = wc.wrist_camera_pose_in_link7(side, subframe="color", urdf_path=urdf_path)
    for sub in ("depth", "infra1"):
        T = wc.wrist_camera_pose_in_link7(side, subframe=sub, urdf_path=urdf_path)
        np.testing.assert_allclose(T, base, atol=0)
    # The camera body frame itself coincides with them too.
    np.testing.assert_allclose(
        wc.wrist_camera_pose_in_link7(side, subframe=None, urdf_path=urdf_path), base, atol=0
    )


@pytest.mark.parametrize("side", wc.SIDES)
def test_infra2_is_the_18mm_stereo_baseline(side, urdf_path):
    color = wc.wrist_camera_pose_in_link7(side, subframe="color", urdf_path=urdf_path)
    infra2 = wc.wrist_camera_pose_in_link7(side, subframe="infra2", urdf_path=urdf_path)
    rel = wc.invert_transform(color) @ infra2
    np.testing.assert_allclose(rel[:3, :3], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(rel[:3, 3], (0.0, -0.018, 0.0), atol=1e-15)
    assert np.linalg.norm(infra2[:3, 3] - color[:3, 3]) == pytest.approx(0.018, abs=1e-12)


# --------------------------------------------------------------------------- #
# roll_180
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("side", wc.SIDES)
def test_roll_180_is_exactly_a_180_degree_roll(side, urdf_path):
    A = wc.wrist_camera_pose_in_link7(side, urdf_path=urdf_path)
    B = wc.wrist_camera_pose_in_link7(side, roll_180=True, urdf_path=urdf_path)
    assert_rigid(B, "rolled")

    rel = wc.invert_transform(A) @ B
    np.testing.assert_allclose(rel[:3, 3], 0.0, atol=1e-15)  # pure rotation
    assert rot_angle_deg(rel) == pytest.approx(180.0, abs=1e-9)
    # ... about the camera-link +X axis, which is the optical axis.
    np.testing.assert_allclose(rel[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-15)
    # Position of the camera body is unchanged: it is a roll, not a move.
    np.testing.assert_allclose(B[:3, 3], A[:3, 3], atol=1e-15)
    # The optical axis is unchanged: it still looks at the same place.
    np.testing.assert_allclose(B[:3, 0], A[:3, 0], atol=1e-15)


def test_roll_180_is_involutive():
    assert_rigid(wc.T_ROLL_180, "T_ROLL_180")
    np.testing.assert_allclose(wc.T_ROLL_180 @ wc.T_ROLL_180, np.eye(4), atol=1e-15)


@pytest.mark.parametrize("side", wc.SIDES)
def test_roll_180_in_link_frame_equals_180_about_optical_z(side, urdf_path):
    """Rolling in the REP-103 frame and rolling about optical +Z agree exactly."""
    opt = wc.wrist_camera_pose_in_link7(side, optical=True, urdf_path=urdf_path)
    opt_rolled = wc.wrist_camera_pose_in_link7(
        side, optical=True, roll_180=True, urdf_path=urdf_path
    )
    rel = wc.invert_transform(opt) @ opt_rolled
    np.testing.assert_allclose(rel[:3, :3], np.diag([-1.0, -1.0, 1.0]), atol=1e-15)


# --------------------------------------------------------------------------- #
# World-frame FK
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("side", wc.SIDES)
def test_zero_pose_world_fk(side, urdf_path):
    T = wc.wrist_camera_pose(None, side, frame="world", urdf_path=urdf_path)
    assert_rigid(T, f"{side} world_from_camera", tol=1e-9)
    expected = VERIFIED_ZERO_POSE_WORLD[f"{side}_wrist_camera_link"]
    np.testing.assert_allclose(T[:3, 3], expected, atol=1e-4)


@pytest.mark.parametrize("side", wc.SIDES)
def test_zero_pose_link7_world_fk(side, urdf_path):
    T = wc.link7_pose(None, side, urdf_path=urdf_path)
    expected = VERIFIED_ZERO_POSE_WORLD[f"openarm_{side}_link7"]
    np.testing.assert_allclose(T[:3, 3], expected, atol=1e-4)


def test_zero_pose_other_reference_frames(urdf_path):
    for name in ("left_hand_base_link",):
        T = wc._frame_pose(name, None, urdf_path)
        np.testing.assert_allclose(T[:3, 3], VERIFIED_ZERO_POSE_WORLD[name], atol=1e-4)


@pytest.mark.parametrize("side", wc.SIDES)
def test_world_equals_base_by_default(side, urdf_path):
    a = wc.wrist_camera_pose(None, side, frame="world", urdf_path=urdf_path)
    b = wc.wrist_camera_pose(None, side, frame="base", urdf_path=urdf_path)
    np.testing.assert_allclose(a, b, atol=0)


@pytest.mark.parametrize("side", wc.SIDES)
def test_world_from_base_is_left_multiplied(side, urdf_path):
    c2r = np.eye(4)
    c2r[:3, :3] = wc.rpy_to_matrix((0.1, -0.2, 0.3))
    c2r[:3, 3] = (1.0, -2.0, 0.5)
    base = wc.wrist_camera_pose(None, side, frame="base", urdf_path=urdf_path)
    world = wc.wrist_camera_pose(
        None, side, frame="world", world_from_base=c2r, urdf_path=urdf_path
    )
    np.testing.assert_allclose(world, c2r @ base, atol=1e-12)


@pytest.mark.parametrize("side", wc.SIDES)
def test_world_pose_decomposes_as_fk_times_link7_offset(side, urdf_path):
    """world_from_camera == base_from_link7 @ link7_from_camera, at a non-zero q."""
    q = wc.READY_POSE
    base_from_link7 = wc.link7_pose(q, side, urdf_path=urdf_path)
    link7_from_cam = wc.wrist_camera_pose_in_link7(side, urdf_path=urdf_path)
    got = wc.wrist_camera_pose(q, side, frame="world", urdf_path=urdf_path)
    np.testing.assert_allclose(got, base_from_link7 @ link7_from_cam, atol=1e-12)


def test_link7_frame_pose_is_configuration_independent(urdf_path):
    a = wc.wrist_camera_pose(None, "left", frame="link7", urdf_path=urdf_path)
    b = wc.wrist_camera_pose(wc.READY_POSE, "left", frame="link7", urdf_path=urdf_path)
    np.testing.assert_allclose(a, b, atol=0)


def test_pinocchio_agrees_with_the_parsed_chain(urdf_path):
    """Cross-check: pinocchio's own FK for *_wrist_camera_link matches ours."""
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    q = wc.resolve_qpos(wc.READY_POSE, urdf_path=urdf_path)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    for side in wc.SIDES:
        fid = model.getFrameId(wc.camera_link_frame(side))
        expected = np.asarray(data.oMf[fid].homogeneous)
        got = wc.wrist_camera_pose(q, side, frame="world", urdf_path=urdf_path)
        np.testing.assert_allclose(got, expected, atol=1e-12)


# --------------------------------------------------------------------------- #
# Every exported matrix is a valid rigid transform
# --------------------------------------------------------------------------- #


def test_all_returned_matrices_are_rigid(urdf_path):
    q = wc.READY_POSE
    for side in wc.SIDES:
        for optical in (False, True):
            for roll in (False, True):
                for sub in (None,) + wc.D405_SUBFRAMES:
                    kw = dict(
                        optical=optical, roll_180=roll, subframe=sub, urdf_path=urdf_path
                    )
                    assert_rigid(wc.wrist_camera_pose_in_link7(side, **kw), f"{side}/link7")
                    for frame in ("base", "world"):
                        T = wc.wrist_camera_pose(q, side, frame=frame, **kw)
                        assert_rigid(T, f"{side}/{frame}", tol=1e-9)
                        assert_rigid(wc.invert_transform(T), f"{side}/{frame} inv", tol=1e-9)


def test_invert_transform_matches_numpy_inverse(urdf_path):
    T = wc.wrist_camera_pose(wc.READY_POSE, "right", frame="world", optical=True)
    np.testing.assert_allclose(wc.invert_transform(T), np.linalg.inv(T), atol=1e-12)
    np.testing.assert_allclose(wc.invert_transform(T) @ T, np.eye(4), atol=1e-12)


def test_rpy_matrix_roundtrip_and_pinocchio_agreement():
    pin = pytest.importorskip("pinocchio")
    rng = np.random.default_rng(0)
    for _ in range(50):
        rpy = rng.uniform(-1.5, 1.5, size=3)
        R = wc.rpy_to_matrix(rpy)
        np.testing.assert_allclose(R, pin.rpy.rpyToMatrix(*rpy), atol=1e-12)
        np.testing.assert_allclose(wc.matrix_to_rpy(R), rpy, atol=1e-9)


# --------------------------------------------------------------------------- #
# Joint handling
# --------------------------------------------------------------------------- #


def test_mimic_laws_match_the_urdf(urdf_path):
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    found = {}
    for joint in root.iter("joint"):
        m = joint.find("mimic")
        if m is not None:
            found[joint.get("name")] = (m.get("joint"), float(m.get("multiplier")))
            assert float(m.get("offset", 0.0)) == 0.0
    assert found == wc.MIMIC_LAWS
    assert len(found) == 12


def test_mimic_is_chained_for_the_thumb():
    q = wc.apply_mimic_joints({"left_hand_thumb_2_joint": 0.5})
    assert q["left_hand_thumb_3_joint"] == pytest.approx(0.5 * 1.2953)
    assert q["left_hand_thumb_4_joint"] == pytest.approx(0.5 * 1.2953 * 0.8962)


def test_mimic_overwrites_a_supplied_child_value():
    q = wc.apply_mimic_joints(
        {"left_hand_index_1_joint": 0.4, "left_hand_index_2_joint": 99.0}
    )
    assert q["left_hand_index_2_joint"] == pytest.approx(0.4 * 1.1545)


def test_resolve_qpos_accepts_14_16_and_full_vectors(urdf_path):
    names = wc.joint_order(urdf_path)
    nq = len(names)
    assert nq == 40

    arm14 = np.arange(1, 15, dtype=float) * 0.01
    q14 = wc.resolve_qpos(arm14, urdf_path=urdf_path)
    for name, val in zip(wc.ARM_JOINT_ORDER_14, arm14):
        assert q14[names.index(name)] == pytest.approx(val)

    q16 = wc.resolve_qpos(np.concatenate([[0.11, 0.22], arm14]), urdf_path=urdf_path)
    assert q16[names.index("openarm_head_pitch")] == pytest.approx(0.11)
    assert q16[names.index("openarm_head_yaw")] == pytest.approx(0.22)
    np.testing.assert_allclose(q16, q14 + _head_delta(names, 0.11, 0.22), atol=1e-12)

    full = np.linspace(0, 1, nq)
    np.testing.assert_allclose(wc.resolve_qpos(full, urdf_path=urdf_path), full, atol=0)

    with pytest.raises(ValueError):
        wc.resolve_qpos(np.zeros(7), urdf_path=urdf_path)
    with pytest.raises(KeyError):
        wc.resolve_qpos({"no_such_joint": 0.0}, urdf_path=urdf_path)


def _head_delta(names, pitch, yaw):
    d = np.zeros(len(names))
    d[names.index("openarm_head_pitch")] = pitch
    d[names.index("openarm_head_yaw")] = yaw
    return d


def test_joint_order_is_pinocchio_order_not_urdf_order(urdf_path):
    """Guard rail: pinocchio sorts hand joints alphabetically. Index by name."""
    names = wc.joint_order(urdf_path)
    assert names[:9] == (
        "openarm_head_pitch",
        "openarm_head_yaw",
    ) + tuple(f"openarm_left_joint{i}" for i in range(1, 8))
    # Alphabetical inside the left hand -> index before thumb.
    assert names.index("left_hand_index_1_joint") < names.index("left_hand_thumb_1_joint")


# --------------------------------------------------------------------------- #
# Intrinsics
# --------------------------------------------------------------------------- #


def test_nominal_intrinsics_are_labelled_nominal_and_documented():
    K = wc.d405_nominal_intrinsics(848, 480)
    assert K.source == "nominal"
    assert not K.is_measured
    assert (K.width, K.height) == (848, 480)
    assert K.fx == pytest.approx(K.fy)
    assert K.fx == pytest.approx(446.8, abs=0.5)
    assert K.cx == pytest.approx(424.0)
    assert K.cy == pytest.approx(240.0)
    assert K.hfov_deg == pytest.approx(87.0, abs=1e-9)
    np.testing.assert_allclose(K.dist, 0.0)


def test_measured_intrinsics_are_labelled_measured():
    K = np.array([[430.0, 0, 421.5], [0, 430.5, 238.9], [0, 0, 1.0]])
    intr = wc.D405Intrinsics.from_measured(K, 848, 480, serial="123456")
    assert intr.is_measured and intr.source == "measured"
    assert intr.serial == "123456"
    assert intr.to_paradex_dict()["source"] == "measured"


def test_from_realsense_accepts_dict_and_object():
    d = dict(fx=431.0, fy=431.2, ppx=422.0, ppy=239.0, width=848, height=480, coeffs=[0] * 5)
    a = wc.D405Intrinsics.from_realsense(d, serial="abc")
    assert a.is_measured and a.fx == pytest.approx(431.0) and a.cx == pytest.approx(422.0)

    class Fake:
        fx, fy, ppx, ppy, width, height = 431.0, 431.2, 422.0, 239.0, 848, 480
        coeffs = [0.0] * 5

    b = wc.D405Intrinsics.from_realsense(Fake())
    np.testing.assert_allclose(a.K, b.K)

    with pytest.raises(ValueError):
        wc.D405Intrinsics.from_realsense({"fx": 1.0})


def test_intrinsics_reject_bad_source():
    with pytest.raises(ValueError):
        wc.D405Intrinsics(np.eye(3), 848, 480, np.zeros(5), source="guessed")


def test_intrinsics_scaling_preserves_fov():
    a = wc.d405_nominal_intrinsics(848, 480)
    b = a.scaled(424, 240)
    assert b.hfov_deg == pytest.approx(a.hfov_deg, abs=1e-9)
    assert b.vfov_deg == pytest.approx(a.vfov_deg, abs=1e-9)
    assert (b.width, b.height) == (424, 240)
    assert b.source == a.source


def test_to_paradex_dict_matches_load_camparam_schema():
    d = wc.d405_nominal_intrinsics().to_paradex_dict()
    for key in ("original_intrinsics", "intrinsics_undistort", "dist_params", "height", "width"):
        assert key in d
    assert d["original_intrinsics"].shape == (3, 3)
    assert d["intrinsics_undistort"].shape == (3, 3)


def test_nominal_intrinsics_warn_when_used_for_projection(urdf_path):
    wc._NOMINAL_WARNED.clear()
    K = wc.d405_nominal_intrinsics()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wc.project_points(np.zeros((1, 3)), None, "left", intrinsics=K, urdf_path=urdf_path)
    assert any("NOMINAL" in str(w.message) for w in caught), [str(w.message) for w in caught]

    # Measured intrinsics must not warn.
    meas = wc.D405Intrinsics.from_measured(K.K, K.width, K.height)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wc.project_points(np.zeros((1, 3)), None, "left", intrinsics=meas, urdf_path=urdf_path)
    assert not any("NOMINAL" in str(w.message) for w in caught)


def test_opengl_projection_matches_repo_helper():
    from paradex.image.projection import intr_opencv_to_opengl_proj

    K = wc.d405_nominal_intrinsics()
    np.testing.assert_allclose(
        K.opengl_projection(0.05, 3.0),
        intr_opencv_to_opengl_proj(K.K, K.width, K.height, 0.05, 3.0),
        atol=0,
    )


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #


@pytest.fixture
def measured_intrinsics():
    """Measured-flavoured intrinsics so projection tests do not trip the warning."""
    nominal = wc.d405_nominal_intrinsics(848, 480)
    return wc.D405Intrinsics.from_measured(nominal.K, 848, 480, serial="TEST")


@pytest.mark.parametrize("side", wc.SIDES)
@pytest.mark.parametrize("q_name", ["zero", "ready"])
def test_projection_round_trip(side, q_name, measured_intrinsics, urdf_path):
    """Project known 3-D points, unproject the pixels along their rays, recover them."""
    q = None if q_name == "zero" else wc.READY_POSE
    T = wc.wrist_camera_pose(q, side, frame="world", optical=True, urdf_path=urdf_path)

    # Build points that are genuinely in front of the camera and inside the frame.
    pts_cam = np.array(
        [
            [0.00, 0.00, 0.20],
            [0.03, -0.02, 0.15],
            [-0.05, 0.04, 0.35],
            [0.08, 0.06, 0.50],
        ]
    )
    pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]

    out = wc.project_points(
        pts_world, q, side, intrinsics=measured_intrinsics, frame="world", urdf_path=urdf_path
    )
    assert out["valid"].all(), out["uv"]
    np.testing.assert_allclose(out["points_camera"], pts_cam, atol=1e-12)
    np.testing.assert_allclose(out["z"], pts_cam[:, 2], atol=1e-12)

    back = wc.unproject(
        out["uv"], out["z"], q, side, intrinsics=measured_intrinsics, frame="world",
        urdf_path=urdf_path,
    )
    np.testing.assert_allclose(back, pts_world, atol=1e-9)


def test_projection_round_trip_single_point(measured_intrinsics, urdf_path):
    T = wc.wrist_camera_pose(None, "left", frame="world", optical=True, urdf_path=urdf_path)
    p_world = np.array([0.01, -0.02, 0.25]) @ T[:3, :3].T + T[:3, 3]
    out = wc.project_points(
        p_world, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path
    )
    assert out["uv"].shape == (2,)
    assert out["valid"] is True
    back = wc.unproject(
        out["uv"], out["z"], None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path
    )
    assert back.shape == (3,)
    np.testing.assert_allclose(back, p_world, atol=1e-9)


def test_principal_ray_lands_on_the_principal_point(measured_intrinsics, urdf_path):
    T = wc.wrist_camera_pose(None, "right", frame="world", optical=True, urdf_path=urdf_path)
    p = T[:3, 3] + 0.4 * T[:3, 2]  # 40 cm straight down the optical axis
    out = wc.project_points(p, None, "right", intrinsics=measured_intrinsics, urdf_path=urdf_path)
    np.testing.assert_allclose(
        out["uv"], (measured_intrinsics.cx, measured_intrinsics.cy), atol=1e-9
    )
    assert out["z"] == pytest.approx(0.4)


def test_points_behind_the_camera_are_invalid(measured_intrinsics, urdf_path):
    T = wc.wrist_camera_pose(None, "left", frame="world", optical=True, urdf_path=urdf_path)
    p = T[:3, 3] - 0.3 * T[:3, 2]  # 30 cm behind the lens
    out = wc.project_points(p, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path)
    assert out["in_front"] is False
    assert out["valid"] is False
    assert np.isnan(out["uv"]).all()


def test_projection_axis_signs_are_opencv(measured_intrinsics, urdf_path):
    """+X in optical coords must move u right; +Y must move v down."""
    T = wc.wrist_camera_pose(None, "left", frame="world", optical=True, urdf_path=urdf_path)
    centre = T[:3, 3] + 0.4 * T[:3, 2]
    right = centre + 0.05 * T[:3, 0]
    down = centre + 0.05 * T[:3, 1]
    uv = lambda p: wc.project_points(
        p, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path
    )["uv"]
    c, r, d = uv(centre), uv(right), uv(down)
    assert r[0] > c[0] and r[1] == pytest.approx(c[1])
    assert d[1] > c[1] and d[0] == pytest.approx(c[0])


@pytest.mark.parametrize("side", wc.SIDES)
@pytest.mark.parametrize("distort", [False, True])
def test_projection_matches_cv2_project_points(side, distort, urdf_path):
    """Independent implementation check against OpenCV's own projection.

    Uses a non-trivial, non-symmetric distortion vector so the Brown-Conrady
    model is actually exercised rather than short-circuited by zeros.
    """
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)

    dist = np.array([0.12, -0.05, 0.003, -0.002, 0.01])
    nominal = wc.d405_nominal_intrinsics()
    intr = wc.D405Intrinsics.from_measured(nominal.K, 848, 480, dist, serial="CV2")

    q = wc.READY_POSE
    T = wc.wrist_camera_pose(q, side, frame="world", optical=True, urdf_path=urdf_path)
    pts_cam = np.column_stack(
        [
            rng.uniform(-0.10, 0.10, 40),
            rng.uniform(-0.08, 0.08, 40),
            rng.uniform(0.10, 0.60, 40),
        ]
    )
    pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]

    cam_from_world = wc.invert_transform(T)
    rvec, _ = cv2.Rodrigues(cam_from_world[:3, :3])
    tvec = cam_from_world[:3, 3]

    ours = wc.project_points(
        pts_world, q, side, intrinsics=intr, frame="world", distort=distort,
        urdf_path=urdf_path,
    )["uv"]
    theirs, _ = cv2.projectPoints(
        pts_world.reshape(-1, 1, 3), rvec, tvec, intr.K,
        dist if distort else np.zeros(5),
    )
    np.testing.assert_allclose(ours, theirs.reshape(-1, 2), atol=1e-8)


def test_camera_rays_match_cv2_undistort_points(measured_intrinsics, urdf_path):
    """camera_rays' z-normalised directions are cv2.undistortPoints' output."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(11)
    uv = np.column_stack([rng.uniform(0, 848, 25), rng.uniform(0, 480, 25)])

    ours = wc.camera_rays(
        uv, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path
    )["direction_camera"]
    theirs = cv2.undistortPoints(
        uv.reshape(-1, 1, 2), measured_intrinsics.K, np.zeros(5)
    ).reshape(-1, 2)
    theirs = np.column_stack([theirs, np.ones(len(theirs))])
    np.testing.assert_allclose(ours, theirs, atol=1e-9)


def test_camera_rays_origin_and_direction(measured_intrinsics, urdf_path):
    T = wc.wrist_camera_pose(None, "left", frame="world", optical=True, urdf_path=urdf_path)
    rays = wc.camera_rays(
        np.array([[measured_intrinsics.cx, measured_intrinsics.cy]]),
        None,
        "left",
        intrinsics=measured_intrinsics,
        urdf_path=urdf_path,
    )
    np.testing.assert_allclose(rays["origin"], T[:3, 3], atol=1e-12)
    np.testing.assert_allclose(rays["direction"][0], T[:3, 2], atol=1e-12)
    np.testing.assert_allclose(rays["direction_camera"][0], (0, 0, 1), atol=1e-12)


def test_unproject_scales_along_the_ray(measured_intrinsics, urdf_path):
    uv = np.array([[100.0, 90.0], [700.0, 400.0]])
    p1 = wc.unproject(uv, 0.5, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path)
    p2 = wc.unproject(uv, 1.0, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path)
    origin = wc.wrist_camera_pose(None, "left", frame="world", optical=True)[:3, 3]
    np.testing.assert_allclose(p2 - origin, 2.0 * (p1 - origin), atol=1e-12)

    with pytest.raises(ValueError):
        wc.unproject(uv, np.array([0.5, 0.6, 0.7]), None, "left", intrinsics=measured_intrinsics)


def test_project_points_in_link7_frame_matches_world(measured_intrinsics, urdf_path):
    q = wc.READY_POSE
    T7 = wc.link7_pose(q, "left", urdf_path=urdf_path)
    p7 = np.array([[0.15, -0.02, 0.15]])
    pw = p7 @ T7[:3, :3].T + T7[:3, 3]
    a = wc.project_points(
        p7, q, "left", intrinsics=measured_intrinsics, frame="link7", urdf_path=urdf_path
    )
    b = wc.project_points(
        pw, q, "left", intrinsics=measured_intrinsics, frame="world", urdf_path=urdf_path
    )
    np.testing.assert_allclose(a["uv"], b["uv"], atol=1e-9)
    np.testing.assert_allclose(a["z"], b["z"], atol=1e-12)


def test_roll_180_flips_the_image_about_the_principal_point(measured_intrinsics, urdf_path):
    """A 180 deg roll must map (u, v) -> (2cx - u, 2cy - v). That is 'upside down'."""
    T = wc.wrist_camera_pose(None, "left", frame="world", optical=True, urdf_path=urdf_path)
    p = T[:3, 3] + 0.4 * T[:3, 2] + 0.06 * T[:3, 0] + 0.03 * T[:3, 1]
    a = wc.project_points(p, None, "left", intrinsics=measured_intrinsics, urdf_path=urdf_path)
    b = wc.project_points(
        p, None, "left", intrinsics=measured_intrinsics, roll_180=True, urdf_path=urdf_path
    )
    cx, cy = measured_intrinsics.cx, measured_intrinsics.cy
    np.testing.assert_allclose(b["uv"], (2 * cx - a["uv"][0], 2 * cy - a["uv"][1]), atol=1e-9)
    assert b["z"] == pytest.approx(a["z"])


# --------------------------------------------------------------------------- #
# Extrinsics export
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("side", wc.SIDES)
def test_extrinsics_direction_conventions(side, urdf_path):
    """Each exported matrix must actually map the direction its name claims."""
    q = wc.READY_POSE
    c2r = np.eye(4)
    c2r[:3, :3] = wc.rpy_to_matrix((0.05, 0.1, -0.2))
    c2r[:3, 3] = (0.3, -0.4, 1.1)

    info = wc.wristcam_extrinsics(q, side, c2r=c2r, urdf_path=urdf_path)

    base_from_cam = info["base_from_camera"]
    cam_from_base = info["camera_from_base"]
    world_from_cam = info["world_from_camera"]
    cam_from_world = info["camera_from_world"]

    for name in ("base_from_camera", "camera_from_base", "world_from_camera", "camera_from_world"):
        assert_rigid(info[name], name, tol=1e-9)

    np.testing.assert_allclose(base_from_cam @ cam_from_base, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(world_from_cam @ cam_from_world, np.eye(4), atol=1e-12)

    # world_from_camera == C2R @ base_from_camera  (C2R is world_from_robot)
    np.testing.assert_allclose(world_from_cam, c2r @ base_from_cam, atol=1e-12)

    # base_from_camera really maps camera coords into the base frame: the camera
    # origin in camera coords is 0, and must land on the camera's base position.
    expected = wc.wrist_camera_pose(
        q, side, frame="base", optical=True, subframe="color", urdf_path=urdf_path
    )
    np.testing.assert_allclose(base_from_cam, expected, atol=1e-12)
    np.testing.assert_allclose(base_from_cam[:3, 3], expected[:3, 3], atol=1e-12)

    # extrinsic_3x4 has the same direction as the static rig's extrinsics.json
    # entries (world -> camera), and is the top 3 rows of camera_from_world.
    np.testing.assert_allclose(info["extrinsic_3x4"], cam_from_world[:3, :], atol=0)
    assert info["extrinsic_3x4"].shape == (3, 4)


def test_extrinsics_defaults_to_the_optical_frame(urdf_path):
    info = wc.wristcam_extrinsics(None, "left", urdf_path=urdf_path)
    assert info["optical"] is True
    assert info["frame_id"] == "left_wrist_camera_color_optical_frame"
    np.testing.assert_allclose(
        info["link7_from_camera"],
        wc.wrist_camera_optical_in_link7("left", urdf_path=urdf_path),
        atol=0,
    )

    link = wc.wristcam_extrinsics(None, "left", optical=False, urdf_path=urdf_path)
    assert link["frame_id"] == "left_wrist_camera_color_frame"


def test_extrinsics_records_provenance(urdf_path):
    K = wc.d405_nominal_intrinsics()
    info = wc.wristcam_extrinsics(None, "right", roll_180=True, intrinsics=K, urdf_path=urdf_path)
    assert info["roll_180"] is True
    assert info["intrinsics_source"] == "nominal"
    assert info["urdf_path"] == urdf_path
    assert "world_from_robot" in info["convention"]


def test_extrinsics_without_c2r_omits_world_keys(urdf_path):
    info = wc.wristcam_extrinsics(None, "left", urdf_path=urdf_path)
    for k in ("world_from_camera", "camera_from_world", "extrinsic_3x4", "world_from_base"):
        assert k not in info


def test_extrinsics_accepts_3x4_c2r(urdf_path):
    c2r4 = np.eye(4)
    c2r4[:3, 3] = (0.1, 0.2, 0.3)
    a = wc.wristcam_extrinsics(None, "left", c2r=c2r4, urdf_path=urdf_path)
    b = wc.wristcam_extrinsics(None, "left", c2r=c2r4[:3, :], urdf_path=urdf_path)
    np.testing.assert_allclose(a["world_from_camera"], b["world_from_camera"], atol=0)
    with pytest.raises(ValueError):
        wc.wristcam_extrinsics(None, "left", c2r=np.eye(3), urdf_path=urdf_path)


def test_save_wristcam_extrinsics(tmp_path, urdf_path):
    import json

    c2r = np.eye(4)
    c2r[:3, 3] = (1.0, 2.0, 3.0)
    path = wc.save_wristcam_extrinsics(
        str(tmp_path), wc.READY_POSE, "left", c2r=c2r, urdf_path=urdf_path
    )
    saved = np.load(path)
    expected = wc.wristcam_extrinsics(
        wc.READY_POSE, "left", c2r=c2r, urdf_path=urdf_path
    )["world_from_camera"]
    np.testing.assert_allclose(saved, expected, atol=0)

    meta = json.loads((tmp_path / "wristcam_extrinsics_left.json").read_text())
    assert meta["saved_matrix"] == "world_from_camera"
    assert meta["frame_id"] == "left_wrist_camera_color_optical_frame"
    assert meta["roll_180"] is False


def test_save_wristcam_extrinsics_without_c2r_saves_base_frame(tmp_path, urdf_path):
    import json

    path = wc.save_wristcam_extrinsics(str(tmp_path), None, "right", urdf_path=urdf_path)
    meta = json.loads((tmp_path / "wristcam_extrinsics_right.json").read_text())
    assert meta["saved_matrix"] == "base_from_camera"
    np.testing.assert_allclose(
        np.load(path),
        wc.wrist_camera_pose(None, "right", frame="base", optical=True, urdf_path=urdf_path),
        atol=0,
    )


# --------------------------------------------------------------------------- #
# Argument validation
# --------------------------------------------------------------------------- #


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        wc.wrist_camera_pose_in_link7("middle")
    with pytest.raises(ValueError):
        wc.wrist_camera_pose_in_link7("left", subframe="fisheye")
    with pytest.raises(ValueError):
        wc.wrist_camera_pose(None, "left", frame="elbow")
    with pytest.raises(ValueError):
        wc.wrist_camera_pose(None, "left", frame="link7", world_from_base=np.eye(4))
    with pytest.raises(ValueError):
        wc.wrist_camera_pose(None, "left", frame="base", world_from_base=np.eye(4))


def test_frame_and_joint_names():
    assert wc.link7_frame("left") == "openarm_left_link7"
    assert wc.camera_link_frame("right") == "right_wrist_camera_link"
    assert wc.mount_link_frame("left") == "left_wrist_camera_mount_link"
    assert wc.optical_frame_name("left", "depth") == "left_wrist_camera_depth_optical_frame"
    assert wc.subframe_name("right", "infra2") == "right_wrist_camera_infra2_frame"
    assert wc.chain_joint_names("left") == (
        "left_wrist_camera_mount_joint",
        "left_wrist_camera_joint",
        "left_wrist_camera_link_joint",
    )


def test_hardware_constants_match_the_urdf(urdf_path):
    import xml.etree.ElementTree as ET

    root = ET.parse(urdf_path).getroot()
    for link in root.iter("link"):
        if link.get("name") == "left_wrist_camera_link":
            mass = float(link.find("inertial/mass").get("value"))
            box = tuple(
                float(v) for v in link.find("collision/geometry/box").get("size").split()
            )
            assert mass == pytest.approx(wc.D405_MASS_KG)
            assert box == pytest.approx(wc.D405_COLLISION_BOX_M)
        if link.get("name") == "left_wrist_camera_mount_link":
            mass = float(link.find("inertial/mass").get("value"))
            assert mass == pytest.approx(wc.WRIST_CAM_BRACKET_MASS_KG)
