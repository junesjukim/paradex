"""Regression tests for the OpenArm MuJoCo backend + headless renderer.

Run with::

    export PYTHONPATH=$PWD MUJOCO_GL=egl
    python -m pytest tests/test_openarm_mujoco.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("MUJOCO_GL", "egl")

from paradex.simulator.openarm_mujoco import (  # noqa: E402
    ACTUATED_JOINT_NAMES,
    DEFAULT_GRID_CAMERAS,
    MIMIC_LAW,
    N_ACTUATED,
    OpenArmMujoco,
    VideoRecorder,
    _topological_mimic_order,
    expand_mimic,
    resolve_urdf_path,
)

import importlib.util  # noqa: E402

_CLI_PATH = os.path.join(_REPO_ROOT, "tools", "openarm", "render_openarm.py")
_spec = importlib.util.spec_from_file_location("_u5_render_openarm", _CLI_PATH)
render_openarm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_openarm)  # loaded by path: no sys.path pollution

DEMOS = render_openarm.DEMOS
JOINT_GROUPS = render_openarm.JOINT_GROUPS
load_trajectory = render_openarm.load_trajectory
render_main = render_openarm.main
make_demo = render_openarm.make_demo

# Zero-pose forward kinematics, world frame.  Independently verified with both
# pinocchio and MuJoCo -- these are the project's ground-truth fixtures.
ZERO_POSE_FK = {
    "openarm_left_link7": (0.0000, 0.1535, 0.2620),
    "openarm_right_link7": (0.0000, -0.1535, 0.2620),
    "left_wrist_camera_link": (0.1051, 0.1624, 0.1916),
    "right_wrist_camera_link": (0.1051, -0.1444, 0.1916),
    "left_hand_base_link": (0.0000, 0.1535, 0.2065),
    "camera": (0.0441, 0.0000, 0.8791),
}

PYTHON = sys.executable


@pytest.fixture(scope="module")
def sim():
    s = OpenArmMujoco(mode="kinematic", verbose=False)
    yield s
    s.close()


@pytest.fixture(scope="module")
def sim_pos():
    s = OpenArmMujoco(mode="position", verbose=False)
    yield s
    s.close()


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


def test_urdf_resolves():
    path = resolve_urdf_path()
    assert os.path.isfile(path)
    assert path.endswith("v10_complete_mujoco.urdf"), (
        "only the '_mujoco' URDF variant loads in MuJoCo"
    )


#: The 28-DOF command layout every other OpenArm unit codes against.  Written out
#: literally: a (N, 28) array carries no names, so this ORDER is the contract.
#: Changing it silently re-interprets every recorded trajectory in the project.
CANONICAL_JOINT_ORDER = [
    "openarm_head_pitch",
    "openarm_head_yaw",
    "openarm_left_joint1",
    "openarm_left_joint2",
    "openarm_left_joint3",
    "openarm_left_joint4",
    "openarm_left_joint5",
    "openarm_left_joint6",
    "openarm_left_joint7",
    "openarm_right_joint1",
    "openarm_right_joint2",
    "openarm_right_joint3",
    "openarm_right_joint4",
    "openarm_right_joint5",
    "openarm_right_joint6",
    "openarm_right_joint7",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_1_joint",
    "left_hand_ring_1_joint",
    "left_hand_little_1_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_1_joint",
    "right_hand_ring_1_joint",
    "right_hand_little_1_joint",
]


def test_canonical_joint_order_is_frozen():
    assert list(ACTUATED_JOINT_NAMES) == CANONICAL_JOINT_ORDER
    assert list(OpenArmMujoco.actuated_joint_names) == CANONICAL_JOINT_ORDER
    for group, sl in JOINT_GROUPS.items():
        names = CANONICAL_JOINT_ORDER[sl]
        assert names, group
        if group == "head":
            assert all("head" in n for n in names)
        else:
            side, part = group.split("_")
            assert all(n.startswith(f"openarm_{side}_joint") for n in names) or all(
                n.startswith(f"{side}_hand_") for n in names
            ), (group, names)
    assert sum(len(CANONICAL_JOINT_ORDER[s]) for s in JOINT_GROUPS.values()) == 28


def test_model_dimensions(sim):
    assert sim.model.nq == 40
    assert sim.model.nv == 40
    assert sim.model.njnt == 40
    assert sim.model.nbody == 86
    assert len(ACTUATED_JOINT_NAMES) == N_ACTUATED == 28
    assert len(MIMIC_LAW) == 12
    assert len(set(ACTUATED_JOINT_NAMES)) == 28
    assert set(ACTUATED_JOINT_NAMES).isdisjoint(MIMIC_LAW)


def test_scene_augmentation(sim):
    """The bare URDF has no cameras/lights/floor -- the wrapper must add them."""
    assert sim.model.ncam >= 6, sim.camera_names
    assert sim.model.nlight >= 2
    for name in ("front", "side", "top", "wrist_left", "wrist_right"):
        assert name in sim.camera_names
    # every camera the "grid" pseudo-camera will ask for must exist
    assert sim.grid_cameras
    assert all(n in sim.camera_names for n in sim.grid_cameras)
    import mujoco

    assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "openarm_floor") >= 0


def test_grid_falls_back_when_wrist_cameras_are_disabled():
    """DEFAULT_GRID_CAMERAS names a wrist camera, which is optional."""
    s = OpenArmMujoco(mode="kinematic", add_wrist_cameras=False, verbose=False)
    try:
        assert "wrist_right" not in s.camera_names
        assert "wrist_right" in DEFAULT_GRID_CAMERAS  # the trap this guards
        assert all(c in s.camera_names for c in s.grid_cameras)
        frame = s.render(camera="grid", width=320, height=240)  # must not raise
        assert frame.shape == (240, 320, 3)
    finally:
        s.close()


def test_position_mode_has_actuators_and_equalities(sim_pos):
    assert sim_pos.model.nu == 28, "position mode must add one actuator per joint"
    assert sim_pos.model.neq == 12, "the 12 <mimic> couplings must become equalities"


def test_zero_pose_forward_kinematics(sim):
    sim.reset()
    sim.set_qpos(np.zeros(N_ACTUATED))
    for link, expected in ZERO_POSE_FK.items():
        got = sim.get_link_pose(link)[:3, 3]
        assert np.allclose(got, expected, atol=1e-4), f"{link}: {got} != {expected}"


def test_get_link_pose_is_homogeneous(sim):
    sim.reset()
    T = sim.get_link_pose("openarm_left_link7")
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
    # ... and it must be *this* link, not the world body or a constant
    assert np.allclose(T[:3, 3], ZERO_POSE_FK["openarm_left_link7"], atol=1e-4)
    assert not np.allclose(T, np.eye(4))
    assert not np.allclose(
        T[:3, 3], sim.get_link_pose("openarm_right_link7")[:3, 3]
    )


def test_forward_kinematics_matches_yourdfpy_at_a_non_zero_pose(sim):
    """Independent FK oracle -- catches any joint-name -> qpos-index mistake.

    The zero pose cannot catch a permuted index table (every angle is 0), so
    cross-check a random in-range pose against yourdfpy, which resolves the URDF
    by joint *name*.

    NOTE: `*_hand_thumb_tip` is deliberately excluded. yourdfpy implements the
    naive one-pass mimic expansion and freezes `thumb_4` at 0 (it even warns
    about it), which is exactly the trap this module works around -- see
    test_thumb_4_chain_moves_the_thumb_tip.
    """
    yourdfpy = pytest.importorskip("yourdfpy")
    urdf = yourdfpy.URDF.load(
        resolve_urdf_path(),
        build_scene_graph=True,
        load_meshes=False,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
    )
    assert set(urdf.actuated_joint_names) == set(ACTUATED_JOINT_NAMES)

    rng = np.random.default_rng(7)
    q = sim.joint_lower + rng.random(N_ACTUATED) * (sim.joint_upper - sim.joint_lower)
    urdf.update_cfg(dict(zip(ACTUATED_JOINT_NAMES, q)))
    sim.set_qpos(q)

    for link in (
        "openarm_left_link7",
        "openarm_right_link7",
        "openarm_left_link3",
        "openarm_right_link5",
        "left_hand_middle_tip",
        "right_hand_index_tip",
        "left_hand_base_link",
        "left_wrist_camera_link",
        "right_wrist_camera_link",
        "camera",
    ):
        expected = urdf.get_transform(link, urdf.base_link)[:3, 3]
        got = sim.get_link_pose(link)[:3, 3]
        assert np.allclose(got, expected, atol=1e-6), f"{link}: {got} != {expected}"
    sim.reset()


def test_thumb_4_chain_moves_the_thumb_tip(sim):
    """A frozen thumb_4 is not just a joint-angle difference -- it moves the tip."""
    import mujoco

    q = np.zeros(N_ACTUATED)
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_2_joint")] = 0.45
    sim.set_qpos(q)
    chained = sim.get_link_pose("left_hand_thumb_tip")[:3, 3].copy()

    # same state but with the chained follower forced to zero (the naive result)
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT,
                            "left_hand_thumb_4_joint")
    sim.data.qpos[sim.model.jnt_qposadr[jid]] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    naive = sim.get_link_pose("left_hand_thumb_tip")[:3, 3].copy()

    assert np.linalg.norm(chained - naive) > 1e-4, (
        "thumb_4 has no effect on the tip -- this test cannot detect the bug"
    )
    sim.reset()


def test_unknown_link_raises(sim):
    with pytest.raises(KeyError):
        sim.get_link_pose("no_such_link")


def test_home_pose(sim):
    q = OpenArmMujoco.home_qpos()
    assert q.shape == (N_ACTUATED,)
    assert q[ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] == pytest.approx(1.57)
    assert q[ACTUATED_JOINT_NAMES.index("openarm_left_joint5")] == pytest.approx(1.57)
    assert q[ACTUATED_JOINT_NAMES.index("openarm_right_joint5")] == pytest.approx(-1.57)
    sim.set_qpos(q)
    assert np.allclose(sim.get_qpos(), q)


# --------------------------------------------------------------------------- #
# mimic law
# --------------------------------------------------------------------------- #


def test_mimic_law_multipliers_match_the_urdf():
    """Pin every multiplier to the literal value in v10_complete_mujoco.urdf.

    Without this, every other mimic assertion in this file is self-consistent
    with whatever MIMIC_LAW happens to say.
    """
    for side in ("left", "right"):
        assert MIMIC_LAW[f"{side}_hand_thumb_3_joint"] == (
            f"{side}_hand_thumb_2_joint", 1.2953
        )
        assert MIMIC_LAW[f"{side}_hand_thumb_4_joint"] == (
            f"{side}_hand_thumb_3_joint", 0.8962
        )
        for finger in ("index", "middle", "ring", "little"):
            assert MIMIC_LAW[f"{side}_hand_{finger}_2_joint"] == (
                f"{side}_hand_{finger}_1_joint", 1.1545
            )


def test_mimic_law_matches_the_urdf_source():
    """Parse the <mimic> tags straight out of the URDF and compare."""
    import xml.etree.ElementTree as ET

    root = ET.parse(resolve_urdf_path()).getroot()
    from_urdf = {}
    for joint in root.iter("joint"):
        mimic = joint.find("mimic")
        if mimic is None:
            continue
        from_urdf[joint.get("name")] = (
            mimic.get("joint"),
            float(mimic.get("multiplier")),
        )
        assert float(mimic.get("offset", 0.0)) == 0.0, joint.get("name")
    assert from_urdf == dict(MIMIC_LAW)


def test_expand_mimic_resolves_the_thumb_chain():
    out = expand_mimic({"left_hand_thumb_2_joint": 0.3})
    assert out["left_hand_thumb_3_joint"] == pytest.approx(0.3 * 1.2953)
    # a naive one-pass expansion would leave thumb_4 at 0.0
    assert out["left_hand_thumb_4_joint"] == pytest.approx(0.3 * 1.2953 * 0.8962)
    assert out["left_hand_thumb_4_joint"] > 1e-3
    # drivers must be left untouched
    assert out["left_hand_thumb_2_joint"] == pytest.approx(0.3)


def test_topological_mimic_order_handles_deep_chains_and_cycles():
    law = {"B": ("A", 2.0), "C": ("B", 3.0), "D": ("C", 5.0)}
    order = _topological_mimic_order(law)
    assert order.index("B") < order.index("C") < order.index("D")
    resolved = {"A": 1.0}
    for follower in order:
        driver, mult = law[follower]
        resolved[follower] = mult * resolved[driver]
    assert resolved["D"] == pytest.approx(30.0)  # a 2-bucket sort would give 0

    with pytest.raises(ValueError, match="cyclic"):
        _topological_mimic_order({"X": ("Y", 1.0), "Y": ("X", 1.0)})


#: distinct value per finger so a permuted index table cannot hide
_FINGER_COMMAND = {"index": 0.4, "middle": 0.7, "ring": 1.0, "little": 1.3}


def _mimic_command() -> np.ndarray:
    q = np.zeros(N_ACTUATED)
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_1_joint")] = 1.1
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_2_joint")] = 0.35
    q[ACTUATED_JOINT_NAMES.index("right_hand_thumb_2_joint")] = 0.22
    for finger, value in _FINGER_COMMAND.items():
        q[ACTUATED_JOINT_NAMES.index(f"left_hand_{finger}_1_joint")] = value
        q[ACTUATED_JOINT_NAMES.index(f"right_hand_{finger}_1_joint")] = value * 0.8
    return q


def test_mimic_law_kinematic_mode(sim):
    sim.set_qpos(_mimic_command())
    named = sim.get_named_qpos()
    # literal expected values -- NOT derived from MIMIC_LAW, so a wrong
    # multiplier or a wrong driver in the table fails here.
    assert named["left_hand_thumb_2_joint"] == pytest.approx(0.35)
    assert named["left_hand_thumb_3_joint"] == pytest.approx(0.35 * 1.2953, abs=1e-9)
    assert named["left_hand_thumb_4_joint"] == pytest.approx(
        0.35 * 1.2953 * 0.8962, abs=1e-9
    )
    assert named["right_hand_thumb_3_joint"] == pytest.approx(0.22 * 1.2953, abs=1e-9)
    assert named["right_hand_thumb_4_joint"] == pytest.approx(
        0.22 * 1.2953 * 0.8962, abs=1e-9
    )
    for finger, value in _FINGER_COMMAND.items():
        assert named[f"left_hand_{finger}_1_joint"] == pytest.approx(value)
        assert named[f"left_hand_{finger}_2_joint"] == pytest.approx(
            value * 1.1545, abs=1e-9
        )
        assert named[f"right_hand_{finger}_2_joint"] == pytest.approx(
            value * 0.8 * 1.1545, abs=1e-9
        )
    assert sim.mimic_residual() < 1e-9
    sim.reset()


def test_mimic_law_position_mode(sim_pos):
    """Here the 12 couplings come from MuJoCo <equality> solving, not from us."""
    sim_pos.reset()
    sim_pos.set_qpos(_mimic_command())
    sim_pos.settle(2.5)
    named = sim_pos.get_named_qpos()
    # literal expected values, same as the kinematic-mode test
    assert named["left_hand_thumb_2_joint"] == pytest.approx(0.35, abs=5e-3)
    assert named["left_hand_thumb_3_joint"] == pytest.approx(0.35 * 1.2953, abs=5e-3)
    assert named["left_hand_thumb_4_joint"] == pytest.approx(
        0.35 * 1.2953 * 0.8962, abs=5e-3
    )
    assert named["left_hand_thumb_4_joint"] > 1e-3
    for finger, value in _FINGER_COMMAND.items():
        assert named[f"left_hand_{finger}_1_joint"] == pytest.approx(value, abs=5e-3)
        assert named[f"left_hand_{finger}_2_joint"] == pytest.approx(
            value * 1.1545, abs=5e-3
        )
    assert sim_pos.mimic_residual() < 1e-3


def test_mimic_order_is_a_valid_topological_order():
    """Guards the module-level _MIMIC_ORDER itself, not just the helper."""
    from paradex.simulator import openarm_mujoco as mod

    assert set(mod._MIMIC_ORDER) == set(MIMIC_LAW)
    seen: set = set()
    for follower in mod._MIMIC_ORDER:
        driver = MIMIC_LAW[follower][0]
        if driver in MIMIC_LAW:
            assert driver in seen, (
                f"{follower} is resolved before its driver {driver}; the chained "
                "thumb would freeze at 0"
            )
        seen.add(follower)
    for side in ("left", "right"):
        assert mod._MIMIC_ORDER.index(f"{side}_hand_thumb_3_joint") < \
            mod._MIMIC_ORDER.index(f"{side}_hand_thumb_4_joint")


def test_reset_seeds_the_controllers_with_what_it_applied(sim_pos):
    """reset() must not push the raw argument into data.ctrl."""
    q = OpenArmMujoco.home_qpos()
    j = ACTUATED_JOINT_NAMES.index("openarm_left_joint4")
    q[j] = 99.0  # far outside [0, 2.443461]
    applied = sim_pos.reset(q, on_violation="clamp")
    assert applied[j] == pytest.approx(sim_pos.joint_upper[j])
    assert np.allclose(sim_pos.get_ctrl(), applied), (
        "data.ctrl disagrees with the pose reset() actually applied"
    )
    assert np.allclose(sim_pos.get_qpos(), applied)
    # column-vector input must not tear the state either
    sim_pos.reset(OpenArmMujoco.home_qpos().reshape(-1, 1))
    assert np.allclose(sim_pos.get_ctrl(), OpenArmMujoco.home_qpos())
    sim_pos.reset()


def test_position_mode_set_qpos_only_writes_ctrl(sim_pos):
    """The robot must not teleport -- it has to be driven there by the actuators."""
    sim_pos.reset()
    before = sim_pos.get_full_qpos().copy()
    target = OpenArmMujoco.home_qpos()
    sim_pos.set_qpos(target)
    assert np.allclose(sim_pos.get_ctrl(), target)
    assert np.allclose(sim_pos.get_full_qpos(), before), (
        "set_qpos() teleported data.qpos in position mode"
    )
    sim_pos.settle(3.0)
    assert np.allclose(sim_pos.get_qpos(), target, atol=5e-3)
    sim_pos.reset()


def test_unlimited_joints_are_neither_checked_nor_clamped(sim):
    """MuJoCo writes jnt_range=[0,0] for a continuous joint; clipping to that
    would silently pin the command to zero.

    This URDF has no continuous joints, so fake one to exercise the guard.
    """
    sim.reset()
    j = ACTUATED_JOINT_NAMES.index("openarm_head_yaw")
    saved = (sim.joint_limited.copy(), sim.joint_lower.copy(),
             sim.joint_upper.copy())
    try:
        sim.joint_limited[j] = False
        sim.joint_lower[j] = 0.0
        sim.joint_upper[j] = 0.0
        q = np.zeros(N_ACTUATED)
        q[j] = 3.0  # way outside the fake [0, 0] "range"
        q[ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] = 9.0  # a real violation
        assert sim.check_qpos(q)["n_violations"] == 1  # only the real one
        applied = sim.set_qpos(q, on_violation="clamp")
        assert applied[j] == pytest.approx(3.0), "unlimited joint was clamped to 0"
    finally:
        sim.joint_limited[:], sim.joint_lower[:], sim.joint_upper[:] = saved
        sim.reset()


def test_reset_rejects_out_of_limit_when_asked(sim_pos):
    q = np.zeros(N_ACTUATED)
    q[ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] = 99.0
    with pytest.raises(ValueError, match="joint limit"):
        sim_pos.reset(q, on_violation="raise")
    sim_pos.reset()


def test_both_modes_agree_on_static_pose(sim, sim_pos):
    q = OpenArmMujoco.home_qpos()
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_2_joint")] = 0.4
    q[ACTUATED_JOINT_NAMES.index("right_hand_index_1_joint")] = 1.0
    q[ACTUATED_JOINT_NAMES.index("openarm_head_yaw")] = 0.5

    sim.reset()
    sim.set_qpos(q)
    sim_pos.reset()
    sim_pos.set_qpos(q)
    sim_pos.settle(3.0)

    assert np.allclose(sim_pos.get_qpos(), sim.get_qpos(), atol=5e-3), (
        "position-controlled pose diverged from the kinematic pose: max err "
        f"{np.abs(sim_pos.get_qpos() - sim.get_qpos()).max():.4f} rad"
    )
    for link in ("openarm_left_link7", "openarm_right_link7", "left_hand_thumb_tip"):
        p_kin = sim.get_link_pose(link)[:3, 3]
        p_pos = sim_pos.get_link_pose(link)[:3, 3]
        assert np.allclose(p_kin, p_pos, atol=5e-3), f"{link}: {p_kin} vs {p_pos}"


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #


def test_nan_command_is_rejected(sim):
    # explicitly establish a NON-zero baseline so that "wrote the finite parts
    # of the command and dropped the NaN" would also fail this test
    sim.set_qpos(OpenArmMujoco.home_qpos())
    before = sim.get_qpos().copy()
    assert np.abs(before).max() > 1.0

    q = np.zeros(N_ACTUATED)
    q[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sim.set_qpos(q)
    assert np.allclose(sim.get_qpos(), before), "NaN must not reach data.qpos"
    assert np.isfinite(sim.get_full_qpos()).all()

    q[3] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        sim.set_qpos(q)
    assert np.allclose(sim.get_qpos(), before)
    sim.reset()


def test_unknown_on_violation_is_rejected_even_for_a_valid_command(sim):
    with pytest.raises(ValueError, match="on_violation"):
        sim.set_qpos(np.zeros(N_ACTUATED), on_violation="clmap")


def test_out_of_limit_command_is_rejected_not_silently_written(sim):
    sim.reset()
    q = np.zeros(N_ACTUATED)
    j = ACTUATED_JOINT_NAMES.index("openarm_left_joint4")  # range 0 .. 2.443461
    q[j] = 5.0
    report = sim.check_qpos(q)
    assert report["n_violations"] == 1
    assert report["violations"][0][0] == "openarm_left_joint4"

    with pytest.raises(ValueError, match="joint limit"):
        sim.set_qpos(q)
    assert sim.get_qpos()[j] == pytest.approx(0.0), "rejected command must not apply"

    applied = sim.set_qpos(q, on_violation="clamp")
    assert applied[j] == pytest.approx(sim.joint_upper[j])
    assert sim.get_qpos()[j] == pytest.approx(sim.joint_upper[j])
    sim.reset()


def test_wrong_length_command_raises(sim):
    with pytest.raises(ValueError, match="expected 28"):
        sim.set_qpos(np.zeros(7))


def test_set_named(sim):
    sim.reset()
    sim.set_named({"openarm_head_yaw": 0.4, "openarm_right_joint1": 0.25})
    named = sim.get_named_qpos()
    assert named["openarm_head_yaw"] == pytest.approx(0.4)
    assert named["openarm_right_joint1"] == pytest.approx(0.25)
    assert named["openarm_left_joint1"] == pytest.approx(0.0)
    with pytest.raises(KeyError):
        sim.set_named({"left_hand_thumb_3_joint": 0.1})  # mimic follower, not actuated
    sim.reset()


def test_joint_limits_match_the_datasheet(sim):
    lo = dict(zip(ACTUATED_JOINT_NAMES, sim.joint_lower))
    hi = dict(zip(ACTUATED_JOINT_NAMES, sim.joint_upper))
    assert lo["openarm_left_joint1"] == pytest.approx(-3.490659, abs=1e-5)
    assert hi["openarm_left_joint1"] == pytest.approx(1.396263, abs=1e-5)
    assert lo["openarm_right_joint1"] == pytest.approx(-1.396263, abs=1e-5)
    assert hi["openarm_right_joint1"] == pytest.approx(3.490659, abs=1e-5)
    assert lo["openarm_left_joint4"] == pytest.approx(0.0, abs=1e-6)
    assert hi["openarm_left_joint4"] == pytest.approx(2.443461, abs=1e-5)
    assert hi["left_hand_thumb_1_joint"] == pytest.approx(2.0943951, abs=1e-6)
    assert hi["left_hand_thumb_2_joint"] == pytest.approx(0.474555024, abs=1e-8)
    assert hi["left_hand_index_1_joint"] == pytest.approx(1.52855936, abs=1e-8)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "camera", ["front", "side", "top", "shoulder", "closeup", "wrist_left",
               "wrist_right", None]
)
def test_render_single_camera(sim, camera):
    sim.set_qpos(OpenArmMujoco.home_qpos())
    frame = sim.render(camera=camera, width=320, height=240)
    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert frame.var() > 1.0, f"camera {camera} rendered a flat/black frame"
    assert frame.max() > 20, f"camera {camera} rendered an all-black frame"


def test_render_grid(sim):
    sim.set_qpos(OpenArmMujoco.home_qpos())
    frame = sim.render(camera="grid", width=640, height=480)
    assert frame.shape == (480, 640, 3)
    assert frame.dtype == np.uint8
    assert frame.var() > 1.0

    n = len(sim.grid_cameras)
    cols = 1 if n == 1 else 2
    rows = int(np.ceil(n / cols))
    h, w = 480 // rows, 640 // cols
    for i in range(n):  # only the occupied tiles; blanks are legitimately flat
        r, c = divmod(i, cols)
        tile = frame[r * h:(r + 1) * h, c * w:(c + 1) * w]
        assert tile.var() > 1.0, f"tile {i} ({sim.grid_cameras[i]}) is flat"


def test_render_tiled_list(sim):
    sim.set_qpos(OpenArmMujoco.home_qpos())
    frame = sim.render(camera=["front", "side"], width=640, height=240)
    assert frame.shape == (240, 640, 3)
    left, right = frame[:, :320], frame[:, 320:]
    assert left.var() > 1.0 and right.var() > 1.0
    # front and side are genuinely different viewpoints
    assert np.abs(left.astype(int) - right.astype(int)).mean() > 2.0


def test_render_actually_shows_the_robot(sim):
    """A frame containing only sky + floor still has plenty of variance.

    So instead assert that the image *responds to the robot state*: two very
    different poses must produce visibly different pixels.
    """
    sim.reset()
    a = sim.render(camera="front", width=320, height=240).astype(np.int16)
    q = OpenArmMujoco.home_qpos()
    q[ACTUATED_JOINT_NAMES.index("openarm_left_joint2")] = -2.0
    q[ACTUATED_JOINT_NAMES.index("openarm_right_joint2")] = 2.0
    sim.set_qpos(q)
    b = sim.render(camera="front", width=320, height=240).astype(np.int16)
    diff = np.abs(a - b)
    assert diff.mean() > 2.0, "the render does not react to the robot pose"
    assert (diff.max(axis=2) > 30).sum() > 500, "too few pixels changed"
    sim.reset()


def test_depth_render(sim):
    sim.reset()
    depth = sim.render(camera="front", width=160, height=120, depth=True)
    assert depth.shape == (120, 160)
    assert np.isfinite(depth).any()
    with pytest.raises(ValueError, match="single camera"):
        sim.render(camera="grid", width=160, height=120, depth=True)


def test_render_unknown_camera_raises(sim):
    with pytest.raises(KeyError):
        sim.render(camera="no_such_camera", width=64, height=64)


def test_render_exceeding_framebuffer_raises(sim):
    with pytest.raises(ValueError, match="offscreen framebuffer"):
        sim.render(camera="front", width=9000, height=9000)


def test_wrist_camera_looks_at_the_hand(sim):
    """20 deg off link7 +Z, pointing at the grasp region."""
    import mujoco

    sim.set_qpos(np.zeros(N_ACTUATED))
    for side in ("left", "right"):
        cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, f"wrist_{side}")
        assert cid >= 0
        forward = -sim.data.cam_xmat[cid].reshape(3, 3)[:, 2]
        z7 = sim.get_link_pose(f"openarm_{side}_link7")[:3, 2]
        angle = np.degrees(np.arccos(np.clip(forward @ z7, -1, 1)))
        assert angle == pytest.approx(20.0, abs=0.1), f"{side}: {angle}"

        # the fingertips must be inside the D405 field of view
        tip = sim.get_link_pose(f"{side}_hand_middle_tip")[:3, 3]
        v = tip - sim.data.cam_xpos[cid]
        off_axis = np.degrees(np.arccos(np.clip(forward @ (v / np.linalg.norm(v)),
                                                -1, 1)))
        assert off_axis < 29.0, f"{side} fingertip {off_axis:.1f} deg off-axis"


# --------------------------------------------------------------------------- #
# video
# --------------------------------------------------------------------------- #


def _count_frames(path: str) -> int:
    import cv2

    assert os.path.exists(path), f"{path} does not exist"
    assert os.path.getsize(path) > 0, f"{path} is empty"
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f"cv2 could not open {path} (missing FFMPEG backend?)"
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def test_recorder_writes_expected_frame_count(sim, tmp_path):
    out = str(tmp_path / "rec.mp4")
    traj = make_demo("home", 12, sim.joint_lower, sim.joint_upper)
    with sim.recorder(out, fps=10, camera="front", width=320, height=240) as rec:
        for q in traj:
            sim.set_qpos(q)
            rec.grab()
    assert rec.n_frames == 12
    assert rec.result_path == os.path.abspath(out)
    assert _count_frames(out) == 12
    # no intermediate mp4v file left behind
    assert not os.path.exists(os.path.splitext(out)[0] + "_mp4v_tmp.mp4")
    # close() is idempotent and must not claim a path it did not write
    assert rec.close() == os.path.abspath(out)
    sim.reset()


def test_recorder_handles_a_dot_mp4_parent_directory(sim, tmp_path):
    """str.replace('.mp4','') would mangle this path and lose every frame."""
    weird = tmp_path / "run.mp4.d"
    weird.mkdir()
    out = str(weird / "clip.mp4")
    sim.reset()
    with sim.recorder(out, fps=5, camera="front", width=160, height=120) as rec:
        for _ in range(4):
            rec.grab()
    assert rec.n_frames == 4
    assert rec.result_path == os.path.abspath(out)
    assert _count_frames(out) == 4


def test_recorder_with_no_frames_reports_no_video(sim, tmp_path):
    out = str(tmp_path / "empty.mp4")
    with sim.recorder(out, fps=5, camera="front") as rec:
        pass
    assert rec.n_frames == 0
    assert rec.result_path is None
    assert rec.close() is None, "a second close() must not invent a path"
    assert not os.path.exists(out)


def test_grab_after_close_raises(sim, tmp_path):
    rec = VideoRecorder(sim, str(tmp_path / "x.mp4"), fps=5, camera="front",
                        width=160, height=120)
    rec.grab()
    rec.close()
    with pytest.raises(RuntimeError, match="closed"):
        rec.grab()


def test_recorder_rejects_non_uint8_frames(sim, tmp_path):
    rec = VideoRecorder(sim, str(tmp_path / "y.mp4"), fps=5, camera="front")
    with pytest.raises(ValueError, match="uint8"):
        rec.grab(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="HxWx3"):
        rec.grab(np.zeros((8, 8), dtype=np.uint8))


def test_record_helper_returns_stats(sim, tmp_path):
    out = str(tmp_path / "rec2.mp4")
    traj = make_demo("wave", 8, sim.joint_lower, sim.joint_upper)
    stats = sim.record(traj, out, fps=8, camera=["front", "wrist_right"],
                       width=320, height=120)
    assert stats["n_frames"] == 8
    assert stats["path"] == os.path.abspath(out)
    assert stats["n_nan"] == 0
    assert stats["n_limit_violations"] == 0
    assert stats["max_mimic_residual"] < 1e-6
    assert stats["qpos"].shape == (8, N_ACTUATED)
    assert np.allclose(stats["qpos"], traj, atol=1e-9)
    assert stats["elapsed_sec"] > 0 and stats["achieved_fps"] > 0
    assert _count_frames(out) == 8
    sim.reset()


def test_record_with_empty_source_reports_no_path(sim, tmp_path):
    out = str(tmp_path / "none.mp4")
    stats = sim.record([], out, fps=8, camera="front", width=160, height=120)
    assert stats["n_frames"] == 0
    assert stats["path"] is None, "must not hand out a path to a missing file"
    assert not os.path.exists(out)


def test_recorder_does_not_mask_a_loop_exception(sim, tmp_path):
    out = str(tmp_path / "boom.mp4")
    with pytest.raises(ZeroDivisionError):
        with sim.recorder(out, fps=5, camera="front", width=160, height=120) as rec:
            rec.grab()
            raise ZeroDivisionError("caller's bug")


def test_class_level_tables_are_immutable():
    with pytest.raises((TypeError, AttributeError)):
        OpenArmMujoco.actuated_joint_names.append("nope")  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        OpenArmMujoco.mimic_law["nope"] = ("x", 1.0)  # type: ignore[index]


def test_render_context_cache_is_bounded(sim):
    sim.reset()
    for w in range(120, 120 + 3 * OpenArmMujoco.MAX_RENDER_CONTEXTS, 3):
        sim.render(camera="front", width=w, height=90)
    assert len(sim._renderers) <= OpenArmMujoco.MAX_RENDER_CONTEXTS
    # the cache must stay usable after eviction
    assert sim.render(camera="front", width=160, height=120).shape == (120, 160, 3)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("demo", DEMOS)
@pytest.mark.parametrize("n_frames", [1, 2, 31])
def test_demos_have_the_requested_length_and_stay_in_range(sim, demo, n_frames):
    traj = make_demo(demo, n_frames, sim.joint_lower, sim.joint_upper)
    assert traj.shape == (n_frames, N_ACTUATED)
    assert np.isfinite(traj).all()
    for row in traj:
        assert sim.check_qpos(row)["n_violations"] == 0


@pytest.mark.parametrize("demo", DEMOS)
def test_demos_reject_non_positive_frame_counts(sim, demo):
    for bad in (0, -1):
        with pytest.raises(ValueError, match="frames"):
            make_demo(demo, bad, sim.joint_lower, sim.joint_upper)


def test_demos_actually_move_the_robot(sim):
    """np.clip() at the end of make_demo makes 'in range' free -- so also assert
    that each demo does what its name says."""
    span = sim.joint_upper - sim.joint_lower

    sweep = make_demo("sweep", 200, sim.joint_lower, sim.joint_upper)
    covered = (sweep.max(axis=0) - sweep.min(axis=0)) / span
    assert covered.min() > 0.6, (
        f"sweep barely moves {ACTUATED_JOINT_NAMES[int(np.argmin(covered))]}"
    )

    home = make_demo("home", 40, sim.joint_lower, sim.joint_upper)
    assert np.allclose(home[0], np.zeros(N_ACTUATED), atol=1e-9)
    assert np.allclose(home[-1], OpenArmMujoco.home_qpos(), atol=1e-9)

    reach = make_demo("reach", 40, sim.joint_lower, sim.joint_upper)
    assert np.allclose(reach[0], OpenArmMujoco.home_qpos(), atol=1e-9)
    assert np.allclose(reach[-1], OpenArmMujoco.home_qpos(), atol=1e-6)
    fingers = [ACTUATED_JOINT_NAMES.index(f"{s}_hand_{f}_1_joint")
               for s in ("left", "right")
               for f in ("index", "middle", "ring", "little")]
    assert reach[:, fingers].max() > 1.0, "reach must close the hands"

    wave = make_demo("wave", 60, sim.joint_lower, sim.joint_upper)
    moved = wave.max(axis=0) - wave.min(axis=0)
    assert moved[ACTUATED_JOINT_NAMES.index("openarm_right_joint6")] > 0.5
    assert moved[ACTUATED_JOINT_NAMES.index("openarm_head_yaw")] > 0.5
    for j in range(*JOINT_GROUPS["left_arm"].indices(N_ACTUATED)):
        assert moved[j] == pytest.approx(0.0, abs=1e-9), (
            f"wave should leave the left arm still, but {ACTUATED_JOINT_NAMES[j]} moved"
        )


def test_load_trajectory_array(tmp_path, sim):
    path = str(tmp_path / "t.npy")
    traj = make_demo("home", 5, sim.joint_lower, sim.joint_upper)
    np.save(path, traj)
    assert np.allclose(load_trajectory(path), traj)


def test_load_trajectory_named_dict(tmp_path):
    path = str(tmp_path / "named.npy")
    np.save(path, {"openarm_head_yaw": np.linspace(0, 0.5, 4),
                   "openarm_left_joint4": np.linspace(0, 1.0, 4)},
            allow_pickle=True)
    traj = load_trajectory(path)
    assert traj.shape == (4, N_ACTUATED)
    assert traj[-1, ACTUATED_JOINT_NAMES.index("openarm_head_yaw")] == pytest.approx(0.5)
    assert traj[-1, ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] == pytest.approx(
        1.0
    )
    assert traj[:, ACTUATED_JOINT_NAMES.index("openarm_right_joint1")].max() == 0.0


def test_load_trajectory_frame_dict_list(tmp_path):
    path = str(tmp_path / "frames.npy")
    np.save(path, [{"openarm_head_yaw": 0.1}, {"openarm_head_yaw": 0.2}],
            allow_pickle=True)
    traj = load_trajectory(path)
    assert traj.shape == (2, N_ACTUATED)
    assert traj[1, ACTUATED_JOINT_NAMES.index("openarm_head_yaw")] == pytest.approx(0.2)


def test_load_trajectory_single_frame(tmp_path):
    path = str(tmp_path / "one.npy")
    q = OpenArmMujoco.home_qpos()
    np.save(path, q)
    traj = load_trajectory(path)
    assert traj.shape == (1, N_ACTUATED)
    assert np.allclose(traj[0], q)


def test_load_trajectory_bad_shape(tmp_path):
    path = str(tmp_path / "bad.npy")
    np.save(path, np.zeros((5, 7)))
    with pytest.raises(ValueError, match=r"\(N, 28\)"):
        load_trajectory(path)


def test_cli_renders_video(tmp_path):
    out = str(tmp_path / "cli.mp4")
    code = render_main(
        ["--demo", "home", "--frames", "6", "--camera", "front", "--render", out,
         "--fps", "6", "--width", "320", "--height", "240", "--stats"]
    )
    assert code == 0
    assert _count_frames(out) == 6


def test_cli_dump_frames(tmp_path):
    out = str(tmp_path / "d.mp4")
    frames_dir = str(tmp_path / "frames")
    assert render_main(
        ["--demo", "home", "--frames", "3", "--camera", "front", "--render", out,
         "--width", "160", "--height", "120", "--dump-frames", frames_dir]
    ) == 0
    assert sorted(os.listdir(frames_dir)) == [
        "frame_00000.png", "frame_00001.png", "frame_00002.png"
    ]


def test_cli_out_of_limit_trajectory_clamps_without_strict(tmp_path):
    """The --strict test below is only meaningful if the default differs."""
    path = str(tmp_path / "bad_traj.npy")
    traj = np.zeros((4, N_ACTUATED))
    traj[:, ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] = 9.0
    np.save(path, traj)
    assert render_main(["--traj", path]) == 0
    assert render_main(["--traj", path, "--strict"]) == 4
    assert render_main(["--traj", path, "--strict", "--stats"]) == 4


def test_cli_rejects_nan_trajectory(tmp_path):
    path = str(tmp_path / "nan_traj.npy")
    traj = np.zeros((4, N_ACTUATED))
    traj[2, 0] = np.nan
    np.save(path, traj)
    assert render_main(["--traj", path]) == 4
    # --stats must not crash on all-NaN columns
    assert render_main(["--traj", path, "--stats"]) == 4


def test_cli_rejects_bad_arguments(tmp_path):
    assert render_main(["--demo", "sweep", "--frames", "0"]) == 1
    assert render_main(["--traj", "  "]) == 1
    assert render_main(["--demo", "home", "--frames", "2",
                        "--camera", "no_such_camera"]) == 1
    assert render_main(["--traj", str(tmp_path / "missing.npy")]) == 1


def test_cli_list_cameras(capsys):
    assert render_main(["--list-cameras"]) == 0
    out = capsys.readouterr().out
    assert "wrist_left" in out and "grid" in out


def test_cli_position_mode(tmp_path):
    out = str(tmp_path / "pos.mp4")
    assert render_main(
        ["--demo", "home", "--frames", "4", "--mode", "position", "--settle", "0.02",
         "--camera", "front", "--render", out, "--width", "160", "--height", "120"]
    ) == 0
    assert _count_frames(out) == 4


def test_cli_subprocess_exit_code(tmp_path):
    """The script must be runnable as a plain file by other units / CI."""
    env = dict(os.environ)
    env["PYTHONPATH"] = _REPO_ROOT
    env.setdefault("MUJOCO_GL", "egl")
    out = str(tmp_path / "sub.mp4")
    proc = subprocess.run(
        [PYTHON, os.path.join(_REPO_ROOT, "tools", "openarm", "render_openarm.py"),
         "--demo", "reach", "--frames", "4", "--camera", "grid",
         "--render", out, "--width", "320", "--height", "240", "--stats"],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert os.path.exists(out)
    assert "OpenArm trajectory statistics" in proc.stdout
