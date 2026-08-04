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
    expand_mimic,
    resolve_urdf_path,
)

sys.path.insert(0, os.path.join(_REPO_ROOT, "tools", "openarm"))
from render_openarm import (  # noqa: E402
    DEMOS,
    load_trajectory,
    main as render_main,
    make_demo,
)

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
    assert any(n in sim.camera_names for n in DEFAULT_GRID_CAMERAS)
    import mujoco

    assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "openarm_floor") >= 0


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
    T = sim.get_link_pose("openarm_left_link7")
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0, 0, 0, 1])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)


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


def test_expand_mimic_resolves_the_thumb_chain():
    out = expand_mimic({"left_hand_thumb_2_joint": 0.3})
    assert out["left_hand_thumb_3_joint"] == pytest.approx(0.3 * 1.2953)
    # a naive one-pass expansion would leave thumb_4 at 0.0
    assert out["left_hand_thumb_4_joint"] == pytest.approx(0.3 * 1.2953 * 0.8962)
    assert out["left_hand_thumb_4_joint"] > 1e-3


def _mimic_command() -> np.ndarray:
    q = np.zeros(N_ACTUATED)
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_1_joint")] = 1.1
    q[ACTUATED_JOINT_NAMES.index("left_hand_thumb_2_joint")] = 0.35
    q[ACTUATED_JOINT_NAMES.index("right_hand_thumb_2_joint")] = 0.22
    for finger in ("index", "middle", "ring", "little"):
        q[ACTUATED_JOINT_NAMES.index(f"left_hand_{finger}_1_joint")] = 0.9
        q[ACTUATED_JOINT_NAMES.index(f"right_hand_{finger}_1_joint")] = 1.2
    return q


def test_mimic_law_kinematic_mode(sim):
    sim.set_qpos(_mimic_command())
    named = sim.get_named_qpos()
    for follower, (driver, mult) in MIMIC_LAW.items():
        assert named[follower] == pytest.approx(mult * named[driver], abs=1e-9), follower
    # explicitly pin the chained thumb
    t2 = named["left_hand_thumb_2_joint"]
    assert named["left_hand_thumb_3_joint"] == pytest.approx(1.2953 * t2, abs=1e-9)
    assert named["left_hand_thumb_4_joint"] == pytest.approx(
        0.8962 * 1.2953 * t2, abs=1e-9
    )
    assert sim.mimic_residual() < 1e-9


def test_mimic_law_position_mode(sim_pos):
    sim_pos.reset()
    sim_pos.set_qpos(_mimic_command())
    sim_pos.settle(2.5)
    named = sim_pos.get_named_qpos()
    for follower, (driver, mult) in MIMIC_LAW.items():
        assert named[follower] == pytest.approx(
            mult * named[driver], abs=1e-3
        ), follower
    t2 = named["left_hand_thumb_2_joint"]
    assert t2 == pytest.approx(0.35, abs=5e-3)
    assert named["left_hand_thumb_4_joint"] == pytest.approx(
        0.8962 * 1.2953 * t2, abs=1e-3
    )
    assert named["left_hand_thumb_4_joint"] > 1e-3
    assert sim_pos.mimic_residual() < 1e-3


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
    q = np.zeros(N_ACTUATED)
    before = sim.get_qpos().copy()
    q[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sim.set_qpos(q)
    assert np.allclose(sim.get_qpos(), before), "NaN must not reach data.qpos"
    assert np.isfinite(sim.get_full_qpos()).all()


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
    # each quadrant must contain something
    h, w = 240, 320
    for r in (0, 1):
        for c in (0, 1):
            tile = frame[r * h:(r + 1) * h, c * w:(c + 1) * w]
            assert tile.var() > 1.0, f"tile ({r},{c}) is flat"


def test_render_tiled_list(sim):
    frame = sim.render(camera=["front", "side"], width=640, height=240)
    assert frame.shape == (240, 640, 3)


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

    cap = cv2.VideoCapture(path)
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
    assert os.path.exists(out) and os.path.getsize(out) > 0
    assert _count_frames(out) == 12


def test_record_helper_returns_stats(sim, tmp_path):
    out = str(tmp_path / "rec2.mp4")
    traj = make_demo("wave", 8, sim.joint_lower, sim.joint_upper)
    stats = sim.record(traj, out, fps=8, camera=["front", "wrist_right"],
                       width=320, height=120)
    assert stats["n_frames"] == 8
    assert stats["n_nan"] == 0
    assert stats["n_limit_violations"] == 0
    assert stats["max_mimic_residual"] < 1e-6
    assert stats["qpos"].shape == (8, N_ACTUATED)
    assert _count_frames(out) == 8


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("demo", DEMOS)
def test_demos_respect_joint_limits(sim, demo):
    traj = make_demo(demo, 30, sim.joint_lower, sim.joint_upper)
    assert traj.shape == (30, N_ACTUATED)
    assert np.isfinite(traj).all()
    for row in traj:
        assert sim.check_qpos(row)["n_violations"] == 0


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


def test_load_trajectory_bad_shape(tmp_path):
    path = str(tmp_path / "bad.npy")
    np.save(path, np.zeros((5, 7)))
    with pytest.raises(ValueError, match="expected"):
        load_trajectory(path)


def test_cli_renders_video(tmp_path):
    out = str(tmp_path / "cli.mp4")
    code = render_main(
        ["--demo", "home", "--frames", "6", "--camera", "front", "--render", out,
         "--fps", "6", "--width", "320", "--height", "240", "--stats"]
    )
    assert code == 0
    assert _count_frames(out) == 6


def test_cli_strict_rejects_out_of_limit_trajectory(tmp_path):
    path = str(tmp_path / "bad_traj.npy")
    traj = np.zeros((4, N_ACTUATED))
    traj[:, ACTUATED_JOINT_NAMES.index("openarm_left_joint4")] = 9.0
    np.save(path, traj)
    assert render_main(["--traj", path, "--strict"]) == 4


def test_cli_rejects_nan_trajectory(tmp_path):
    path = str(tmp_path / "nan_traj.npy")
    traj = np.zeros((4, N_ACTUATED))
    traj[2, 0] = np.nan
    np.save(path, traj)
    assert render_main(["--traj", path]) == 4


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
