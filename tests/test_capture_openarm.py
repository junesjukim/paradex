"""CaptureSession integration for OpenArm + the optional teleop camera rig.

Follows the idiom of ``tests/test_capture_bimanual_state.py``: sessions are
built with ``CaptureSession.__new__`` plus attribute injection when only the
teleop loop is under test, and through the real constructor (with the factories
monkeypatched) when construction itself is under test.
"""

import os
import sys
from threading import Event

import numpy as np
import pytest

from paradex.dataset_acqusition import capture as capture_module
from paradex.io.teleop.vive import receiver as vive_receiver_module

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src",
        "dataset_acquisition",
        "hri",
    ),
)


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #

class FakeArm:
    def __init__(self, position=None):
        self.moves = []
        self.started = None
        self.stopped = 0
        self.ended = 0
        self._position = np.eye(4) if position is None else position

    def get_data(self):
        return {"position": self._position.copy()}

    def move(self, pose):
        self.moves.append(np.asarray(pose, dtype=float).copy())

    def start(self, save_path):
        self.started = save_path
        os.makedirs(save_path, exist_ok=True)

    def stop(self):
        self.stopped += 1

    def end(self):
        self.ended += 1


class FakeHand:
    def __init__(self):
        self.moves = []
        self.started = None

    def move(self, action):
        self.moves.append(action)

    def start(self, save_path):
        self.started = save_path
        os.makedirs(save_path, exist_ok=True)

    def stop(self):
        pass

    def end(self):
        pass


class FakeRetargetor:
    """Records start/stop and returns the pose sequence it was primed with."""

    def __init__(self, poses=None):
        self.starts = []
        self.stop_count = 0
        self.poses = list(poses or [])
        self.index = 0

    def start(self, home_pose):
        self.starts.append(home_pose)

    def stop(self):
        self.stop_count += 1

    def _next_pose(self):
        if not self.poses:
            return np.eye(4)
        pose = self.poses[min(self.index, len(self.poses) - 1)]
        self.index += 1
        return np.asarray(pose, dtype=float).copy()

    def get_action(self, _data):
        return self._next_pose(), np.zeros(6)


class ScriptedTeleopDevice:
    """Replays a fixed list of states, then sets ``exit``."""

    def __init__(self, states, exit_event):
        self.states = list(states)
        self.exit_event = exit_event
        self.index = 0
        self.started = None

    def get_data(self):
        return {"Left": {"wrist": np.eye(4)}, "Right": {"wrist": np.eye(4)}}

    def get_state(self):
        if self.index >= len(self.states):
            self.exit_event.set()
            return 0
        state = self.states[self.index]
        self.index += 1
        if self.index >= len(self.states):
            # Arm the exit now so the loop's top-of-tick check ends the run
            # right after this state is processed — exactly len(states) ticks.
            self.exit_event.set()
        return state

    def start(self, save_path):
        self.started = save_path
        os.makedirs(save_path, exist_ok=True)

    def stop(self):
        pass

    def end(self):
        pass


class FakeCameraRig:
    """Camera-rig device contract, recording lifecycle order into a shared log."""

    def __init__(self, log, name="rig", fail_on_start=False):
        self.log = log
        self.name = name
        self.fail_on_start = fail_on_start
        self.save_path = None
        self.error = False

    def start(self, save_path):
        self.log.append(f"{self.name}.start")
        if self.fail_on_start:
            raise RuntimeError("rig failed to start")
        self.save_path = save_path

    def stop(self):
        self.log.append(f"{self.name}.stop")

    def end(self):
        self.log.append(f"{self.name}.end")

    def get_data(self):
        return {}

    def is_error(self):
        return self.error


class FakeFlirCamera:
    def __init__(self, log, fail_on_validate=False):
        self.log = log
        self.fail_on_validate = fail_on_validate

    def start(self, *_args, **_kwargs):
        self.log.append("camera.start")

    def validate(self, timeout=10.0):
        self.log.append("camera.validate")
        if self.fail_on_validate:
            raise RuntimeError("camera never produced frames")

    def stop(self):
        self.log.append("camera.stop")

    def end(self):
        self.log.append("camera.end")


class FakeSyncGenerator:
    def __init__(self, log):
        self.log = log

    def start(self, fps=30):
        self.log.append("sync.start")

    def stop(self):
        self.log.append("sync.stop")

    def end(self):
        self.log.append("sync.end")


@pytest.fixture(autouse=True)
def silence_chime(monkeypatch):
    for name in ("warning", "success", "info"):
        monkeypatch.setattr(capture_module.chime, name, lambda **_kwargs: None)


def make_events():
    return {"save": Event(), "stop": Event(), "exit": Event()}


def make_loop_session(states, events, retargetor=None, teleop_name="vive"):
    """Unimanual session wired for the teleop loop only."""
    session = capture_module.CaptureSession.__new__(capture_module.CaptureSession)
    session.teleop_device = ScriptedTeleopDevice(states, events["exit"])
    session.hand_side = "Right"
    session.hand_side_opposite = "Left"
    session.arm = FakeArm()
    session.arm_left = None
    session.arm_right = None
    session.hand = None
    session.hand_left = None
    session.hand_right = None
    session.retargetor = retargetor if retargetor is not None else FakeRetargetor()
    session.state_extractor = None
    session.teleop_name = teleop_name
    session.camera_rig = None
    session.save_path = None
    session.events = events
    return session


# --------------------------------------------------------------------------- #
# Construction: the line-256 OpenArm special case
# --------------------------------------------------------------------------- #

@pytest.fixture
def openarm_frames(monkeypatch):
    """Assert the real OpenArm retarget frames are registered.

    This used to install placeholders because the coordinate/retargeting unit
    had not landed. It has: ``DEVICE2WRIST['openarm_*']`` and
    ``DEVICE2GLOBAL['openarm']`` are now authoritative, so the fixture only
    guards the precondition and hands back the module. Copies of the two dicts
    are installed so a test that mutates them cannot leak into its siblings.
    """
    import capture_openarm_vive

    from paradex.transforms import coordinate

    for key in ("openarm_vive_Left", "openarm_vive_Right",
                "openarm_Left", "openarm_Right"):
        assert key in coordinate.DEVICE2WRIST, f"DEVICE2WRIST[{key!r}] is missing"
    assert "openarm" in coordinate.DEVICE2GLOBAL

    monkeypatch.setattr(
        coordinate, "DEVICE2WRIST", dict(coordinate.DEVICE2WRIST), raising=True
    )
    monkeypatch.setattr(
        coordinate, "DEVICE2GLOBAL", dict(coordinate.DEVICE2GLOBAL), raising=True
    )
    return capture_openarm_vive


@pytest.mark.parametrize("arm_name", ["openarm", "openarm_v10"])
def test_openarm_builds_retargetor_and_state_extractor(monkeypatch, openarm_frames,
                                                       arm_name):
    monkeypatch.setattr(capture_module, "get_arm", lambda *_a, **_k: FakeArm())
    monkeypatch.setattr(
        vive_receiver_module, "ViveManusROSReceiver", lambda **_k: object()
    )

    session = capture_module.CaptureSession(
        camera=False,
        arm=arm_name,
        hand=None,
        teleop="vive",
        hand_side="bimanual",
    )

    assert session.retargetor is not None, "OpenArm must get a Retargetor"
    assert session.state_extractor is not None
    assert session.retargetor.arm_name == "openarm"
    assert session.arm_left is not None and session.arm_right is not None


def test_arm_family_collapses_openarm_variants():
    assert capture_module._arm_family("openarm") == "openarm"
    assert capture_module._arm_family("openarm_v10") == "openarm"
    assert capture_module._arm_family("xarm") == "xarm"
    assert capture_module._arm_family(None) is None


def test_openarm_retarget_frames_are_registered_and_right_handed(openarm_frames):
    """The real frames replaced the sim placeholders — and none of them mirrors.

    OpenArm's left ``hand_base_link`` is already mirrored in the URDF, so
    copying xArm's ``det = -1`` left frame would double-count the chirality and
    invert two of the three left-wrist rotation axes. All four entries must be
    proper rotations.
    """
    from paradex.transforms.coordinate import DEVICE2GLOBAL, DEVICE2WRIST

    for key in ("openarm_vive_Left", "openarm_vive_Right",
                "openarm_Left", "openarm_Right"):
        det = np.linalg.det(DEVICE2WRIST[key][:3, :3])
        assert det == pytest.approx(1.0, abs=1e-9), f"{key} has det {det:+.6f}"

    assert np.allclose(DEVICE2GLOBAL["openarm"], np.eye(4))


def test_openarm_builds_with_hand_retargetor(monkeypatch, openarm_frames):
    """With the hand unit landed, a bimanual arm+hand session constructs."""
    monkeypatch.setattr(capture_module, "get_arm", lambda *_a, **_k: FakeArm())
    monkeypatch.setattr(capture_module, "get_hand", lambda **_k: FakeHand())
    monkeypatch.setattr(
        vive_receiver_module, "ViveManusROSReceiver", lambda **_k: object()
    )

    session = capture_module.CaptureSession(
        camera=False,
        arm="openarm_v10",
        hand="openarm_rh56f1",
        teleop="vive",
        hand_side="bimanual",
    )

    assert session.retargetor is not None


def test_unknown_arm_controller_raises_instead_of_none(monkeypatch):
    monkeypatch.setattr(capture_module, "get_arm", lambda *_a, **_k: None)

    with pytest.raises(RuntimeError, match="robot_controller"):
        capture_module.CaptureSession(camera=False, arm="openarm_v10", hand_side="right")


def test_injected_controllers_bypass_factories(monkeypatch, openarm_frames):
    def explode(*_args, **_kwargs):
        raise AssertionError("factory must not be called when a controller is injected")

    monkeypatch.setattr(capture_module, "get_arm", explode)
    monkeypatch.setattr(capture_module, "get_hand", explode)

    arm_left, arm_right = FakeArm(), FakeArm()
    session = capture_module.CaptureSession(
        camera=False,
        arm="openarm_v10",
        hand=None,
        teleop="vive",
        hand_side="bimanual",
        controllers={
            "arm_left": arm_left,
            "arm_right": arm_right,
            "teleop_device": ScriptedTeleopDevice([], Event()),
        },
    )

    assert session.arm_left is arm_left
    assert session.arm_right is arm_right


def test_unknown_controllers_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown controllers keys"):
        capture_module.CaptureSession(camera=False, controllers={"grippers": object()})


# --------------------------------------------------------------------------- #
# Camera rig lifecycle
# --------------------------------------------------------------------------- #

def make_camera_session(camera_rig, tmp_path, monkeypatch, fail_on_validate=False):
    log = []
    session = capture_module.CaptureSession.__new__(capture_module.CaptureSession)
    session.camera = FakeFlirCamera(log, fail_on_validate=fail_on_validate)
    session.sync_generator = FakeSyncGenerator(log)
    session.timestamp_monitor = None
    session.camera_rig = camera_rig
    session.realsense = None
    session.human_tactile = None
    session.arm = session.arm_left = session.arm_right = None
    session.hand = session.hand_left = session.hand_right = None
    session.arm_name = None
    session.teleop_device = None
    session.save_path = None
    session._camera_capture_started = False
    session._timestamp_monitor_started = False
    session._sync_generator_started = False
    session._camera_rig_started = False
    monkeypatch.setattr(capture_module, "shared_dir", str(tmp_path))
    monkeypatch.setattr(capture_module, "save_current_camparam", lambda _p: None)
    monkeypatch.setattr(capture_module, "save_current_C2R", lambda _p, **_k: None)
    return session, log


def test_camera_rig_none_leaves_camera_ordering_identical(tmp_path, monkeypatch):
    session, log = make_camera_session(None, tmp_path, monkeypatch)

    session.start("episode")
    session.stop()

    assert log == [
        "camera.start", "sync.start", "camera.validate",
        "sync.stop", "camera.stop",
    ]
    assert session._camera_rig_started is False


def test_camera_rig_starts_before_trigger_and_stops_after_cameras(tmp_path,
                                                                  monkeypatch):
    log = []
    rig = FakeCameraRig(log)
    session, _ = make_camera_session(rig, tmp_path, monkeypatch)
    session.camera.log = log
    session.sync_generator.log = log

    session.start("episode")
    assert log == ["rig.start", "camera.start", "sync.start", "camera.validate"]
    assert rig.save_path == os.path.join(
        str(tmp_path), "episode", "raw", "camera_rig"
    )

    session.stop()
    # Reverse of start order: FLIR first, then the rig.
    assert log[4:] == ["sync.stop", "camera.stop", "rig.stop"]


def test_camera_rig_torn_down_in_reverse_when_flir_start_fails(tmp_path, monkeypatch):
    log = []
    rig = FakeCameraRig(log)
    session, _ = make_camera_session(rig, tmp_path, monkeypatch, fail_on_validate=True)
    session.camera.log = log
    session.sync_generator.log = log

    with pytest.raises(RuntimeError, match="never produced frames"):
        session.start("episode")

    assert log == [
        "rig.start", "camera.start", "sync.start", "camera.validate",
        "sync.stop", "camera.stop", "rig.stop",
    ]
    assert session._camera_rig_started is False


def test_camera_rig_start_failure_does_not_arm_cameras(tmp_path, monkeypatch):
    log = []
    rig = FakeCameraRig(log, fail_on_start=True)
    session, _ = make_camera_session(rig, tmp_path, monkeypatch)
    session.camera.log = log
    session.sync_generator.log = log

    with pytest.raises(RuntimeError, match="rig failed to start"):
        session.start("episode")

    assert log == ["rig.start"]
    assert session._camera_rig_started is False


def test_camera_rig_is_ended_even_if_flir_end_raises(tmp_path, monkeypatch):
    log = []
    rig = FakeCameraRig(log)
    session, _ = make_camera_session(rig, tmp_path, monkeypatch)
    session.camera.log = log
    session.sync_generator.log = log

    def failing_end():
        raise RuntimeError("daemon lock stuck")

    session.camera.end = failing_end

    with pytest.raises(RuntimeError, match="daemon lock stuck"):
        session.end()

    assert "rig.end" in log


# --------------------------------------------------------------------------- #
# Episode manager / session control seam
# --------------------------------------------------------------------------- #

class FakeEpisodeManager:
    """Minimal stand-in for the external episode/session driver."""

    def __init__(self, stop_after=3):
        self.events = {"save": Event(), "stop": Event(), "exit": Event()}
        self.polls = 0
        self.stop_after = stop_after

    def poll(self, _session):
        self.polls += 1
        if self.polls >= self.stop_after:
            self.events["exit"].set()


def test_episode_manager_events_drive_the_loop():
    events = make_events()
    manager = FakeEpisodeManager(stop_after=3)
    session = make_loop_session([0, 0, 0, 0, 0], events)

    result = session.teleop(
        session_events=events,
        state_policy="keyboard_control",
        episode_manager=manager,
    )

    assert result == "exit"
    assert manager.polls == 3
    # Keyboard events still work alongside the manager's.
    assert not events["exit"].is_set()


def test_episode_manager_poll_may_take_no_arguments():
    events = make_events()
    calls = []

    class ZeroArgManager:
        def __init__(self):
            self.events = {"exit": Event()}

        def poll(self):
            calls.append(1)
            if len(calls) >= 2:
                self.events["exit"].set()

    session = make_loop_session([0, 0, 0, 0], events)
    result = session.teleop(
        session_events=events,
        state_policy="keyboard_control",
        session_control=ZeroArgManager(),
    )

    assert result == "exit"
    assert len(calls) == 2


def test_partial_episode_manager_events_do_not_keyerror():
    """A driver that publishes only some of save/stop/exit must not kill the loop.

    ``teleop`` indexes all three keys unconditionally, so an unfilled mapping
    used to die with a bare ``KeyError: 'save'`` on the first tick.
    """
    calls = []

    class ExitOnlyManager:
        def __init__(self):
            self.events = {"exit": Event()}

        def poll(self, _session):
            calls.append(1)
            if len(calls) >= 3:
                self.events["exit"].set()

    session = make_loop_session([0] * 10, make_events())
    session.events = None

    result = session.teleop(
        session_events=None,
        state_policy="keyboard_control",
        episode_manager=ExitOnlyManager(),
    )

    assert result == "exit"
    assert len(calls) == 3


def test_partial_events_are_filled_but_never_set():
    filled = capture_module._normalize_session_events({"exit": Event()})
    assert set(filled) == {"save", "stop", "exit"}
    assert not filled["save"].is_set()
    assert not filled["stop"].is_set()


def test_merged_events_fire_from_either_source():
    keyboard = make_events()
    manager = make_events()
    merged = capture_module._merge_session_events(keyboard, manager)

    assert not merged["stop"].is_set()
    manager["stop"].set()
    assert merged["stop"].is_set(), "the manager must be able to stop the episode"

    merged["stop"].clear()
    assert not manager["stop"].is_set(), "clear() must fan out to both sources"
    keyboard["stop"].set()
    assert merged["stop"].is_set(), "the keyboard must still stop the episode"


def test_episode_manager_and_session_control_are_exclusive():
    events = make_events()
    session = make_loop_session([0], events)
    with pytest.raises(ValueError, match="aliases"):
        session.teleop(
            session_events=events,
            episode_manager=FakeEpisodeManager(),
            session_control=FakeEpisodeManager(),
        )


def test_unusable_episode_manager_raises_actionable_error():
    events = make_events()
    session = make_loop_session([0], events)

    class Useless:
        pass

    with pytest.raises(TypeError) as excinfo:
        session.teleop(session_events=events, episode_manager=Useless())

    message = str(excinfo.value)
    assert "episode" in message and "lichtblick_bridge" in message


def test_raising_loop_callback_is_not_permanently_disabled(capsys):
    events = make_events()
    calls = []

    def bad_callback(_session):
        calls.append(1)
        if len(calls) >= 4:
            events["exit"].set()
        raise RuntimeError("transport hiccup")

    session = make_loop_session([0, 0, 0, 0, 0, 0], events)
    session.teleop(
        session_events=events,
        state_policy="keyboard_control",
        loop_callback=bad_callback,
    )

    assert len(calls) == 4, "callback must keep running after it raises"
    assert "teleop loop_callback failed" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Smoothness invariants: clutch and limiter
# --------------------------------------------------------------------------- #

def _translated(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


def test_pause_clutch_produces_no_pose_jump_on_resume():
    """After a pause the retargetor re-anchors, so resume is a zero-magnitude step."""
    from paradex.retargetor.unimanual import Retargetor

    retargetor = Retargetor(arm_name="xarm", hand_side="Right", teleop_name="vive")
    home = np.eye(4)
    home[:3, 3] = [0.4, 0.0, 0.3]
    retargetor.start(home)

    def human(x):
        return {"Right": {"wrist": _translated(x)}}

    first = retargetor.get_action(human(0.00))[0]
    second = retargetor.get_action(human(0.05))[0]
    assert second[0, 3] - first[0, 3] == pytest.approx(0.05)

    # Operator pauses, walks their hand a long way, then resumes.
    retargetor.stop()
    resumed = retargetor.get_action(human(0.90))[0]

    np.testing.assert_allclose(resumed, second, atol=1e-12)


def test_limiter_reject_holds_position_and_resyncs():
    """A rejected tick sends nothing and never chases the outlier."""
    events = make_events()
    poses = [
        _translated(0.000),   # accepted
        _translated(0.500),   # rejected: 500 mm in one tick
        _translated(0.503),   # accepted: 3 mm relative to the *raw* pose
    ]
    retargetor = FakeRetargetor(poses)
    session = make_loop_session([0, 0, 0], events, retargetor=retargetor)

    session.teleop(session_events=events, state_policy="keyboard_control")

    moves = session.arm.moves
    assert len(moves) == 2, "the rejected tick must send nothing"
    assert moves[0][0, 3] == pytest.approx(0.0)
    assert moves[1][0, 3] == pytest.approx(0.003, abs=1e-6)


def test_limiter_only_built_for_vive():
    events = make_events()
    poses = [_translated(0.0), _translated(0.5)]
    session = make_loop_session(
        [0, 0], events, retargetor=FakeRetargetor(poses), teleop_name="xsens"
    )

    session.teleop(session_events=events, state_policy="keyboard_control")

    assert len(session.arm.moves) == 2, "xsens path has no limiter"
    assert session.arm.moves[1][0, 3] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# A full episode through start -> teleop -> stop
# --------------------------------------------------------------------------- #

def test_full_episode_writes_expected_raw_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_module, "shared_dir", str(tmp_path))
    events = make_events()
    session = make_loop_session([0, 0, 1, 0], events)
    session.camera = None
    session.sync_generator = None
    session.timestamp_monitor = None
    session.realsense = None
    session.human_tactile = None
    session.arm_name = "openarm_v10"
    session._camera_capture_started = False
    session._timestamp_monitor_started = False
    session._sync_generator_started = False
    session._camera_rig_started = False

    session.start(os.path.join("capture", "openarm", "1"))
    session.teleop(session_events=events, state_policy="keyboard_control")
    session.stop()

    raw = tmp_path / "capture" / "openarm" / "1" / "raw"
    assert (raw / "arm").is_dir()
    assert (raw / "teleop").is_dir()
    assert (raw / "state" / "state_hist.npy").is_file()
    assert (raw / "state" / "state_time.npy").is_file()

    states = np.load(raw / "state" / "state_hist.npy")
    assert states.tolist() == [0, 0, 1, 0]
    assert len(np.load(raw / "state" / "state_time.npy")) == 4
    assert session.retargetor.stop_count == 1, "state 1 engages the clutch"


def test_loop_hz_pacing_is_opt_in():
    events = make_events()
    session = make_loop_session([0] * 40, events)

    import time as time_module

    start = time_module.perf_counter()
    session.teleop(
        session_events=events, state_policy="keyboard_control", loop_hz=200.0
    )
    paced = time_module.perf_counter() - start

    assert paced < 40 * 0.01, "loop_hz=200 must be faster than the legacy 100 Hz sleep"

    with pytest.raises(ValueError, match="loop_hz"):
        make_loop_session([0], make_events()).teleop(
            session_events=make_events(), loop_hz=0.0
        )


# --------------------------------------------------------------------------- #
# The --sim entry point
# --------------------------------------------------------------------------- #

def test_sim_mujoco_arm_follows_a_commanded_wrist_pose():
    import capture_openarm_vive

    sim = capture_openarm_vive.OpenArmMujocoSim()
    controller = capture_openarm_vive.SimArmController(sim, "left")

    home = controller.get_data()["position"]
    target = home.copy()
    target[:3, 3] += [0.02, 0.0, 0.03]

    for _ in range(30):
        controller.move(target)

    achieved = controller.get_data()["position"]
    assert np.linalg.norm(achieved[:3, 3] - target[:3, 3]) < 5e-3
    assert np.isfinite(sim.data.qpos).all()


def test_sim_home_pose_matches_the_openarm_ready_pose():
    import capture_openarm_vive

    sim = capture_openarm_vive.OpenArmMujocoSim()
    np.testing.assert_allclose(
        sim.data.qpos[sim.arm_qpos["left"]], [0, 0, 0, 1.57, 1.57, 0, 0], atol=1e-9
    )
    np.testing.assert_allclose(
        sim.data.qpos[sim.arm_qpos["right"]], [0, 0, 0, 1.57, -1.57, 0, 0], atol=1e-9
    )


def test_sim_dry_run_reports_the_plan(capsys):
    import capture_openarm_vive

    assert capture_openarm_vive.main(
        ["--sim", "--dry-run", "--name", "smoke"]
    ) == 0
    output = capsys.readouterr().out
    assert "--dry-run" in output
    assert "openarm_v10" in output


def test_optional_unit_loader_names_the_missing_module():
    import capture_openarm_vive

    with pytest.raises(RuntimeError, match="has not landed on this branch yet"):
        capture_openarm_vive.load_optional(
            "paradex.io.camera_system.definitely_missing_rig",
            "TeleopCameraRig",
            "The teleop camera rig (--camera-rig)",
        )

    with pytest.raises(RuntimeError, match="does not define"):
        capture_openarm_vive.load_optional(
            "paradex.dataset_acqusition.capture",
            "NoSuchSymbol",
            "Some unit",
        )
