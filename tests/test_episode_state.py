import json
import os
import threading

import pytest

from paradex.dataset_acqusition import episode as episode_module
from paradex.dataset_acqusition.episode import (
    CMD_DISCARD,
    CMD_EXIT,
    CMD_FAIL,
    CMD_PAUSE,
    CMD_RESUME,
    CMD_START,
    CMD_SUCCESS,
    RESULT_FILENAME,
    STATE_ENDED,
    STATE_IDLE,
    STATE_PAUSED,
    STATE_RECORDING,
    CommandResult,
    EpisodeManager,
    EpisodeNameError,
    EpisodeTransitionError,
    find_latest_index_safe,
    next_episode_index,
    sanitize_episode_name,
    scan_episode_indices,
)
from paradex.utils.file_io import find_latest_index


class FakeClock:
    """Deterministic injectable clock; every read advances by ``step``."""

    def __init__(self, start=1_700_000_000.0, step=1.0):
        self.now = float(start)
        self.step = float(step)

    def __call__(self):
        value = self.now
        self.now += self.step
        return value


class RecordingObserver:
    def __init__(self):
        self.calls = []

    def __call__(self, old_state, new_state, ctx):
        self.calls.append((old_state, new_state, ctx))

    @property
    def pairs(self):
        return [(old, new) for old, new, _ctx in self.calls]


class ExplodingObserver:
    def __init__(self):
        self.calls = 0

    def __call__(self, old_state, new_state, ctx):
        self.calls += 1
        raise RuntimeError("gui went away")


def make_manager(tmp_path, **kwargs):
    kwargs.setdefault("time_fn", FakeClock())
    kwargs.setdefault("verbose", False)
    return EpisodeManager(
        capture_root="openarm_pick",
        session_name="mug",
        root_dir=str(tmp_path),
        **kwargs,
    )


def read_result(manager, index):
    with open(os.path.join(manager.session_dir, str(index), RESULT_FILENAME)) as handle:
        return json.load(handle)


def write_fake_raw(manager):
    """Stand in for CaptureSession dropping data into the episode directory."""
    raw = os.path.join(manager.episode_dir, "raw", "arm_left")
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, "time.npy"), "w") as handle:
        handle.write("fake")
    return raw


# ---------------------------------------------------------------------------
# state machine
# ---------------------------------------------------------------------------
def test_full_episode_lifecycle(tmp_path):
    manager = make_manager(tmp_path)
    assert manager.state == STATE_IDLE

    assert manager.apply(CMD_START).ok
    assert manager.state == STATE_RECORDING
    assert manager.episode_index == 0

    assert manager.apply(CMD_PAUSE).ok
    assert manager.state == STATE_PAUSED

    assert manager.apply(CMD_RESUME).ok
    assert manager.state == STATE_RECORDING

    assert manager.apply(CMD_SUCCESS).ok
    assert manager.state == STATE_IDLE
    assert manager.episode_index is None
    assert manager.tally == {"total": 1, "success": 1, "fail": 0, "discard": 0}


@pytest.mark.parametrize("command", [CMD_PAUSE, CMD_RESUME, CMD_SUCCESS, CMD_FAIL, CMD_DISCARD])
def test_commands_rejected_from_idle(tmp_path, command):
    manager = make_manager(tmp_path)
    result = manager.apply(command)
    assert not result.ok
    assert f"cannot '{command}' from state 'idle'" in result.reason
    assert manager.state == STATE_IDLE


@pytest.mark.parametrize("command", [CMD_START, CMD_RESUME])
def test_commands_rejected_while_recording(tmp_path, command):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    result = manager.apply(command)
    assert not result.ok
    assert f"cannot '{command}' from state 'recording'" in result.reason
    assert manager.state == STATE_RECORDING
    assert manager.episode_index == 0


@pytest.mark.parametrize("command", [CMD_START, CMD_PAUSE])
def test_commands_rejected_while_paused(tmp_path, command):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    manager.apply(CMD_PAUSE)
    result = manager.apply(command)
    assert not result.ok
    assert f"cannot '{command}' from state 'paused'" in result.reason
    assert manager.state == STATE_PAUSED


@pytest.mark.parametrize("command", [CMD_SUCCESS, CMD_FAIL, CMD_DISCARD])
def test_terminal_commands_valid_from_both_recording_and_paused(tmp_path, command):
    for pause_first in (False, True):
        manager = make_manager(tmp_path / f"root_{command}_{pause_first}")
        manager.apply(CMD_START)
        if pause_first:
            manager.apply(CMD_PAUSE)
        assert manager.apply(command).ok
        assert manager.state == STATE_IDLE


def test_unknown_command_is_rejected_not_ignored(tmp_path):
    manager = make_manager(tmp_path)
    result = manager.apply("teleport")
    assert not result.ok
    assert "unknown command 'teleport'" in result.reason


def test_apply_strict_raises_on_invalid_transition(tmp_path):
    manager = make_manager(tmp_path)
    with pytest.raises(EpisodeTransitionError, match="cannot 'pause' from state 'idle'"):
        manager.apply_strict(CMD_PAUSE)


def test_command_result_unpacks_as_ok_reason(tmp_path):
    manager = make_manager(tmp_path)
    ok, reason = manager.apply(CMD_PAUSE)
    assert ok is False
    assert "cannot 'pause'" in reason
    assert bool(CommandResult(True)) is True


def test_exit_is_terminal_and_keeps_in_flight_data(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    write_fake_raw(manager)
    episode_dir = manager.episode_dir

    assert manager.apply(CMD_EXIT).ok
    assert manager.state == STATE_ENDED
    # exit never destroys data.
    assert os.path.isdir(episode_dir)
    assert not os.path.exists(os.path.join(episode_dir, RESULT_FILENAME))

    rejected = manager.apply(CMD_START)
    assert not rejected.ok
    assert "cannot 'start' from state 'ended'" in rejected.reason


# ---------------------------------------------------------------------------
# episode identity / index discovery
# ---------------------------------------------------------------------------
def test_indices_increment_and_are_never_reused_after_discard(tmp_path):
    manager = make_manager(tmp_path)
    seen = []
    for command in (CMD_SUCCESS, CMD_DISCARD, CMD_FAIL):
        manager.apply(CMD_START)
        seen.append(manager.episode_index)
        write_fake_raw(manager)
        manager.apply(command)

    assert seen == [0, 1, 2]
    # 1 was discarded, so its directory is gone; the next index must still be 3.
    assert scan_episode_indices(manager.session_dir) == [0, 2]
    assert manager.peek_next_index() == 3
    manager.apply(CMD_START)
    assert manager.episode_index == 3


def test_manager_continues_numbering_from_existing_episodes(tmp_path):
    session = tmp_path / "capture" / "openarm_pick" / "mug"
    for index in (0, 1, 2, 7):
        (session / str(index)).mkdir(parents=True)
    manager = make_manager(tmp_path)
    assert manager.peek_next_index() == 8
    manager.apply(CMD_START)
    assert manager.episode_index == 8


def test_scan_tolerates_strays_where_find_latest_index_raises(tmp_path):
    session = tmp_path / "capture" / "openarm_pick" / "mug"
    session.mkdir(parents=True)
    (session / "0").mkdir()
    (session / "1").mkdir()
    (session / ".DS_Store").write_text("junk")
    (session / "notes.txt").write_text("junk")
    (session / "backup_2").mkdir()

    # The shipped helper blows up on exactly this directory ...
    with pytest.raises(ValueError):
        find_latest_index(str(session))

    # ... while the hardened scan ignores the strays and returns an int.
    assert scan_episode_indices(str(session)) == [0, 1]
    latest = find_latest_index_safe(str(session))
    assert latest == 1
    assert isinstance(latest, int)
    assert next_episode_index(str(session)) == 2

    manager = make_manager(tmp_path)
    assert manager.peek_next_index() == 2


def test_scan_helpers_on_missing_directory(tmp_path):
    missing = str(tmp_path / "nope")
    assert scan_episode_indices(missing) == []
    assert find_latest_index_safe(missing) == -1
    assert next_episode_index(missing) == 0


def test_scan_ignores_non_ascii_digit_entries(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "3").mkdir()
    # "²".isdigit() is True but int("²") raises; the regex gate must skip it.
    (session / "²").mkdir()
    assert scan_episode_indices(str(session)) == [3]


def test_episode_directory_is_created_and_named_by_index_only(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START, episode_name="pick the red mug")
    assert os.path.isdir(manager.episode_dir)
    assert os.path.basename(manager.episode_dir) == "0"
    # The operator name never appears in the path.
    assert "mug" not in os.path.basename(manager.episode_dir)
    assert manager.episode_rel_path(0) == os.path.join("capture", "openarm_pick", "mug", "0")


# ---------------------------------------------------------------------------
# episode names
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "../../etc/passwd",
        "..",
        ".",
        "a/b",
        "a\\b",
        "/absolute",
        "~/secrets",
        "sub/../..",
        "bad\x00name",
        "bell\x07name",
    ],
)
def test_path_escape_names_are_rejected(tmp_path, name):
    with pytest.raises(EpisodeNameError, match="unsafe episode name"):
        sanitize_episode_name(name)

    manager = make_manager(tmp_path)
    result = manager.set_episode_name(name)
    assert not result.ok
    assert "unsafe episode name" in result.reason
    assert manager.episode_name == ""

    start = manager.apply(CMD_START, episode_name=name)
    assert not start.ok
    assert manager.state == STATE_IDLE


def test_malicious_episode_name_cannot_escape_the_capture_root(tmp_path):
    victim = tmp_path / "capture" / "openarm_pick" / "precious"
    victim.mkdir(parents=True)
    (victim / "irreplaceable.npy").write_text("30 hours of demos")

    manager = make_manager(tmp_path)
    assert not manager.set_episode_name("../precious").ok
    assert not manager.set_episode_name("../../../../etc").ok

    manager.apply(CMD_START)
    assert not manager.set_episode_name("../precious").ok
    write_fake_raw(manager)
    assert manager.apply(CMD_DISCARD).ok

    # The episode went away, the sibling directory did not.
    assert not os.path.exists(os.path.join(manager.session_dir, "0"))
    assert (victim / "irreplaceable.npy").read_text() == "30 hours of demos"


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("pick_mug", "pick_mug"),
        ("  pick mug (red)  ", "pick mug (red)"),
        ("pick\tmug", "pick mug"),
        ("line\nbreak", "line break"),
        ("dröle;rm -rf *", "dr_le_rm -rf _"),
        ("x" * 400, "x" * 128),
    ],
)
def test_sanitize_episode_name_accepts_and_cleans(raw, expected):
    assert sanitize_episode_name(raw) == expected


def test_episode_name_is_sticky_and_clearable(tmp_path):
    manager = make_manager(tmp_path)
    manager.set_episode_name("pick_mug")
    manager.apply(CMD_START)
    assert manager.episode_name == "pick_mug"
    manager.apply(CMD_SUCCESS)
    # Sticky: a GUI text field keeps labelling the series.
    assert manager.episode_name == "pick_mug"
    manager.clear_episode_name()
    assert manager.episode_name == ""


def test_episode_name_settable_during_an_episode(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    assert manager.set_episode_name("relabelled mid run").ok
    manager.apply(CMD_SUCCESS)
    with open(os.path.join(manager.session_dir, "0", RESULT_FILENAME)) as handle:
        assert json.load(handle)["episode_name"] == "relabelled mid run"


def test_non_string_episode_name_is_rejected(tmp_path):
    manager = make_manager(tmp_path)
    assert not manager.set_episode_name(17).ok
    with pytest.raises(EpisodeNameError, match="expected str"):
        sanitize_episode_name(17)


@pytest.mark.parametrize("bad", ["", "   ", "../evil", "a/b", "."])
def test_constructor_rejects_unsafe_path_segments(tmp_path, bad):
    with pytest.raises(ValueError, match="capture_root"):
        EpisodeManager(capture_root=bad, session_name="mug", root_dir=str(tmp_path))
    with pytest.raises(ValueError, match="session_name"):
        EpisodeManager(capture_root="openarm_pick", session_name=bad, root_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# result recording
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("command,expected", [(CMD_SUCCESS, "success"), (CMD_FAIL, "fail")])
def test_result_file_contents(tmp_path, command, expected):
    clock = FakeClock(start=1_700_000_000.0, step=1.0)
    manager = make_manager(tmp_path, time_fn=clock)
    manager.apply(CMD_START, episode_name="pick mug (red)")
    write_fake_raw(manager)
    manager.apply(command, notes="operator note")

    path = os.path.join(manager.session_dir, "0", RESULT_FILENAME)
    with open(path) as handle:
        payload = json.load(handle)

    assert payload["result"] == expected
    assert payload["episode_index"] == 0
    assert payload["episode_name"] == "pick mug (red)"
    assert payload["capture_root"] == "openarm_pick"
    assert payload["session_name"] == "mug"
    assert payload["notes"] == "operator note"
    assert payload["duration"] >= 0
    assert payload["marked_from"] == STATE_RECORDING
    assert payload["schema_version"] == episode_module.RESULT_SCHEMA_VERSION
    assert payload["episode_rel_path"] == os.path.join("capture", "openarm_pick", "mug", "0")
    # untouched raw data
    assert os.path.exists(os.path.join(manager.session_dir, "0", "raw", "arm_left", "time.npy"))
    # No temp file left behind.
    assert not os.path.exists(path + ".tmp")


@pytest.mark.parametrize("key", ["started_at", "ended_at"])
def test_result_timestamps_are_timezone_aware_iso8601(tmp_path, key):
    from datetime import datetime

    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    manager.apply(CMD_SUCCESS)
    with open(os.path.join(manager.session_dir, "0", RESULT_FILENAME)) as handle:
        payload = json.load(handle)

    parsed = datetime.fromisoformat(payload[key])
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() is not None


def test_result_file_lives_inside_the_episode_dir_so_scanning_still_works(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    manager.apply(CMD_SUCCESS)
    # Nothing non-numeric at the session level, so even the fragile shipped
    # helper keeps working on this layout.
    assert sorted(os.listdir(manager.session_dir)) == ["0"]
    assert int(find_latest_index(manager.session_dir)) == 0
    assert RESULT_FILENAME in os.listdir(os.path.join(manager.session_dir, "0"))


def test_duration_excludes_pause_time(tmp_path):
    clock = FakeClock(start=1_000.0, step=0.0)
    manager = make_manager(
        tmp_path, time_fn=lambda: clock.now, monotonic_fn=lambda: clock.now
    )

    clock.now = 100.0
    manager.apply(CMD_START)
    clock.now = 110.0
    manager.apply(CMD_PAUSE)
    clock.now = 150.0
    manager.apply(CMD_RESUME)
    clock.now = 155.0
    manager.apply(CMD_SUCCESS)

    with open(os.path.join(manager.session_dir, "0", RESULT_FILENAME)) as handle:
        payload = json.load(handle)
    assert payload["duration"] == pytest.approx(55.0)
    assert payload["recording_duration"] == pytest.approx(15.0)
    assert payload["paused_duration"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# discard
# ---------------------------------------------------------------------------
def test_discard_deletes_the_episode_directory(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    write_fake_raw(manager)
    episode_dir = manager.episode_dir
    assert os.path.isdir(episode_dir)

    assert manager.apply(CMD_DISCARD).ok
    assert not os.path.exists(episode_dir)
    assert manager.tally == {"total": 1, "success": 0, "fail": 0, "discard": 1}
    assert manager.state == STATE_IDLE


def test_dry_run_discard_removes_nothing(tmp_path):
    manager = make_manager(tmp_path, dry_run=True)
    manager.apply(CMD_START)
    raw = write_fake_raw(manager)
    episode_dir = manager.episode_dir

    result = manager.apply(CMD_DISCARD)
    assert result.ok
    assert "dry run" in result.reason
    assert os.path.isdir(episode_dir)
    assert os.path.exists(os.path.join(raw, "time.npy"))
    # The tally still records the operator's judgement.
    assert manager.tally["discard"] == 1
    assert manager.status()["dry_run"] is True


def test_discard_refuses_a_symlinked_episode_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "raw").mkdir()
    (outside / "precious.npy").write_text("keep me")

    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    episode_dir = manager.episode_dir
    os.rmdir(episode_dir)
    os.symlink(str(outside), episode_dir)

    result = manager.apply(CMD_DISCARD)
    assert not result.ok
    assert "symlink" in result.reason
    # Still in the episode, nothing deleted.
    assert manager.state == STATE_RECORDING
    assert (outside / "precious.npy").read_text() == "keep me"


def test_discard_refuses_a_target_outside_the_session_dir(tmp_path):
    outside = tmp_path / "elsewhere" / "0"
    outside.mkdir(parents=True)
    (outside / "raw").mkdir()

    manager = make_manager(tmp_path)
    with pytest.raises(episode_module.EpisodeDiscardError, match="not a direct child"):
        manager._assert_removable(str(outside))
    assert os.path.isdir(outside)


def test_discard_refuses_a_traversal_target(tmp_path):
    manager = make_manager(tmp_path)
    os.makedirs(manager.session_dir, exist_ok=True)
    sneaky = os.path.join(manager.session_dir, "0", "..", "..", "mug")
    with pytest.raises(episode_module.EpisodeDiscardError):
        manager._assert_removable(sneaky)
    assert os.path.isdir(manager.session_dir)


def test_discard_refuses_a_non_numeric_directory(tmp_path):
    manager = make_manager(tmp_path)
    other = os.path.join(manager.session_dir, "notes")
    os.makedirs(other, exist_ok=True)
    with pytest.raises(episode_module.EpisodeDiscardError, match="not a numeric episode index"):
        manager._assert_removable(other)
    assert os.path.isdir(other)


def test_discard_refuses_a_directory_that_does_not_look_like_an_episode(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    # Somebody else's data landed on our index.
    with open(os.path.join(manager.episode_dir, "thesis.tex"), "w") as handle:
        handle.write("do not delete")

    result = manager.apply(CMD_DISCARD)
    assert not result.ok
    assert "does not look like an episode" in result.reason
    assert os.path.exists(os.path.join(manager.episode_dir, "thesis.tex"))


def test_discard_of_an_empty_episode_is_allowed(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    episode_dir = manager.episode_dir
    assert manager.apply(CMD_DISCARD).ok
    assert not os.path.exists(episode_dir)


# ---------------------------------------------------------------------------
# status + observers
# ---------------------------------------------------------------------------
def test_status_schema_and_json_serialisable(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START, episode_name="pick_mug")
    status = manager.status()

    for key in ("state", "episode_index", "episode_name", "elapsed", "tally",
                "last_result", "message"):
        assert key in status
    assert status["state"] == STATE_RECORDING
    assert status["episode_index"] == 0
    assert status["episode_name"] == "pick_mug"
    assert status["tally"] == {"total": 0, "success": 0, "fail": 0, "discard": 0}
    assert status["last_result"] is None

    encoded = json.dumps(status)
    assert json.loads(encoded) == status
    assert json.loads(manager.status_json())["state"] == STATE_RECORDING

    manager.apply(CMD_FAIL, notes="dropped it")
    after = manager.status()
    assert after["state"] == STATE_IDLE
    assert after["last_result"]["result"] == "fail"
    assert after["last_result"]["episode_index"] == 0
    assert after["last_result"]["notes"] == "dropped it"
    json.dumps(after)


def test_status_updated_at_is_timezone_aware(tmp_path):
    from datetime import datetime

    manager = make_manager(tmp_path)
    parsed = datetime.fromisoformat(manager.status()["updated_at"])
    assert parsed.tzinfo is not None


def test_elapsed_tracks_recording_and_freezes_while_paused(tmp_path):
    clock = FakeClock(step=0.0)
    manager = make_manager(
        tmp_path, time_fn=lambda: clock.now, monotonic_fn=lambda: clock.now
    )

    clock.now = 10.0
    manager.apply(CMD_START)
    clock.now = 13.0
    assert manager.status()["elapsed"] == pytest.approx(3.0)

    manager.apply(CMD_PAUSE)
    clock.now = 100.0
    assert manager.status()["elapsed"] == pytest.approx(3.0)  # frozen

    manager.apply(CMD_RESUME)
    clock.now = 102.0
    assert manager.status()["elapsed"] == pytest.approx(5.0)

    manager.apply(CMD_SUCCESS)
    assert manager.status()["elapsed"] == 0.0


def test_observers_receive_transitions_with_context(tmp_path):
    observer = RecordingObserver()
    extra = RecordingObserver()
    manager = make_manager(tmp_path, on_transition=observer)
    manager.add_observer(extra)

    manager.apply(CMD_START, episode_name="pick_mug")
    manager.apply(CMD_PAUSE)
    manager.apply(CMD_RESUME)
    manager.apply(CMD_SUCCESS)

    expected = [
        (STATE_IDLE, STATE_RECORDING),
        (STATE_RECORDING, STATE_PAUSED),
        (STATE_PAUSED, STATE_RECORDING),
        (STATE_RECORDING, STATE_IDLE),
    ]
    assert observer.pairs == expected
    assert extra.pairs == expected

    start_ctx = observer.calls[0][2]
    assert start_ctx["command"] == CMD_START
    assert start_ctx["episode_index"] == 0
    assert start_ctx["episode_name"] == "pick_mug"
    assert start_ctx["episode_rel_path"] == os.path.join("capture", "openarm_pick", "mug", "0")
    assert start_ctx["episode_dir"] == manager.episode_path(0)
    assert start_ctx["status"]["state"] == STATE_RECORDING
    json.dumps(start_ctx)

    finish_ctx = observer.calls[-1][2]
    assert finish_ctx["result"] == "success"
    assert finish_ctx["episode_index"] == 0  # still reports the episode it closed

    manager.remove_observer(extra)
    manager.apply(CMD_START)
    assert len(observer.calls) == 5
    assert len(extra.calls) == 4


def test_observers_are_not_called_for_rejected_commands(tmp_path):
    observer = RecordingObserver()
    manager = make_manager(tmp_path, on_transition=observer)
    manager.apply(CMD_PAUSE)
    manager.apply("teleport")
    assert observer.calls == []


def test_failing_observer_does_not_break_the_loop(tmp_path):
    boom = ExplodingObserver()
    good = RecordingObserver()
    manager = make_manager(tmp_path, on_transition=boom)
    manager.add_observer(good)

    assert manager.apply(CMD_START).ok
    assert manager.state == STATE_RECORDING
    assert boom.calls == 1
    assert good.pairs == [(STATE_IDLE, STATE_RECORDING)]


def test_observer_may_read_status_without_deadlocking(tmp_path):
    seen = []

    def observer(_old, _new, _ctx):
        seen.append(manager.status()["state"])

    manager = make_manager(tmp_path, on_transition=observer)
    manager.apply(CMD_START)
    assert seen == [STATE_RECORDING]


# ---------------------------------------------------------------------------
# deferred request / poll
# ---------------------------------------------------------------------------
def test_request_defers_work_until_poll(tmp_path):
    manager = make_manager(tmp_path)
    result = manager.request(CMD_START, episode_name="pick_mug")
    assert result.ok
    assert manager.pending_command == CMD_START
    # Nothing happened yet: no state change, and nothing was written to disk.
    assert manager.state == STATE_IDLE
    assert not os.path.exists(manager.session_dir)

    applied = manager.poll()
    assert applied.ok
    assert applied.command == CMD_START
    assert manager.state == STATE_RECORDING
    assert os.path.isdir(manager.episode_dir)
    assert manager.pending_command is None
    assert manager.poll() is None


def test_request_validates_immediately(tmp_path):
    manager = make_manager(tmp_path)
    result = manager.request(CMD_PAUSE)
    assert not result.ok
    assert "cannot 'pause' from state 'idle'" in result.reason
    assert manager.pending_command is None


def test_second_request_rejected_while_one_is_pending(tmp_path):
    manager = make_manager(tmp_path)
    assert manager.request(CMD_START).ok
    second = manager.request(CMD_START)
    assert not second.ok
    assert "already pending" in second.reason
    assert manager.pending_command == CMD_START


def test_request_notes_reach_the_result_file(tmp_path):
    manager = make_manager(tmp_path)
    manager.request(CMD_START)
    manager.poll()
    manager.request(CMD_SUCCESS, notes="from the GUI")
    manager.poll()
    with open(os.path.join(manager.session_dir, "0", RESULT_FILENAME)) as handle:
        assert json.load(handle)["notes"] == "from the GUI"


def test_cancel_pending(tmp_path):
    manager = make_manager(tmp_path)
    manager.request(CMD_START)
    assert manager.cancel_pending() == CMD_START
    assert manager.pending_command is None
    assert manager.cancel_pending() is None
    assert manager.poll() is None
    assert manager.state == STATE_IDLE


def test_request_convenience_wrappers(tmp_path):
    manager = make_manager(tmp_path)
    assert manager.request_start("pick_mug").ok
    manager.poll()
    assert manager.request_pause().ok
    manager.poll()
    assert manager.request_resume().ok
    manager.poll()
    assert manager.request_success(notes="ok").ok
    manager.poll()
    assert manager.tally["success"] == 1
    assert manager.request_exit().ok
    manager.poll()
    assert manager.state == STATE_ENDED


def test_concurrent_starts_never_double_start(tmp_path):
    manager = make_manager(tmp_path)
    barrier = threading.Barrier(8)
    accepted = []
    errors = []
    lock = threading.Lock()

    def worker():
        try:
            barrier.wait()
            outcome = manager.request(CMD_START)
            if outcome.ok:
                with lock:
                    accepted.append(outcome)
        except BaseException as exc:  # threads swallow these otherwise
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(accepted) == 1
    manager.poll()
    assert manager.state == STATE_RECORDING
    assert manager.episode_index == 0
    assert scan_episode_indices(manager.session_dir) == [0]


def test_concurrent_mixed_commands_keep_a_consistent_state(tmp_path):
    manager = make_manager(tmp_path, time_fn=FakeClock(step=0.001))
    barrier = threading.Barrier(4)
    started = []
    errors = []
    lock = threading.Lock()

    def worker(worker_id):
        try:
            barrier.wait()
            for _ in range(50):
                for command in (CMD_START, CMD_PAUSE, CMD_RESUME, CMD_SUCCESS, CMD_DISCARD):
                    manager.request(command, source=f"t{worker_id}")
                    applied = manager.poll()
                    if applied is not None and applied.ok and applied.command == CMD_START:
                        # Give the episode the shape of a real one so the
                        # discard look-alike gate is genuinely exercised.
                        os.makedirs(
                            os.path.join(manager.episode_path(applied.episode_index), "raw"),
                            exist_ok=True,
                        )
                        with lock:
                            started.append(applied.episode_index)
        except BaseException as exc:  # threads swallow these otherwise
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    while manager.poll() is not None:
        pass

    assert errors == [], f"worker thread raised: {errors[:3]}"
    assert started, "no episode ever started"
    assert len(started) == len(set(started)), "an index was handed out twice"
    assert sorted(started) == list(range(len(started)))
    assert manager.peek_next_index() == len(started)
    assert manager.state in (STATE_IDLE, STATE_RECORDING, STATE_PAUSED)
    tally = manager.tally
    assert tally["total"] == tally["success"] + tally["fail"] + tally["discard"]
    assert set(scan_episode_indices(manager.session_dir)) <= set(started)
    json.dumps(manager.status())


# ---------------------------------------------------------------------------
# regressions found in review
# ---------------------------------------------------------------------------
def test_refused_discard_does_not_corrupt_timing(tmp_path):
    """A refused discard must leave the running episode's clocks untouched.

    Regression: the accumulators used to be advanced before the containment
    check, so every refused discard double-counted the current segment.
    """
    clock = FakeClock(step=0.0)
    manager = make_manager(
        tmp_path, time_fn=lambda: clock.now, monotonic_fn=lambda: clock.now
    )

    clock.now = 100.0
    manager.apply(CMD_START)
    # Make the episode fail the look-alike gate so discard is refused.
    with open(os.path.join(manager.episode_dir, "thesis.tex"), "w") as handle:
        handle.write("do not delete")

    clock.now = 110.0
    manager.apply(CMD_PAUSE)
    assert manager.status()["elapsed"] == pytest.approx(10.0)

    clock.now = 120.0
    for _ in range(3):  # an operator jabbing the discard button
        assert not manager.apply(CMD_DISCARD).ok
    assert manager.state == STATE_PAUSED
    assert manager.status()["elapsed"] == pytest.approx(10.0)  # still frozen

    clock.now = 150.0
    manager.apply(CMD_RESUME)
    clock.now = 155.0
    manager.apply(CMD_SUCCESS)

    payload = read_result(manager, 0)
    assert payload["duration"] == pytest.approx(55.0)
    assert payload["recording_duration"] == pytest.approx(15.0)
    assert payload["paused_duration"] == pytest.approx(40.0)
    assert payload["recording_duration"] + payload["paused_duration"] == pytest.approx(
        payload["duration"]
    )


def test_refused_discard_from_recording_keeps_state_and_tally(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    with open(os.path.join(manager.episode_dir, "thesis.tex"), "w") as handle:
        handle.write("do not delete")

    result = manager.apply(CMD_DISCARD)
    assert not result.ok
    assert manager.state == STATE_RECORDING
    assert manager.episode_index == 0
    assert manager.tally == {"total": 0, "success": 0, "fail": 0, "discard": 0}
    assert manager.status()["last_result"] is None


def test_rmtree_failure_does_not_escape_into_the_control_loop(tmp_path, monkeypatch):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    write_fake_raw(manager)
    episode_dir = manager.episode_dir

    def boom(_path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(episode_module.shutil, "rmtree", boom)
    result = manager.apply(CMD_DISCARD)

    assert not result.ok
    assert "Permission denied" in result.reason
    assert manager.state == STATE_RECORDING  # operator can retry
    assert manager.tally["discard"] == 0
    assert os.path.isdir(episode_dir)


def test_start_survives_a_stray_non_directory_on_a_numeric_name(tmp_path):
    session = tmp_path / "capture" / "openarm_pick" / "mug"
    session.mkdir(parents=True)
    (session / "0").write_text("a stray file, not a directory")

    manager = make_manager(tmp_path)
    result = manager.apply(CMD_START)
    assert result.ok
    assert manager.episode_index == 1
    assert os.path.isdir(manager.episode_dir)
    assert (session / "0").read_text() == "a stray file, not a directory"


def test_start_never_adopts_a_preexisting_directory(tmp_path):
    """Exclusive mkdir: discard must never delete data we did not create."""
    session = tmp_path / "capture" / "openarm_pick" / "mug"
    session.mkdir(parents=True)
    foreign = session / "0"
    (foreign / "raw").mkdir(parents=True)
    (foreign / "raw" / "precious.npy").write_text("another process's episode")

    manager = make_manager(tmp_path)
    manager._scanned_next = 0  # force a stale scan, as a racing process would
    assert manager.apply(CMD_START).ok
    assert manager.episode_index == 1

    manager.apply(CMD_DISCARD)
    assert (foreign / "raw" / "precious.npy").read_text() == "another process's episode"


def test_start_reports_failure_instead_of_raising(tmp_path, monkeypatch):
    manager = make_manager(tmp_path)
    os.makedirs(manager.session_dir, exist_ok=True)

    def boom(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(episode_module.os, "mkdir", boom)
    result = manager.apply(CMD_START)
    assert not result.ok
    assert "Permission denied" in result.reason
    assert manager.state == STATE_IDLE


def test_failed_result_write_still_ends_the_episode_but_reports_the_error(tmp_path, monkeypatch):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    write_fake_raw(manager)

    def boom(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(episode_module.json, "dump", boom)
    result = manager.apply(CMD_SUCCESS)

    # Deliberately asymmetric with discard: the episode really ended, so we
    # transition and keep the data rather than trapping the operator.
    assert result.ok
    assert manager.state == STATE_IDLE
    assert "No space left on device" in result.reason
    status = manager.status()
    assert "No space left on device" in status["message"]
    assert "No space left on device" in status["last_result"]["error"]
    # No half-written temp file left to confuse a later discard.
    assert os.listdir(os.path.join(manager.session_dir, "0")) == ["raw"]


def test_non_string_notes_do_not_crash_the_result_write(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    result = manager.apply(CMD_SUCCESS, notes={"not": "a string"})
    assert result.ok
    assert isinstance(read_result(manager, 0)["notes"], str)


def test_notes_are_capped(tmp_path):
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    manager.apply(CMD_SUCCESS, notes="x" * 100_000)

    payload = read_result(manager, 0)
    assert len(payload["notes"]) < 5_000
    assert "truncated" in payload["notes"]
    assert len(json.dumps(manager.status())) < 10_000


def test_rejected_values_are_not_echoed_unbounded_into_status(tmp_path):
    manager = make_manager(tmp_path)
    manager.set_episode_name("/" + "x" * 100_000)
    assert len(manager.status()["message"]) < 500
    manager.apply("z" * 100_000)
    assert len(manager.status()["message"]) < 500


def test_paused_duration_resets_between_episodes(tmp_path):
    clock = FakeClock(step=0.0)
    manager = make_manager(
        tmp_path, time_fn=lambda: clock.now, monotonic_fn=lambda: clock.now
    )
    clock.now = 10.0
    manager.apply(CMD_START)
    manager.apply(CMD_PAUSE)
    clock.now = 60.0
    manager.apply(CMD_SUCCESS)

    assert manager.status()["paused_duration"] == 0.0
    assert manager.status()["last_result"]["paused_duration"] == pytest.approx(50.0)

    manager.apply(CMD_START)
    assert manager.status()["paused_duration"] == 0.0


def test_durations_survive_a_wall_clock_step(tmp_path):
    """Durations come off the monotonic clock, so an NTP step cannot go negative."""
    wall = {"t": 1_700_000_000.0}
    mono = {"t": 500.0}
    manager = make_manager(
        tmp_path, time_fn=lambda: wall["t"], monotonic_fn=lambda: mono["t"]
    )
    manager.apply(CMD_START)
    mono["t"] = 510.0
    wall["t"] -= 3600.0  # NTP steps the wall clock backwards mid-episode
    manager.apply(CMD_SUCCESS)

    payload = read_result(manager, 0)
    assert payload["duration"] == pytest.approx(10.0)
    assert payload["recording_duration"] == pytest.approx(10.0)


def test_discard_refuses_a_symlink_to_a_numeric_sibling(tmp_path):
    """The islink check is the sole defence when the target resolves inside."""
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)  # episode 0
    write_fake_raw(manager)
    manager.apply(CMD_SUCCESS)

    manager.apply(CMD_START)  # episode 1
    episode_dir = manager.episode_dir
    os.rmdir(episode_dir)
    os.symlink(os.path.join(manager.session_dir, "0"), episode_dir)

    result = manager.apply(CMD_DISCARD)
    assert not result.ok
    assert "symlink" in result.reason
    assert os.path.exists(os.path.join(manager.session_dir, "0", "raw", "arm_left", "time.npy"))


def test_status_is_not_blocked_by_a_slow_discard(tmp_path, monkeypatch):
    """The GUI thread polls status() at a few Hz; it must not wait on a rmtree."""
    manager = make_manager(tmp_path)
    manager.apply(CMD_START)
    write_fake_raw(manager)

    inside_rmtree = threading.Event()
    release_rmtree = threading.Event()
    real_rmtree = episode_module.shutil.rmtree

    def slow_rmtree(path):
        inside_rmtree.set()
        assert release_rmtree.wait(timeout=5), "status() never completed"
        return real_rmtree(path)

    monkeypatch.setattr(episode_module.shutil, "rmtree", slow_rmtree)

    outcome = {}

    def discarder():
        outcome["result"] = manager.apply(CMD_DISCARD)

    thread = threading.Thread(target=discarder)
    thread.start()
    assert inside_rmtree.wait(timeout=5)

    # The delete is in flight and holding no state lock: status() returns now.
    status = manager.status()
    assert status["state"] == STATE_RECORDING  # not committed until the rm lands
    release_rmtree.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert outcome["result"].ok
    assert manager.state == STATE_IDLE


def test_observers_fire_in_transition_order_under_concurrency(tmp_path):
    observed = []
    lock = threading.Lock()

    def observer(old, new, _ctx):
        with lock:
            observed.append((old, new))

    manager = make_manager(tmp_path, on_transition=observer)
    errors = []

    def worker():
        try:
            for _ in range(60):
                for command in (CMD_START, CMD_PAUSE, CMD_RESUME, CMD_SUCCESS):
                    manager.apply(command)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    # Every notification must chain: the new state of one is the old state of
    # the next. Out-of-order dispatch breaks this immediately.
    for (_prev_old, prev_new), (next_old, _next_new) in zip(observed, observed[1:]):
        assert prev_new == next_old, f"out of order: {observed[:10]}"


# ---------------------------------------------------------------------------
# EpisodeHandler: the protocol the Lichtblick ROS bridge (unit 8) drives
# ---------------------------------------------------------------------------
def make_handler(tmp_path, **kwargs):
    return episode_module.EpisodeHandler(make_manager(tmp_path, **kwargs))


def test_handler_happy_path_returns_messages(tmp_path):
    handler = make_handler(tmp_path)
    assert isinstance(handler.start(), str)
    assert isinstance(handler.pause(), str)
    assert isinstance(handler.resume(), str)
    assert isinstance(handler.mark("success"), str)
    assert handler.status()["tally"]["success"] == 1


@pytest.mark.parametrize("method", ["pause", "resume"])
def test_handler_raises_on_invalid_transition(tmp_path, method):
    handler = make_handler(tmp_path)
    with pytest.raises(episode_module.EpisodeError, match="cannot"):
        getattr(handler, method)()


def test_handler_mark_rejects_unknown_result(tmp_path):
    handler = make_handler(tmp_path)
    handler.start()
    with pytest.raises(episode_module.EpisodeError, match="unknown result"):
        handler.mark("maybe")
    assert handler.status()["state"] == STATE_RECORDING


def test_handler_mark_from_idle_raises(tmp_path):
    handler = make_handler(tmp_path)
    with pytest.raises(episode_module.EpisodeError, match="cannot 'success'"):
        handler.mark("success")


def test_handler_start_twice_raises(tmp_path):
    handler = make_handler(tmp_path)
    handler.start()
    with pytest.raises(episode_module.EpisodeError, match="cannot 'start'"):
        handler.start()


def test_handler_mark_discard_deletes(tmp_path):
    handler = make_handler(tmp_path)
    handler.start()
    write_fake_raw(handler.manager)
    episode_dir = handler.manager.episode_dir
    handler.mark("discard")
    assert not os.path.exists(episode_dir)
    assert handler.status()["tally"] == {"total": 1, "success": 0, "fail": 0, "discard": 1}


def test_handler_set_name_raises_on_unsafe_name(tmp_path):
    handler = make_handler(tmp_path)
    with pytest.raises(episode_module.EpisodeError, match="unsafe episode name"):
        handler.set_name("../../etc/passwd")
    assert handler.set_name("pick_mug") is not None
    assert handler.status()["episode_name"] == "pick_mug"


def test_handler_status_keys_and_state_enum(tmp_path):
    handler = make_handler(tmp_path)
    for expected in (STATE_IDLE, STATE_RECORDING, STATE_PAUSED):
        if expected == STATE_RECORDING:
            handler.start()
        if expected == STATE_PAUSED:
            handler.pause()
        status = handler.status()
        for key in ("state", "episode_index", "episode_name", "elapsed", "tally",
                    "last_result"):
            assert key in status
        assert status["state"] == expected
        assert set(status["tally"]) == {"total", "success", "fail", "discard"}
        json.dumps(status)

    # The manager's terminal 'ended' is reported to the bridge as 'idle'.
    handler.mark("fail")
    handler.exit()
    assert handler.manager.state == "ended"
    assert handler.status()["state"] == STATE_IDLE
    assert handler.status()["session_ended"] is True


def test_handler_status_is_safe_while_a_mutator_runs(tmp_path):
    """The bridge polls status() at 4 Hz from a thread that may overlap a mutator."""
    handler = make_handler(tmp_path)
    stop = threading.Event()
    errors = []
    samples = []

    def poller():
        try:
            while not stop.is_set():
                status = handler.status()
                assert status["state"] in (STATE_IDLE, STATE_RECORDING, STATE_PAUSED)
                json.dumps(status)
                samples.append(status["state"])
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=poller)
    thread.start()
    try:
        for _ in range(100):
            handler.start()
            write_fake_raw(handler.manager)
            handler.pause()
            handler.resume()
            handler.mark("success")
    finally:
        stop.set()
        thread.join(timeout=5)

    assert errors == []
    assert samples
    assert handler.status()["tally"]["success"] == 100
