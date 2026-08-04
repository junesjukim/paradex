"""Episode session state machine for teleop capture.

One operator-facing state machine that owns *when* an episode starts, pauses,
resumes, and how it ends (success / fail / discard). It is deliberately
transport-agnostic: it knows nothing about ROS, Lichtblick, HTTP, the keyboard,
or ``CaptureSession``. Whoever drives it just calls :meth:`EpisodeManager.request`
from their thread and lets the control loop call :meth:`EpisodeManager.poll`.

State machine
-------------
::

    idle ──start──▶ recording ⇄ pause/resume ⇄ paused
                       │  └──────────────┬──────────────┘
                       └──── success | fail | discard ────▶ idle

    (any state) ──exit──▶ ended        # terminal, nothing runs after it

Every command is validated against the current state. Invalid transitions are
**rejected explicitly** with ``CommandResult(ok=False, reason=...)`` — they are
never silently ignored. ``success`` / ``fail`` / ``discard`` are valid from both
``recording`` and ``paused``, because the operator usually pauses first and then
judges the outcome.

Threading model (deferred-request pattern)
------------------------------------------
Commands arrive from at least three threads: a ROS subscription callback, a
keyboard listener, and the teleop control loop. Those callback threads must
never touch the filesystem and must never stall the control loop, so the class
splits every command in two halves:

* :meth:`EpisodeManager.request` — **callback-thread half.** Takes the lock,
  validates the transition, stores a single pending command, returns. No
  filesystem access, no user callbacks, no sleeping. Only one command may be
  pending at a time; a second one is rejected rather than queued, which is what
  guarantees an episode can never be double-started by two racing callbacks.
* :meth:`EpisodeManager.poll` — **control-loop half.** Pops the pending command
  and performs the real transition: ``mkdir`` the episode directory, write
  ``episode_result.json``, ``rmtree`` a discarded episode, notify observers.

:meth:`EpisodeManager.apply` is the synchronous "do it now" form used by the
loop itself and by tests.

There are two locks, always acquired in this order:

* ``_command_lock`` serialises a whole command — validate, filesystem work,
  commit, notify — so validate-then-commit is atomic against other mutators
  and observers always fire in transition order.
* ``_lock`` guards the state fields and is only ever held for short, I/O-free
  critical sections.

:meth:`EpisodeManager.status` takes only ``_lock`` and performs no filesystem
access, so a GUI thread polling status at a few Hz can never be blocked behind
a ``rmtree`` of a multi-gigabyte episode. Observers run under ``_command_lock``
but *not* ``_lock``, so an observer may safely call ``status()``; an observer
that wants to issue a command must use ``request()``, not ``apply()``.

Two front ends are provided:

* :class:`EpisodeManager` — the full surface: ``request``/``poll``/``apply``,
  every command returning a :class:`CommandResult` (``ok, reason``).
* :class:`EpisodeHandler` — a thin adapter exposing exactly the protocol the
  Lichtblick ROS bridge expects: ``start`` / ``pause`` / ``resume`` /
  ``mark(result)`` / ``set_name(name)`` / ``status()``, returning the operator
  message and **raising** :class:`EpisodeError` on a rejected transition.

Episode identity
----------------
The directory name is the integer index only (``…/<session>/7``), matching the
existing on-disk layout. The operator-supplied episode *name* lives in
``episode_result.json`` and in :meth:`EpisodeManager.status`, **never in the
path** — it is free text from a GUI field, it carries no uniqueness guarantee,
and putting it in a path would both break integer index discovery and turn a
typo into a filesystem escape. See :func:`sanitize_episode_name`.

Nothing is ever written at the *session* level (``…/<capture_root>/<session>/``);
only numeric episode directories live there. That is deliberate:
``paradex.utils.file_io.find_latest_index`` does ``max(os.listdir(d), key=int)``
and raises ``ValueError`` on any non-numeric entry, so a session-level summary
file would break every existing capture script. Use :func:`find_latest_index_safe`
here, which tolerates strays and returns an ``int``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from paradex.utils.path import shared_dir

# --- states -----------------------------------------------------------------
STATE_IDLE = "idle"
STATE_RECORDING = "recording"
STATE_PAUSED = "paused"
STATE_ENDED = "ended"

# --- commands ---------------------------------------------------------------
CMD_START = "start"
CMD_PAUSE = "pause"
CMD_RESUME = "resume"
CMD_SUCCESS = "success"
CMD_FAIL = "fail"
CMD_DISCARD = "discard"
CMD_EXIT = "exit"

# --- results ----------------------------------------------------------------
RESULT_SUCCESS = "success"
RESULT_FAIL = "fail"
RESULT_DISCARD = "discard"

#: Commands that terminate an episode, mapped to the tally key they bump.
TERMINAL_COMMANDS = {
    CMD_SUCCESS: RESULT_SUCCESS,
    CMD_FAIL: RESULT_FAIL,
    CMD_DISCARD: RESULT_DISCARD,
}

#: command -> states the command is legal from.
VALID_TRANSITIONS: Dict[str, frozenset] = {
    CMD_START: frozenset({STATE_IDLE}),
    CMD_PAUSE: frozenset({STATE_RECORDING}),
    CMD_RESUME: frozenset({STATE_PAUSED}),
    CMD_SUCCESS: frozenset({STATE_RECORDING, STATE_PAUSED}),
    CMD_FAIL: frozenset({STATE_RECORDING, STATE_PAUSED}),
    CMD_DISCARD: frozenset({STATE_RECORDING, STATE_PAUSED}),
    CMD_EXIT: frozenset({STATE_IDLE, STATE_RECORDING, STATE_PAUSED, STATE_ENDED}),
}

COMMANDS = tuple(VALID_TRANSITIONS.keys())

RESULT_FILENAME = "episode_result.json"
RESULT_SCHEMA_VERSION = 1

#: Entries that mark a directory as a real episode directory, used as a
#: sanity gate before the destructive ``discard`` deletes anything.
#:
#: ``CaptureSession.start`` always creates ``raw/`` before any teleop runs, and
#: ``stop`` adds ``cam_param/`` and ``C2R.npy``, so a real episode always
#: matches. The gate only fires on a directory that is neither empty nor
#: shaped like our own output — in which case it refuses loudly and deletes
#: nothing, which is the right way to fail on a destructive path.
EPISODE_MARKERS = frozenset(
    {
        "raw",
        "videos",
        "images",
        "depth_cam",
        "cam_param",
        "C2R.npy",
        RESULT_FILENAME,
        "grasp_result.json",
        "paired_human_episode.json",
    }
)

# ``str.isdigit()`` is True for characters like "²" and "٣" that ``int()`` either
# rejects or silently reinterprets, so match plain ASCII digits explicitly.
_INDEX_RE = re.compile(r"^[0-9]+$")

# Anything that could steer a path, plus control characters. Names containing
# these are rejected outright rather than mangled.
_UNSAFE_NAME_RE = re.compile(r"[/\\\x00-\x1f\x7f]")

# Characters kept verbatim in a sanitised name; everything else becomes "_".
_NAME_ALLOWED_RE = re.compile(r"[^0-9A-Za-z._ +()\[\]-]")

MAX_NAME_LENGTH = 128

#: Cap on operator ``notes``. status() is republished continuously as a ROS
#: std_msgs/String, so an unbounded paste would saturate the transport.
MAX_NOTES_LENGTH = 4096

#: Cap on how much of a *rejected* value is echoed back into an error message
#: (which also ends up in status().message and therefore on the wire).
MAX_ECHO_LENGTH = 80

#: Cap on how many removed files a discard prints before summarising.
MAX_LOGGED_REMOVALS = 20

#: How many indices ``start`` will step over before giving up on finding a free
#: episode directory.
MAX_INDEX_ALLOCATION_ATTEMPTS = 64


class EpisodeError(Exception):
    """Base class for episode-manager errors."""


class EpisodeNameError(EpisodeError, ValueError):
    """Raised when an operator-supplied episode name is unsafe."""


class EpisodeTransitionError(EpisodeError):
    """Raised by :meth:`EpisodeManager.apply_strict` on an invalid transition."""


class EpisodeDiscardError(EpisodeError):
    """Raised when a discard target fails the containment / sanity checks."""


@dataclass(frozen=True)
class CommandResult:
    """Outcome of a command.

    Truthy when the command was accepted. Also unpacks as ``ok, reason`` so
    callers can write ``ok, reason = manager.request("start")``.
    """

    ok: bool
    reason: str = ""
    command: str = ""
    state: str = ""
    episode_index: Optional[int] = None
    episode_dir: Optional[str] = None

    def __bool__(self) -> bool:
        return self.ok

    def __iter__(self):
        yield self.ok
        yield self.reason


@dataclass
class _Pending:
    command: str
    notes: str = ""
    requested_at: float = 0.0
    source: str = ""


@dataclass
class _Tally:
    total: int = 0
    success: int = 0
    fail: int = 0
    discard: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "total": self.total,
            "success": self.success,
            "fail": self.fail,
            "discard": self.discard,
        }


# ---------------------------------------------------------------------------
# path / index helpers
# ---------------------------------------------------------------------------
def _clip_text(value: Optional[str], limit: int) -> str:
    """Coerce *value* to a string and cap its length.

    Operator free text (``notes``) reaches ``episode_result.json`` and the
    status message that unit 8 republishes as a ROS ``std_msgs/String``, so it
    must never be unbounded.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    if len(value) <= limit:
        return value
    return value[:limit] + f"... [truncated, {len(value)} chars]"


def _echo(value: Any) -> str:
    """``repr`` of a rejected value, clipped, for use in an error message.

    ``repr`` also escapes control characters and bidi overrides, so a hostile
    name cannot smuggle ANSI escapes into the operator's terminal.
    """
    text = repr(value)
    if len(text) <= MAX_ECHO_LENGTH:
        return text
    return text[:MAX_ECHO_LENGTH] + f"...' [{len(text)} chars]"


def sanitize_episode_name(name: Optional[str]) -> str:
    """Return a safe episode name, or raise :class:`EpisodeNameError`.

    ``None`` and ``""`` mean "no name" and return ``""``. Anything that could
    act as a path — a separator, a ``..`` segment, a NUL or control byte, an
    absolute path, a leading ``~`` — is **rejected**, not silently stripped: the
    operator should see that their input was refused. Whitespace (including a
    tab or newline pasted from a spreadsheet) is collapsed to single spaces,
    surviving exotic characters become ``_``, and the result is trimmed to
    ``MAX_NAME_LENGTH``.
    """
    if name is None:
        return ""
    if not isinstance(name, str):
        raise EpisodeNameError(f"unsafe episode name: expected str, got {type(name).__name__}")

    # Collapse whitespace first so a pasted tab/newline is tidied rather than
    # tripping the control-character gate below.
    cleaned = re.sub(r"\s+", " ", name).strip()
    if cleaned == "":
        return ""

    if _UNSAFE_NAME_RE.search(cleaned):
        raise EpisodeNameError(
            f"unsafe episode name {_echo(name)}: path separators and control characters are not allowed"
        )
    if cleaned in (".", "..") or ".." in cleaned:
        raise EpisodeNameError(f"unsafe episode name {_echo(name)}: '..' is not allowed")
    if cleaned.startswith("~"):
        raise EpisodeNameError(f"unsafe episode name {_echo(name)}: '~' expansion is not allowed")
    if os.path.isabs(cleaned):
        raise EpisodeNameError(f"unsafe episode name {_echo(name)}: absolute paths are not allowed")

    safe = _NAME_ALLOWED_RE.sub("_", cleaned)
    return safe[:MAX_NAME_LENGTH]


def _validate_path_segment(value: str, label: str) -> str:
    """Validate a single directory segment supplied by the caller (not the GUI)."""
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"{label} must be a non-empty string")
    value = value.strip()
    if _UNSAFE_NAME_RE.search(value) or ".." in value or os.path.isabs(value) or value in (".", ".."):
        raise ValueError(f"{label} must be a single safe path segment, got {_echo(value)}")
    return value


def scan_episode_indices(directory: str) -> List[int]:
    """Return the sorted integer indices of the episode directories in *directory*.

    Hardened replacement for the listing half of
    ``paradex.utils.file_io.find_latest_index``: non-numeric entries, plain
    files, and a missing directory are ignored instead of raising.
    """
    if not os.path.isdir(directory):
        return []
    indices = set()
    for entry in os.listdir(directory):
        if not _INDEX_RE.match(entry):
            continue
        if not os.path.isdir(os.path.join(directory, entry)):
            continue
        indices.add(int(entry))
    return sorted(indices)


def find_latest_index_safe(directory: str) -> int:
    """Latest episode index in *directory* as an ``int``, or ``-1`` if there is none."""
    indices = scan_episode_indices(directory)
    return indices[-1] if indices else -1


def next_episode_index(directory: str) -> int:
    """Index the next episode in *directory* should use."""
    return find_latest_index_safe(directory) + 1


def _iso(epoch: float) -> str:
    """Epoch seconds -> timezone-aware ISO-8601 (UTC)."""
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()


def _looks_like_episode(path: str) -> bool:
    """True when *path* has the shape of an episode directory (or is empty)."""
    try:
        entries = set(os.listdir(path))
    except OSError:
        return False
    if not entries:
        return True
    return bool(entries & EPISODE_MARKERS)


# ---------------------------------------------------------------------------
# manager
# ---------------------------------------------------------------------------
class EpisodeManager:
    """Own the episode lifecycle for one capture session.

    Parameters
    ----------
    capture_root : str
        Dataset bucket, e.g. ``"openarm_pick"``. One safe path segment.
    session_name : str
        Session/task directory inside the bucket. One safe path segment.
    root_dir : str, optional
        Root that episode paths are relative to. Defaults to
        ``paradex.utils.path.shared_dir`` so ``episode_rel_path`` can be handed
        straight to ``CaptureSession.start``.
    subdir : str
        Bucket parent under ``root_dir``. Defaults to ``"capture"``, giving
        ``<root_dir>/capture/<capture_root>/<session_name>/<index>``.
    time_fn : callable
        Injected clock returning epoch seconds. Defaults to ``time.time``.
    on_transition : callable, optional
        ``on_transition(old_state, new_state, ctx)``. More can be added with
        :meth:`add_observer`. Observers run **outside** the lock and their
        exceptions are caught and printed, never propagated into the loop.
    dry_run : bool
        When True, ``discard`` reports what it would remove and removes nothing.
    verbose : bool
        Print a ``[episode] …`` line for every transition and rejection
        (repo convention). Set False when a GUI already surfaces the state.
    """

    def __init__(
        self,
        capture_root: str,
        session_name: str,
        root_dir: Optional[str] = None,
        subdir: str = "capture",
        time_fn: Callable[[], float] = time.time,
        monotonic_fn: Optional[Callable[[], float]] = None,
        on_transition: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        dry_run: bool = False,
        verbose: bool = True,
    ) -> None:
        self.capture_root = _validate_path_segment(capture_root, "capture_root")
        self.session_name = _validate_path_segment(session_name, "session_name")
        self.subdir = _validate_path_segment(subdir, "subdir")
        self.root_dir = os.path.abspath(root_dir if root_dir is not None else shared_dir)
        self.session_rel_path = os.path.join(self.subdir, self.capture_root, self.session_name)
        self.session_dir = os.path.join(self.root_dir, self.session_rel_path)
        self.time_fn = time_fn
        # Durations come off a monotonic clock so an NTP step mid-episode cannot
        # produce a negative duration; time_fn stays the wall clock for the ISO
        # timestamps. Tests inject both.
        self.monotonic_fn = monotonic_fn if monotonic_fn is not None else time.monotonic
        self.dry_run = bool(dry_run)
        self.verbose = bool(verbose)

        # _command_lock serialises whole commands (validate -> I/O -> commit ->
        # notify). _lock guards the state fields and is only ever held for short
        # I/O-free sections, so status() on the GUI thread never waits on a
        # rmtree. Lock order is always _command_lock -> _lock; status() takes
        # only _lock, so the two can never deadlock.
        self._command_lock = threading.RLock()
        self._lock = threading.RLock()
        self._observers: List[Callable[[str, str, Dict[str, Any]], None]] = []
        if on_transition is not None:
            self._observers.append(on_transition)

        self._state = STATE_IDLE
        self._pending: Optional[_Pending] = None
        self._tally = _Tally()

        self._episode_index: Optional[int] = None
        self._episode_dir: Optional[str] = None
        self._episode_name = ""
        self._created_dir = False

        # Highest index ever handed out by this manager. Guarantees indices are
        # never reused after a discard removed the directory again.
        self._max_issued_index = -1

        self._started_epoch: Optional[float] = None  # wall clock, for ISO stamps
        self._started_mono: Optional[float] = None  # monotonic, for durations
        self._segment_start: Optional[float] = None  # monotonic
        self._pause_start: Optional[float] = None  # monotonic
        self._elapsed_accum = 0.0
        self._paused_accum = 0.0

        self._last_result: Optional[Dict[str, Any]] = None
        self._message = "ready"

        # Cached result of the last directory scan so status() — which a ROS
        # callback thread calls — never touches the filesystem under the lock.
        self._scanned_next = next_episode_index(self.session_dir)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    # -- introspection ------------------------------------------------------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def episode_index(self) -> Optional[int]:
        with self._lock:
            return self._episode_index

    @property
    def episode_dir(self) -> Optional[str]:
        with self._lock:
            return self._episode_dir

    @property
    def episode_name(self) -> str:
        with self._lock:
            return self._episode_name

    @property
    def tally(self) -> Dict[str, int]:
        with self._lock:
            return self._tally.as_dict()

    @property
    def pending_command(self) -> Optional[str]:
        with self._lock:
            return self._pending.command if self._pending is not None else None

    def peek_next_index(self) -> int:
        """Index the next :meth:`start` would use, without reserving it.

        Rescans the session directory, so this touches the filesystem. Prefer
        ``status()["next_episode_index"]`` in hot paths — it uses the cache.
        """
        with self._lock:
            return self._next_index_locked()

    def episode_path(self, index: int) -> str:
        """Absolute directory for *index* in this session."""
        return os.path.join(self.session_dir, str(int(index)))

    def episode_rel_path(self, index: int) -> str:
        """Path for *index* relative to ``root_dir`` (feeds ``CaptureSession.start``)."""
        return os.path.join(self.session_rel_path, str(int(index)))

    # -- observers ----------------------------------------------------------
    def add_observer(self, callback: Callable[[str, str, Dict[str, Any]], None]) -> None:
        """Register ``callback(old_state, new_state, ctx)``."""
        with self._lock:
            if callback not in self._observers:
                self._observers.append(callback)

    def remove_observer(self, callback: Callable[[str, str, Dict[str, Any]], None]) -> None:
        with self._lock:
            if callback in self._observers:
                self._observers.remove(callback)

    # -- naming -------------------------------------------------------------
    def set_episode_name(self, name: Optional[str]) -> CommandResult:
        """Set the operator-supplied episode name.

        Legal in any state. While ``idle`` it labels the *next* episode; while
        ``recording``/``paused`` it relabels the current one. The name is
        **sticky**: it survives across episodes until changed, so a GUI text
        field holding ``"pick_mug"`` labels a whole series. Pass ``""`` to clear.
        """
        with self._lock:
            return self._set_name_locked(name)

    def clear_episode_name(self) -> CommandResult:
        return self.set_episode_name("")

    def _set_name_locked(self, name: Optional[str]) -> CommandResult:
        try:
            safe = sanitize_episode_name(name)
        except EpisodeNameError as exc:
            self._message = str(exc)
            self._log(f"[episode] rejected episode name: {exc}")
            return CommandResult(False, str(exc), command="set_episode_name", state=self._state)
        self._episode_name = safe
        return CommandResult(
            True,
            f"episode name set to {_echo(safe)}" if safe else "episode name cleared",
            command="set_episode_name",
            state=self._state,
            episode_index=self._episode_index,
        )

    # -- command intake (callback threads) ----------------------------------
    def request(
        self,
        command: str,
        episode_name: Optional[str] = None,
        notes: Optional[str] = None,
        source: str = "",
    ) -> CommandResult:
        """Queue *command* for the control loop. Cheap, non-blocking, no I/O.

        Validates the transition against the current state so the caller gets
        immediate feedback. Only one command may be pending; requesting a second
        one before :meth:`poll` consumed the first is rejected, which is what
        stops two racing threads from double-starting an episode.
        """
        with self._lock:
            check = self._check_locked(command)
            if not check.ok:
                self._message = check.reason
                self._log(f"[episode] rejected {_echo(command)}: {check.reason}")
                return check
            if self._pending is not None:
                reason = (
                    f"cannot request '{command}': a '{self._pending.command}' request "
                    "is already pending"
                )
                self._message = reason
                self._log(f"[episode] rejected {_echo(command)}: {reason}")
                return CommandResult(False, reason, command=command, state=self._state)
            if episode_name is not None:
                named = self._set_name_locked(episode_name)
                if not named.ok:
                    return CommandResult(False, named.reason, command=command, state=self._state)
            self._pending = _Pending(
                command=command,
                notes=_clip_text(notes, MAX_NOTES_LENGTH),
                requested_at=self.time_fn(),
                source=source,
            )
            self._message = f"'{command}' requested"
            return CommandResult(
                True,
                f"'{command}' queued",
                command=command,
                state=self._state,
                episode_index=self._episode_index,
                episode_dir=self._episode_dir,
            )

    # Thin conveniences so GUI/keyboard glue reads well.
    def request_start(self, episode_name: Optional[str] = None, **kwargs) -> CommandResult:
        return self.request(CMD_START, episode_name=episode_name, **kwargs)

    def request_pause(self, **kwargs) -> CommandResult:
        return self.request(CMD_PAUSE, **kwargs)

    def request_resume(self, **kwargs) -> CommandResult:
        return self.request(CMD_RESUME, **kwargs)

    def request_success(self, notes: Optional[str] = None, **kwargs) -> CommandResult:
        return self.request(CMD_SUCCESS, notes=notes, **kwargs)

    def request_fail(self, notes: Optional[str] = None, **kwargs) -> CommandResult:
        return self.request(CMD_FAIL, notes=notes, **kwargs)

    def request_discard(self, notes: Optional[str] = None, **kwargs) -> CommandResult:
        return self.request(CMD_DISCARD, notes=notes, **kwargs)

    def request_exit(self, **kwargs) -> CommandResult:
        return self.request(CMD_EXIT, **kwargs)

    def cancel_pending(self) -> Optional[str]:
        """Drop a queued command without running it. Returns the dropped command."""
        with self._lock:
            pending = self._pending
            self._pending = None
            return pending.command if pending is not None else None

    # -- command execution (control loop) -----------------------------------
    def poll(self) -> Optional[CommandResult]:
        """Consume one pending command, if any. Call this from the control loop."""
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is None:
            return None
        return self.apply(pending.command, notes=pending.notes)

    def apply(
        self,
        command: str,
        episode_name: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> CommandResult:
        """Run *command* synchronously in the calling thread (performs I/O).

        ``_command_lock`` serialises whole commands so validate-then-commit is
        atomic against other mutators and observers fire in transition order.
        The state lock is only taken for short, I/O-free critical sections, so
        ``status()`` on the GUI thread never waits on a ``rmtree``.
        """
        with self._command_lock:
            with self._lock:
                check = self._check_locked(command)
                if not check.ok:
                    self._message = check.reason
                    self._log(f"[episode] rejected {_echo(command)}: {check.reason}")
                    return check
                if episode_name is not None:
                    named = self._set_name_locked(episode_name)
                    if not named.ok:
                        return CommandResult(
                            False, named.reason, command=command, state=self._state
                        )
                old_state = self._state

            if command == CMD_START:
                result, ctx = self._exec_start()
            elif command == CMD_PAUSE:
                result, ctx = self._exec_pause()
            elif command == CMD_RESUME:
                result, ctx = self._exec_resume()
            elif command in TERMINAL_COMMANDS:
                result, ctx = self._exec_finish(command, notes)
            else:  # CMD_EXIT
                result, ctx = self._exec_exit()

            # Only a real transition notifies observers. A rejected command
            # (e.g. a discard that failed containment) reports back through the
            # returned CommandResult instead. Dispatch happens inside the
            # command lock (so ordering is guaranteed) but outside the state
            # lock (so an observer may safely call status()).
            if ctx is not None:
                self._notify(old_state, ctx["status"]["state"], ctx)
            return result

    def apply_strict(self, command: str, **kwargs) -> CommandResult:
        """:meth:`apply`, but raise :class:`EpisodeTransitionError` when rejected."""
        result = self.apply(command, **kwargs)
        if not result.ok:
            raise EpisodeTransitionError(result.reason)
        return result

    # Symmetric conveniences for loop-side code.
    def start(self, episode_name: Optional[str] = None) -> CommandResult:
        return self.apply(CMD_START, episode_name=episode_name)

    def pause(self) -> CommandResult:
        return self.apply(CMD_PAUSE)

    def resume(self) -> CommandResult:
        return self.apply(CMD_RESUME)

    def success(self, notes: Optional[str] = None) -> CommandResult:
        return self.apply(CMD_SUCCESS, notes=notes)

    def fail(self, notes: Optional[str] = None) -> CommandResult:
        return self.apply(CMD_FAIL, notes=notes)

    def discard(self, notes: Optional[str] = None) -> CommandResult:
        return self.apply(CMD_DISCARD, notes=notes)

    def exit(self) -> CommandResult:
        return self.apply(CMD_EXIT)

    end_session = exit

    # -- status -------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """JSON-serialisable snapshot for the GUI. See module docs for the schema."""
        with self._lock:
            return self._status_locked()

    def status_json(self, **kwargs) -> str:
        """:meth:`status` rendered as a JSON string (what unit 8 publishes)."""
        return json.dumps(self.status(), **kwargs)

    # -- internals ----------------------------------------------------------
    def _check_locked(self, command: str) -> CommandResult:
        if command not in VALID_TRANSITIONS:
            reason = f"unknown command {_echo(command)}; expected one of {sorted(COMMANDS)}"
            return CommandResult(False, reason, command=str(command), state=self._state)
        allowed = VALID_TRANSITIONS[command]
        if self._state not in allowed:
            reason = (
                f"cannot '{command}' from state '{self._state}' "
                f"(valid from: {', '.join(sorted(allowed))})"
            )
            return CommandResult(
                False,
                reason,
                command=command,
                state=self._state,
                episode_index=self._episode_index,
            )
        return CommandResult(
            True, "", command=command, state=self._state, episode_index=self._episode_index
        )

    def _next_index_locked(self) -> int:
        """Rescan the session directory and return the next free index."""
        self._scanned_next = next_episode_index(self.session_dir)
        return self._cached_next_index_locked()

    def _cached_next_index_locked(self) -> int:
        """Next index from the cached scan. No filesystem access.

        ``_max_issued_index`` is what stops a discarded episode's index from
        being handed out a second time: the directory is gone, so a fresh scan
        would happily reuse it.
        """
        return max(self._scanned_next, self._max_issued_index + 1)

    def _exec_start(self):
        """Allocate and create the episode directory, then commit the transition.

        The mkdir happens with **no state lock held**; the lock is taken only for
        the short snapshot and the short commit.
        """
        with self._lock:
            start_index = self._next_index_locked()

        try:
            os.makedirs(self.session_dir, exist_ok=True)
        except OSError as exc:
            return self._fail(CMD_START, f"cannot create session directory {self.session_dir}: {exc}")

        # Claim the index with an *exclusive* mkdir. exist_ok=True would let us
        # silently adopt somebody else's directory (a second capture process, or
        # a leftover), and discard would then delete data we never wrote. It also
        # steps over a stray non-directory sitting on a numeric name, which the
        # index scan ignores but makedirs would choke on.
        index = None
        episode_dir = None
        candidate = start_index
        for _attempt in range(MAX_INDEX_ALLOCATION_ATTEMPTS):
            candidate_dir = self.episode_path(candidate)
            try:
                os.mkdir(candidate_dir)
            except FileExistsError:
                candidate += 1
                continue
            except OSError as exc:
                return self._fail(
                    CMD_START, f"cannot create episode directory {candidate_dir}: {exc}"
                )
            index = candidate
            episode_dir = candidate_dir
            break

        if index is None:
            return self._fail(
                CMD_START,
                f"could not allocate a free episode index in {self.session_dir} after "
                f"{MAX_INDEX_ALLOCATION_ATTEMPTS} attempts",
            )

        now = self.time_fn()
        now_mono = self.monotonic_fn()
        with self._lock:
            self._episode_index = index
            self._episode_dir = episode_dir
            self._scanned_next = max(self._scanned_next, index + 1)
            self._max_issued_index = max(self._max_issued_index, index)
            self._created_dir = True
            self._started_epoch = now
            self._started_mono = now_mono
            self._segment_start = now_mono
            self._pause_start = None
            self._elapsed_accum = 0.0
            self._paused_accum = 0.0
            self._state = STATE_RECORDING
            label = f" ({self._episode_name})" if self._episode_name else ""
            self._message = f"recording episode {index}{label}"
            result = CommandResult(
                True,
                self._message,
                command=CMD_START,
                state=self._state,
                episode_index=index,
                episode_dir=episode_dir,
            )
            ctx = self._context_locked(CMD_START, result)
        self._log(f"[episode] start episode {index}{label} -> {episode_dir}")
        return result, ctx

    def _exec_pause(self):
        now_mono = self.monotonic_fn()
        with self._lock:
            if self._segment_start is not None:
                self._elapsed_accum += now_mono - self._segment_start
            self._segment_start = None
            self._pause_start = now_mono
            self._state = STATE_PAUSED
            self._message = f"paused episode {self._episode_index}"
            result = CommandResult(
                True,
                self._message,
                command=CMD_PAUSE,
                state=self._state,
                episode_index=self._episode_index,
                episode_dir=self._episode_dir,
            )
            ctx = self._context_locked(CMD_PAUSE, result)
            message = self._message
        self._log(f"[episode] {message}")
        return result, ctx

    def _exec_resume(self):
        now_mono = self.monotonic_fn()
        with self._lock:
            if self._pause_start is not None:
                self._paused_accum += now_mono - self._pause_start
            self._pause_start = None
            self._segment_start = now_mono
            self._state = STATE_RECORDING
            self._message = f"resumed episode {self._episode_index}"
            result = CommandResult(
                True,
                self._message,
                command=CMD_RESUME,
                state=self._state,
                episode_index=self._episode_index,
                episode_dir=self._episode_dir,
            )
            ctx = self._context_locked(CMD_RESUME, result)
            message = self._message
        self._log(f"[episode] {message}")
        return result, ctx

    def _exec_finish(self, command: str, notes: Optional[str]):
        """End the current episode: write the result file, or delete the episode.

        Ordering matters here. Everything that can *refuse* runs before any
        state is mutated, and the mutation happens only after the filesystem
        work succeeded. An earlier version accumulated the elapsed/pause timers
        before the containment check, so a refused discard double-counted the
        current segment and corrupted the duration of the still-running episode.
        """
        result_kind = TERMINAL_COMMANDS[command]
        notes = _clip_text(notes, MAX_NOTES_LENGTH)
        now = self.time_fn()
        now_mono = self.monotonic_fn()

        # --- snapshot (no mutation yet) -------------------------------------
        with self._lock:
            index = self._episode_index
            episode_dir = self._episode_dir
            name = self._episode_name
            marked_from = self._state
            created_dir = self._created_dir
            started = self._started_epoch if self._started_epoch is not None else now
            started_mono = self._started_mono if self._started_mono is not None else now_mono
            elapsed_total = self._elapsed_accum
            paused_total = self._paused_accum
            if marked_from == STATE_RECORDING and self._segment_start is not None:
                elapsed_total += now_mono - self._segment_start
            elif marked_from == STATE_PAUSED and self._pause_start is not None:
                paused_total += now_mono - self._pause_start

        payload = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "result": result_kind,
            "episode_index": index,
            "episode_name": name,
            "capture_root": self.capture_root,
            "session_name": self.session_name,
            "episode_rel_path": self.episode_rel_path(index) if index is not None else None,
            "started_at": _iso(started),
            "ended_at": _iso(now),
            "started_at_epoch": float(started),
            "ended_at_epoch": float(now),
            "duration": float(now_mono - started_mono),
            "recording_duration": float(elapsed_total),
            "paused_duration": float(paused_total),
            "marked_from": marked_from,
            "notes": notes,
        }

        # --- filesystem work, no state lock held ----------------------------
        write_error = None
        if command == CMD_DISCARD:
            if not created_dir:
                # Belt and braces: only ever delete a directory this manager
                # created itself with an exclusive mkdir.
                return self._fail(
                    command,
                    f"refusing to discard {episode_dir!r}: this manager did not create it",
                )
            try:
                detail = self._remove_episode_dir(episode_dir)
            except EpisodeDiscardError as exc:
                # Containment check failed: refuse without touching any state,
                # so the operator can retry once the situation is fixed.
                return self._fail(command, str(exc), log_prefix="discard refused")
            except OSError as exc:
                return self._fail(
                    command,
                    f"could not remove {episode_dir}: {exc}",
                    log_prefix="discard failed",
                )
        else:
            ok, detail = self._write_result_file(episode_dir, payload)
            if not ok:
                # Deliberately asymmetric with discard: the episode really did
                # end and the recorders are stopping, so we still transition and
                # keep the data. Losing the *label* is recoverable; refusing to
                # leave 'recording' after a full disk is not.
                write_error = detail

        # --- commit ---------------------------------------------------------
        with self._lock:
            self._tally.total += 1
            setattr(self._tally, result_kind, getattr(self._tally, result_kind) + 1)
            self._last_result = {
                "result": result_kind,
                "episode_index": index,
                "episode_name": name,
                "at": payload["ended_at"],
                "duration": payload["duration"],
                "recording_duration": payload["recording_duration"],
                "paused_duration": payload["paused_duration"],
                "notes": notes,
                "error": write_error,
            }
            self._state = STATE_IDLE
            self._episode_index = None
            self._episode_dir = None
            self._created_dir = False
            self._started_epoch = None
            self._started_mono = None
            self._segment_start = None
            self._pause_start = None
            self._elapsed_accum = 0.0
            self._paused_accum = 0.0
            if write_error:
                self._message = f"episode {index} marked {result_kind} but {write_error}"
            else:
                self._message = f"episode {index} marked {result_kind}" + (
                    f" ({detail})" if detail else ""
                )
            result = CommandResult(
                True,
                self._message,
                command=command,
                state=self._state,
                episode_index=index,
                episode_dir=episode_dir,
            )
            ctx = self._context_locked(command, result)
            message = self._message
        self._log(f"[episode] {message}")
        return result, ctx

    def _exec_exit(self):
        with self._lock:
            if self._state in (STATE_RECORDING, STATE_PAUSED):
                # Never destroy data on the way out; the episode dir is left
                # intact and unmarked so the operator can inspect or relabel it.
                self._message = (
                    f"session ended while episode {self._episode_index} was in flight; "
                    f"data kept at {self._episode_dir}"
                )
            else:
                self._message = "session ended"
            self._state = STATE_ENDED
            self._episode_index = None
            self._episode_dir = None
            self._created_dir = False
            self._started_epoch = None
            self._started_mono = None
            self._segment_start = None
            self._pause_start = None
            self._elapsed_accum = 0.0
            self._paused_accum = 0.0
            self._pending = None
            result = CommandResult(True, self._message, command=CMD_EXIT, state=self._state)
            ctx = self._context_locked(CMD_EXIT, result)
            message = self._message
        self._log(f"[episode] {message}")
        return result, ctx

    def _fail(self, command: str, reason: str, log_prefix: str = "command failed"):
        """Record a refusal without transitioning. Returns ``(result, None)``."""
        with self._lock:
            self._message = reason
            result = CommandResult(
                False,
                reason,
                command=command,
                state=self._state,
                episode_index=self._episode_index,
                episode_dir=self._episode_dir,
            )
        self._log(f"[episode] {log_prefix}: {reason}")
        return result, None

    # -- filesystem ---------------------------------------------------------
    def _write_result_file(self, episode_dir: Optional[str], payload: Dict[str, Any]):
        """Atomically write ``episode_result.json``. Returns ``(ok, detail)``.

        Never raises: a failure here must not take down the control loop, and
        the caller decides what a failed write means for the transition.
        """
        if episode_dir is None:
            return False, "no episode directory"
        path = os.path.join(episode_dir, RESULT_FILENAME)
        tmp_path = path + ".tmp"
        try:
            os.makedirs(episode_dir, exist_ok=True)
            with open(tmp_path, "w") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            self._log(f"[episode] wrote {path}")
            return True, f"wrote {RESULT_FILENAME}"
        except (OSError, TypeError, ValueError) as exc:
            # A leftover .tmp would also make a later discard fail the
            # look-alike gate, so always clean it up.
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            self._log(f"[episode] failed to write {RESULT_FILENAME} in {episode_dir}: {exc}")
            return False, f"failed to write {RESULT_FILENAME}: {exc}"

    def _assert_removable(self, episode_dir: str) -> str:
        """Return the resolved directory that may be deleted, or raise.

        The containment rule is deliberately strict: after resolving symlinks,
        the target must be a **direct child** of the resolved session directory
        and its basename must be a plain integer. That single check defeats
        ``..`` traversal, absolute paths, and a symlinked episode directory
        pointing at somebody else's data.
        """
        session_real = os.path.realpath(self.session_dir)
        target_real = os.path.realpath(episode_dir)

        if os.path.islink(episode_dir):
            raise EpisodeDiscardError(
                f"refusing to discard {episode_dir!r}: episode directory is a symlink"
            )
        if os.path.dirname(target_real) != session_real:
            raise EpisodeDiscardError(
                f"refusing to discard {episode_dir!r}: resolved path {target_real!r} is not "
                f"a direct child of the session directory {session_real!r}"
            )
        base = os.path.basename(target_real)
        if not _INDEX_RE.match(base):
            raise EpisodeDiscardError(
                f"refusing to discard {episode_dir!r}: {base!r} is not a numeric episode index"
            )
        if target_real in (os.sep, session_real, os.path.realpath(self.root_dir)):
            raise EpisodeDiscardError(f"refusing to discard {episode_dir!r}: unsafe target")
        if os.path.isdir(target_real) and not _looks_like_episode(target_real):
            raise EpisodeDiscardError(
                f"refusing to discard {target_real!r}: directory does not look like an episode "
                f"(expected it to be empty or to contain one of {sorted(EPISODE_MARKERS)}); "
                f"nothing was deleted — remove it by hand if that is really what you want"
            )
        return target_real

    def _remove_episode_dir(self, episode_dir: Optional[str]) -> str:
        if episode_dir is None:
            return "nothing to remove"
        target = self._assert_removable(episode_dir)
        if not os.path.isdir(target):
            self._log(f"[episode] discard: nothing on disk at {target}")
            return "nothing to remove"

        if self.dry_run:
            # Nobody is waiting on a dry run, so enumerate everything.
            removed = [
                os.path.join(dirpath, filename)
                for dirpath, _dirnames, filenames in os.walk(target)
                for filename in filenames
            ]
            self._log(f"[episode] DRY RUN discard {target} ({len(removed)} file(s))")
            for path in removed[:MAX_LOGGED_REMOVALS]:
                self._log(f"[episode]   would remove {path}")
            if len(removed) > MAX_LOGGED_REMOVALS:
                self._log(f"[episode]   ... and {len(removed) - MAX_LOGGED_REMOVALS} more file(s)")
            return f"dry run, {len(removed)} file(s) kept"

        # Log the top-level contents only. A real episode holds thousands of
        # video frames, and walking them just to print a count would double the
        # I/O of the delete for no benefit.
        try:
            entries = sorted(os.listdir(target))
        except OSError:
            entries = []
        self._log(f"[episode] discard {target} ({len(entries)} top-level entr(y|ies))")
        for entry in entries[:MAX_LOGGED_REMOVALS]:
            self._log(f"[episode]   removing {os.path.join(target, entry)}")
        if len(entries) > MAX_LOGGED_REMOVALS:
            self._log(f"[episode]   ... and {len(entries) - MAX_LOGGED_REMOVALS} more entr(y|ies)")

        shutil.rmtree(target)
        return f"removed {target} ({len(entries)} top-level entr(y|ies))"

    # -- snapshots ----------------------------------------------------------
    def _elapsed_locked(self) -> float:
        if self._state == STATE_RECORDING and self._segment_start is not None:
            return float(self._elapsed_accum + (self.monotonic_fn() - self._segment_start))
        if self._state == STATE_PAUSED:
            return float(self._elapsed_accum)
        return 0.0

    def _status_locked(self) -> Dict[str, Any]:
        now = self.time_fn()
        return {
            "state": self._state,
            "episode_index": self._episode_index,
            "episode_name": self._episode_name,
            "elapsed": round(self._elapsed_locked(), 6),
            "tally": self._tally.as_dict(),
            "last_result": dict(self._last_result) if self._last_result else None,
            "message": self._message,
            "capture_root": self.capture_root,
            "session_name": self.session_name,
            "session_rel_path": self.session_rel_path,
            "episode_dir": self._episode_dir,
            "episode_rel_path": (
                self.episode_rel_path(self._episode_index)
                if self._episode_index is not None
                else None
            ),
            "next_episode_index": self._cached_next_index_locked(),
            "paused_duration": round(float(self._paused_accum), 6),
            "pending_command": self._pending.command if self._pending is not None else None,
            "dry_run": self.dry_run,
            "updated_at": _iso(now),
        }

    def _context_locked(self, command: str, result: CommandResult) -> Dict[str, Any]:
        index = result.episode_index
        now = self.time_fn()
        return {
            "command": command,
            "ok": result.ok,
            "result": TERMINAL_COMMANDS.get(command),
            "episode_index": index,
            "episode_name": self._episode_name,
            "episode_dir": result.episode_dir,
            "episode_rel_path": self.episode_rel_path(index) if index is not None else None,
            "timestamp": float(now),
            "timestamp_iso": _iso(now),
            "message": result.reason,
            "status": self._status_locked(),
        }

    def _notify(self, old_state: str, new_state: str, ctx: Dict[str, Any]) -> None:
        with self._lock:
            observers = list(self._observers)
        for observer in observers:
            try:
                observer(old_state, new_state, ctx)
            except Exception as exc:  # a bad GUI callback must not kill the loop
                self._log(f"[episode] observer {observer!r} failed on {old_state}->{new_state}: {exc}")


# ---------------------------------------------------------------------------
# adapter for the Lichtblick ROS bridge (unit 8)
# ---------------------------------------------------------------------------
class EpisodeHandler:
    """Raising, message-returning facade over :class:`EpisodeManager`.

    The ROS bridge wants a different idiom from the control loop: it calls a
    mutator, catches whatever comes out, and shows ``REJECTED: <reason>`` in the
    GUI. So every method here **raises** :class:`EpisodeError` on a rejected
    transition instead of returning ``CommandResult(ok=False)``, and returns the
    operator-visible message on success.

    Threading contract this satisfies:

    * mutators are called from a single bridge worker thread, never concurrently;
    * :meth:`status` is called from a *different* thread at a few Hz and may
      overlap a mutator. It is thread-safe, does no I/O, and only takes the
      short-lived state lock — never the lock a ``rmtree`` runs under.

    ``status()["state"]`` is always one of ``idle`` / ``recording`` / ``paused``;
    the manager's terminal ``ended`` state is reported as ``idle`` because the
    bridge's enum has no fourth value.

    Example
    -------
    >>> handler = EpisodeHandler(manager)      # doctest: +SKIP
    >>> handler.start()                        # doctest: +SKIP
    'recording episode 0'
    >>> handler.mark("success")                # doctest: +SKIP
    'episode 0 marked success (wrote episode_result.json)'
    """

    #: Values :meth:`mark` accepts.
    MARK_RESULTS = (RESULT_SUCCESS, RESULT_FAIL, RESULT_DISCARD)

    def __init__(self, manager: EpisodeManager) -> None:
        self.manager = manager

    def _apply(self, command: str, **kwargs) -> Optional[str]:
        result = self.manager.apply(command, **kwargs)
        if not result.ok:
            raise EpisodeError(result.reason)
        return result.reason or None

    def start(self) -> Optional[str]:
        """Open a new episode. Raises :class:`EpisodeError` if one is running."""
        return self._apply(CMD_START)

    def pause(self) -> Optional[str]:
        """Stop the clock. Raises unless an episode is recording."""
        return self._apply(CMD_PAUSE)

    def resume(self) -> Optional[str]:
        """Restart the clock. Raises unless an episode is paused."""
        return self._apply(CMD_RESUME)

    def mark(self, result: str) -> Optional[str]:
        """End the episode as ``success``, ``fail``, or ``discard``.

        ``discard`` deletes the episode directory. Raises
        :class:`EpisodeError` on an unknown result or an illegal transition.
        """
        if result not in self.MARK_RESULTS:
            raise EpisodeError(
                f"unknown result {_echo(result)}; expected one of {list(self.MARK_RESULTS)}"
            )
        return self._apply(result)

    def set_name(self, name: str) -> Optional[str]:
        """Label the current (or next) episode. Raises on an unsafe name.

        The bridge already validates the name; this is defence in depth, since
        this object also owns the destructive discard path.
        """
        outcome = self.manager.set_episode_name(name)
        if not outcome.ok:
            raise EpisodeError(outcome.reason)
        return outcome.reason or None

    def exit(self) -> Optional[str]:
        """End the session. Never deletes an in-flight episode's data."""
        return self._apply(CMD_EXIT)

    def status(self) -> Dict[str, Any]:
        """Cheap, thread-safe, I/O-free snapshot. Safe to call at any time."""
        snapshot = self.manager.status()
        if snapshot["state"] == STATE_ENDED:
            snapshot["state"] = STATE_IDLE
            snapshot["session_ended"] = True
        else:
            snapshot["session_ended"] = False
        return snapshot


# ---------------------------------------------------------------------------
# scripted end-to-end exercise
# ---------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover - exercised manually, printed in the PR
    import tempfile
    import threading as _threading

    def banner(text):
        print("\n" + "=" * 72)
        print(text)
        print("=" * 72)

    with tempfile.TemporaryDirectory() as root:
        # One fake timeline drives both the wall clock and the monotonic clock,
        # so the printed timestamps and durations are deterministic.
        clock = {"wall": 1_764_000_000.0, "mono": 10_000.0}

        def time_fn():
            clock["wall"] += 0.5
            clock["mono"] += 0.5
            return clock["wall"]

        def monotonic_fn():
            return clock["mono"]

        transitions = []

        def on_transition(old, new, ctx):
            transitions.append((old, new, ctx["command"]))
            print(f"    [observer] {old} -> {new} ({ctx['command']})")

        manager = EpisodeManager(
            capture_root="openarm_demo",
            session_name="pick_mug",
            root_dir=root,
            time_fn=time_fn,
            monotonic_fn=monotonic_fn,
            on_transition=on_transition,
        )

        def fake_recorder(mgr):
            """Stand in for CaptureSession writing into the episode dir."""
            raw = os.path.join(mgr.episode_dir, "raw", "arm_left")
            os.makedirs(raw, exist_ok=True)
            with open(os.path.join(raw, "time.npy"), "w") as handle:
                handle.write("fake")

        banner("1. multi-episode session")
        print("-- episode A: start -> pause -> resume -> success")
        manager.apply(CMD_START, episode_name="pick mug (red)")
        fake_recorder(manager)
        manager.apply(CMD_PAUSE)
        manager.apply(CMD_RESUME)
        manager.apply(CMD_SUCCESS, notes="clean grasp")

        print("-- episode B: start -> fail")
        manager.apply(CMD_START)
        fake_recorder(manager)
        manager.apply(CMD_FAIL, notes="slipped")

        print("-- episode C: start -> pause -> discard")
        manager.apply(CMD_START)
        fake_recorder(manager)
        discarded_dir = manager.episode_dir
        discarded_index = manager.episode_index
        manager.apply(CMD_PAUSE)
        manager.apply(CMD_DISCARD)

        print("-- episode D: start -> success")
        manager.apply(CMD_START, episode_name="pick mug (blue)")
        fake_recorder(manager)
        manager.apply(CMD_SUCCESS)

        banner("2. every invalid transition is rejected with a reason")
        for command in (CMD_PAUSE, CMD_RESUME, CMD_SUCCESS, CMD_FAIL, CMD_DISCARD):
            ok, reason = manager.apply(command)
            print(f"  idle + {command:<8} -> ok={ok} reason={reason}")
        manager.apply(CMD_START)
        for command in (CMD_START, CMD_RESUME):
            ok, reason = manager.apply(command)
            print(f"  recording + {command:<8} -> ok={ok} reason={reason}")
        manager.apply(CMD_PAUSE)
        for command in (CMD_START, CMD_PAUSE):
            ok, reason = manager.apply(command)
            print(f"  paused + {command:<8} -> ok={ok} reason={reason}")
        ok, reason = manager.apply("teleport")
        print(f"  unknown command    -> ok={ok} reason={reason}")
        ok, reason = manager.set_episode_name("../../etc/passwd")
        print(f"  malicious name     -> ok={ok} reason={reason}")
        manager.apply(CMD_DISCARD)  # clean up episode E

        banner("3. directory tree + episode_result.json contents")
        for dirpath, dirnames, filenames in os.walk(manager.session_dir):
            dirnames.sort()
            depth = dirpath.replace(root, "").count(os.sep)
            print("  " + "  " * depth + os.path.basename(dirpath) + "/")
            for filename in sorted(filenames):
                print("  " + "  " * (depth + 1) + filename)
        for index in scan_episode_indices(manager.session_dir):
            path = os.path.join(manager.session_dir, str(index), RESULT_FILENAME)
            if os.path.exists(path):
                with open(path) as handle:
                    print(f"\n  --- {index}/{RESULT_FILENAME} ---")
                    print("  " + handle.read().replace("\n", "\n  ").rstrip())

        banner("4. assertions")
        assert not os.path.exists(discarded_dir), "discarded episode still on disk"
        print(f"  discarded episode {discarded_index} directory is gone: OK")
        surviving = scan_episode_indices(manager.session_dir)
        print(f"  surviving indices: {surviving}")
        assert surviving == [0, 1, 3], surviving
        for index in surviving:
            result_path = os.path.join(manager.session_dir, str(index), RESULT_FILENAME)
            assert os.path.exists(result_path), result_path
            assert os.path.exists(
                os.path.join(manager.session_dir, str(index), "raw", "arm_left", "time.npy")
            )
        print("  every surviving episode kept its raw data and its result file: OK")
        print(f"  next index would be {manager.peek_next_index()} (no reuse of 2 or 4)")
        assert manager.peek_next_index() == 5
        print(f"  tally: {manager.tally}")
        assert manager.tally == {"total": 5, "success": 2, "fail": 1, "discard": 2}
        print(f"  status(): {json.dumps(manager.status(), indent=2)}")
        print(f"  transitions observed: {len(transitions)}")

        banner("5. concurrent hammering from 3 threads")
        hammer = EpisodeManager(
            capture_root="openarm_demo",
            session_name="race",
            root_dir=root,
            time_fn=time_fn,
            monotonic_fn=monotonic_fn,
            verbose=False,  # 3 threads x 40 rounds would flood the console
        )
        accepted = []
        started_indices = []
        record_lock = _threading.Lock()
        barrier = _threading.Barrier(3)

        def worker(worker_id):
            barrier.wait()
            for _ in range(40):
                for command in (CMD_START, CMD_PAUSE, CMD_RESUME, CMD_SUCCESS, CMD_DISCARD):
                    outcome = hammer.request(command, source=f"thread-{worker_id}")
                    if outcome.ok:
                        with record_lock:
                            accepted.append((worker_id, command))
                    applied = hammer.poll()
                    if applied is not None and applied.ok and applied.command == CMD_START:
                        with record_lock:
                            started_indices.append(applied.episode_index)

        threads = [_threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        while hammer.poll() is not None:  # drain anything left queued
            pass

        indices = scan_episode_indices(hammer.session_dir)
        print(f"  accepted requests: {len(accepted)}")
        print(f"  episodes actually started: {len(started_indices)}")
        print(f"  final state: {hammer.state}, tally: {hammer.tally}")
        print(f"  episode dirs left on disk: {len(indices)} "
              f"(first: {indices[:4]}, last: {indices[-4:]})")
        print(f"  next index: {hammer.peek_next_index()}")
        assert hammer.state in (STATE_IDLE, STATE_RECORDING, STATE_PAUSED)
        assert hammer.tally["total"] == hammer.tally["success"] + hammer.tally["discard"]
        # No episode was ever double-started: every start got its own index, the
        # indices form a gapless 0..N-1 run, and none was handed out twice.
        assert len(started_indices) == len(set(started_indices)), "index handed out twice"
        assert sorted(started_indices) == list(range(len(started_indices)))
        assert hammer.peek_next_index() == len(started_indices)
        assert set(indices) <= set(started_indices)
        print("  no double-start, no index collision, no index reuse: OK")

        banner("DEMO COMPLETE")


if __name__ == "__main__":  # pragma: no cover
    _demo()
