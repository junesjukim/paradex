"""Lichtblick operator-GUI bridge for paradex teleop episode control.

Lichtblick (the web build we serve from the OpenArm NUC) can only use *built-in*
panels, and its built-in ``Publish`` panel can only send a **static** payload.
So the operator GUI is built out of dumb buttons plus a smart bridge:

    Lichtblick ``Publish`` button  --->  /paradex/teleop/cmd     (std_msgs/String)
                                          |
                                          v
                                   LichtblickBridge  --->  EpisodeHandler
                                          |
                                          v
    Lichtblick display panels     <---  /paradex/teleop/status   (std_msgs/String, JSON)
                                  <---  /paradex/teleop/state    (std_msgs/String, one word)
                                  <---  /paradex/teleop/summary  (std_msgs/String, one line)

Command grammar (see ``parse_command``)::

    start | pause | resume | success | fail | discard | status
    set_name:<episode name>

Everything is ``std_msgs/String`` because that is the only message type an
operator can reliably hand-type into a ``Publish`` panel.

``rclpy`` is *not* installed on the operator desktop, so every ROS call goes
through the injectable ``RosBackend`` protocol.  ``FakeRosBackend`` makes the
whole unit testable and demoable without ROS::

    python -m paradex.io.teleop.lichtblick_bridge --self-test

Run it for real (needs rclpy, ``ROS_DOMAIN_ID=200`` and cyclonedds)::

    python -m paradex.io.teleop.lichtblick_bridge
"""

import argparse
import json
import queue
import sys
import threading
import time

# ---------------------------------------------------------------------------
# Protocol constants -- the layout JSON and the docs must agree with these.
# ---------------------------------------------------------------------------

CMD_TOPIC = "/paradex/teleop/cmd"
STATUS_TOPIC = "/paradex/teleop/status"
STATE_TOPIC = "/paradex/teleop/state"
SUMMARY_TOPIC = "/paradex/teleop/summary"

STRING_MSG_TYPE = "std_msgs/msg/String"

DEFAULT_NODE_NAME = "paradex_lichtblick_bridge"
DEFAULT_STATUS_RATE_HZ = 4.0

# Commands that take no argument.
SIMPLE_COMMANDS = ("start", "pause", "resume", "success", "fail", "discard", "status")
# Commands of the form "<verb>:<argument>".
ARG_COMMANDS = ("set_name",)
# Commands routed to handler.mark(result).
RESULT_COMMANDS = ("success", "fail", "discard")

KNOWN_COMMANDS = tuple(sorted(SIMPLE_COMMANDS + ARG_COMMANDS))

# Canonical session states.  The Indicator panel colour-maps these.
STATE_IDLE = "idle"
STATE_RECORDING = "recording"
STATE_PAUSED = "paused"
STATE_ERROR = "error"
KNOWN_STATES = (STATE_IDLE, STATE_RECORDING, STATE_PAUSED, STATE_ERROR)

TALLY_KEYS = ("total", "success", "fail", "discard")

MAX_EPISODE_NAME_LEN = 128
# Characters that must never reach a filesystem path built from the name.
FORBIDDEN_NAME_CHARS = ("/", "\\", "\x00", "\n", "\r", "\t")


class EpisodeError(ValueError):
    """Raised by a handler when a command is not valid in the current state.

    The bridge catches this (and any other exception) and turns it into a
    status ``message`` -- an operator mis-click must never kill the node.
    """


# ---------------------------------------------------------------------------
# Command parsing
# ---------------------------------------------------------------------------


class ParsedCommand:
    """Result of parsing one ``/paradex/teleop/cmd`` payload.

    Exactly one of ``error`` / ``verb`` is meaningful: if ``error`` is not
    ``None`` the command is rejected and ``verb`` is ``None``.
    """

    __slots__ = ("verb", "arg", "error", "raw")

    def __init__(self, verb=None, arg=None, error=None, raw=""):
        self.verb = verb
        self.arg = arg
        self.error = error
        self.raw = raw

    def __repr__(self):
        return "ParsedCommand(verb=%r, arg=%r, error=%r)" % (self.verb, self.arg, self.error)

    def __eq__(self, other):
        if not isinstance(other, ParsedCommand):
            return NotImplemented
        return (self.verb, self.arg, self.error) == (other.verb, other.arg, other.error)


def parse_command(payload):
    """Parse a raw command payload defensively.  Never raises.

    Grammar::

        command  := verb | verb ":" argument
        verb     := start | pause | resume | success | fail | discard
                  | status | set_name

    The verb is case-insensitive and ``-`` is accepted in place of ``_``
    (so ``Set-Name:foo`` works).  Everything after the *first* ``:`` is the
    argument, verbatim apart from surrounding whitespace -- so an episode
    name may itself contain ``:``.
    """
    if payload is None:
        return ParsedCommand(error="empty command payload (expected one of: %s)" % ", ".join(KNOWN_COMMANDS), raw="")
    if not isinstance(payload, str):
        return ParsedCommand(
            error="command payload must be a string, got %s" % type(payload).__name__,
            raw=repr(payload),
        )

    raw = payload
    text = payload.strip()
    if not text:
        return ParsedCommand(
            error="empty command payload (expected one of: %s)" % ", ".join(KNOWN_COMMANDS),
            raw=raw,
        )

    if ":" in text:
        verb_part, arg_part = text.split(":", 1)
        arg = arg_part.strip()
    else:
        verb_part, arg = text, None

    verb = verb_part.strip().lower().replace("-", "_")
    if verb not in KNOWN_COMMANDS:
        return ParsedCommand(
            error="unknown command %r (expected one of: %s)" % (verb_part.strip(), ", ".join(KNOWN_COMMANDS)),
            raw=raw,
        )

    if verb in SIMPLE_COMMANDS:
        if arg:
            return ParsedCommand(
                error="command %r takes no argument, got %r" % (verb, arg),
                raw=raw,
            )
        return ParsedCommand(verb=verb, arg=None, raw=raw)

    # verb in ARG_COMMANDS
    if arg is None or not arg:
        return ParsedCommand(
            error="command %r needs an argument, e.g. %r" % (verb, verb + ":my_episode"),
            raw=raw,
        )
    return ParsedCommand(verb=verb, arg=arg, raw=raw)


def validate_episode_name(name):
    """Return ``(clean_name, error)``.  ``error`` is ``None`` when accepted.

    The name may end up as a directory name, so path separators, control
    characters and pure-dot names are refused.  The literal placeholder that
    ships in the layout (``<type here>``) is refused with a message that tells
    the operator to edit the payload first.
    """
    if not isinstance(name, str):
        return None, "episode name must be a string, got %s" % type(name).__name__

    clean = name.strip()
    if not clean:
        return None, "episode name is empty"

    if clean.startswith("<") and clean.endswith(">"):
        return None, (
            "episode name %r is still the placeholder -- edit the payload text "
            "in the panel before clicking the button" % clean
        )

    if len(clean) > MAX_EPISODE_NAME_LEN:
        return None, "episode name is %d chars, max is %d" % (len(clean), MAX_EPISODE_NAME_LEN)

    bad = sorted({c for c in clean if c in FORBIDDEN_NAME_CHARS or ord(c) < 0x20})
    if bad:
        return None, "episode name contains forbidden character(s): %s" % ", ".join(repr(c) for c in bad)

    if set(clean) == {"."}:
        return None, "episode name %r is not a usable directory name" % clean

    return clean, None


# ---------------------------------------------------------------------------
# ROS backends
# ---------------------------------------------------------------------------


class RosBackend:
    """Narrow ROS surface the bridge needs.  Everything is std_msgs/String.

    Implementations must provide:

    * ``create_subscription(topic, callback)`` -- ``callback(str)`` on new msg.
    * ``create_publisher(topic)`` -- returns ``publish(str) -> None``.
    * ``spin(stop_event)`` -- block until ``stop_event`` is set.
    * ``shutdown()``.
    * ``log(level, message)`` with level in ``{"info", "warn", "error"}``.
    """

    def create_subscription(self, topic, callback):
        raise NotImplementedError

    def create_publisher(self, topic):
        raise NotImplementedError

    def spin(self, stop_event):
        raise NotImplementedError

    def shutdown(self):
        raise NotImplementedError

    def log(self, level, message):
        raise NotImplementedError


class FakeRosBackend(RosBackend):
    """In-process backend: no ROS, no network.  Used by tests and --self-test."""

    def __init__(self):
        self.published = {}
        self.subscriptions = {}
        self.logs = []
        self.shutdown_called = False
        self._lock = threading.Lock()

    def create_subscription(self, topic, callback):
        self.subscriptions.setdefault(topic, []).append(callback)

    def create_publisher(self, topic):
        with self._lock:
            self.published.setdefault(topic, [])

        def _publish(text):
            with self._lock:
                self.published[topic].append(text)

        return _publish

    def spin(self, stop_event):
        stop_event.wait()

    def shutdown(self):
        self.shutdown_called = True

    def log(self, level, message):
        self.logs.append((level, message))

    # -- test helpers -------------------------------------------------------

    def inject(self, topic, data):
        """Deliver ``data`` to every subscriber of ``topic`` (synchronously)."""
        for callback in list(self.subscriptions.get(topic, [])):
            callback(data)

    def messages(self, topic):
        with self._lock:
            return list(self.published.get(topic, []))

    def last(self, topic):
        msgs = self.messages(topic)
        return msgs[-1] if msgs else None

    def statuses(self):
        """All ``/paradex/teleop/status`` payloads, parsed."""
        return [json.loads(text) for text in self.messages(STATUS_TOPIC)]

    def last_status(self):
        text = self.last(STATUS_TOPIC)
        return json.loads(text) if text is not None else None


class RclpyRosBackend(RosBackend):
    """Real ROS 2 backend.  ``rclpy`` is imported lazily, on first use.

    Follows the ownership idiom used elsewhere in ``paradex.io.teleop``: we
    only call ``rclpy.shutdown()`` if *we* were the ones who called
    ``rclpy.init()``, so the bridge can be embedded in a process that already
    brought ROS up.
    """

    def __init__(self, node_name=DEFAULT_NODE_NAME, qos_depth=10):
        self.node_name = node_name
        self.qos_depth = qos_depth
        self._rclpy = None
        self._string_msg = None
        self._node = None
        self._executor = None
        self._owns_rclpy = False

    def _ensure_node(self):
        if self._node is not None:
            return
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from std_msgs.msg import String
        except ImportError as exc:  # pragma: no cover - depends on host
            raise RuntimeError(
                "rclpy / std_msgs are not importable. Source your ROS 2 setup "
                "(and use ROS_DOMAIN_ID=200 + rmw_cyclonedds_cpp), or run the "
                "bridge with FakeRosBackend / --self-test."
            ) from exc

        self._rclpy = rclpy
        self._string_msg = String
        if not rclpy.ok():
            rclpy.init(args=None)
            self._owns_rclpy = True
        self._node = Node(self.node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

    def create_subscription(self, topic, callback):
        self._ensure_node()
        self._node.create_subscription(
            self._string_msg, topic, lambda msg: callback(msg.data), self.qos_depth
        )

    def create_publisher(self, topic):
        self._ensure_node()
        publisher = self._node.create_publisher(self._string_msg, topic, self.qos_depth)
        string_msg = self._string_msg

        def _publish(text):
            msg = string_msg()
            msg.data = text
            publisher.publish(msg)

        return _publish

    def spin(self, stop_event):
        self._ensure_node()
        while self._rclpy.ok() and not stop_event.is_set():
            self._executor.spin_once(timeout_sec=0.1)

    def shutdown(self):
        if self._node is not None:
            try:
                self._executor.remove_node(self._node)
                self._executor.shutdown()
            except Exception:
                pass
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        # Deliberately outside the block above: if _ensure_node() blew up *after*
        # rclpy.init() succeeded, _node is None but we still own rclpy and must
        # not leak it.
        if self._owns_rclpy:
            try:
                self._rclpy.shutdown()
            except Exception:
                pass
            self._owns_rclpy = False

    def log(self, level, message):
        if self._node is None:
            print("[lichtblick_bridge][%s] %s" % (level, message))
            return
        logger = self._node.get_logger()
        if level == "error":
            logger.error(message)
        elif level == "warn":
            logger.warn(message)
        else:
            logger.info(message)


# ---------------------------------------------------------------------------
# Episode handler protocol + reference implementation
# ---------------------------------------------------------------------------


class EpisodeHandler:
    """The narrow protocol the bridge drives.  Unit 7's episode manager
    satisfies this; the bridge never imports it.

    Every mutating method may return a human-readable ``str`` (shown to the
    operator as ``status.message``) or ``None`` (the bridge synthesises one).
    Invalid transitions should raise :class:`EpisodeError`; the bridge catches
    *any* exception and reports it as a message instead of dying.

    ``status()`` returns a dict; all keys are optional and defaulted by the
    bridge::

        {
          "state": "idle" | "recording" | "paused" | "error",
          "episode_index": int,
          "episode_name": str,
          "elapsed": float,          # seconds in the current episode
          "tally": {"total": int, "success": int, "fail": int, "discard": int},
          "last_result": str | None,
        }
    """

    def start(self):
        raise NotImplementedError

    def pause(self):
        raise NotImplementedError

    def resume(self):
        raise NotImplementedError

    def mark(self, result):
        """``result`` is one of ``"success"``, ``"fail"``, ``"discard"``."""
        raise NotImplementedError

    def set_name(self, name):
        raise NotImplementedError

    def status(self):
        raise NotImplementedError


class SimpleEpisodeHandler(EpisodeHandler):
    """In-memory reference handler: full state machine, no disk, no robot.

    Used by ``--self-test`` and the unit tests, and usable standalone if you
    only want the GUI wired up (nothing is recorded).
    """

    def __init__(self, start_index=0, name_prefix="episode"):
        self._lock = threading.Lock()
        self._state = STATE_IDLE
        self._next_index = int(start_index)
        self._episode_index = -1
        self._episode_name = ""
        self._pending_name = None
        self._name_prefix = name_prefix
        self._t0 = None
        self._accumulated = 0.0
        self._last_result = None
        self._tally = {key: 0 for key in TALLY_KEYS}

    # -- helpers ------------------------------------------------------------

    def _elapsed_locked(self):
        if self._state == STATE_RECORDING and self._t0 is not None:
            return self._accumulated + (time.time() - self._t0)
        return self._accumulated

    # -- protocol -----------------------------------------------------------

    def start(self):
        with self._lock:
            if self._state != STATE_IDLE:
                raise EpisodeError(
                    "cannot start while %s -- finish the episode with "
                    "SUCCESS / FAIL / DISCARD first" % self._state
                )
            self._episode_index = self._next_index
            self._next_index += 1
            self._episode_name = self._pending_name or "%s_%04d" % (
                self._name_prefix,
                self._episode_index,
            )
            self._pending_name = None
            self._t0 = time.time()
            self._accumulated = 0.0
            self._state = STATE_RECORDING
            return "episode %d '%s' started" % (self._episode_index, self._episode_name)

    def pause(self):
        with self._lock:
            if self._state != STATE_RECORDING:
                raise EpisodeError("cannot pause while %s" % self._state)
            self._accumulated = self._elapsed_locked()
            self._t0 = None
            self._state = STATE_PAUSED
            return "episode %d paused at %.1fs" % (self._episode_index, self._accumulated)

    def resume(self):
        with self._lock:
            if self._state != STATE_PAUSED:
                raise EpisodeError("cannot resume while %s" % self._state)
            self._t0 = time.time()
            self._state = STATE_RECORDING
            return "episode %d resumed" % self._episode_index

    def mark(self, result):
        if result not in RESULT_COMMANDS:
            raise EpisodeError(
                "unknown result %r (expected one of: %s)" % (result, ", ".join(RESULT_COMMANDS))
            )
        with self._lock:
            if self._state not in (STATE_RECORDING, STATE_PAUSED):
                raise EpisodeError("cannot mark %s while %s -- no episode is open" % (result, self._state))
            duration = self._elapsed_locked()
            self._accumulated = duration
            self._t0 = None
            self._state = STATE_IDLE
            self._last_result = result
            self._tally[result] += 1
            self._tally["total"] += 1
            return "episode %d '%s' -> %s (%.1fs)" % (
                self._episode_index,
                self._episode_name,
                result.upper(),
                duration,
            )

    def set_name(self, name):
        with self._lock:
            if self._state == STATE_IDLE:
                self._pending_name = name
                return "next episode will be named '%s'" % name
            self._episode_name = name
            return "episode %d renamed to '%s'" % (self._episode_index, name)

    def status(self):
        with self._lock:
            return {
                "state": self._state,
                "episode_index": self._episode_index,
                "episode_name": self._episode_name,
                "elapsed": round(self._elapsed_locked(), 3),
                "tally": dict(self._tally),
                "last_result": self._last_result,
            }


# ---------------------------------------------------------------------------
# The bridge
# ---------------------------------------------------------------------------


def build_summary(status):
    """One-line human summary of a status dict (published on SUMMARY_TOPIC)."""
    tally = status.get("tally") or {}
    index = status.get("episode_index", -1)
    index_text = "--" if index is None or index < 0 else str(index)
    name = status.get("episode_name") or "(unnamed)"
    parts = [
        "[%s]" % str(status.get("state", "unknown")).upper(),
        "ep %s '%s'" % (index_text, name),
        "%.1fs" % float(status.get("elapsed") or 0.0),
        "ok %d / fail %d / discard %d (total %d)"
        % (
            tally.get("success", 0),
            tally.get("fail", 0),
            tally.get("discard", 0),
            tally.get("total", 0),
        ),
        "seq %d" % status.get("seq", 0),
    ]
    message = status.get("message")
    if message:
        parts.append(str(message))
    return " | ".join(parts)


class LichtblickBridge:
    """Turns Lichtblick ``Publish``-button commands into episode-handler calls.

    Threading model (three threads, all daemons):

    * the ROS executor thread runs :meth:`_on_command`, which only parses and
      enqueues -- no handler call, no publish, no file I/O;
    * a worker thread drains the queue, calls the handler and publishes a
      status update immediately, so button feedback feels instant;
    * a status thread republishes at ``status_rate_hz`` so a display panel
      that joined late still fills in, and so a frozen ``seq`` is visible.
    """

    def __init__(
        self,
        handler,
        backend=None,
        status_rate_hz=DEFAULT_STATUS_RATE_HZ,
        node_name=DEFAULT_NODE_NAME,
        cmd_topic=CMD_TOPIC,
        status_topic=STATUS_TOPIC,
        state_topic=STATE_TOPIC,
        summary_topic=SUMMARY_TOPIC,
        verbose=True,
    ):
        self.handler = handler
        self.backend = backend if backend is not None else RclpyRosBackend(node_name=node_name)
        self.status_rate_hz = float(status_rate_hz)
        self.cmd_topic = cmd_topic
        self.status_topic = status_topic
        self.state_topic = state_topic
        self.summary_topic = summary_topic
        self.verbose = verbose

        self._lock = threading.Lock()
        self._exit_event = threading.Event()
        self._queue = queue.Queue()
        self._pending = 0
        self._seq = 0
        self._message = "bridge started"
        self._started_at = time.time()
        self._started = False
        self._stopped = False

        self._pub_status = None
        self._pub_state = None
        self._pub_summary = None
        self._worker_thread = None
        self._status_thread = None

    # -- lifecycle ----------------------------------------------------------

    def start(self):
        """Wire up ROS, start the worker + status threads, publish once.

        A bridge is single-use: once :meth:`stop` has torn the backend down,
        restarting it would re-subscribe on a dead node and silently do nothing,
        so we refuse loudly instead.
        """
        if self._stopped:
            raise RuntimeError(
                "this LichtblickBridge has already been stopped; construct a new one"
            )
        if self._started:
            return self
        self._pub_status = self.backend.create_publisher(self.status_topic)
        self._pub_state = self.backend.create_publisher(self.state_topic)
        self._pub_summary = self.backend.create_publisher(self.summary_topic)
        self.backend.create_subscription(self.cmd_topic, self._on_command)

        self._started = True
        self._started_at = time.time()

        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="lichtblick-bridge-worker", daemon=True
        )
        self._worker_thread.start()

        if self.status_rate_hz > 0.0:
            self._status_thread = threading.Thread(
                target=self._status_loop, name="lichtblick-bridge-status", daemon=True
            )
            self._status_thread.start()

        self._log(
            "info",
            "listening on %s, publishing %s / %s / %s"
            % (self.cmd_topic, self.status_topic, self.state_topic, self.summary_topic),
        )
        self.publish_status()
        return self

    def spin(self):
        """Block in the backend's spin loop until :meth:`stop` is called."""
        if not self._started:
            self.start()
        try:
            self.backend.spin(self._exit_event)
        except KeyboardInterrupt:
            pass

    def stop(self):
        """Stop the threads and tear the backend down.  Safe to call twice."""
        if self._stopped:
            return
        self._exit_event.set()
        for thread in (self._worker_thread, self._status_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        self._worker_thread = None
        self._status_thread = None
        # Stop publishing before the backend goes away, so a late worker wake-up
        # cannot poke a destroyed ROS node.
        self._pub_status = None
        self._pub_state = None
        self._pub_summary = None
        try:
            self.backend.shutdown()
        except Exception as exc:
            self._log("warn", "backend shutdown failed: %s" % exc)
        self._stopped = self._started
        self._started = False

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # -- ROS callback (executor thread): parse + enqueue only ---------------

    def _on_command(self, data):
        """Cheap, non-blocking.  Runs on the ROS executor thread."""
        try:
            parsed = parse_command(data)
        except Exception as exc:  # defensive: a bad payload must not kill ROS
            parsed = ParsedCommand(error="malformed command payload: %s" % exc, raw=repr(data))
        with self._lock:
            self._pending += 1
        self._queue.put(parsed)

    # -- worker thread ------------------------------------------------------

    def _worker_loop(self):
        while not self._exit_event.is_set():
            try:
                parsed = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._execute(parsed)
            except Exception as exc:  # never let the worker die
                self._set_message("internal bridge error: %s" % exc)
                self._log("error", "internal bridge error: %s" % exc)
                # The recovery publish can itself fail (e.g. the backend was torn
                # down under us).  Swallow it -- letting it escape the loop body
                # would kill the worker thread and silently deafen every button.
                try:
                    self.publish_status()
                except Exception as publish_exc:
                    self._log("error", "status publish failed: %s" % publish_exc)
            finally:
                with self._lock:
                    self._pending -= 1
                self._queue.task_done()

    def _execute(self, parsed):
        if parsed.error is not None:
            self._set_message("REJECTED: %s" % parsed.error)
            self._log("warn", parsed.error)
            self.publish_status()
            return

        verb = parsed.verb
        try:
            if verb == "status":
                message = "status refreshed"
            elif verb in RESULT_COMMANDS:
                message = self.handler.mark(verb) or "episode marked %s" % verb
            elif verb == "set_name":
                clean, error = validate_episode_name(parsed.arg)
                if error is not None:
                    self._set_message("REJECTED: %s" % error)
                    self._log("warn", error)
                    self.publish_status()
                    return
                message = self.handler.set_name(clean) or "episode name set to '%s'" % clean
            else:  # start / pause / resume
                message = getattr(self.handler, verb)() or "%s ok" % verb
        except Exception as exc:
            message = "REJECTED: %s -- %s" % (verb, exc)
            self._set_message(message)
            self._log("warn", message)
            self.publish_status()
            return

        self._set_message(str(message))
        self._log("info", str(message))
        self.publish_status()

    # -- status thread ------------------------------------------------------

    def _status_loop(self):
        period = 1.0 / self.status_rate_hz
        while not self._exit_event.wait(period):
            try:
                self.publish_status()
            except Exception as exc:  # keep the heartbeat alive
                self._log("error", "status publish failed: %s" % exc)

    # -- status assembly ----------------------------------------------------

    def _set_message(self, message):
        with self._lock:
            self._message = message

    def build_status(self):
        """Assemble the status dict.  Always succeeds, even if the handler
        misbehaves -- a broken handler shows up as ``state == "error"``."""
        handler_error = None
        raw = {}
        try:
            raw = self.handler.status() or {}
            if not isinstance(raw, dict):
                handler_error = "handler.status() returned %s, expected dict" % type(raw).__name__
                raw = {}
        except Exception as exc:
            handler_error = "handler.status() failed: %s" % exc
            raw = {}

        raw_tally = raw.get("tally") or {}
        tally = {}
        for key in TALLY_KEYS:
            try:
                tally[key] = int(raw_tally.get(key, 0) or 0)
            except (TypeError, ValueError):
                tally[key] = 0

        try:
            elapsed = round(float(raw.get("elapsed") or 0.0), 3)
        except (TypeError, ValueError):
            elapsed = 0.0

        try:
            episode_index = int(raw.get("episode_index", -1))
        except (TypeError, ValueError):
            episode_index = -1

        with self._lock:
            self._seq += 1
            seq = self._seq
            if handler_error is not None:
                self._message = handler_error
            message = self._message
            uptime = time.time() - self._started_at

        state = raw.get("state") if handler_error is None else STATE_ERROR
        status = {
            "seq": seq,
            "stamp": round(time.time(), 3),
            "state": str(state or STATE_IDLE),
            "episode_index": episode_index,
            "episode_name": str(raw.get("episode_name") or ""),
            "elapsed": elapsed,
            "tally": tally,
            "last_result": raw.get("last_result"),
            "message": message,
            "bridge_uptime": round(uptime, 1),
        }
        return status

    def publish_status(self):
        """Build and publish status / state / summary.  Returns the dict."""
        status = self.build_status()
        if self._pub_status is None:
            return status
        payload = json.dumps(status)
        self._pub_status(payload)
        self._pub_state(status["state"])
        self._pub_summary(build_summary(status))
        return status

    # -- introspection / test helpers ---------------------------------------

    def wait_idle(self, timeout=2.0):
        """Block until every enqueued command has been executed.

        Returns ``True`` if the queue drained within ``timeout``.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._pending == 0:
                    return True
            time.sleep(0.002)
        with self._lock:
            return self._pending == 0

    @property
    def seq(self):
        with self._lock:
            return self._seq

    def _log(self, level, message):
        try:
            self.backend.log(level, message)
        except Exception:
            pass
        if self.verbose:
            print("[lichtblick_bridge][%s] %s" % (level, message))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SELF_TEST_SCRIPT = (
    "status",
    "set_name:<type here>",
    "set_name:pick_cup",
    "start",
    "pause",
    "resume",
    "success",
    "start",
    "fail",
    "start",
    "discard",
    "resume",
    "bogus_command",
    "",
    "set_name:bad/name",
    "start",
)


def run_self_test():
    """Drive the whole protocol over FakeRosBackend.  Returns 0 on success."""
    handler = SimpleEpisodeHandler()
    backend = FakeRosBackend()
    failures = []

    with LichtblickBridge(handler, backend=backend, status_rate_hz=0.0, verbose=False) as bridge:
        print("%-22s %-10s %-4s %s" % ("COMMAND", "STATE", "SEQ", "MESSAGE"))
        print("-" * 100)
        for command in SELF_TEST_SCRIPT:
            backend.inject(CMD_TOPIC, command)
            if not bridge.wait_idle(timeout=2.0):
                failures.append("command %r never drained" % command)
                continue
            status = backend.last_status()
            print(
                "%-22s %-10s %-4d %s"
                % (repr(command)[:22], status["state"], status["seq"], status["message"])
            )

        print("-" * 100)
        print("summary topic : %s" % backend.last(SUMMARY_TOPIC))
        print("state topic   : %s" % backend.last(STATE_TOPIC))

    statuses = backend.statuses()
    seqs = [status["seq"] for status in statuses]
    if seqs != sorted(seqs) or len(set(seqs)) != len(seqs):
        failures.append("seq is not strictly increasing: %s" % seqs)

    if not statuses:
        failures.append("no status was published at all")
    else:
        final = statuses[-1]
        if final["tally"] != {"total": 3, "success": 1, "fail": 1, "discard": 1}:
            failures.append("unexpected tally: %s" % final["tally"])
        if final["state"] != STATE_RECORDING:
            failures.append("unexpected final state: %s" % final["state"])
        if final["episode_name"] != "episode_0003":
            failures.append("unexpected final episode name: %s" % final["episode_name"])

    published_topics = sorted(backend.published)
    expected_topics = sorted([STATUS_TOPIC, STATE_TOPIC, SUMMARY_TOPIC])
    if published_topics != expected_topics:
        failures.append("published topics %s != %s" % (published_topics, expected_topics))
    if not backend.shutdown_called:
        failures.append("backend.shutdown() was not called")

    print("")
    if failures:
        for failure in failures:
            print("SELF-TEST FAILURE: %s" % failure)
        return 1
    print(
        "SELF-TEST OK: %d commands, %d status messages published"
        % (len(SELF_TEST_SCRIPT), len(seqs))
    )
    return 0


def _build_parser():
    parser = argparse.ArgumentParser(
        description="paradex teleop episode-control bridge for the Lichtblick operator GUI",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the whole protocol over FakeRosBackend (no ROS needed) and exit",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_STATUS_RATE_HZ,
        help="status publish rate in Hz (default: %(default)s; 0 disables the heartbeat)",
    )
    parser.add_argument(
        "--node-name", default=DEFAULT_NODE_NAME, help="ROS 2 node name (default: %(default)s)"
    )
    parser.add_argument(
        "--start-index", type=int, default=0, help="first episode index (default: %(default)s)"
    )
    parser.add_argument(
        "--name-prefix",
        default="episode",
        help="prefix for auto-generated episode names (default: %(default)s)",
    )
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    handler = SimpleEpisodeHandler(start_index=args.start_index, name_prefix=args.name_prefix)
    bridge = LichtblickBridge(
        handler,
        backend=RclpyRosBackend(node_name=args.node_name),
        status_rate_hz=args.rate,
        node_name=args.node_name,
        # the ROS node logger already writes to the console; don't double-print
        verbose=False,
    )
    print("paradex lichtblick bridge: SimpleEpisodeHandler (nothing is recorded to disk)")
    try:
        bridge.spin()
    finally:
        bridge.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
