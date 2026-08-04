"""ZMQ wrist-camera agent for the OpenArm D405 NUC.

Same shape as ``src/camera/server_daemon.py`` /
``paradex.io.camera_system.camera_server_daemon`` -- ping / monitor / command
threads plus an HTTP JPEG preview -- but it drives the two Intel RealSense D405
wrist cameras through :class:`paradex.io.camera_system.realsense_d405.RealsenseD405Recorder`
instead of the FLIR array, and it binds a separate port block so it can coexist
with a capture-PC agent.

Ports (the capture-PC agent owns 5480-5484; ``remote_camera`` 5563,
``remote_data`` 5564, ``remote_command`` 5567 and viser 5572 are also taken)::

    5490  ping        REP    "ping" -> "pong"
    5491  monitor     PUB    status JSON at 10 Hz
    5492  command     REP    {"action", "controller_name", ...} -> {"status", "msg"}
    5493  connection  reserved, mirrors the capture-PC agent's spare port
    5494  preview     HTTP   /cameras, /stats, /preview/<role> (JPEG)

Run on the NUC::

    python src/camera/wristcam_daemon.py --serials left=<serial>,right=<serial>

See ``docs/wristcam_nuc_deployment.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import zmq

# Allow the documented command to run directly from a source checkout as well as
# from an editable install on the NUC.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paradex.io.camera_system.realsense_d405 import (  # noqa: E402
    WRISTCAM_COMMAND_PORT,
    WRISTCAM_CONNECTION_PORT,
    WRISTCAM_MONITOR_PORT,
    WRISTCAM_PING_PORT,
    WRISTCAM_PREVIEW_PORT,
    RealsenseD405Recorder,
)

SESSION_VERBS = ("prepare", "start", "stop", "snapshot", "validate", "abort")


class WristcamServerDaemon(object):
    """Serve the wrist-camera lifecycle protocol on the NUC.

    The recorder is kept streaming between episodes so the operator preview stays
    live; ``prepare``/``start`` only arm and flip the archival writers.
    """

    def __init__(
        self,
        recorder=None,
        recorder_factory=None,
        serials=None,
        ping_port=WRISTCAM_PING_PORT,
        monitor_port=WRISTCAM_MONITOR_PORT,
        command_port=WRISTCAM_COMMAND_PORT,
        connection_port=WRISTCAM_CONNECTION_PORT,
        preview_port=WRISTCAM_PREVIEW_PORT,
        preview_fps=4.0,
        monitor_period=0.1,
        command_timeout_ms=5000,
        controller_timeout=15.0,
        start_threads=True,
        open_on_start=True,
        **recorder_kwargs
    ):
        self._recorder_factory = recorder_factory or (
            lambda: RealsenseD405Recorder(serials=serials, **recorder_kwargs)
        )
        self.recorder = recorder if recorder is not None else self._recorder_factory()

        self.ping_port = int(ping_port)
        self.monitor_port = int(monitor_port)
        self.command_port = int(command_port)
        self.connection_port = int(connection_port)
        self.preview_port = int(preview_port)
        self.preview_period = 1.0 / max(0.1, float(preview_fps))
        self.monitor_period = float(monitor_period)
        self.command_timeout_ms = int(command_timeout_ms)
        # The receive timeout is only how often the watchdog gets to look; the
        # controller is not considered gone until controller_timeout elapses.
        # WristcamRemoteController heartbeats at 1 Hz to stay inside it.
        self.controller_timeout = float(controller_timeout)
        self._last_command_time = time.perf_counter()

        self.ctx = zmq.Context()
        self.current_controller = None
        self.state = "idle"
        self._threads = []
        self._shutdown_event = threading.Event()
        self._close_lock = threading.Lock()
        self._recorder_lock = threading.RLock()
        self._preview_server = None
        self._preview_cache = {}
        self._preview_lock = threading.Lock()

        if open_on_start:
            try:
                with self._recorder_lock:
                    self.recorder.open()
            except Exception as exc:
                self.state = "error"
                print("[Wristcam] cameras unavailable at startup: {}".format(exc), flush=True)

        if start_threads:
            self._start_threads()

    # -- plumbing ----------------------------------------------------------------

    def _start_threads(self):
        for target in (self.pingpong_thread, self.monitor_thread, self.command_thread):
            thread = threading.Thread(target=target, name=target.__name__, daemon=True)
            thread.start()
            self._threads.append(thread)
        self._start_preview_server()

    def _start_preview_server(self):
        daemon = self

        class PreviewHandler(BaseHTTPRequestHandler):
            def _send_json(self, status, payload):
                body = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/cameras", "/stats"):
                    self._send_json(200, daemon.describe())
                    return
                if path.startswith("/preview/"):
                    role = unquote(path[len("/preview/") :])
                    jpeg = daemon.get_preview(role)
                    if jpeg is None:
                        self._send_json(404, {"error": "preview unavailable", "role": role})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                self._send_json(404, {"error": "not found"})

            def log_message(self, _format, *_args):
                return

        self._preview_server = ThreadingHTTPServer(("0.0.0.0", self.preview_port), PreviewHandler)
        self.preview_port = self._preview_server.server_address[1]
        thread = threading.Thread(
            target=self._preview_server.serve_forever, name="wristcam-preview-http", daemon=True
        )
        thread.start()
        self._threads.append(thread)
        print("[Wristcam] preview API listening on port {}.".format(self.preview_port), flush=True)

    def get_preview(self, role):
        """Throttled JPEG preview so an operator can confirm the cams are alive."""

        now = time.perf_counter()
        with self._preview_lock:
            cached = self._preview_cache.get(role)
            if cached is not None and now - cached[0] < self.preview_period:
                return cached[1]
        try:
            jpeg = self.recorder.preview_jpeg(role)
        except Exception:
            traceback.print_exc()
            jpeg = None
        with self._preview_lock:
            self._preview_cache[role] = (now, jpeg)
        return jpeg

    def describe(self):
        recorder = self.recorder  # reload() can swap it underneath us
        try:
            cameras = recorder.stats()
            error = bool(recorder.is_error())
        except Exception as exc:
            cameras = {"error": str(exc)}
            error = True
        return {
            "backend": "realsense-d405",
            "state": self.state,
            "controller": self.current_controller or "None",
            "error": error,
            "cameras": cameras,
        }

    def close(self):
        """Release the cameras and every ZMQ resource; safe to call twice."""

        with self._close_lock:
            if self._shutdown_event.is_set():
                return
            print("[Wristcam] shutting down the wrist-camera agent...", flush=True)
            self._shutdown_event.set()
            try:
                with self._recorder_lock:
                    self.recorder.end()
            except Exception:
                print("[Wristcam] camera cleanup failed during shutdown:", flush=True)
                traceback.print_exc()
            finally:
                self.current_controller = None
                self.state = "closed"

            if self._preview_server is not None:
                self._preview_server.shutdown()
                self._preview_server.server_close()
                self._preview_server = None

            # command_thread can be waiting on its receive timeout.
            for thread in self._threads:
                thread.join(timeout=(self.command_timeout_ms / 1000.0) + 2.0)
            self._threads = []
            self.ctx.destroy(linger=0)
            print("[Wristcam] shutdown complete.", flush=True)

    # -- ZMQ threads -------------------------------------------------------------

    def pingpong_thread(self):
        socket = self.ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind("tcp://*:{}".format(self.ping_port))
        try:
            while not self._shutdown_event.is_set():
                try:
                    socket.recv_string(flags=zmq.NOBLOCK)
                    socket.send_string("pong")
                except zmq.ZMQError:
                    time.sleep(0.1)
        finally:
            socket.close(linger=0)

    def monitor_thread(self):
        socket = self.ctx.socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind("tcp://*:{}".format(self.monitor_port))
        try:
            while not self._shutdown_event.is_set():
                try:
                    # default=str so one unexpected value can never kill the
                    # status feed; recv_json() on the subscriber still works.
                    socket.send(json.dumps(self.describe(), default=str).encode("utf-8"))
                except zmq.ZMQError:
                    break
                except Exception:
                    traceback.print_exc()
                time.sleep(self.monitor_period)
        finally:
            socket.close(linger=0)

    def command_thread(self):
        socket = self.ctx.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.command_timeout_ms)
        socket.bind("tcp://*:{}".format(self.command_port))
        try:
            while not self._shutdown_event.is_set():
                try:
                    raw = socket.recv()
                except zmq.Again:
                    self._handle_command_timeout()
                    continue
                except zmq.ZMQError:
                    break

                # A REP socket owes exactly one reply per request, so from here on
                # every path must send something or the control plane wedges.
                self._last_command_time = time.perf_counter()
                try:
                    command = json.loads(raw.decode("utf-8"))
                    if not isinstance(command, dict):
                        raise ValueError("command must be a JSON object")
                    response = self.execute_command(command)
                except Exception as exc:
                    traceback.print_exc()
                    response = {"status": "error", "msg": "{}: {}".format(type(exc).__name__, exc)}
                try:
                    socket.send_json(response)
                except zmq.ZMQError:
                    break
                except Exception as exc:
                    # Nothing was transmitted, so the socket still owes a reply.
                    traceback.print_exc()
                    try:
                        socket.send_json(
                            {"status": "error", "msg": "unserializable response: {}".format(exc)}
                        )
                    except Exception:
                        break
        finally:
            socket.close(linger=0)

    def _handle_command_timeout(self):
        """A controller that stopped talking must not keep the cameras locked."""

        if self._shutdown_event.is_set() or self.current_controller is None:
            return
        if time.perf_counter() - self._last_command_time < self.controller_timeout:
            return
        print(
            "[Wristcam] no command for {:.0f}s; stopping the recording and releasing {}.".format(
                self.controller_timeout, self.current_controller
            ),
            flush=True,
        )
        try:
            with self._recorder_lock:
                self.recorder.stop()
        except Exception:
            traceback.print_exc()
        self.current_controller = None
        self.state = "idle"

    # -- protocol ----------------------------------------------------------------

    def _locked_response(self, controller_name):
        if controller_name != self.current_controller and self.current_controller is not None:
            print(
                "[Wristcam] {} tried to access, but locked by {}".format(
                    controller_name, self.current_controller
                ),
                flush=True,
            )
            return {"status": "error", "msg": "locked by {}".format(self.current_controller)}
        return None

    def reload_cameras(self):
        with self._recorder_lock:
            try:
                self.recorder.end()
            except Exception:
                traceback.print_exc()
            time.sleep(0.5)
            self.recorder = self._recorder_factory()
            self.recorder.open()
        with self._preview_lock:
            self._preview_cache.clear()
        print("[Wristcam] recorder reloaded.", flush=True)

    def execute_command(self, cmd):
        action = cmd.get("action")
        controller_name = cmd.get("controller_name")

        if action == "status":
            return {"status": "ok", "msg": "status", "info": self.describe()}

        locked = self._locked_response(controller_name)
        if locked is not None:
            return locked

        if action == "register":
            self.current_controller = controller_name
            return {"status": "ok", "msg": "registered", "backend": "realsense-d405"}
        if self.current_controller is None:
            return {"status": "error", "msg": "no active controller"}

        try:
            if action == "prepare":
                self.state = "preparing"
                with self._recorder_lock:
                    self.recorder.prepare(cmd.get("save_path"))
                self.state = "prepared"
                return {"status": "ok", "msg": "prepared"}
            if action == "start":
                self.state = "starting"
                with self._recorder_lock:
                    self.recorder.activate()
                self.state = "capturing"
                # Barrier for the main PC: both D405 pipelines are streaming and
                # every writer is armed once this reply goes out.
                return {"status": "ok", "msg": "ready", "info": self.recorder.stats()}
            if action == "stop":
                self.state = "stopping"
                with self._recorder_lock:
                    stats = self.recorder.stop()
                self.state = "idle"
                return {"status": "ok", "msg": "stopped", "info": stats}
            if action == "snapshot":
                with self._recorder_lock:
                    written = self.recorder.snapshot(cmd.get("save_path"))
                return {"status": "ok", "msg": "snapshot saved", "info": written}
            if action == "validate":
                with self._recorder_lock:
                    self.recorder.validate(cmd.get("timeout", 5.0))
                return {"status": "ok", "msg": "frames received"}
            if action == "abort":
                with self._recorder_lock:
                    self.recorder.abort()
                self.state = "idle"
                return {"status": "ok", "msg": "aborted"}
            if action == "end":
                with self._recorder_lock:
                    self.recorder.stop()
                self.current_controller = None
                self.state = "idle"
                return {"status": "ok", "msg": "ended"}
            if action == "heartbeat":
                if not self.recorder.is_error():
                    return {"status": "ok", "msg": "heartbeat received"}
                errors = {
                    role: status.get("error")
                    for role, status in self.recorder.stats().items()
                    if status.get("error")
                }
                return {"status": "error", "msg": "wrist camera errors detected: {}".format(errors)}
            if action == "reload":
                self.reload_cameras()
                return {"status": "ok", "msg": "cameras reloaded"}
            return {"status": "error", "msg": "unknown action {!r}".format(action)}
        except Exception as exc:
            self.state = "error"
            print(
                "[Wristcam] command {!r} failed: {}: {}".format(action, type(exc).__name__, exc),
                flush=True,
            )
            traceback.print_exc()
            return {
                "status": "error",
                "msg": "{}: {}".format(type(exc).__name__, exc),
                "traceback": traceback.format_exc(),
            }


def build_parser():
    parser = argparse.ArgumentParser(description="Paradex OpenArm D405 wrist-camera agent")
    parser.add_argument(
        "--serials",
        default=os.getenv("PARADEX_WRISTCAM_SERIALS"),
        help="Explicit role map, e.g. 'left=123456789,right=987654321'. "
        "Falls back to PARADEX_WRISTCAM_SERIALS, then system/current/wristcam.json.",
    )
    parser.add_argument("--config", default=None, help="Path to a wristcam.json with {'serials': {...}}.")
    parser.add_argument("--width", type=int, default=848, help="Color and depth width (default 848).")
    parser.add_argument("--height", type=int, default=480, help="Color and depth height (default 480).")
    parser.add_argument("--fps", type=int, default=30, help="Stream rate (default 30).")
    parser.add_argument(
        "--depth-format",
        choices=("png16", "npy"),
        default="png16",
        help="Lossless depth archive format (default png16).",
    )
    parser.add_argument(
        "--color-format",
        choices=("mp4", "png"),
        default="mp4",
        help="Color archive format (default mp4; png is lossless but large).",
    )
    parser.add_argument(
        "--align-depth-to-color",
        action="store_true",
        help="Run rs.align. Off by default: the D405 shares one optical origin.",
    )
    parser.add_argument(
        "--transcode-h264",
        action="store_true",
        help="Re-encode color to H.264 at stop(). Costs a few seconds per episode.",
    )
    parser.add_argument("--ping-port", type=int, default=WRISTCAM_PING_PORT)
    parser.add_argument("--monitor-port", type=int, default=WRISTCAM_MONITOR_PORT)
    parser.add_argument("--command-port", type=int, default=WRISTCAM_COMMAND_PORT)
    parser.add_argument("--preview-port", type=int, default=WRISTCAM_PREVIEW_PORT)
    parser.add_argument("--preview-fps", type=float, default=4.0)
    parser.add_argument(
        "--stall-timeout",
        type=float,
        default=3.0,
        help="Seconds without a frame after which a previously streaming camera "
        "is declared failed (a USB brownout can stop delivery without raising).",
    )
    parser.add_argument(
        "--controller-timeout",
        type=float,
        default=15.0,
        help="Seconds of silence after which a registered controller is released "
        "and its episode flushed. WristcamRemoteController heartbeats at 1 Hz; "
        "raise this if you drive the agent with a client that does not.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    server = None

    def handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        server = WristcamServerDaemon(
            serials=args.serials,
            config_path=args.config,
            color_size=(args.width, args.height),
            depth_size=(args.width, args.height),
            fps=args.fps,
            depth_format=args.depth_format,
            color_format=args.color_format,
            align_depth_to_color=args.align_depth_to_color,
            transcode_h264=args.transcode_h264,
            stall_timeout=args.stall_timeout,
            ping_port=args.ping_port,
            monitor_port=args.monitor_port,
            command_port=args.command_port,
            preview_port=args.preview_port,
            preview_fps=args.preview_fps,
            controller_timeout=args.controller_timeout,
        )
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Wristcam] shutdown requested.", flush=True)
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    main()
