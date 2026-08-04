"""Five-camera teleop rig manager for the OpenArm bimanual setup.

The rig is two ZED 2i + one ZED Mini on the main PC plus two RealSense D405s on
the NUC.  **None of these five cameras sits on the FLIR array's 30 Hz UTG
hardware trigger** - they all free-run, so software timestamp alignment is the
only sync mechanism available.  That is why the bulk of this module is about
clocks and manifests rather than about pixels.

The rig both *satisfies* and *consumes* the Paradex duck-typed device contract:

    start(save_path) / stop() / end() / get_data() / is_error()
    validate(timeout) / snapshot(path)

so :class:`paradex.dataset_acqusition.capture.CaptureSession` can drive it next
to the FLIR path, and so it can drive the per-camera backends written by the ZED
and D405 units.

Backend contract (what this rig calls on a per-camera backend)
-------------------------------------------------------------
Required::

    start(save_path: str) -> None
        Arm and begin recording into ``save_path`` (already created by the rig).
        Must return promptly; frames need not have started flowing yet.
    stop() -> None
    end() -> None
    get_data() -> dict
        At least ``{"frame_id": int, "timestamp": float}``.  ``frame_id`` must be
        non-decreasing and must advance once per delivered frame.  ``timestamp``
        is the host's CLOCK_REALTIME (unix seconds) of the newest frame.
        Optional extra keys: ``"monotonic"`` (host CLOCK_MONOTONIC),
        ``"image"`` (HxWx3 uint8 BGR, newest frame).
    is_error() -> bool

Optional (the rig degrades gracefully if absent)::

    wait_until_streaming(timeout: float) -> bool
        A direct readiness signal.  Without it the rig falls back to polling
        ``get_data()["frame_id"]``, which works but is coarser.
    snapshot(path: str) -> None
        Write one frame to ``path``.  Without it the rig encodes
        ``get_data()["image"]`` itself.
    stats() -> dict
        Merged into :meth:`TeleopCameraRig.stats` under ``"backend"``.

Note the rig does **not** call ``backend.validate()``.  It implements its own
``validate()`` on top of frame progress, so that one honest liveness check
covers every backend whether or not it chose to implement one.

On-disk contract - by the time ``stop()`` returns, the backend must have written
into its ``save_path``::

    timestamp.npy    float64, one entry per *written* frame, host CLOCK_REALTIME
    frame_id.npy     int64,   the device/stream frame sequence number
    monotonic.npy    float64, optional, host CLOCK_MONOTONIC (used for jitter)

``timestamp.npy`` is deliberately CLOCK_REALTIME and not CLOCK_MONOTONIC: a
monotonic clock is meaningless across machines, and the NUC's frames have to end
up on the same timeline as the main PC's.  Monotonic is only used for jitter,
where it is better because it is immune to NTP steps.
"""

from __future__ import annotations

import json
import os
import glob
import math
import random
import socket
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

LOG = "[TeleopRig]"

#: Vendor id of Stereolabs, used by the USB pre-flight probe.
STEREOLABS_VENDOR_ID = "2b03"
#: Product ids of the *video* (UVC) interface of each ZED model.  The link speed
#: of these nodes is what tells us whether the camera got a USB 3.0 link.
ZED_VIDEO_PRODUCT_IDS = {"f880": "ZED 2i", "f682": "ZED Mini"}
#: Product ids of the *HID* interface.  Only these carry the real serial number.
ZED_HID_PRODUCT_IDS = {"f881": "ZED 2i", "f681": "ZED Mini"}

FAILURE_POLICIES = ("strict", "best_effort")

MANIFEST_SCHEMA_VERSION = 1


class TeleopRigError(RuntimeError):
    """The rig could not honour the episode contract."""


class RigBackendUnavailable(TeleopRigError):
    """A camera backend module is not importable in this interpreter."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def default_rig_config_path(site="paraoffice"):
    """Return the packaged rig description for ``site``."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "..", "system", site, "camera_rig.json"))


def _unwrap(entry):
    """Unwrap the paradex1 ``{"name": ..., "param": {...}}`` config shape."""
    if isinstance(entry, dict) and "param" in entry and isinstance(entry["param"], dict):
        param = dict(entry["param"])
        if "name" in entry and "name" not in param:
            param["name"] = entry["name"]
        return param
    if isinstance(entry, dict):
        return dict(entry)
    raise TeleopRigError("expected a config object, got {!r}".format(entry))


class HostSpec:
    """Where a camera physically lives."""

    def __init__(self, name, param):
        self.name = name
        self.kind = param.get("kind", "local")
        self.ip = param.get("ip")
        self.command_port = param.get("command_port")
        self.clock_port = param.get("clock_port")
        self.ssh_port = param.get("ssh_port", 22)
        self.zed_python = param.get("zed_python")
        self.note = param.get("note", "")
        if self.kind not in ("local", "remote"):
            raise TeleopRigError("host {}: kind must be 'local' or 'remote'".format(name))
        if self.kind == "remote" and not self.ip:
            raise TeleopRigError("host {}: remote hosts need an 'ip'".format(name))

    @property
    def is_remote(self):
        return self.kind == "remote"

    def to_dict(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "ip": self.ip,
            "command_port": self.command_port,
            "clock_port": self.clock_port,
        }


class CameraSpec:
    """One camera in the rig, keyed by its stable *role*."""

    def __init__(self, role, param):
        self.role = param.get("role", role)
        self.name = param.get("name", self.role)
        self.type = param.get("type")
        self.serial = str(param.get("serial", ""))
        self.host = param.get("host", "local")
        self.resolution = list(param.get("resolution", [1280, 720]))
        self.fps = float(param.get("fps", 30))
        self.depth = bool(param.get("depth", False))
        self.enabled = bool(param.get("enabled", True))
        self.model = param.get("model", "")
        self.note = param.get("note", "")
        self.options = dict(param.get("options", {}))
        if self.type not in ("zed", "d405"):
            raise TeleopRigError(
                "camera {}: type must be 'zed' or 'd405', got {!r}".format(self.role, self.type)
            )
        if not self.serial:
            raise TeleopRigError("camera {}: a serial is required".format(self.role))

    @property
    def is_placeholder(self):
        return self.serial.upper().startswith("PLACEHOLDER")

    def to_dict(self):
        return {
            "role": self.role,
            "serial": self.serial,
            "type": self.type,
            "host": self.host,
            "resolution": list(self.resolution),
            "fps_configured": self.fps,
            "depth": self.depth,
            "enabled": self.enabled,
            "model": self.model,
        }


class RigConfig:
    """Parsed ``camera_rig.json``."""

    def __init__(self, raw, source=None):
        self.raw = raw
        self.source = source
        self.rig_name = raw.get("rig_name", "teleop_rig")
        self.failure_policy = raw.get("failure_policy", "strict")
        if self.failure_policy not in FAILURE_POLICIES:
            raise TeleopRigError(
                "failure_policy must be one of {}, got {!r}".format(FAILURE_POLICIES, self.failure_policy)
            )
        self.start_barrier_timeout = float(raw.get("start_barrier_timeout", 20.0))
        self.stop_timeout = float(raw.get("stop_timeout", 10.0))
        self.min_ready_frames = int(raw.get("min_ready_frames", 2))
        self.stall_timeout = float(raw.get("stall_timeout", 2.0))
        self.watchdog_interval = float(raw.get("watchdog_interval", 0.25))
        self.alignment_tolerance = float(raw.get("alignment_tolerance", 0.020))

        self.hosts = {}
        for name, entry in (raw.get("hosts") or {}).items():
            self.hosts[name] = HostSpec(name, _unwrap(entry))
        self.hosts.setdefault("local", HostSpec("local", {"kind": "local"}))

        self.cameras = {}
        for role, entry in (raw.get("cameras") or {}).items():
            spec = CameraSpec(role, _unwrap(entry))
            if spec.host not in self.hosts:
                raise TeleopRigError(
                    "camera {}: unknown host {!r} (known: {})".format(
                        spec.role, spec.host, sorted(self.hosts)
                    )
                )
            self.cameras[spec.role] = spec
        if not self.cameras:
            raise TeleopRigError("rig config declares no cameras")

    @property
    def enabled_roles(self):
        return [role for role, spec in self.cameras.items() if spec.enabled]

    def host_of(self, role):
        return self.hosts[self.cameras[role].host]


def load_rig_config(source=None):
    """Load a :class:`RigConfig` from a path, a dict, or the packaged default."""
    if source is None:
        source = default_rig_config_path()
    if isinstance(source, RigConfig):
        return source
    if isinstance(source, dict):
        return RigConfig(json.loads(json.dumps(source)), source="<dict>")
    path = str(source)
    if not os.path.exists(path):
        raise TeleopRigError("rig config not found: {}".format(path))
    with open(path, "r") as handle:
        return RigConfig(json.load(handle), source=path)


# ---------------------------------------------------------------------------
# clocks
# ---------------------------------------------------------------------------

def _wall():
    return time.time()


def _mono():
    return time.monotonic()


class ClockOffsetEstimator:
    """NTP-lite offset estimate between this PC and a remote camera host.

    The remote agent (D405 unit) must answer a ZMQ ``REQ``/``REP`` exchange on
    ``host.clock_port``::

        request  {"action": "clock_ping", "t0": <main pc CLOCK_REALTIME>}
        reply    {"status": "ok",
                  "t1": <remote CLOCK_REALTIME at receipt>,
                  "t2": <remote CLOCK_REALTIME at reply>}

    With ``t3`` the main PC's receive time, the classic NTP estimators are::

        offset = ((t1 - t0) + (t2 - t3)) / 2      # remote_clock - main_clock
        rtt    = (t3 - t0) - (t2 - t1)

    The best sample of a burst is the one with the smallest ``rtt``; its residual
    error is bounded by ``rtt / 2``.  We keep that bound in the manifest as
    ``uncertainty_s`` so nobody has to guess how much to trust the alignment.
    """

    def __init__(self, host, rounds=9, timeout=1.0):
        self.host = host
        self.rounds = int(rounds)
        self.timeout = float(timeout)

    def estimate(self):
        if not self.host.is_remote:
            return {
                "method": "none",
                "status": "not_applicable",
                "offset_s": 0.0,
                "rtt_s": 0.0,
                "uncertainty_s": 0.0,
                "note": "local host shares the common clock by definition",
            }
        if not self.host.clock_port:
            return self._failed("host {} declares no clock_port".format(self.host.name))

        try:
            import zmq
        except ImportError as exc:  # pragma: no cover - pyzmq is a hard dep here
            return self._failed("pyzmq unavailable: {}".format(exc))

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, int(self.timeout * 1000))
        sock.setsockopt(zmq.SNDTIMEO, int(self.timeout * 1000))
        samples = []
        try:
            sock.connect("tcp://{}:{}".format(self.host.ip, self.host.clock_port))
            for _ in range(self.rounds):
                t0 = _wall()
                try:
                    sock.send_json({"action": "clock_ping", "t0": t0})
                    reply = sock.recv_json()
                except Exception as exc:
                    return self._failed(
                        "no clock_ping reply from {}:{} ({})".format(
                            self.host.ip, self.host.clock_port, exc
                        )
                    )
                t3 = _wall()
                if reply.get("status") != "ok":
                    return self._failed("clock_ping rejected: {}".format(reply))
                try:
                    t1 = float(reply["t1"])
                    t2 = float(reply["t2"])
                except (KeyError, TypeError, ValueError):
                    return self._failed("malformed clock_ping reply: {}".format(reply))
                samples.append(
                    {
                        "t_local": t0,
                        "offset_s": ((t1 - t0) + (t2 - t3)) / 2.0,
                        "rtt_s": (t3 - t0) - (t2 - t1),
                    }
                )
        finally:
            sock.close()

        best = min(samples, key=lambda s: s["rtt_s"])
        return {
            "method": "zmq_ntp_lite",
            "status": "estimated",
            "offset_s": best["offset_s"],
            "rtt_s": best["rtt_s"],
            "uncertainty_s": abs(best["rtt_s"]) / 2.0,
            "t_local": best["t_local"],
            "rounds": len(samples),
            "samples": samples,
        }

    def _failed(self, message):
        return {
            "method": "zmq_ntp_lite",
            "status": "failed",
            "offset_s": 0.0,
            "rtt_s": None,
            "uncertainty_s": None,
            "note": (
                "{}. Remote timestamps are recorded UNCORRECTED in the host's own "
                "CLOCK_REALTIME. To use this episode, either (a) keep both machines "
                "disciplined by the same NTP/PTP server and treat the residual as the "
                "alignment error, or (b) re-record with the clock agent running.".format(message)
            ),
        }


class HostClockModel:
    """Maps one host's CLOCK_REALTIME onto the common (main PC) timeline.

    Two offset estimates - one at ``start()``, one at ``stop()`` - define a
    linear model, so slow relative drift between the two machines is removed
    instead of being smeared over the episode.
    """

    def __init__(self, start_sample=None, stop_sample=None):
        self.start_sample = start_sample or {}
        self.stop_sample = stop_sample or {}

    @property
    def usable(self):
        return self.start_sample.get("status") == "estimated"

    @property
    def drift_ppm(self):
        a, b = self.start_sample, self.stop_sample
        if a.get("status") != "estimated" or b.get("status") != "estimated":
            return None
        dt = b.get("t_local", 0.0) - a.get("t_local", 0.0)
        if dt <= 1.0:
            return None
        return (b["offset_s"] - a["offset_s"]) / dt * 1e6

    def _line(self):
        """Return ``(offset_0, slope, t_ref)`` of ``offset(t_common)``, or ``None``."""
        a, b = self.start_sample, self.stop_sample
        if a.get("status") != "estimated":
            return None
        if b.get("status") != "estimated":
            return a["offset_s"], 0.0, a.get("t_local") or 0.0
        ta, tb = a.get("t_local"), b.get("t_local")
        if ta is None or tb is None or abs(tb - ta) < 1e-9:
            return (a["offset_s"] + b["offset_s"]) / 2.0, 0.0, ta or 0.0
        return a["offset_s"], (b["offset_s"] - a["offset_s"]) / (tb - ta), ta

    def offset_at(self, t_local):
        """Offset (``remote_clock - common_clock``) at **common** time ``t_local``."""
        line = self._line()
        if line is None:
            return 0.0
        offset_0, slope, t_ref = line
        return offset_0 + slope * (np.asarray(t_local, dtype=float) - t_ref)

    def to_common(self, host_wall_times):
        """Convert an array of host wall times onto the common timeline.

        ``offset_at`` is parameterised by *common* time, so mapping the other way
        means inverting ``t_remote = t_common + offset(t_common)``.  That is
        linear, so we invert it exactly rather than evaluating the model at the
        remote times - the shortcut would leak ``offset * drift`` of error, which
        for a 100 ms offset and a 1000 ppm drift is a visible 100 us.
        """
        times = np.asarray(host_wall_times, dtype=float)
        if times.size == 0 or not self.usable:
            return times
        line = self._line()
        if line is None:
            return times
        offset_0, slope, t_ref = line
        # t_r = t_c + o0 + k (t_c - t_ref)  =>  t_c = (t_r - o0 + k t_ref) / (1 + k)
        return (times - offset_0 + slope * t_ref) / (1.0 + slope)

    def to_dict(self):
        return {
            "start": self.start_sample or None,
            "stop": self.stop_sample or None,
            "drift_ppm": self.drift_ppm,
            "usable": self.usable,
        }


# ---------------------------------------------------------------------------
# simulated backend
# ---------------------------------------------------------------------------

class SimulatedCameraBackend:
    """A fake camera that honours the backend contract.

    Everything the real rig has to survive is expressible here: a slow start, a
    wrong frame rate, jitter, dropped frames, a host whose clock is skewed, a
    camera that refuses to arm, and a camera that dies mid-episode.
    """

    def __init__(
        self,
        role,
        serial="SIM",
        cam_type="sim",
        resolution=(320, 180),
        fps=30.0,
        jitter_s=0.0,
        drop_rate=0.0,
        clock_skew_s=0.0,
        clock_drift_ppm=0.0,
        start_delay_s=0.0,
        fail_on_start=False,
        fail_after_s=None,
        hang_on_stop_s=0.0,
        produce_images=True,
        seed=0,
    ):
        self.role = role
        self.serial = str(serial)
        self.type = cam_type
        self.resolution = tuple(int(v) for v in resolution)
        self.fps = float(fps)
        self.jitter_s = float(jitter_s)
        self.drop_rate = float(drop_rate)
        self.clock_skew_s = float(clock_skew_s)
        self.clock_drift_ppm = float(clock_drift_ppm)
        self.start_delay_s = float(start_delay_s)
        self.fail_on_start = bool(fail_on_start)
        self.fail_after_s = fail_after_s
        self.hang_on_stop_s = float(hang_on_stop_s)
        self.produce_images = bool(produce_images)
        self._rng = random.Random(seed)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._error = False
        self._error_message = None
        self.save_path = None
        self.started = False
        self.ended = False

        self._frame_id = 0
        self._written = 0
        self._last_wall = 0.0
        self._last_mono = 0.0
        self._last_image = None
        self._wall_times = []
        self._frame_ids = []
        self._mono_times = []

    # -- device contract ---------------------------------------------------
    def start(self, save_path):
        if self.fail_on_start:
            self._error = True
            self._error_message = "simulated failure to arm {}".format(self.role)
            raise RuntimeError(self._error_message)
        if self.started:
            raise RuntimeError("{} already started".format(self.role))
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        self._stop_event.clear()
        self._error = False
        self._error_message = None
        self._frame_id = 0
        self._written = 0
        self._wall_times = []
        self._frame_ids = []
        self._mono_times = []
        self._thread = threading.Thread(target=self._run, name="sim-{}".format(self.role), daemon=True)
        self._thread.start()
        self.started = True

    def stop(self):
        if not self.started:
            return
        if self.hang_on_stop_s:
            time.sleep(self.hang_on_stop_s)
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._flush()
        self.started = False

    def end(self):
        if self.started:
            self.stop()
        self.ended = True

    def get_data(self):
        with self._lock:
            data = {
                "frame_id": self._frame_id,
                "timestamp": self._last_wall,
                "monotonic": self._last_mono,
                "frames_written": self._written,
            }
            if self._last_image is not None:
                data["image"] = self._last_image
            return data

    def is_error(self):
        return self._error

    def validate(self, timeout=5.0):
        return not self._error and self.started

    def snapshot(self, path):
        image = self.get_data().get("image")
        if image is None:
            return False
        try:
            import cv2
        except ImportError:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return bool(cv2.imwrite(path, image))

    def stats(self):
        with self._lock:
            return {
                "role": self.role,
                "serial": self.serial,
                "type": self.type,
                "frame_id": self._frame_id,
                "frames_written": self._written,
                "error": self._error,
                "error_message": self._error_message,
            }

    # -- internals ---------------------------------------------------------
    def _run(self):
        if self.start_delay_s:
            if self._stop_event.wait(self.start_delay_s):
                return
        period = 1.0 / self.fps if self.fps > 0 else 0.033
        t_start_mono = _mono()
        t_start_wall = _wall()
        index = 0
        while not self._stop_event.is_set():
            target = t_start_mono + index * period
            if self.jitter_s:
                target += self._rng.gauss(0.0, self.jitter_s)
            delay = target - _mono()
            if delay > 0 and self._stop_event.wait(delay):
                break
            index += 1
            elapsed = _mono() - t_start_mono
            if self.fail_after_s is not None and elapsed >= self.fail_after_s:
                with self._lock:
                    self._error = True
                    self._error_message = "simulated mid-run failure of {} after {:.2f}s".format(
                        self.role, elapsed
                    )
                print("{} [{}] SIMULATED MID-RUN FAILURE".format(LOG, self.role))
                return
            frame_mono = _mono()
            # A skewed / drifting host clock: what the *camera's host* believes
            # CLOCK_REALTIME is, which is not what the main PC believes.
            frame_wall = (
                t_start_wall
                + (frame_mono - t_start_mono) * (1.0 + self.clock_drift_ppm * 1e-6)
                + self.clock_skew_s
            )
            with self._lock:
                self._frame_id += 1
                frame_id = self._frame_id
            if self.drop_rate and self._rng.random() < self.drop_rate:
                # Dropped: the sequence number still advances, no frame is stored.
                continue
            image = self._make_image(frame_id) if self.produce_images else None
            with self._lock:
                self._written += 1
                self._last_wall = frame_wall
                self._last_mono = frame_mono
                if image is not None:
                    self._last_image = image
                self._wall_times.append(frame_wall)
                self._mono_times.append(frame_mono)
                self._frame_ids.append(frame_id)

    def _make_image(self, frame_id):
        width, height = self.resolution
        try:
            import cv2
        except ImportError:
            return np.zeros((height, width, 3), dtype=np.uint8)
        # Stable per-role hue so an operator can tell the tiles apart at a glance.
        # Deliberately not hash(): that is salted per process, which would repaint
        # every tile on every run and make simulated output unreproducible.
        seed = sum(self.role.encode("utf-8")) * 37 % 180
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :, 0] = seed
        image[:, :, 1] = 160
        image[:, :, 2] = 110 + int(60 * math.sin(frame_id * 0.15))
        image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)
        bar = int((frame_id * 7) % width)
        cv2.rectangle(image, (bar, 0), (min(bar + 12, width), height), (255, 255, 255), -1)
        cv2.putText(
            image, "{} #{}".format(self.role, frame_id), (8, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 2, cv2.LINE_AA,
        )
        return image

    def _flush(self):
        if not self.save_path:
            return
        with self._lock:
            wall = np.asarray(self._wall_times, dtype=np.float64)
            mono = np.asarray(self._mono_times, dtype=np.float64)
            ids = np.asarray(self._frame_ids, dtype=np.int64)
        np.save(os.path.join(self.save_path, "timestamp.npy"), wall)
        np.save(os.path.join(self.save_path, "monotonic.npy"), mono)
        np.save(os.path.join(self.save_path, "frame_id.npy"), ids)


# ---------------------------------------------------------------------------
# real backend resolution (units 10 / 11 land in parallel with this module)
# ---------------------------------------------------------------------------

_ZED_HINT = (
    "The ZED backend (paradex.io.camera_system.zed_controller) is not importable.\n"
    "  - If the module does not exist yet, the ZED camera unit has not landed on this branch.\n"
    "  - If it exists but pyzed does not, you are in the wrong interpreter: pyzed only\n"
    "    lives in the 'zed' conda env. Either run this process with that env's python or\n"
    "    start the ZED cameras as a separate agent process and point the rig at it.\n"
    "  - To exercise the rig without hardware, construct it with simulated=True."
)

_D405_HINT = (
    "The RealSense D405 backend (paradex.io.camera_system.realsense_d405) is not importable.\n"
    "  - If the module does not exist yet, the D405 unit has not landed on this branch.\n"
    "  - The two wrist D405s hang off the NUC, so the main PC never needs pyrealsense2:\n"
    "    it drives them over ZMQ. Make sure the D405 agent is running on the NUC.\n"
    "  - To exercise the rig without hardware, construct it with simulated=True."
)


def _resolve_zed_backend():
    try:
        from paradex.io.camera_system import zed_controller
    except Exception as exc:
        raise RigBackendUnavailable("{}\n  underlying error: {}".format(_ZED_HINT, exc)) from exc
    for attr in ("ZedCameraController", "ZedController", "zed_controller"):
        factory = getattr(zed_controller, attr, None)
        if factory is not None:
            return factory
    raise RigBackendUnavailable(
        "{}\n  underlying error: paradex.io.camera_system.zed_controller exposes no "
        "ZedCameraController".format(_ZED_HINT)
    )


def _resolve_d405_backend():
    try:
        from paradex.io.camera_system import realsense_d405
    except Exception as exc:
        raise RigBackendUnavailable("{}\n  underlying error: {}".format(_D405_HINT, exc)) from exc
    for attr in ("RealsenseD405Recorder", "RealsenseD405Controller",
                 "RealSenseD405Controller"):
        factory = getattr(realsense_d405, attr, None)
        if factory is not None:
            return factory
    raise RigBackendUnavailable(
        "{}\n  underlying error: paradex.io.camera_system.realsense_d405 exposes no "
        "RealsenseD405Recorder".format(_D405_HINT)
    )


BACKEND_RESOLVERS = {"zed": _resolve_zed_backend, "d405": _resolve_d405_backend}


# ---------------------------------------------------------------------------
# per-role adapters over the multi-camera recorders
# ---------------------------------------------------------------------------
#
# The rig models one backend per role; both real recorders are multi-camera and
# key ``get_data()`` by camera name. They also disagree on what the frame
# counter is called -- ZED reports ``frame_index``, the D405 reports the SDK's
# ``frame_number`` -- while the rig's readiness barrier and watchdog want a
# monotone ``frame_id`` count of frames seen since ``start()``. The adapters
# below own exactly that translation, so neither recorder has to know the rig
# exists and the rig does not have to special-case either recorder.

#: ZED init parameters are named resolutions, not (w, h) pairs.
_ZED_RESOLUTION_NAMES = {
    (2208, 1242): "HD2K",
    (1920, 1080): "HD1080",
    (1280, 720): "HD720",
    (672, 376): "VGA",
    (1920, 1200): "HD1200",
    (960, 600): "SVGA",
}


def zed_resolution_name(resolution):
    """Map a (width, height) pair onto the ZED SDK's resolution name."""
    key = (int(resolution[0]), int(resolution[1]))
    try:
        return _ZED_RESOLUTION_NAMES[key]
    except KeyError:
        raise TeleopRigError(
            "{}x{} is not a ZED SDK resolution. Use one of: {}".format(
                key[0], key[1],
                ", ".join(
                    "{}={}x{}".format(name, w, h)
                    for (w, h), name in sorted(_ZED_RESOLUTION_NAMES.items())
                ),
            )
        )


class _RoleBackendAdapter(object):
    """Expose one camera of a multi-camera recorder under the rig's contract.

    Presents ``start``/``stop``/``end``/``is_error``/``get_data`` and normalizes
    ``get_data()`` to the flat ``{"frame_id": int, "image": ndarray, ...}`` shape
    the rig consumes. ``frame_id`` is counted here rather than forwarded: the
    underlying counters are an SDK frame *number* (D405, need not start at zero)
    and a frame *index* (ZED, ``-1`` until the first frame), neither of which is
    "frames delivered since start" -- which is what the readiness barrier
    (``frame_id >= min_ready_frames``) and the stall watchdog actually test.
    """

    def __init__(self, controller, key, marker_fields, image_fields):
        self._controller = controller
        self._key = key
        self._marker_fields = tuple(marker_fields)
        self._image_fields = tuple(image_fields)
        self._lock = threading.Lock()
        self._count = 0
        self._marker = None

    def start(self, save_path):
        with self._lock:
            self._count = 0
            self._marker = None
        return self._controller.start(save_path)

    def stop(self):
        return self._controller.stop()

    def end(self):
        return self._controller.end()

    def is_error(self):
        return bool(self._controller.is_error())

    def get_data(self, include_image=True):
        raw = self._controller.get_data() or {}
        entry = dict(raw.get(self._key) or {})

        marker = None
        for field in self._marker_fields:
            value = entry.get(field)
            if value is not None:
                marker = value
                break
        with self._lock:
            # A repeated marker means the camera has not advanced -- that is
            # exactly the stall the watchdog is looking for, so do not count it.
            if marker is not None and marker != self._marker:
                self._marker = marker
                self._count += 1
            entry["frame_id"] = self._count

        image = None
        for field in self._image_fields:
            if entry.get(field) is not None:
                image = entry[field]
                break
        if include_image and image is not None:
            entry["image"] = image
        else:
            entry.pop("image", None)
        return entry

    def __getattr__(self, name):
        # snapshot(), stats(), validate(), ... stay reachable on the recorder.
        return getattr(self._controller, name)


def build_zed_role_backend(spec, host, **options):
    """One ZED camera, wrapped so the rig sees a single-role backend."""
    from paradex.io.camera_system import zed_controller

    # Probe the SDK before validating anything else: "pyzed is not installed"
    # is a more fundamental (and more actionable) failure than a bad resolution,
    # so it must not be masked by a config complaint.
    zed_controller.zed_device_list()

    config = zed_controller.ZedCameraConfig(
        serial=spec.serial,
        name=spec.role,
        resolution=zed_resolution_name(spec.resolution),
        fps=int(spec.fps),
        depth=bool(spec.depth),
        save_depth=bool(spec.depth),
        **options
    )
    controller = zed_controller.ZedController(configs=[config])
    return _RoleBackendAdapter(
        controller, spec.role,
        marker_fields=("frame_index", "total_frames"),
        image_fields=("image",),
    )


#: Rig roles are scene-relative ("wrist_left"); the D405 recorder names its two
#: wrist cameras "left"/"right". Translate rather than loosening the recorder,
#: whose role whitelist is what stops a serial being assigned to a third camera
#: that does not exist.
_D405_ROLE_ALIASES = {
    "wrist_left": "left",
    "wrist_right": "right",
    "left": "left",
    "right": "right",
}


def d405_recorder_role(role):
    """Map a rig role onto the D405 recorder's ``left``/``right`` role."""
    key = str(role).strip().lower()
    try:
        return _D405_ROLE_ALIASES[key]
    except KeyError:
        raise TeleopRigError(
            "camera {!r} is typed 'd405' but is not a wrist camera. The D405 "
            "recorder only knows {}; rename the role or retype the camera.".format(
                role, sorted(set(_D405_ROLE_ALIASES.values()))
            )
        )


def build_d405_role_backend(spec, host, **options):
    """One D405 wrist camera, wrapped so the rig sees a single-role backend."""
    from paradex.io.camera_system import realsense_d405

    recorder_role = d405_recorder_role(spec.role)
    controller = realsense_d405.RealsenseD405Recorder(
        serials={recorder_role: spec.serial},
        color_size=tuple(int(v) for v in spec.resolution),
        fps=int(spec.fps),
        # The rig already hands each backend its own per-role directory, so the
        # recorder must not nest another "wrist_<role>" level inside it.
        dir_template="",
        **options
    )
    return _RoleBackendAdapter(
        controller, recorder_role,
        marker_fields=("frame_number", "sdk_timestamp_ms"),
        image_fields=("color", "image"),
    )


BACKEND_BUILDERS = {"zed": build_zed_role_backend, "d405": build_d405_role_backend}


def _SDK_UNAVAILABLE_ERRORS():
    """Recorder exceptions that mean "the SDK bindings are not here".

    Resolved lazily and defensively: either recorder module may be absent on a
    given checkout, and a missing module must not turn this except-clause into
    an ImportError of its own.
    """
    errors = []
    try:
        from paradex.io.camera_system.zed_controller import ZedSdkUnavailable

        errors.append(ZedSdkUnavailable)
    except Exception:
        pass
    try:
        from paradex.io.camera_system.realsense_d405 import WristcamSDKUnavailableError

        errors.append(WristcamSDKUnavailableError)
    except Exception:
        pass
    return tuple(errors) or (RigBackendUnavailable,)


# ---------------------------------------------------------------------------
# pre-flight probes
# ---------------------------------------------------------------------------

def probe_usb_stereolabs():
    """Enumerate Stereolabs USB nodes from sysfs.

    Returns ``{"serials": {serial: {...}}, "video_links": [...], "available": bool}``.
    Only the HID interface carries the real serial; only the video interface
    carries the link speed, so we pair them by their parent hub.  A ZED whose
    video node sits on the *same* bus as its HID node did not negotiate a
    SuperSpeed link - that is the USB-2.0 signature we are hunting for.
    """
    result = {"available": False, "serials": {}, "video_links": [], "error": None}
    root = "/sys/bus/usb/devices"
    if not os.path.isdir(root):
        result["error"] = "sysfs USB tree not present"
        return result

    def read(path):
        try:
            with open(path, "r") as handle:
                return handle.read().strip()
        except OSError:
            return None

    hid_nodes, video_nodes = [], []
    for entry in sorted(glob.glob(os.path.join(root, "*"))):
        vendor = read(os.path.join(entry, "idVendor"))
        if vendor != STEREOLABS_VENDOR_ID:
            continue
        product_id = read(os.path.join(entry, "idProduct"))
        node = {
            "path": os.path.basename(entry),
            "product_id": product_id,
            "speed_mbps": read(os.path.join(entry, "speed")),
            "serial": read(os.path.join(entry, "serial")),
            "product": read(os.path.join(entry, "product")),
        }
        if product_id in ZED_HID_PRODUCT_IDS:
            node["model"] = ZED_HID_PRODUCT_IDS[product_id]
            hid_nodes.append(node)
        elif product_id in ZED_VIDEO_PRODUCT_IDS:
            node["model"] = ZED_VIDEO_PRODUCT_IDS[product_id]
            video_nodes.append(node)

    result["available"] = bool(hid_nodes or video_nodes)
    result["video_links"] = video_nodes

    def parent(path):
        return path.rsplit(".", 1)[0] if "." in path else path

    for hid in hid_nodes:
        serial = hid.get("serial")
        if not serial:
            continue
        entry = {
            "model": hid.get("model"),
            "usb_path": hid["path"],
            "link_speed_mbps": None,
            "link_class": "unknown",
            "link_speed_source": "unknown",
        }
        # A ZED exposes its UVC and HID interfaces through one internal hub.  On a
        # USB 3.0 link the UVC interface enumerates on the SuperSpeed root (a
        # different bus), so it can no longer share a parent with the HID node.
        # A same-parent video sibling therefore *is* the USB-2.0 signature.
        sibling = next(
            (v for v in video_nodes if parent(v["path"]) == parent(hid["path"])),
            None,
        )
        if sibling is not None:
            try:
                entry["link_speed_mbps"] = int(sibling["speed_mbps"])
            except (TypeError, ValueError):
                entry["link_speed_mbps"] = None
            entry["link_speed_source"] = "hub_sibling"
            if entry["link_speed_mbps"] is not None:
                entry["link_class"] = "USB2" if entry["link_speed_mbps"] < 5000 else "USB3"
        elif video_nodes:
            entry["link_class"] = "USB3"
            entry["link_speed_source"] = "inferred_video_interface_on_superspeed_bus"
        result["serials"][serial] = entry
    return result


def probe_zed_sdk(python_executable=None, timeout=30.0):
    """List the serials the ZED SDK can actually open.

    ``pyzed`` only exists in the ``zed`` conda env, so if it is missing here we
    shell out to the interpreter named in the rig config.
    """
    snippet = (
        "import json, pyzed.sl as sl\n"
        "print('@@@' + json.dumps([\n"
        "    {'serial': str(d.serial_number), 'model': str(d.camera_model)}\n"
        "    for d in sl.Camera.get_device_list()\n"
        "]))\n"
    )
    try:
        import pyzed.sl as sl  # noqa: F401  (in-process fast path)
    except ImportError:
        pass
    else:
        devices = [
            {"serial": str(d.serial_number), "model": str(d.camera_model)}
            for d in sl.Camera.get_device_list()
        ]
        return {"available": True, "devices": devices, "via": "in-process"}

    if not python_executable or not os.path.exists(python_executable):
        return {
            "available": False,
            "devices": [],
            "via": None,
            "error": (
                "pyzed is not importable here and no usable 'zed_python' is configured "
                "for the local host (looked for {!r}). Set hosts.local.param.zed_python "
                "in camera_rig.json to the 'zed' conda env python.".format(python_executable)
            ),
        }
    try:
        completed = subprocess.run(
            [python_executable, "-c", snippet],
            capture_output=True, text=True, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "devices": [], "via": python_executable, "error": str(exc)}
    for line in completed.stdout.splitlines():
        if line.startswith("@@@"):
            return {
                "available": True,
                "devices": json.loads(line[3:]),
                "via": python_executable,
            }
    return {
        "available": False,
        "devices": [],
        "via": python_executable,
        "error": (completed.stderr or completed.stdout or "no device list returned").strip()[-500:],
    }


def probe_tcp(ip, port, timeout=1.0):
    """Return ``(reachable, detail)`` for a plain TCP connect."""
    if not ip or not port:
        return False, "no address configured"
    try:
        with socket.create_connection((ip, int(port)), timeout=timeout):
            return True, "connected"
    except OSError as exc:
        return False, str(exc)


def probe_remote_host(host, timeout=1.0):
    """Distinguish 'NUC is down' from 'NUC is up but the camera agent is not'."""
    result = {"host": host.name, "ip": host.ip, "kind": host.kind}
    if not host.is_remote:
        result["status"] = "local"
        return result
    agent_ok, agent_detail = probe_tcp(host.ip, host.command_port, timeout)
    result["agent"] = {"port": host.command_port, "reachable": agent_ok, "detail": agent_detail}
    clock_ok, clock_detail = probe_tcp(host.ip, host.clock_port, timeout)
    result["clock"] = {"port": host.clock_port, "reachable": clock_ok, "detail": clock_detail}
    if agent_ok:
        result["status"] = "agent_up"
        return result
    ssh_ok, ssh_detail = probe_tcp(host.ip, host.ssh_port, timeout)
    result["ssh"] = {"port": host.ssh_port, "reachable": ssh_ok, "detail": ssh_detail}
    result["status"] = "agent_down" if ssh_ok else "host_unreachable"
    return result


# ---------------------------------------------------------------------------
# the rig
# ---------------------------------------------------------------------------

class TeleopCameraRig:
    """Drive all five teleop cameras as a single Paradex device.

    Parameters
    ----------
    config : str | dict | RigConfig | None
        Path to ``camera_rig.json``, an equivalent dict, or ``None`` for the
        packaged ``system/paraoffice/camera_rig.json``.
    simulated : bool
        Replace every backend with :class:`SimulatedCameraBackend`.  This is what
        makes the rig exercisable on a machine with no cameras at all.
    failure_policy : {"strict", "best_effort"} | None
        Overrides the config.  Default is **strict**: the operator asked for all
        five cameras on every episode, and an episode that silently holds three
        of them is worse than no episode, because it is only discovered after the
        demonstration has been performed.  ``best_effort`` records whatever is
        alive but shouts about it - banner on stdout, ``missing_cameras`` in the
        manifest, and an ``INCOMPLETE_RIG`` marker file in the episode directory.
    backend_factory : callable | None
        ``f(CameraSpec, HostSpec) -> backend``.  Used by tests to inject fakes.
    simulation : dict | None
        ``{role: {...SimulatedCameraBackend kwargs...}}`` for ``simulated=True``.
    """

    def __init__(
        self,
        config=None,
        simulated=False,
        failure_policy=None,
        backend_factory=None,
        simulation=None,
        clock_rounds=9,
        clock_timeout=1.0,
    ):
        self.config = load_rig_config(config)
        self.simulated = bool(simulated)
        self.failure_policy = failure_policy or self.config.failure_policy
        if self.failure_policy not in FAILURE_POLICIES:
            raise TeleopRigError(
                "failure_policy must be one of {}, got {!r}".format(FAILURE_POLICIES, self.failure_policy)
            )
        self._backend_factory = backend_factory
        self._simulation = dict(simulation or {})
        self._clock_rounds = clock_rounds
        self._clock_timeout = clock_timeout

        self.backends = {}
        self.save_path = None
        self.episode_dir = None
        self.manifest = None

        self._lock = threading.Lock()
        self._error_event = threading.Event()
        self._running = False
        self._started_order = []
        self._start_errors = {}
        self._missing_roles = []
        self._runtime_failures = {}
        self._stall_events = []
        self._clock_start = {}
        self._clock_stop = {}
        self._clock_models = {}
        self._barrier_report = {}
        self._time_base = {}
        self._watchdog_thread = None
        self._watchdog_stop = threading.Event()

    # -- introspection -----------------------------------------------------
    @property
    def roles(self):
        return list(self.config.enabled_roles)

    def is_error(self):
        return self._error_event.is_set()

    def get_data(self):
        """Latest per-role frame info (images stripped - use ``snapshot``)."""
        out = {}
        with self._lock:
            backends = dict(self.backends)
        for role, backend in backends.items():
            try:
                data = dict(backend.get_data() or {})
            except Exception as exc:
                data = {"error": str(exc)}
            data.pop("image", None)
            out[role] = data
        return out

    def stats(self):
        """Aggregate each backend's stats plus the rig's own bookkeeping."""
        with self._lock:
            backends = dict(self.backends)
            missing = list(self._missing_roles)
            runtime = dict(self._runtime_failures)
            start_errors = dict(self._start_errors)
            stalls = list(self._stall_events)
            running = self._running
        cameras = {}
        for role in self.roles:
            spec = self.config.cameras[role]
            entry = spec.to_dict()
            backend = backends.get(role)
            if backend is None:
                entry["status"] = "missing"
                entry["error"] = start_errors.get(role)
            else:
                entry["status"] = "failed_mid_run" if role in runtime else "ok"
                entry["error"] = runtime.get(role)
                stats_fn = getattr(backend, "stats", None)
                if callable(stats_fn):
                    try:
                        entry["backend"] = stats_fn()
                    except Exception as exc:
                        entry["backend"] = {"error": str(exc)}
                else:
                    try:
                        entry["backend"] = dict(backend.get_data() or {})
                        entry["backend"].pop("image", None)
                    except Exception as exc:
                        entry["backend"] = {"error": str(exc)}
            cameras[role] = entry
        return {
            "rig_name": self.config.rig_name,
            "simulated": self.simulated,
            "failure_policy": self.failure_policy,
            "running": running,
            "episode_dir": self.episode_dir,
            "expected": list(self.roles),
            "active": sorted(backends),
            "missing": missing,
            "runtime_failures": runtime,
            "stall_events": stalls,
            "error": self.is_error(),
            "cameras": cameras,
        }

    # -- pre-flight --------------------------------------------------------
    def preflight(self, probe_hardware=True, timeout=1.0):
        """Report per-camera readiness without arming anything."""
        local_host = self.config.hosts.get("local")
        zed_needed = any(
            spec.type == "zed" for spec in self.config.cameras.values() if spec.enabled
        )
        zed = {"available": False, "devices": [], "skipped": True}
        usb = {"available": False, "serials": {}}
        hosts = {}
        if probe_hardware and not self.simulated:
            if zed_needed:
                zed = probe_zed_sdk(getattr(local_host, "zed_python", None))
                usb = probe_usb_stereolabs()
            for name, host in self.config.hosts.items():
                hosts[name] = probe_remote_host(host, timeout=timeout)

        zed_serials = {str(d.get("serial")) for d in zed.get("devices", [])}
        cameras = {}
        for role, spec in self.config.cameras.items():
            entry = spec.to_dict()
            entry["hints"] = []
            if not spec.enabled:
                entry["status"] = "DISABLED"
                entry["detail"] = "enabled=false in camera_rig.json"
                cameras[role] = entry
                continue
            if self.simulated:
                entry["status"] = "OK"
                entry["detail"] = "simulated backend"
                cameras[role] = entry
                continue

            if spec.type == "zed":
                self._preflight_zed(entry, spec, zed, usb, zed_serials)
            else:
                self._preflight_d405(entry, spec, hosts.get(spec.host, {}))
            cameras[role] = entry

        summary = {
            "rig_name": self.config.rig_name,
            "config_source": self.config.source,
            "simulated": self.simulated,
            "failure_policy": self.failure_policy,
            "cameras": cameras,
            "zed_sdk": zed,
            "usb": usb,
            "hosts": hosts,
            "ok": all(c["status"] in ("OK", "DISABLED") for c in cameras.values()),
        }
        return summary

    def _preflight_zed(self, entry, spec, zed, usb, zed_serials):
        if spec.is_placeholder:
            entry["status"] = "MISSING"
            entry["detail"] = "serial is still the placeholder {!r}".format(spec.serial)
            entry["hints"].append(
                "Read the real serial off the camera with the ZED SDK "
                "(`python -c \"import pyzed.sl as sl; "
                "print([d.serial_number for d in sl.Camera.get_device_list()])\"`) "
                "and write it into {}.".format(self.config.source)
            )
            return
        usb_entry = (usb.get("serials") or {}).get(spec.serial)
        slow_links = [
            v for v in usb.get("video_links", [])
            if str(v.get("speed_mbps") or "") and int(v["speed_mbps"]) < 5000
        ]
        if not zed.get("available"):
            entry["status"] = "UNKNOWN"
            entry["detail"] = "could not query the ZED SDK"
            entry["hints"].append(zed.get("error") or _ZED_HINT.splitlines()[0])
            return
        if spec.serial in zed_serials:
            entry["status"] = "OK"
            entry["detail"] = "ZED SDK enumerates {} ({})".format(spec.serial, spec.model or "ZED")
            if usb_entry and usb_entry.get("link_class") == "USB2":
                entry["status"] = "DEGRADED"
                entry["hints"].append(
                    "USB link is only {} Mbps; move it to a USB 3.0 port before recording.".format(
                        usb_entry.get("link_speed_mbps")
                    )
                )
            return
        entry["status"] = "MISSING"
        if usb_entry is not None:
            speed = usb_entry.get("link_speed_mbps")
            entry["detail"] = (
                "USB sees serial {} at {} but the ZED SDK does not enumerate it"
                .format(spec.serial, usb_entry.get("usb_path"))
            )
            if usb_entry.get("link_class") == "USB2":
                entry["hints"].append(
                    "ZED {} {} is negotiating a {} Mbps (USB 2.0) link. The ZED SDK "
                    "refuses to open a ZED 2i below USB 3.0. MOVE IT TO A USB 3.0 PORT "
                    "(blue socket / any port on the USB3 root hub) and re-run rig_check."
                    .format(spec.model or "", spec.serial, speed)
                )
            elif slow_links:
                entry["hints"].append(
                    "{} Stereolabs video interface(s) are linked below 5000 Mbps, so at "
                    "least one ZED is on a USB 2.0 port. {} is the camera the SDK cannot "
                    "see - move it to a USB 3.0 port.".format(len(slow_links), spec.serial)
                )
            else:
                entry["hints"].append(
                    "The camera is on the bus but the SDK will not open it. Check for another "
                    "process holding it (ZED Explorer / a stale recorder), then replug."
                )
        else:
            entry["detail"] = "serial {} is not on the USB bus at all".format(spec.serial)
            entry["hints"].append("Check the cable and power; the camera is not enumerated by the kernel.")

    def _preflight_d405(self, entry, spec, host_probe):
        """Report the host *and* the serial.

        These are independent failures and an operator needs to see both: a
        placeholder serial that hides an unreachable NUC sends them off editing
        JSON when the real problem is that the machine is down.
        """
        status = host_probe.get("status")
        host = self.config.hosts[spec.host]
        details = []
        host_ok = status == "agent_up"

        if host_ok:
            details.append("D405 agent answering on {}:{}".format(host.ip, host.command_port))
            if not host_probe.get("clock", {}).get("reachable", False):
                entry["hints"].append(
                    "The clock-sync port {}:{} is closed. Without it the rig cannot estimate "
                    "the NUC/main-PC clock offset, so this camera's timestamps land on the "
                    "wrong timeline.".format(host.ip, host.clock_port)
                )
        elif status == "agent_down":
            details.append(
                "host {} is up but nothing is listening on port {}".format(host.ip, host.command_port)
            )
            entry["hints"].append(
                "Start the D405 agent on the NUC (ssh {} and run the realsense agent), "
                "then re-run rig_check.".format(host.ip)
            )
        else:
            details.append("host {} is unreachable".format(host.ip))
            entry["hints"].append(
                "Check the NUC is powered and on the lab network, then `ping {}`.".format(host.ip)
            )

        if spec.is_placeholder:
            details.append("serial is still the placeholder {!r}".format(spec.serial))
            entry["hints"].append(
                "Run `rs-enumerate-devices -s` on the NUC and write the real serial "
                "into {}.".format(self.config.source)
            )

        entry["detail"] = "; ".join(details)
        if not host_ok or spec.is_placeholder:
            entry["status"] = "MISSING"
        elif entry["hints"]:
            entry["status"] = "DEGRADED"
        else:
            entry["status"] = "OK"

    # -- lifecycle ---------------------------------------------------------
    def _build_backend(self, spec):
        host = self.config.hosts[spec.host]
        if self._backend_factory is not None:
            return self._backend_factory(spec, host)
        if self.simulated:
            kwargs = dict(
                role=spec.role,
                serial=spec.serial,
                cam_type=spec.type,
                resolution=(min(spec.resolution[0], 480), min(spec.resolution[1], 270)),
                fps=spec.fps,
            )
            kwargs.update(self._simulation.get(spec.role, {}))
            return SimulatedCameraBackend(**kwargs)
        if spec.is_placeholder:
            raise TeleopRigError(
                "camera {} still has the placeholder serial {!r}. Fill in the real serial in "
                "{} before recording.".format(spec.role, spec.serial, self.config.source)
            )
        # Fail with the actionable RigBackendUnavailable hint before the builder
        # touches the recorder module, so a missing module never surfaces as a
        # bare ImportError from inside the builder.
        BACKEND_RESOLVERS[spec.type]()
        try:
            return BACKEND_BUILDERS[spec.type](spec, host, **spec.options)
        except _SDK_UNAVAILABLE_ERRORS() as exc:
            # The module imported but its SDK bindings are absent (pyzed lives
            # only in the 'zed' env; pyrealsense2 only on the NUC). Same
            # operator-facing situation as a missing module, so same hint.
            hint = _ZED_HINT if spec.type == "zed" else _D405_HINT
            raise RigBackendUnavailable(
                "{}\n  underlying error: {}: {}".format(hint, type(exc).__name__, exc)
            ) from exc

    def start(self, save_path, mode="video", fps=None):
        """Arm every camera in parallel and hold until they are all producing.

        Mirrors the ordering discipline of :class:`CaptureSession`: nothing is
        considered started until the readiness barrier clears, and any failure
        tears the whole rig down in exact reverse order before propagating.
        ``mode`` and ``fps`` are accepted so the rig is call-compatible with the
        remote FLIR controller; the per-camera rate comes from the rig config.
        """
        if self._running:
            raise TeleopRigError("rig is already recording into {}".format(self.episode_dir))

        self.save_path = save_path
        self.episode_dir = os.path.abspath(save_path)
        os.makedirs(self.episode_dir, exist_ok=True)
        self.manifest = None
        self._error_event.clear()
        self._started_order = []
        self._start_errors = {}
        self._missing_roles = []
        self._runtime_failures = {}
        self._stall_events = []
        self._clock_start = {}
        self._clock_stop = {}
        self._clock_models = {}
        self._barrier_report = {}
        self._time_base = {
            "common_clock": "main_pc_CLOCK_REALTIME_unix_seconds",
            "wall_at_start": _wall(),
            "monotonic_at_start": _mono(),
        }

        roles = self.roles
        if not roles:
            raise TeleopRigError("no enabled cameras in {}".format(self.config.source))
        print("{} starting {} camera(s) -> {}".format(LOG, len(roles), self.episode_dir))

        # 1. clock offsets first: they are cheap, and if the remote host is not
        #    answering we want to know before any recorder thread exists.
        self._clock_start = self._estimate_clock_offsets("start")

        # 2. build + arm every camera concurrently.
        results = {}
        errors = {}
        arm_times = {}

        def arm(role):
            spec = self.config.cameras[role]
            role_dir = os.path.join(self.episode_dir, role)
            try:
                os.makedirs(role_dir, exist_ok=True)
                backend = self._build_backend(spec)
                backend.start(role_dir)
                results[role] = backend
                arm_times[role] = _mono()
                print("{} [{}] armed ({} {})".format(LOG, role, spec.type, spec.serial))
            except Exception as exc:
                errors[role] = "{}: {}".format(type(exc).__name__, exc)
                print("{} [{}] FAILED TO ARM: {}".format(LOG, role, errors[role]))
                if not isinstance(exc, (TeleopRigError, RigBackendUnavailable)):
                    traceback.print_exc()

        self._fan_out(arm, roles, "arm")

        with self._lock:
            self.backends = dict(results)
        # Arm-completion order defines the teardown order (its exact reverse).
        self._started_order = sorted(results, key=lambda r: arm_times.get(r, 0.0))

        # 3. readiness barrier - do not return until frames are actually flowing.
        barrier_t0 = _mono()
        not_ready = {}
        if results:
            def wait_ready(role):
                ok, detail = self._wait_until_streaming(
                    results[role], self.config.start_barrier_timeout
                )
                if not ok:
                    not_ready[role] = detail

            self._fan_out(wait_ready, list(results), "barrier")
        barrier_elapsed = _mono() - barrier_t0

        for role, detail in not_ready.items():
            errors.setdefault(role, "not streaming after barrier: {}".format(detail))
            print("{} [{}] NOT STREAMING: {}".format(LOG, role, detail))

        self._barrier_report = {
            "timeout_s": self.config.start_barrier_timeout,
            "min_ready_frames": self.config.min_ready_frames,
            "elapsed_s": barrier_elapsed,
            "ready": sorted(set(results) - set(not_ready)),
            "not_ready": sorted(not_ready),
        }
        self._start_errors = dict(errors)
        self._missing_roles = sorted(errors)

        # 4. apply the failure policy.
        if errors:
            self._error_event.set()
            if self.failure_policy == "strict":
                print(
                    "{} STRICT policy: aborting episode, {} of {} cameras unavailable: {}".format(
                        LOG, len(errors), len(roles), sorted(errors)
                    )
                )
                self._abort(errors)
                raise TeleopRigError(
                    "teleop rig aborted: {} of {} cameras did not start ({}). "
                    "Fix them or re-run with failure_policy='best_effort' to record "
                    "the remaining cameras anyway.".format(
                        len(errors), len(roles), ", ".join(
                            "{}: {}".format(r, errors[r]) for r in sorted(errors)
                        )
                    )
                )
            self._shout_incomplete(errors)

        self._running = True
        self._start_watchdog()
        print(
            "{} RECORDING - {} of {} cameras live (barrier {:.2f}s)".format(
                LOG, len(results), len(roles), barrier_elapsed
            )
        )
        return self.stats()

    def _abort(self, errors):
        """Tear a half-started rig down completely, then write a forensic manifest."""
        try:
            self._teardown(call_end=True)
        finally:
            with self._lock:
                self.backends = {}
            manifest = self._build_manifest(status="aborted")
            self._write_manifest(manifest)
            self._running = False

    def _shout_incomplete(self, errors):
        banner = "!" * 78
        print(banner)
        print("{} BEST_EFFORT policy: RECORDING WITH A PARTIAL RIG".format(LOG))
        for role in sorted(errors):
            print("{}   MISSING {} -> {}".format(LOG, role, errors[role]))
        print("{}   This episode will be marked incomplete in manifest.json".format(LOG))
        print(banner)
        marker = os.path.join(self.episode_dir, "INCOMPLETE_RIG")
        with open(marker, "w") as handle:
            json.dump(
                {
                    "expected": list(self.roles),
                    "missing": sorted(errors),
                    "errors": errors,
                    "wall_time": _wall(),
                },
                handle,
                indent=2,
            )

    def stop(self):
        """Stop every camera in reverse arm order, then write ``manifest.json``."""
        if not self._running:
            return None
        self._stop_watchdog()
        # Sample the clocks while the remote sockets are still meaningful.
        self._clock_stop = self._estimate_clock_offsets("stop")
        self._time_base["wall_at_stop"] = _wall()
        self._time_base["monotonic_at_stop"] = _mono()

        self._teardown(call_end=False)
        self._running = False

        status = "complete" if not self._missing_roles and not self._runtime_failures else "incomplete"
        manifest = self._build_manifest(status=status)
        self._write_manifest(manifest)
        self.manifest = manifest
        print(
            "{} stopped. status={} manifest={}".format(
                LOG, status, os.path.join(self.episode_dir, "manifest.json")
            )
        )
        return manifest

    def end(self):
        """Release every camera.  Safe to call twice and after a failed start."""
        if self._running:
            try:
                self.stop()
            except Exception:
                traceback.print_exc()
        self._stop_watchdog()
        self._teardown(call_end=True)
        with self._lock:
            self.backends = {}
        self._running = False

    def _teardown(self, call_end):
        """Reverse-order teardown; a hung backend cannot block its neighbours."""
        with self._lock:
            backends = dict(self.backends)
        order = [r for r in reversed(self._started_order) if r in backends]
        order += [r for r in backends if r not in order]
        if order:
            print("{} teardown order: {}".format(LOG, " -> ".join(order)))
        for role in order:
            backend = backends[role]
            for verb in (("stop", "end") if call_end else ("stop",)):
                method = getattr(backend, verb, None)
                if not callable(method):
                    continue
                ok, detail = self._call_with_timeout(method, self.config.stop_timeout)
                if not ok:
                    print("{} [{}] {}() problem: {}".format(LOG, role, verb, detail))
        if call_end:
            with self._lock:
                for role in order:
                    self.backends.pop(role, None)

    @staticmethod
    def _call_with_timeout(method, timeout):
        """Run ``method`` on a daemon thread so one hung camera cannot wedge teardown."""
        box = {}

        def runner():
            try:
                method()
            except Exception as exc:
                box["error"] = "{}: {}".format(type(exc).__name__, exc)

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            return False, "did not return within {:.1f}s (leaked thread)".format(timeout)
        if "error" in box:
            return False, box["error"]
        return True, "ok"

    @staticmethod
    def _fan_out(function, items, label):
        """Threaded fan-out, the same idiom :class:`CommandSender` uses."""
        threads = []
        for item in items:
            thread = threading.Thread(
                target=function, args=(item,), name="rig-{}-{}".format(label, item), daemon=True
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()

    def _wait_until_streaming(self, backend, timeout):
        """Block until the backend has delivered ``min_ready_frames`` frames."""
        waiter = getattr(backend, "wait_until_streaming", None)
        if callable(waiter):
            try:
                if waiter(timeout):
                    return True, "ok"
                return False, "backend.wait_until_streaming() returned False"
            except Exception as exc:
                return False, "backend.wait_until_streaming() raised {}".format(exc)

        need = max(1, self.config.min_ready_frames)
        deadline = _mono() + timeout
        last = None
        while _mono() < deadline:
            try:
                if backend.is_error():
                    return False, "backend reported an error before the first frame"
                data = backend.get_data() or {}
                last = data.get("frame_id", 0)
                if last is not None and int(last) >= need:
                    return True, "ok"
            except Exception as exc:
                return False, "get_data() raised {}: {}".format(type(exc).__name__, exc)
            time.sleep(0.01)
        return False, "only {} of {} frames after {:.1f}s".format(last, need, timeout)

    # -- watchdog ----------------------------------------------------------
    def _start_watchdog(self):
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="rig-watchdog", daemon=True
        )
        self._watchdog_thread.start()

    def _stop_watchdog(self):
        self._watchdog_stop.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2.0)
            self._watchdog_thread = None

    def _watchdog_loop(self):
        last_seen = {}
        while not self._watchdog_stop.is_set():
            with self._lock:
                backends = dict(self.backends)
            now = _mono()
            for role, backend in backends.items():
                try:
                    errored = bool(backend.is_error())
                    frame_id = int((backend.get_data() or {}).get("frame_id", 0))
                except Exception as exc:
                    errored, frame_id = True, -1
                    self._note_runtime_failure(role, "get_data() raised {}".format(exc))
                if errored and role not in self._runtime_failures:
                    self._note_runtime_failure(role, "backend.is_error() went true")
                seen = last_seen.get(role)
                if seen is None or frame_id > seen[0]:
                    last_seen[role] = (frame_id, now)
                elif now - seen[1] > self.config.stall_timeout:
                    if role not in self._runtime_failures:
                        self._note_runtime_failure(
                            role,
                            "no new frame for {:.1f}s (stalled at frame_id={})".format(
                                now - seen[1], frame_id
                            ),
                        )
                    last_seen[role] = (frame_id, now)
            self._watchdog_stop.wait(self.config.watchdog_interval)

    def _note_runtime_failure(self, role, message):
        with self._lock:
            if role in self._runtime_failures:
                return
            self._runtime_failures[role] = message
            self._stall_events.append(
                {"role": role, "wall_time": _wall(), "message": message}
            )
        self._error_event.set()
        print("{} [{}] RUNTIME FAILURE: {}".format(LOG, role, message))

    # -- clocks ------------------------------------------------------------
    def _estimate_clock_offsets(self, phase):
        samples = {}
        for name, host in self.config.hosts.items():
            if not host.is_remote:
                continue
            if not any(
                spec.host == name for role, spec in self.config.cameras.items()
                if spec.enabled and role in (self.roles if phase == "start" else self.backends)
            ):
                continue
            if self.simulated or self._backend_factory is not None:
                # No real agent to talk to; the simulation supplies skew directly.
                continue
            sample = ClockOffsetEstimator(
                host, rounds=self._clock_rounds, timeout=self._clock_timeout
            ).estimate()
            samples[name] = sample
            if sample.get("status") == "estimated":
                print(
                    "{} clock offset {} ({}) = {:+.6f}s (rtt {:.6f}s)".format(
                        LOG, name, phase, sample["offset_s"], sample["rtt_s"]
                    )
                )
            else:
                print("{} clock offset {} ({}) UNAVAILABLE: {}".format(
                    LOG, name, phase, sample.get("note")))
        return samples

    def set_clock_samples(self, host_name, start_sample=None, stop_sample=None):
        """Inject clock-offset samples (used by tests and by external estimators)."""
        if start_sample is not None:
            self._clock_start[host_name] = start_sample
        if stop_sample is not None:
            self._clock_stop[host_name] = stop_sample

    def _clock_model(self, host_name):
        if host_name not in self._clock_models:
            self._clock_models[host_name] = HostClockModel(
                self._clock_start.get(host_name), self._clock_stop.get(host_name)
            )
        return self._clock_models[host_name]

    # -- manifest ----------------------------------------------------------
    def _build_manifest(self, status):
        cameras = {}
        warnings = []
        for role in self.roles:
            spec = self.config.cameras[role]
            entry = spec.to_dict()
            entry["dir"] = role
            role_dir = os.path.join(self.episode_dir, role)
            if role in self._start_errors:
                entry["status"] = "failed_to_start"
                entry["error"] = self._start_errors[role]
            elif role in self._runtime_failures:
                entry["status"] = "failed_mid_run"
                entry["error"] = self._runtime_failures[role]
            else:
                entry["status"] = "ok"
                entry["error"] = None
            entry.update(self._read_track(role, role_dir, spec))
            entry["stall_events"] = [e for e in self._stall_events if e["role"] == role]
            if entry["status"] == "ok" and entry["frame_count"] == 0:
                entry["status"] = "no_frames"
                warnings.append("{}: started but wrote zero frames".format(role))
            cameras[role] = entry

        for role in self.roles:
            spec = self.config.cameras[role]
            if not spec.enabled:
                continue
            host = self.config.hosts[spec.host]
            if host.is_remote and not self._clock_model(host.name).usable:
                warnings.append(
                    "{}: host {} clock offset was NOT measured; its timestamps are in "
                    "{}'s own CLOCK_REALTIME and are only as good as the two machines' "
                    "NTP discipline.".format(role, host.name, host.name)
                )

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "rig_name": self.config.rig_name,
            "config_source": self.config.source,
            "episode_dir": self.episode_dir,
            "status": status,
            "failure_policy": self.failure_policy,
            "simulated": self.simulated,
            "written_at": _wall(),
            "time_base": dict(self._time_base),
            "hosts": {
                name: dict(host.to_dict(), clock_offset=self._clock_model(name).to_dict())
                for name, host in self.config.hosts.items()
            },
            "cameras": cameras,
            "expected_cameras": list(self.roles),
            "missing_cameras": sorted(set(self._missing_roles) | set(self._runtime_failures)),
            "start_barrier": dict(self._barrier_report),
            "teardown_order": list(reversed(self._started_order)),
            "warnings": sorted(set(warnings)),
        }
        return manifest

    def _read_track(self, role, role_dir, spec):
        """Read back what the backend actually wrote - the manifest never guesses."""
        out = {
            "files": {},
            "frame_count": 0,
            "timestamp_source": "none",
            "first_timestamp": None,
            "last_timestamp": None,
            "first_wall": None,
            "last_wall": None,
            "duration_s": None,
            "fps_measured": None,
            "interval_mean_s": None,
            "interval_std_s": None,
            "jitter_p95_s": None,
            "jitter_max_s": None,
            "dropped_frames": None,
            "drop_method": "none",
        }
        wall_path = os.path.join(role_dir, "timestamp.npy")
        mono_path = os.path.join(role_dir, "monotonic.npy")
        id_path = os.path.join(role_dir, "frame_id.npy")
        if not os.path.exists(wall_path):
            return out

        try:
            wall = np.load(wall_path).astype(float).ravel()
        except Exception as exc:
            out["timestamp_source"] = "unreadable: {}".format(exc)
            return out

        out["files"]["timestamp"] = os.path.relpath(wall_path, self.episode_dir)
        out["timestamp_source"] = "timestamp.npy"
        out["frame_count"] = int(wall.size)
        for name, path in (("monotonic", mono_path), ("frame_id", id_path)):
            if os.path.exists(path):
                out["files"][name] = os.path.relpath(path, self.episode_dir)
        for extra in sorted(glob.glob(os.path.join(role_dir, "*"))):
            base = os.path.basename(extra)
            if base in ("timestamp.npy", "monotonic.npy", "frame_id.npy"):
                continue
            out["files"].setdefault("data", []).append(os.path.relpath(extra, self.episode_dir))

        if wall.size == 0:
            return out

        host = self.config.hosts[spec.host]
        common = self._clock_model(host.name).to_common(wall)
        out["first_wall"] = float(wall[0])
        out["last_wall"] = float(wall[-1])
        out["first_timestamp"] = float(common[0])
        out["last_timestamp"] = float(common[-1])
        out["duration_s"] = float(common[-1] - common[0])

        # Jitter from the monotonic clock when available: immune to NTP steps.
        jitter_base = common
        if os.path.exists(mono_path):
            try:
                mono = np.load(mono_path).astype(float).ravel()
                if mono.size == wall.size:
                    jitter_base = mono
                    out["jitter_clock"] = "monotonic"
            except Exception:
                pass
        out.setdefault("jitter_clock", "common_wall")

        if jitter_base.size >= 2:
            intervals = np.diff(jitter_base)
            out["interval_mean_s"] = float(np.mean(intervals))
            out["interval_std_s"] = float(np.std(intervals))
            if out["interval_mean_s"] > 0:
                out["fps_measured"] = float(1.0 / out["interval_mean_s"])
            deviation = np.abs(intervals - np.median(intervals))
            out["jitter_p95_s"] = float(np.percentile(deviation, 95))
            out["jitter_max_s"] = float(np.max(deviation))

        if os.path.exists(id_path):
            try:
                ids = np.load(id_path).astype(np.int64).ravel()
                if ids.size == wall.size and ids.size > 0:
                    expected = int(ids[-1] - ids[0]) + 1
                    out["dropped_frames"] = int(max(0, expected - ids.size))
                    out["drop_method"] = "frame_id_gaps"
                    out["first_frame_id"] = int(ids[0])
                    out["last_frame_id"] = int(ids[-1])
            except Exception:
                pass
        if out["drop_method"] == "none" and jitter_base.size >= 3:
            intervals = np.diff(jitter_base)
            median = float(np.median(intervals))
            if median > 0:
                out["dropped_frames"] = int(np.sum(np.maximum(0, np.round(intervals / median) - 1)))
                out["drop_method"] = "timestamp_gaps"
        return out

    def _write_manifest(self, manifest):
        os.makedirs(self.episode_dir, exist_ok=True)
        path = os.path.join(self.episode_dir, "manifest.json")
        with open(path, "w") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=False)
        return path

    # -- contract extras ---------------------------------------------------
    def validate(self, timeout=10.0):
        """Confirm every live camera is still producing frames."""
        with self._lock:
            backends = dict(self.backends)
        report = {}
        failed = []
        for role, backend in backends.items():
            ok, detail = self._wait_until_streaming(backend, timeout)
            report[role] = {"ok": ok, "detail": detail}
            if not ok:
                failed.append(role)
                self._note_runtime_failure(role, "validate(): {}".format(detail))
        for role in self._missing_roles:
            report[role] = {"ok": False, "detail": self._start_errors.get(role, "missing")}
        if failed and self.failure_policy == "strict":
            raise TeleopRigError("validate() failed for {}".format(sorted(failed)))
        return report

    def snapshot(self, path):
        """Write one frame per camera under ``path`` (keyed by role)."""
        os.makedirs(path, exist_ok=True)
        with self._lock:
            backends = dict(self.backends)
        written = {}
        for role, backend in backends.items():
            target = os.path.join(path, "{}.png".format(role))
            snap = getattr(backend, "snapshot", None)
            done = False
            if callable(snap):
                try:
                    done = snap(target) is not False and os.path.exists(target)
                except Exception as exc:
                    print("{} [{}] snapshot() raised {}".format(LOG, role, exc))
            if not done:
                image = (backend.get_data() or {}).get("image")
                if image is not None:
                    try:
                        import cv2

                        done = bool(cv2.imwrite(target, image))
                    except ImportError:
                        done = False
            written[role] = target if done else None
        return written

    def probe_liveness(self, probe_s=0.25):
        """Which cameras are *currently* delivering frames.

        Sampling ``frame_id`` twice is the only clock-free way to tell a live
        feed from a dead one holding up its last frame, and it works the same for
        the local ZEDs and the NUC's D405s.
        """
        with self._lock:
            backends = dict(self.backends)

        def sample():
            out = {}
            for role, backend in backends.items():
                try:
                    out[role] = int((backend.get_data() or {}).get("frame_id", 0) or 0)
                except Exception:
                    out[role] = -1
            return out

        first = sample()
        time.sleep(max(0.0, probe_s))
        second = sample()
        return {
            role: {
                "live": second.get(role, -1) > first.get(role, -1),
                "frame_id": second.get(role, -1),
                "advanced": second.get(role, -1) - first.get(role, -1),
            }
            for role in backends
        }

    def save_contact_sheet(self, path, cols=3, rows=2, tile_size=(320, 180), probe_s=0.25):
        """Tile one live frame per camera into a single PNG.

        The fastest way for an operator to confirm all five feeds are live.  A
        camera that never armed becomes an explicit MISSING tile; one that armed
        and then died becomes a dimmed STALLED tile with the reason stamped
        across it.  A dead camera must never be able to look healthy here just
        because it is still holding up the last frame it managed to grab - that
        is the whole failure mode this sheet exists to expose.
        """
        try:
            import cv2
        except ImportError as exc:
            raise TeleopRigError("contact sheet needs cv2: {}".format(exc)) from exc

        width, height = tile_size
        liveness = self.probe_liveness(probe_s)
        with self._lock:
            backends = dict(self.backends)
            start_errors = dict(self._start_errors)
            runtime_failures = dict(self._runtime_failures)
        roles = self.roles
        sheet = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)

        def stamp(tile, text, origin, scale, colour, thickness=1):
            cv2.putText(tile, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                        thickness + 2, cv2.LINE_AA)
            cv2.putText(tile, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thickness, cv2.LINE_AA)

        for index in range(rows * cols):
            row, col = divmod(index, cols)
            y0, x0 = row * height, col * width
            tile = np.zeros((height, width, 3), dtype=np.uint8)
            if index >= len(roles):
                tile[:] = (12, 12, 12)
                cv2.rectangle(tile, (0, 0), (width - 1, height - 1), (90, 90, 90), 1)
                sheet[y0:y0 + height, x0:x0 + width] = tile
                continue

            role = roles[index]
            spec = self.config.cameras[role]
            backend = backends.get(role)
            image, frames = None, 0
            if backend is not None:
                try:
                    data = backend.get_data() or {}
                    image = data.get("image")
                    frames = int(data.get("frames_written", data.get("frame_id", 0)) or 0)
                except Exception as exc:
                    runtime_failures.setdefault(role, "get_data() raised {}".format(exc))
            live = liveness.get(role, {}).get("live", False)
            reason = start_errors.get(role) or runtime_failures.get(role)

            if image is None:
                # Never armed, or armed and produced nothing at all.
                tile[:] = (24, 24, 24)
                stamp(tile, "MISSING", (10, height // 2 - 6), 0.8, (60, 60, 220), 2)
                stamp(tile, (reason or "no frame")[:38], (10, height // 2 + 20), 0.35, (150, 150, 200))
                colour = (80, 80, 220)
            elif not live:
                # It has a frame, but that frame is stale: the feed is dead.
                tile = (cv2.resize(image, (width, height)) * 0.35).astype(np.uint8)
                band = tile[height // 2 - 16:height // 2 + 14]
                band[:] = (0, 0, 90)
                stamp(tile, "STALLED", (10, height // 2 + 6), 0.7, (80, 80, 255), 2)
                stamp(tile, (reason or "no new frame")[:44], (10, height // 2 + 34), 0.35,
                      (150, 150, 255))
                colour = (80, 80, 255)
            else:
                tile = cv2.resize(image, (width, height))
                colour = (255, 255, 255)

            stamp(tile, "{}  {}".format(role, spec.serial), (8, 18), 0.45, colour)
            stamp(
                tile,
                "{} @ {} | {} frames | {}".format(
                    spec.type, spec.host, frames, "LIVE" if live else "NO SIGNAL"
                ),
                (8, 36), 0.38, colour,
            )
            cv2.rectangle(tile, (0, 0), (width - 1, height - 1), (90, 90, 90), 1)
            sheet[y0:y0 + height, x0:x0 + width] = tile

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not cv2.imwrite(path, sheet):
            raise TeleopRigError("failed to write contact sheet to {}".format(path))
        dead = sorted(r for r in roles if not liveness.get(r, {}).get("live", False))
        print("{} contact sheet -> {} ({} of {} feeds live{})".format(
            LOG, path, len(roles) - len(dead), len(roles),
            "" if not dead else ", NO SIGNAL from {}".format(dead)))
        return path


# ---------------------------------------------------------------------------
# offline alignment
# ---------------------------------------------------------------------------

def align_episode(episode_dir, tolerance_s=None, reference_role=None, write=True):
    """Map every camera's frames onto one common timeline.

    All five cameras free-run, so there is no frame ``k`` that means the same
    instant on all of them.  This builds the mapping after the fact:

    1. Each camera's ``timestamp.npy`` is lifted onto the common timeline using
       its host's clock model from ``manifest.json`` (identity for local hosts).
    2. The reference camera's frame times become the timeline ticks.
    3. Every other camera is nearest-neighbour matched against those ticks;
       matches worse than ``tolerance_s`` are marked ``-1``.

    On the clock-offset problem, stated plainly: **a constant offset between two
    hosts' clocks cannot be recovered from free-running timestamps.**  Nothing in
    the data distinguishes "the NUC's clock is 180 ms ahead" from "the wrist
    camera genuinely saw those photons 180 ms later" - there is no shared trigger
    edge to anchor against.  The ZMQ NTP-lite exchange recorded in the manifest is
    the *only* source of that number, so this helper does not pretend to infer it.
    What it does instead is refuse to be quiet about it: any camera on a remote
    host whose clock offset was never measured is reported ``UNCORRECTED_CLOCK``,
    because its alignment is then only as good as whatever NTP discipline the two
    machines happen to have.

    The residual figures answer a different question - "can I fuse these streams
    at tolerance X?" - and are bounded by half a frame interval by construction,
    so they stay reassuringly small even when a clock is badly wrong.  They must
    never be read as evidence that the clocks agree.
    """
    episode_dir = os.path.abspath(episode_dir)
    manifest_path = os.path.join(episode_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        raise TeleopRigError("no manifest.json in {}".format(episode_dir))
    with open(manifest_path, "r") as handle:
        manifest = json.load(handle)

    if tolerance_s is None:
        tolerance_s = 0.020
    hosts = manifest.get("hosts", {})
    models = {}
    for name, entry in hosts.items():
        offset = entry.get("clock_offset") or {}
        models[name] = HostClockModel(offset.get("start"), offset.get("stop"))

    tracks = {}
    for role, camera in manifest.get("cameras", {}).items():
        rel = (camera.get("files") or {}).get("timestamp")
        if not rel:
            continue
        path = os.path.join(episode_dir, rel)
        if not os.path.exists(path):
            continue
        wall = np.load(path).astype(float).ravel()
        if wall.size == 0:
            continue
        host_name = camera.get("host")
        model = models.get(host_name, HostClockModel())
        host_entry = hosts.get(host_name, {})
        is_remote = host_entry.get("kind") == "remote"
        offset = host_entry.get("clock_offset") or {}
        uncertainty = ((offset.get("start") or {}).get("uncertainty_s")) if model.usable else None
        tracks[role] = {
            "common": np.asarray(model.to_common(wall), dtype=float),
            "host": host_name,
            # A local host defines the common clock, so it needs no correction.
            "clock_corrected": bool(model.usable) or not is_remote,
            "needs_clock_correction": is_remote,
            "clock_uncertainty_s": uncertainty,
        }

    if not tracks:
        raise TeleopRigError("episode {} has no readable timestamp tracks".format(episode_dir))

    if reference_role is None:
        reference_role = max(sorted(tracks), key=lambda r: tracks[r]["common"].size)
    if reference_role not in tracks:
        raise TeleopRigError(
            "reference role {!r} has no timestamps (available: {})".format(
                reference_role, sorted(tracks)
            )
        )

    timeline = tracks[reference_role]["common"]
    roles = sorted(tracks)
    index = np.full((len(roles), timeline.size), -1, dtype=np.int64)
    report = {}

    for row, role in enumerate(roles):
        times = tracks[role]["common"]
        # Nearest neighbour via searchsorted on the (sorted) camera track.
        order = np.argsort(times, kind="stable")
        sorted_times = times[order]
        pos = np.searchsorted(sorted_times, timeline)
        left = np.clip(pos - 1, 0, sorted_times.size - 1)
        right = np.clip(pos, 0, sorted_times.size - 1)
        pick_right = np.abs(sorted_times[right] - timeline) < np.abs(sorted_times[left] - timeline)
        chosen = np.where(pick_right, right, left)
        residual = sorted_times[chosen] - timeline
        good = np.abs(residual) <= tolerance_s
        index[row] = np.where(good, order[chosen], -1)

        matched = residual[good]
        # A camera slower than the reference cannot possibly answer every tick:
        # the best it can do is half its own frame interval.  Judge coverage
        # against that, so a genuine dropout is distinguishable from a camera
        # that is simply running at a lower rate.
        interval = float(np.median(np.diff(times))) if times.size >= 2 else 0.0
        cover_tolerance = interval / 2.0 + tolerance_s
        within_span = (timeline >= times[0]) & (timeline <= times[-1])
        span_ticks = int(np.count_nonzero(within_span))
        covered = int(np.count_nonzero(within_span & (np.abs(residual) <= cover_tolerance)))

        report[role] = {
            "host": tracks[role]["host"],
            "clock_corrected": tracks[role]["clock_corrected"],
            "needs_clock_correction": tracks[role]["needs_clock_correction"],
            "clock_uncertainty_s": tracks[role]["clock_uncertainty_s"],
            "frames": int(times.size),
            "frame_interval_s": interval,
            "matched": int(np.count_nonzero(good)),
            "unmatched": int(np.count_nonzero(~good)),
            "match_ratio": float(np.count_nonzero(good) / timeline.size) if timeline.size else 0.0,
            "coverage_tolerance_s": cover_tolerance,
            "covered": covered,
            "span_ticks": span_ticks,
            "coverage": float(covered / span_ticks) if span_ticks else 0.0,
            "timeline_coverage": float(span_ticks / timeline.size) if timeline.size else 0.0,
            "residual_mean_s": float(np.mean(np.abs(matched))) if matched.size else None,
            "residual_median_s": float(np.median(np.abs(matched))) if matched.size else None,
            "residual_p95_s": float(np.percentile(np.abs(matched), 95)) if matched.size else None,
            "residual_max_s": float(np.max(np.abs(matched))) if matched.size else None,
            "residual_signed_median_s": float(np.median(matched)) if matched.size else None,
            # Where this camera's recording window sits relative to the
            # reference's. This is arming stagger + genuine clock error mixed
            # together and is NOT a clock-offset estimate - see the docstring.
            "start_offset_s": float(times[0] - timeline[0]),
            "end_offset_s": float(times[-1] - timeline[-1]),
        }

        # These are independent problems and a camera can have several at once,
        # so report every one rather than letting the first mask the rest.
        entry = report[role]
        flags, notes = [], []
        if entry["needs_clock_correction"] and not entry["clock_corrected"]:
            flags.append("UNCORRECTED_CLOCK")
            notes.append(
                "host {!r} is a different machine and its clock offset was never measured. "
                "A constant offset is NOT recoverable from free-running timestamps, so these "
                "frames may be paired with the wrong instants by an unknown amount and the "
                "small residuals prove nothing. Run the clock agent on {} so the rig can "
                "record a ZMQ NTP-lite offset, or accept an error as large as the two "
                "machines' NTP disagreement.".format(entry["host"], entry["host"])
            )
        if entry["timeline_coverage"] < 0.95:
            flags.append("TRUNCATED")
            notes.append(
                "covers only {:.1%} of the episode timeline ({:.2f}s of {:.2f}s); it started "
                "late or stopped early.".format(
                    entry["timeline_coverage"],
                    times[-1] - times[0],
                    timeline[-1] - timeline[0],
                )
            )
        if entry["coverage"] < 0.98:
            flags.append("GAPS")
            notes.append(
                "{:.1%} of ticks inside its own recording window have no frame within "
                "{:.1f} ms (half its {:.1f} ms frame interval plus the {:.1f} ms tolerance) "
                "- that is dropped frames, not a slower frame rate.".format(
                    1.0 - entry["coverage"], cover_tolerance * 1e3,
                    interval * 1e3, tolerance_s * 1e3,
                )
            )
        entry["flags"] = flags
        entry["verdict"] = "+".join(flags) if flags else "OK"
        entry["note"] = " ".join(notes)

    result = {
        "episode_dir": episode_dir,
        "reference_role": reference_role,
        "tolerance_s": tolerance_s,
        "timeline_ticks": int(timeline.size),
        "timeline_start": float(timeline[0]),
        "timeline_end": float(timeline[-1]),
        "roles": roles,
        "missing_cameras": manifest.get("missing_cameras", []),
        "cameras": report,
        "index_file": None,
        "timeline_file": None,
    }

    if write:
        out_dir = os.path.join(episode_dir, "alignment")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "index.npy"), index)
        np.save(os.path.join(out_dir, "timeline.npy"), timeline)
        result["index_file"] = os.path.relpath(os.path.join(out_dir, "index.npy"), episode_dir)
        result["timeline_file"] = os.path.relpath(os.path.join(out_dir, "timeline.npy"), episode_dir)
        with open(os.path.join(out_dir, "report.json"), "w") as handle:
            json.dump(result, handle, indent=2)

    result["index"] = index
    result["timeline"] = timeline
    return result


def format_alignment_report(result):
    """Human-readable residual table for :func:`align_episode`."""
    lines = []
    lines.append(
        "Alignment  reference={}  ticks={}  tolerance={:.1f} ms".format(
            result["reference_role"], result["timeline_ticks"], result["tolerance_s"] * 1e3
        )
    )
    header = "{:<13} {:<6} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}  {}".format(
        "role", "host", "frames", "fps", "resid_med", "resid_p95", "coverage", "clock_unc", "verdict"
    )
    lines.append(header)
    lines.append("-" * len(header))

    def ms(value):
        return "-" if value is None else "{:.2f}".format(value * 1e3)

    for role in result["roles"]:
        entry = result["cameras"][role]
        interval = entry.get("frame_interval_s") or 0.0
        if not entry["needs_clock_correction"]:
            clock = "n/a"
        elif entry["clock_corrected"]:
            clock = ms(entry["clock_uncertainty_s"]) if entry["clock_uncertainty_s"] else "ok"
        else:
            clock = "NONE"
        lines.append(
            "{:<13} {:<6} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}  {}".format(
                role,
                str(entry["host"])[:6],
                entry["frames"],
                "{:.1f}".format(1.0 / interval) if interval > 0 else "-",
                ms(entry["residual_median_s"]),
                ms(entry["residual_p95_s"]),
                "{:.1%}".format(entry["coverage"]),
                clock,
                entry["verdict"],
            )
        )
    lines.append(
        "(times in ms; coverage = ticks answered within half a frame interval + tolerance,"
    )
    lines.append(
        " measured inside each camera's own recording window; clock_unc = NTP-lite uncertainty)"
    )
    for role in result["roles"]:
        note = result["cameras"][role].get("note")
        if note:
            lines.append("  ! {}: {}".format(role, note))
    if result.get("missing_cameras"):
        lines.append("  ! cameras missing from this episode: {}".format(result["missing_cameras"]))
    return "\n".join(lines)
