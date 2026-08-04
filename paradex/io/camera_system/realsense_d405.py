"""Dual Intel RealSense D405 wrist-camera recorder for OpenArm teleoperation.

This module replaces :mod:`paradex.io.camera_system.realsense_controller` for the
bimanual OpenArm rig.  The legacy controller opens *the first* device returned by
``rs.context().query_devices()``, so it is structurally incapable of driving two
D405s, and it archives depth as an 8-bit ``COLORMAP_JET`` MP4, which destroys the
metric depth.  This module fixes both:

* cameras are opened **by serial number** with an explicit ``role -> serial`` map,
* depth is archived **losslessly as 16-bit** (PNG16 sequence or per-frame ``.npy``),
* every frame carries an SDK timestamp, a host wall clock, a host monotonic clock
  and the SDK frame number, so drops are detectable and the free-running D405s can
  be software-aligned against the hardware-triggered FLIR array afterwards.

The D405s are **not** wired to the 30 Hz UTG hardware trigger of the FLIR array.
They free-run.  Post-hoc software alignment against the episode timestamps is the
only sync path; see ``docs/wristcam_nuc_deployment.md``.

``pyrealsense2`` is only imported lazily, behind :class:`PyrealsenseSDK`, so this
module imports fine on machines without librealsense (e.g. the main PC) and can be
exercised in tests with a device double.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from typing import Dict, Optional

import cv2
import numpy as np

WRISTCAM_ROLES = ("left", "right")

DEFAULT_COLOR_SIZE = (848, 480)
DEFAULT_DEPTH_SIZE = (848, 480)
DEFAULT_FPS = 30

DEPTH_FORMATS = ("png16", "npy")
COLOR_FORMATS = ("mp4", "png")

SERIAL_ENV_VAR = "PARADEX_WRISTCAM_SERIALS"
CONFIG_ENV_VAR = "PARADEX_WRISTCAM_CONFIG"

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "system", "current", "wristcam.json"
)


class WristcamError(RuntimeError):
    """Base class for every wrist-camera failure."""


class WristcamSDKUnavailableError(WristcamError):
    """``pyrealsense2`` (librealsense) is not importable on this machine."""


class WristcamConfigError(WristcamError):
    """The ``role -> serial`` map could not be resolved."""


class WristcamSerialNotFoundError(WristcamError):
    """A configured D405 serial is not present on the USB bus."""


class WristcamStartupError(WristcamError):
    """One or more cameras did not reach the readiness barrier."""


# ---------------------------------------------------------------------------
# role / serial configuration
# ---------------------------------------------------------------------------


def parse_serial_spec(spec):
    """Parse ``"left=123456,right=234567"`` into ``{"left": "123456", ...}``."""

    serials = {}
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise WristcamConfigError(
                "Bad wrist-camera serial spec {!r}; expected 'left=<serial>,right=<serial>'".format(spec)
            )
        role, serial = chunk.split("=", 1)
        serials[role.strip().lower()] = serial.strip()
    return serials


def _validate_serials(serials, source):
    if not serials:
        raise WristcamConfigError("No wrist-camera serials found in {}".format(source))
    unknown = sorted(set(serials) - set(WRISTCAM_ROLES))
    if unknown:
        raise WristcamConfigError(
            "Unknown wrist-camera role(s) {} from {}; valid roles are {}".format(
                unknown, source, list(WRISTCAM_ROLES)
            )
        )
    duplicates = [s for s in set(serials.values()) if list(serials.values()).count(s) > 1]
    if duplicates:
        raise WristcamConfigError(
            "The same serial {} is assigned to more than one role in {}".format(sorted(duplicates), source)
        )
    return {role: str(serial) for role, serial in serials.items()}


def load_wristcam_serials(serials=None, config_path=None):
    """Resolve the ``role -> serial`` map.

    Precedence (highest first):

    1. the explicit ``serials`` argument (a dict, or a ``"left=..,right=.."`` string),
    2. the ``PARADEX_WRISTCAM_SERIALS`` environment variable (deployment override),
    3. a JSON config file -- ``config_path``, else ``PARADEX_WRISTCAM_CONFIG``,
       else ``system/current/wristcam.json`` -- holding ``{"serials": {...}}``.

    USB enumeration order is not physical placement, so the map is always explicit;
    there is deliberately no "first device wins" fallback.
    """

    if serials is not None:
        if isinstance(serials, str):
            return _validate_serials(parse_serial_spec(serials), "the serials argument")
        return _validate_serials(dict(serials), "the serials argument")

    env_spec = os.environ.get(SERIAL_ENV_VAR)
    if env_spec:
        return _validate_serials(parse_serial_spec(env_spec), SERIAL_ENV_VAR)

    path = config_path or os.environ.get(CONFIG_ENV_VAR) or _DEFAULT_CONFIG_PATH
    if os.path.exists(path):
        with open(path, "r") as handle:
            payload = json.load(handle)
        raw = payload.get("serials", payload)
        return _validate_serials(dict(raw), path)

    raise WristcamConfigError(
        "Cannot resolve the D405 wrist-camera serials.\n"
        "  Pass serials={{'left': '<serial>', 'right': '<serial>'}}, or set\n"
        "  {}='left=<serial>,right=<serial>', or create {} with\n"
        '  {{"serials": {{"left": "<serial>", "right": "<serial>"}}}}.\n'
        "  Discover the serials on the NUC with: rs-enumerate-devices -s".format(SERIAL_ENV_VAR, path)
    )


# ---------------------------------------------------------------------------
# SDK seam
# ---------------------------------------------------------------------------


class RealsenseFrameBundle(object):
    """One synchronized color+depth pair with all of its clocks."""

    __slots__ = (
        "color",
        "depth",
        "sdk_timestamp_ms",
        "frame_number",
        "depth_frame_number",
        "timestamp_domain",
        "host_time",
        "monotonic",
    )

    def __init__(
        self,
        color,
        depth,
        sdk_timestamp_ms,
        frame_number,
        depth_frame_number=-1,
        timestamp_domain="unknown",
        host_time=None,
        monotonic=None,
    ):
        self.color = color
        self.depth = depth
        self.sdk_timestamp_ms = float(sdk_timestamp_ms)
        self.frame_number = int(frame_number)
        self.depth_frame_number = int(depth_frame_number)
        self.timestamp_domain = str(timestamp_domain)
        self.host_time = time.time() if host_time is None else float(host_time)
        self.monotonic = time.perf_counter() if monotonic is None else float(monotonic)


def _import_pyrealsense2():
    try:
        import pyrealsense2 as rs  # noqa: F401  (imported for its side effect)
    except ImportError as exc:  # pragma: no cover - depends on the host machine
        raise WristcamSDKUnavailableError(
            "pyrealsense2 is not installed, so the D405 wrist cameras cannot be opened.\n"
            "  This module is expected to run on the wrist-camera NUC.\n"
            "  Install with:  pip install pyrealsense2   (or build librealsense with -DBUILD_PYTHON_BINDINGS=ON)\n"
            "  Full instructions: docs/wristcam_nuc_deployment.md"
        ) from exc
    return rs


class PyrealsenseDeviceHandle(object):
    """One opened D405 pipeline.  The only place that touches ``pyrealsense2``."""

    def __init__(self, rs, serial, pipeline, profile, align=None, device_info=None):
        self._rs = rs
        self._pipeline = pipeline
        self._profile = profile
        self._align = align
        self.serial = serial
        self.device_info = device_info or {}
        self._closed = False

    # -- static device description ------------------------------------------------

    def depth_scale(self):
        device = self._profile.get_device()
        return float(device.first_depth_sensor().get_depth_scale())

    @staticmethod
    def _intrinsics_dict(intr):
        return {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "ppx": float(intr.ppx),
            "ppy": float(intr.ppy),
            "model": str(intr.model),
            "coeffs": [float(c) for c in intr.coeffs],
        }

    def _video_profile(self, stream):
        return self._profile.get_stream(stream).as_video_stream_profile()

    def intrinsics(self):
        rs = self._rs
        return {
            "color": self._intrinsics_dict(self._video_profile(rs.stream.color).get_intrinsics()),
            "depth": self._intrinsics_dict(self._video_profile(rs.stream.depth).get_intrinsics()),
        }

    def depth_to_color_extrinsics(self):
        rs = self._rs
        depth_profile = self._video_profile(rs.stream.depth)
        color_profile = self._video_profile(rs.stream.color)
        extr = depth_profile.get_extrinsics_to(color_profile)
        return {
            "rotation": [float(v) for v in extr.rotation],
            "translation": [float(v) for v in extr.translation],
            "layout": "rotation is the 3x3 column-major matrix returned by librealsense",
        }

    # -- streaming ----------------------------------------------------------------

    def wait_for_frames(self, timeout_ms=2000):
        """Return a :class:`RealsenseFrameBundle`, or ``None`` on timeout."""

        frames = None
        try_wait = getattr(self._pipeline, "try_wait_for_frames", None)
        if try_wait is not None:
            ok, frames = try_wait(int(timeout_ms))
            if not ok:
                return None
        else:  # pragma: no cover - very old librealsense builds
            try:
                frames = self._pipeline.wait_for_frames(int(timeout_ms))
            except RuntimeError:
                return None
        if frames is None:
            return None

        if self._align is not None:
            frames = self._align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        # librealsense recycles the frame buffer once the frameset is released, so
        # the arrays must be copied out, not merely wrapped.  ``asanyarray`` is the
        # documented idiom: it takes the shape and dtype from the SDK's buffer
        # protocol.  Never pass ``dtype=`` here -- that would silently *cast* a
        # mis-negotiated stream format instead of failing.
        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).copy()
        if depth.dtype != np.uint16:
            raise WristcamError(
                "Depth stream for {} came back as {} rather than uint16 (z16); "
                "refusing to record, the metric depth would be corrupted.".format(self.serial, depth.dtype)
            )

        domain = "unknown"
        get_domain = getattr(color_frame, "get_frame_timestamp_domain", None)
        if get_domain is not None:
            domain = str(get_domain())

        return RealsenseFrameBundle(
            color=color,
            depth=depth,
            sdk_timestamp_ms=color_frame.get_timestamp(),
            frame_number=color_frame.get_frame_number(),
            depth_frame_number=depth_frame.get_frame_number(),
            timestamp_domain=domain,
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._pipeline.stop()
        except Exception:
            pass


class PyrealsenseSDK(object):
    """Thin seam over ``pyrealsense2``.

    Tests inject either a fake ``rs`` module here (which exercises all of the
    adapter code above) or a completely different object implementing
    ``list_devices``/``open``.
    """

    def __init__(self, rs_module=None):
        self._rs = rs_module
        self._context = None
        self._context_lock = threading.Lock()

    @property
    def rs(self):
        if self._rs is None:
            self._rs = _import_pyrealsense2()
        return self._rs

    @property
    def context(self):
        """One long-lived ``rs.context``.

        Building a context per call is slow and, worse, the device handles it
        hands out are only valid while it is alive.  Both cameras share this one.
        """

        with self._context_lock:
            if self._context is None:
                self._context = self.rs.context()
            return self._context

    def list_devices(self):
        rs = self.rs
        devices = []
        for device in self.context.query_devices():
            entry = {"serial": str(device.get_info(rs.camera_info.serial_number))}
            for key, info in (("name", "name"), ("firmware", "firmware_version")):
                try:
                    entry[key] = str(device.get_info(getattr(rs.camera_info, info)))
                except Exception:
                    entry[key] = "unknown"
            devices.append(entry)
        return devices

    def open(self, serial, color_size, depth_size, fps, align_depth_to_color=False):
        rs = self.rs
        available = self.list_devices()
        serials = [entry["serial"] for entry in available]
        if serial not in serials:
            raise WristcamSerialNotFoundError(
                "D405 serial {!r} is not on the USB bus. Connected RealSense devices: {}.\n"
                "  Re-check the role map (see load_wristcam_serials) and the USB3 cabling; "
                "run 'rs-enumerate-devices -s' on the NUC.".format(serial, serials or "none")
            )
        device_info = next(entry for entry in available if entry["serial"] == serial)

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, int(color_size[0]), int(color_size[1]), rs.format.bgr8, int(fps))
        config.enable_stream(rs.stream.depth, int(depth_size[0]), int(depth_size[1]), rs.format.z16, int(fps))
        profile = pipeline.start(config)

        align = rs.align(rs.stream.color) if align_depth_to_color else None
        return PyrealsenseDeviceHandle(rs, serial, pipeline, profile, align=align, device_info=device_info)


# ---------------------------------------------------------------------------
# writers -- the archival formats
# ---------------------------------------------------------------------------


class _DepthSequenceWriter(object):
    """Lossless 16-bit depth archive.  Never colormaps, never quantizes."""

    def __init__(self, directory, fmt="png16", png_compression=1):
        if fmt not in DEPTH_FORMATS:
            raise ValueError("Unknown depth format {!r}; use one of {}".format(fmt, list(DEPTH_FORMATS)))
        self.directory = directory
        self.fmt = fmt
        self.png_compression = int(png_compression)
        os.makedirs(directory, exist_ok=True)

    @property
    def pattern(self):
        return "depth_%06d.png" if self.fmt == "png16" else "depth_%06d.npy"

    def write(self, index, depth):
        if depth.dtype != np.uint16:
            depth = depth.astype(np.uint16)
        path = os.path.join(self.directory, self.pattern % index)
        if self.fmt == "png16":
            if not cv2.imwrite(path, depth, [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression]):
                raise WristcamError("Failed to write 16-bit depth PNG {}".format(path))
        else:
            np.save(path, depth)
        return path

    def close(self):
        return None


class _ColorWriter(object):
    """Color archive.  ``mp4`` for rig use, ``png`` when losslessness matters."""

    def __init__(self, directory, fmt="mp4", fps=DEFAULT_FPS, transcode_h264=False, png_compression=1):
        if fmt not in COLOR_FORMATS:
            raise ValueError("Unknown color format {!r}; use one of {}".format(fmt, list(COLOR_FORMATS)))
        self.directory = directory
        self.fmt = fmt
        self.fps = int(fps)
        self.transcode_h264 = bool(transcode_h264)
        self.png_compression = int(png_compression)
        self._writer = None
        self._size = None
        if fmt == "png":
            os.makedirs(os.path.join(directory, "color"), exist_ok=True)
        else:
            os.makedirs(directory, exist_ok=True)

    @property
    def raw_video_path(self):
        return os.path.join(self.directory, "color_raw.mp4")

    @property
    def video_path(self):
        return os.path.join(self.directory, "color.mp4")

    def write(self, index, color):
        if self.fmt == "png":
            path = os.path.join(self.directory, "color", "color_%06d.png" % index)
            if not cv2.imwrite(path, color, [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression]):
                raise WristcamError("Failed to write color PNG {}".format(path))
            return path

        if self._writer is None:
            # Open lazily against the real frame shape: cv2.VideoWriter silently
            # drops frames whose size differs from the one it was opened with.
            height, width = color.shape[:2]
            self._size = (width, height)
            self._writer = cv2.VideoWriter(
                self.raw_video_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._size
            )
            if not self._writer.isOpened():
                self._writer = None
                raise WristcamError("Failed to open color video writer {}".format(self.raw_video_path))
        self._writer.write(color)
        return self.raw_video_path

    def close(self):
        if self.fmt == "png" or self._writer is None:
            return
        self._writer.release()
        self._writer = None
        if not self.transcode_h264:
            os.replace(self.raw_video_path, self.video_path)
            return
        try:
            from paradex.video.util import change_to_h264

            change_to_h264(self.raw_video_path, self.video_path)
            if os.path.exists(self.video_path) and os.path.getsize(self.video_path) > 0:
                os.remove(self.raw_video_path)
            else:
                os.replace(self.raw_video_path, self.video_path)
        except Exception as exc:
            print("[Wristcam] H.264 transcode failed ({}); keeping the mp4v file.".format(exc))
            if os.path.exists(self.raw_video_path):
                os.replace(self.raw_video_path, self.video_path)


# ---------------------------------------------------------------------------
# recording session
# ---------------------------------------------------------------------------


class _CameraSession(object):
    """Buffers one episode's per-frame clocks and owns its writers."""

    def __init__(self, cam_dir, color_writer, depth_writer):
        self.cam_dir = cam_dir
        self.color_writer = color_writer
        self.depth_writer = depth_writer
        self.frame_count = 0
        self.sdk_timestamps = []
        self.host_timestamps = []
        self.monotonic_timestamps = []
        self.frame_numbers = []
        self.depth_frame_numbers = []
        self.desync_frames = 0
        self.started_host_time = None
        self.stopped_host_time = None

    @staticmethod
    def _discard(path):
        # An mp4 frame cannot be un-written, but a per-frame file can.
        if path and path.endswith((".png", ".npy")) and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def write(self, bundle):
        index = self.frame_count
        depth_path = None
        color_path = None
        try:
            depth_path = self.depth_writer.write(index, bundle.depth)
            color_path = self.color_writer.write(index, bundle.color)
        except Exception:
            # Keep the archive self-consistent: a half-written frame must leave no
            # trace, so len(depth sequence) == frame_count == len(timestamps) holds
            # even when a write fails mid-frame.
            self._discard(depth_path)
            self._discard(color_path)
            raise
        self.sdk_timestamps.append(bundle.sdk_timestamp_ms)
        self.host_timestamps.append(bundle.host_time)
        self.monotonic_timestamps.append(bundle.monotonic)
        self.frame_numbers.append(bundle.frame_number)
        self.depth_frame_numbers.append(bundle.depth_frame_number)
        if bundle.depth_frame_number >= 0 and bundle.depth_frame_number != bundle.frame_number:
            self.desync_frames += 1
        if self.started_host_time is None:
            self.started_host_time = bundle.host_time
        self.frame_count += 1

    def dropped_frames(self):
        if len(self.frame_numbers) < 2:
            return 0
        span = self.frame_numbers[-1] - self.frame_numbers[0] + 1
        return max(0, int(span - len(self.frame_numbers)))

    def achieved_fps(self):
        if len(self.monotonic_timestamps) < 2:
            return 0.0
        elapsed = self.monotonic_timestamps[-1] - self.monotonic_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return float(len(self.monotonic_timestamps) - 1) / elapsed

    def close(self, metadata):
        self.color_writer.close()
        self.depth_writer.close()
        self.stopped_host_time = time.time()

        arrays = {
            "timestamps_sdk_ms": np.asarray(self.sdk_timestamps, dtype=np.float64),
            "timestamps_host": np.asarray(self.host_timestamps, dtype=np.float64),
            "timestamps_monotonic": np.asarray(self.monotonic_timestamps, dtype=np.float64),
            "frame_numbers": np.asarray(self.frame_numbers, dtype=np.int64),
            "depth_frame_numbers": np.asarray(self.depth_frame_numbers, dtype=np.int64),
        }
        for name, array in arrays.items():
            np.save(os.path.join(self.cam_dir, "{}.npy".format(name)), array)

        payload = dict(metadata)
        payload.update(
            {
                "frame_count": int(self.frame_count),
                "dropped_frames": self.dropped_frames(),
                "desync_frames": int(self.desync_frames),
                "achieved_fps": round(self.achieved_fps(), 4),
                "started_host_time": self.started_host_time,
                "stopped_host_time": self.stopped_host_time,
                "first_frame_number": int(self.frame_numbers[0]) if self.frame_numbers else None,
                "last_frame_number": int(self.frame_numbers[-1]) if self.frame_numbers else None,
                "timestamp_files": sorted(arrays),
            }
        )
        with open(os.path.join(self.cam_dir, "metadata.json"), "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        return payload


# ---------------------------------------------------------------------------
# per-camera worker
# ---------------------------------------------------------------------------


class _WristCamera(object):
    """One D405, one daemon thread.  A failure here never touches its partner."""

    def __init__(self, role, serial, config, sdk):
        self.role = role
        self.serial = str(serial)
        self.config = config
        self.sdk = sdk
        self.tag = "[Wristcam:{}]".format(role)

        self.handle = None
        self.device_info = {}
        self.depth_scale = None
        self.intrinsics = None
        self.extrinsics = None
        self.timestamp_domain = "unknown"

        self.startup_event = threading.Event()
        self.ready_event = threading.Event()
        self.error_event = threading.Event()
        self.record_event = threading.Event()
        self.stop_event = threading.Event()
        self.error_message = None

        self._frame_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._latest = None
        self._session = None
        self._last_session_stats = None
        self._frames_seen = 0
        self._timeouts = 0
        self._consecutive_timeouts = 0
        self._thread = None

    # -- lifecycle ---------------------------------------------------------------

    def open(self):
        """Start the worker thread.  Returns immediately; use ``startup_event``."""

        if self._thread is not None:
            if self._thread.is_alive():
                return
            self._thread.join(timeout=self.config["join_timeout"])
        self.stop_event.clear()
        self.startup_event.clear()
        self.ready_event.clear()
        self.error_event.clear()
        self.error_message = None
        self._thread = threading.Thread(target=self._run, name="wristcam-{}".format(self.role), daemon=True)
        self._thread.start()

    def _fail(self, message, exc=None):
        self.error_message = message if exc is None else "{}: {}".format(message, exc)
        self.error_event.set()
        self.ready_event.clear()
        print("{} {}".format(self.tag, self.error_message), flush=True)
        if exc is not None:
            traceback.print_exc()

    def _run(self):
        try:
            self.handle = self.sdk.open(
                self.serial,
                self.config["color_size"],
                self.config["depth_size"],
                self.config["fps"],
                align_depth_to_color=self.config["align_depth_to_color"],
            )
            self.device_info = getattr(self.handle, "device_info", {}) or {}
            self.depth_scale = float(self.handle.depth_scale())
            self.intrinsics = self.handle.intrinsics()
            self.extrinsics = self.handle.depth_to_color_extrinsics()
            print(
                "{} opened serial={} depth_scale={} m/unit".format(self.tag, self.serial, self.depth_scale),
                flush=True,
            )
        except Exception as exc:
            self._fail("failed to open serial {}".format(self.serial), exc)
            self.startup_event.set()
            return

        try:
            self._loop()
        except Exception as exc:  # pragma: no cover - defensive
            self._fail("capture loop crashed", exc)
        finally:
            self.startup_event.set()
            self._close_handle()

    def _loop(self):
        timeout_ms = int(self.config["frame_timeout_ms"])
        while not self.stop_event.is_set():
            try:
                bundle = self.handle.wait_for_frames(timeout_ms)
            except Exception as exc:
                self._fail("wait_for_frames failed", exc)
                self.startup_event.set()
                return
            if bundle is None:
                self._timeouts += 1
                self._consecutive_timeouts += 1
                if not self.ready_event.is_set():
                    if self._consecutive_timeouts >= self.config["startup_timeout_strikes"]:
                        self._fail(
                            "no frames within {} x {} ms of opening".format(
                                self.config["startup_timeout_strikes"], timeout_ms
                            )
                        )
                        self.startup_event.set()
                        return
                elif self._consecutive_timeouts >= self.config["stall_strikes"]:
                    # A USB brownout can stop delivery without ever raising.  Left
                    # unflagged that silently truncates the episode, so treat a
                    # long silence on a camera that *was* streaming as a failure.
                    self._fail(
                        "stopped delivering frames for {:.1f}s".format(
                            self._consecutive_timeouts * timeout_ms / 1000.0
                        )
                    )
                    return
                continue

            self._consecutive_timeouts = 0
            self._frames_seen += 1
            self.timestamp_domain = bundle.timestamp_domain
            with self._frame_lock:
                self._latest = bundle
            if not self.ready_event.is_set():
                self.ready_event.set()
                self.startup_event.set()

            if self.record_event.is_set():
                with self._session_lock:
                    session = self._session if self.record_event.is_set() else None
                    if session is not None:
                        try:
                            session.write(bundle)
                        except Exception as exc:
                            self._fail("failed to archive frame {}".format(session.frame_count), exc)
                            self.record_event.clear()

    def _close_handle(self):
        handle, self.handle = self.handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                traceback.print_exc()

    def close(self):
        self.stop_event.set()
        self.record_event.clear()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=self.config["join_timeout"])
        self._close_handle()
        self.ready_event.clear()

    # -- recording ---------------------------------------------------------------

    def discard_recording(self):
        """Drop an in-flight session without writing timestamps or metadata."""

        self.record_event.clear()
        with self._session_lock:
            session, self._session = self._session, None
        if session is None:
            return
        if session.frame_count:
            print(
                "{} discarding {} unsaved frames from {}".format(
                    self.tag, session.frame_count, session.cam_dir
                ),
                flush=True,
            )
        for writer in (session.color_writer, session.depth_writer):
            try:
                writer.close()
            except Exception:
                traceback.print_exc()

    def prepare(self, cam_dir):
        # A second prepare() without a stop() must not leak the first session's
        # writers (an unreleased cv2.VideoWriter never flushes its file).
        self.discard_recording()
        os.makedirs(cam_dir, exist_ok=True)
        color_writer = _ColorWriter(
            cam_dir,
            fmt=self.config["color_format"],
            fps=self.config["fps"],
            transcode_h264=self.config["transcode_h264"],
        )
        depth_writer = _DepthSequenceWriter(
            os.path.join(cam_dir, "depth"), fmt=self.config["depth_format"]
        )
        with self._session_lock:
            self._session = _CameraSession(cam_dir, color_writer, depth_writer)
        self.record_event.clear()

    def activate(self):
        with self._session_lock:
            if self._session is None:
                raise WristcamError("{} activate() called before prepare()".format(self.tag))
        self.record_event.set()

    def stop_recording(self):
        self.record_event.clear()
        with self._session_lock:
            session, self._session = self._session, None
        if session is None:
            return None
        stats = session.close(self.metadata())
        self._last_session_stats = stats
        print(
            "{} saved {} frames ({:.2f} fps, {} dropped) -> {}".format(
                self.tag,
                stats["frame_count"],
                stats["achieved_fps"],
                stats["dropped_frames"],
                session.cam_dir,
            ),
            flush=True,
        )
        return stats

    # -- introspection -----------------------------------------------------------

    def metadata(self):
        return {
            "role": self.role,
            "serial": self.serial,
            "device": self.device_info,
            "color": {
                "width": int(self.config["color_size"][0]),
                "height": int(self.config["color_size"][1]),
                "fps": int(self.config["fps"]),
                "format": "bgr8",
                "archive": self.config["color_format"],
                "lossless": self.config["color_format"] == "png",
                "pattern": "color/color_%06d.png"
                if self.config["color_format"] == "png"
                else "color.mp4",
            },
            "depth": {
                "width": int(self.config["depth_size"][0]),
                "height": int(self.config["depth_size"][1]),
                "fps": int(self.config["fps"]),
                "format": "z16",
                "archive": self.config["depth_format"],
                "lossless": True,
                "dtype": "uint16",
                "pattern": "depth/depth_%06d.png"
                if self.config["depth_format"] == "png16"
                else "depth/depth_%06d.npy",
            },
            "depth_scale_m_per_unit": self.depth_scale,
            "depth_units": "metres = stored_uint16 * depth_scale_m_per_unit",
            "align_depth_to_color": bool(self.config["align_depth_to_color"]),
            "intrinsics": self.intrinsics,
            "extrinsics": {"depth_to_color": self.extrinsics},
            "timestamp_domain": self.timestamp_domain,
            "timestamp_note": (
                "The D405s free-run; they are NOT on the FLIR 30 Hz UTG hardware trigger. "
                "Align episodes in software using timestamps_host.npy."
            ),
        }

    def latest(self):
        with self._frame_lock:
            return self._latest

    def status(self):
        bundle = self.latest()
        with self._session_lock:
            session = self._session
            recording = session is not None and self.record_event.is_set()
            live_frames = session.frame_count if session is not None else 0
            live_fps = session.achieved_fps() if session is not None else 0.0
            live_dropped = session.dropped_frames() if session is not None else 0
        return {
            "role": self.role,
            "serial": self.serial,
            "ready": self.ready_event.is_set(),
            "error": self.error_message,
            "recording": recording,
            "frames_seen": int(self._frames_seen),
            "timeouts": int(self._timeouts),
            "session_frames": int(live_frames),
            "session_fps": round(float(live_fps), 4),
            "session_dropped": int(live_dropped),
            "last_session": self._last_session_stats,
            "depth_scale_m_per_unit": self.depth_scale,
            "last_frame_number": None if bundle is None else bundle.frame_number,
            "last_sdk_timestamp_ms": None if bundle is None else bundle.sdk_timestamp_ms,
            "last_host_time": None if bundle is None else bundle.host_time,
        }


# ---------------------------------------------------------------------------
# public recorder
# ---------------------------------------------------------------------------


class RealsenseD405Recorder(object):
    """Record both OpenArm D405 wrist cameras for one episode.

    Duck-typed device contract used by the rig manager / ``CaptureSession``::

        rec = RealsenseD405Recorder(serials={"left": "123", "right": "456"})
        rec.start(save_path)     # blocks until both cameras are live
        ...
        rec.stop()               # flush, write timestamps + metadata
        rec.end()                # idempotent teardown

    Layout produced under ``save_path``::

        wrist_left/color.mp4
        wrist_left/depth/depth_000000.png       # 16-bit, lossless, metric
        wrist_left/timestamps_sdk_ms.npy
        wrist_left/timestamps_host.npy
        wrist_left/timestamps_monotonic.npy
        wrist_left/frame_numbers.npy
        wrist_left/depth_frame_numbers.npy
        wrist_left/metadata.json                # intrinsics + depth->color extrinsic
        wrist_right/...
        wristcam_session.json
    """

    def __init__(
        self,
        serials=None,
        config_path=None,
        color_size=DEFAULT_COLOR_SIZE,
        depth_size=DEFAULT_DEPTH_SIZE,
        fps=DEFAULT_FPS,
        depth_format="png16",
        color_format="mp4",
        align_depth_to_color=False,
        transcode_h264=False,
        frame_timeout_ms=2000,
        startup_timeout=15.0,
        stall_timeout=3.0,
        join_timeout=5.0,
        require_all=True,
        dir_template="wrist_{role}",
        sdk=None,
    ):
        if depth_format not in DEPTH_FORMATS:
            raise ValueError("Unknown depth format {!r}; use one of {}".format(depth_format, list(DEPTH_FORMATS)))
        if color_format not in COLOR_FORMATS:
            raise ValueError("Unknown color format {!r}; use one of {}".format(color_format, list(COLOR_FORMATS)))

        self.serials = load_wristcam_serials(serials, config_path=config_path)
        self.sdk = sdk if sdk is not None else PyrealsenseSDK()
        self.require_all = bool(require_all)
        self.dir_template = dir_template
        self.startup_timeout = float(startup_timeout)

        frame_timeout_s = max(0.001, frame_timeout_ms / 1000.0)
        strikes = max(1, int(round(self.startup_timeout / frame_timeout_s)))
        stall_strikes = max(1, int(round(float(stall_timeout) / frame_timeout_s)))
        self.config = {
            "color_size": tuple(color_size),
            "depth_size": tuple(depth_size),
            "fps": int(fps),
            "depth_format": depth_format,
            "color_format": color_format,
            "align_depth_to_color": bool(align_depth_to_color),
            "transcode_h264": bool(transcode_h264),
            "frame_timeout_ms": int(frame_timeout_ms),
            "startup_timeout_strikes": strikes,
            "stall_strikes": stall_strikes,
            "join_timeout": float(join_timeout),
        }

        self.cameras = {
            role: _WristCamera(role, serial, self.config, self.sdk)
            for role, serial in sorted(self.serials.items())
        }
        self.save_path = None
        self._state_lock = threading.RLock()
        self._opened = False
        self._recording = False
        self._ended = False
        self.error_event = threading.Event()

    # -- two-phase arming --------------------------------------------------------

    def open(self):
        """Open both pipelines and block until both stream (readiness barrier)."""

        with self._state_lock:
            if self._ended:
                raise WristcamError("RealsenseD405Recorder.end() was already called")
            if self._opened:
                return self.status()

            for camera in self.cameras.values():
                camera.open()

            deadline = time.perf_counter() + self.startup_timeout
            for camera in self.cameras.values():
                remaining = max(0.0, deadline - time.perf_counter())
                camera.startup_event.wait(remaining)

            failed = {
                role: (camera.error_message or "did not produce a frame within {:.1f}s".format(self.startup_timeout))
                for role, camera in self.cameras.items()
                if not camera.ready_event.is_set()
            }
            if failed and self.require_all:
                for camera in self.cameras.values():
                    camera.close()
                raise WristcamStartupError("D405 wrist cameras failed to start: {}".format(failed))
            if failed:
                self.error_event.set()
                print("[Wristcam] degraded start, continuing without: {}".format(failed), flush=True)

            self._opened = True
            live = sorted(role for role, cam in self.cameras.items() if cam.ready_event.is_set())
            print("[Wristcam] live cameras: {}".format(live), flush=True)
            return self.status()

    def prepare(self, save_path):
        """Create the episode directories and arm the writers (nothing recorded yet)."""

        if not self._opened:
            self.open()
        with self._state_lock:
            self.save_path = str(save_path)
            os.makedirs(self.save_path, exist_ok=True)
            for role, camera in self.cameras.items():
                camera.prepare(os.path.join(self.save_path, self.dir_template.format(role=role)))
            print("[Wristcam] prepared {}".format(self.save_path), flush=True)

    def activate(self):
        """Flip every armed camera into recording.  Short global barrier."""

        with self._state_lock:
            for camera in self.cameras.values():
                if camera.ready_event.is_set():
                    camera.activate()
            self._recording = True

    # -- device contract ---------------------------------------------------------

    def start(self, save_path):
        self.prepare(save_path)
        self.activate()
        return self.status()

    def stop(self):
        with self._state_lock:
            if not self._recording:
                return {}
            self._recording = False
            stats = {}
            for role, camera in self.cameras.items():
                try:
                    result = camera.stop_recording()
                except Exception as exc:
                    camera._fail("failed to finalize recording", exc)
                    result = None
                if result is not None:
                    stats[role] = result

            if self.save_path is not None:
                session_path = os.path.join(self.save_path, "wristcam_session.json")
                with open(session_path, "w") as handle:
                    json.dump(
                        {
                            "roles": self.serials,
                            "config": {
                                key: list(value) if isinstance(value, tuple) else value
                                for key, value in self.config.items()
                            },
                            "cameras": stats,
                            "errors": {
                                role: cam.error_message
                                for role, cam in self.cameras.items()
                                if cam.error_message
                            },
                        },
                        handle,
                        indent=2,
                        sort_keys=True,
                    )
            return stats

    def end(self):
        with self._state_lock:
            if self._ended:
                return
            if self._recording:
                try:
                    self.stop()
                except Exception:
                    traceback.print_exc()
            for camera in self.cameras.values():
                try:
                    camera.close()
                except Exception:
                    traceback.print_exc()
            self._opened = False
            self._ended = True
            print("[Wristcam] ended.", flush=True)

    def abort(self):
        """Drop the in-flight episode but keep the pipelines streaming."""

        with self._state_lock:
            self._recording = False
            for camera in self.cameras.values():
                camera.discard_recording()
        print("[Wristcam] aborted.", flush=True)

    def get_data(self, include_images=False):
        """Latest per-camera state.  Images are opt-in: they are ~1 MB per call."""

        data = {}
        for role, camera in self.cameras.items():
            bundle = camera.latest()
            entry = {
                "serial": camera.serial,
                "ready": camera.ready_event.is_set(),
                "error": camera.error_message,
                "frame_number": None if bundle is None else bundle.frame_number,
                "sdk_timestamp_ms": None if bundle is None else bundle.sdk_timestamp_ms,
                "time": time.time() if bundle is None else bundle.host_time,
                "monotonic": None if bundle is None else bundle.monotonic,
                "depth_scale_m_per_unit": camera.depth_scale,
            }
            if include_images and bundle is not None:
                entry["color"] = bundle.color.copy()
                entry["depth"] = bundle.depth.copy()
            data[role] = entry
        return data

    def is_error(self):
        if self.error_event.is_set():
            return True
        return any(camera.error_event.is_set() for camera in self.cameras.values())

    def validate(self, timeout=5.0):
        """Block until every camera delivers a *new* frame.

        Deliberately stricter than "has ever produced a frame": a camera that
        died five minutes ago still has a cached last frame, and the whole point
        of this call is to prove the streams are live right now.
        """

        if not self._opened:
            self.open()
        deadline = time.perf_counter() + float(timeout)
        pending = set(self.cameras)
        baseline = {role: cam._frames_seen for role, cam in self.cameras.items()}
        while pending and time.perf_counter() < deadline:
            for role in list(pending):
                camera = self.cameras[role]
                if camera.error_event.is_set():
                    continue
                if camera._frames_seen > baseline[role]:
                    pending.discard(role)
            if pending:
                time.sleep(0.005)
        stale = {
            role: (
                self.cameras[role].error_message
                or "no new frame within {:.1f}s".format(float(timeout))
            )
            for role in sorted(pending)
        }
        stale.update(
            {
                role: camera.error_message
                for role, camera in self.cameras.items()
                if camera.error_event.is_set()
            }
        )
        if stale:
            raise WristcamError("D405 validate failed: {}".format(stale))
        return self.status()

    def snapshot(self, save_path):
        """Write one color + one 16-bit depth frame per camera, plus metadata."""

        if not self._opened:
            self.open()
        os.makedirs(save_path, exist_ok=True)
        written = {}
        for role, camera in self.cameras.items():
            bundle = camera.latest()
            if bundle is None:
                continue
            color_path = os.path.join(save_path, "wrist_{}_color.png".format(role))
            depth_path = os.path.join(save_path, "wrist_{}_depth.png".format(role))
            cv2.imwrite(color_path, bundle.color)
            cv2.imwrite(depth_path, bundle.depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            meta = camera.metadata()
            meta.update(
                {
                    "frame_number": bundle.frame_number,
                    "sdk_timestamp_ms": bundle.sdk_timestamp_ms,
                    "host_time": bundle.host_time,
                }
            )
            with open(os.path.join(save_path, "wrist_{}_meta.json".format(role)), "w") as handle:
                json.dump(meta, handle, indent=2, sort_keys=True)
            written[role] = {"color": color_path, "depth": depth_path}
        if not written:
            raise WristcamError("D405 snapshot failed: no camera has produced a frame yet")
        return written

    def stats(self):
        return {role: camera.status() for role, camera in self.cameras.items()}

    def status(self):
        return {
            "opened": self._opened,
            "recording": self._recording,
            "error": self.is_error(),
            "save_path": self.save_path,
            "cameras": self.stats(),
        }

    def preview_jpeg(self, role, quality=70, max_width=424, with_depth=True):
        """Low-rate operator preview: color beside a colormapped depth thumbnail.

        The colormap exists **only** here.  The archive on disk is always the raw
        16-bit depth.
        """

        camera = self.cameras.get(role)
        if camera is None:
            return None
        bundle = camera.latest()
        if bundle is None:
            return None

        color = bundle.color
        if with_depth and camera.depth_scale:
            # 0..2 m mapped across the colormap, independent of the depth unit.
            span_units = max(1.0, 2.0 / camera.depth_scale)
            depth_vis = cv2.applyColorMap(
                np.clip(bundle.depth.astype(np.float32) * (255.0 / span_units), 0, 255).astype(np.uint8),
                cv2.COLORMAP_JET,
            )
            if depth_vis.shape[:2] != color.shape[:2]:
                depth_vis = cv2.resize(depth_vis, (color.shape[1], color.shape[0]))
            color = np.hstack([color, depth_vis])

        if max_width and color.shape[1] > max_width:
            scale = float(max_width) / color.shape[1]
            color = cv2.resize(color, (int(color.shape[1] * scale), max(1, int(color.shape[0] * scale))))
        ok, encoded = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            return None
        return encoded.tobytes()


# ---------------------------------------------------------------------------
# reload helpers
# ---------------------------------------------------------------------------


def _intrinsics_matrix(entry):
    return np.array(
        [[entry["fx"], 0.0, entry["ppx"]], [0.0, entry["fy"], entry["ppy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def load_wristcam_metadata(cam_dir):
    """Load ``metadata.json`` written next to one camera's frames."""

    path = cam_dir if cam_dir.endswith(".json") else os.path.join(cam_dir, "metadata.json")
    with open(path, "r") as handle:
        return json.load(handle)


def load_wristcam_calibration(cam_dir):
    """Reload intrinsics / depth-to-color extrinsic as numpy arrays."""

    meta = load_wristcam_metadata(cam_dir)
    intr = meta.get("intrinsics") or {}
    extr = (meta.get("extrinsics") or {}).get("depth_to_color") or {}

    result = {
        "role": meta.get("role"),
        "serial": meta.get("serial"),
        "depth_scale_m_per_unit": meta.get("depth_scale_m_per_unit"),
    }
    for stream in ("color", "depth"):
        entry = intr.get(stream)
        if entry is None:
            continue
        result[stream] = {
            "K": _intrinsics_matrix(entry),
            "dist": np.asarray(entry.get("coeffs", []), dtype=np.float64),
            "size": (int(entry["width"]), int(entry["height"])),
            "model": entry.get("model"),
        }

    depth_to_color = np.eye(4, dtype=np.float64)
    if extr.get("rotation") and extr.get("translation"):
        # librealsense hands back a column-major 3x3.
        depth_to_color[:3, :3] = np.asarray(extr["rotation"], dtype=np.float64).reshape(3, 3).T
        depth_to_color[:3, 3] = np.asarray(extr["translation"], dtype=np.float64)
    result["depth_to_color"] = depth_to_color
    return result


def load_wristcam_timestamps(cam_dir):
    """Reload the per-frame clocks written by :meth:`RealsenseD405Recorder.stop`."""

    names = (
        "timestamps_sdk_ms",
        "timestamps_host",
        "timestamps_monotonic",
        "frame_numbers",
        "depth_frame_numbers",
    )
    out = {}
    for name in names:
        path = os.path.join(cam_dir, "{}.npy".format(name))
        if os.path.exists(path):
            out[name] = np.load(path)
    return out


def read_depth_frames(cam_dir, depth_format=None):
    """Read the archived depth sequence back as a list of ``uint16`` arrays."""

    depth_dir = os.path.join(cam_dir, "depth")
    if depth_format is None:
        meta_path = os.path.join(cam_dir, "metadata.json")
        depth_format = "png16"
        if os.path.exists(meta_path):
            depth_format = load_wristcam_metadata(cam_dir).get("depth", {}).get("archive", "png16")
    suffix = ".png" if depth_format == "png16" else ".npy"
    files = sorted(name for name in os.listdir(depth_dir) if name.endswith(suffix))
    frames = []
    for name in files:
        path = os.path.join(depth_dir, name)
        if suffix == ".png":
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise WristcamError("Could not read depth frame {}".format(path))
            frames.append(image.astype(np.uint16, copy=False))
        else:
            frames.append(np.load(path))
    return frames


# ---------------------------------------------------------------------------
# main-PC client for the NUC agent
# ---------------------------------------------------------------------------

WRISTCAM_PING_PORT = 5490
WRISTCAM_MONITOR_PORT = 5491
WRISTCAM_COMMAND_PORT = 5492
WRISTCAM_CONNECTION_PORT = 5493
WRISTCAM_PREVIEW_PORT = 5494

HOST_ENV_VAR = "PARADEX_WRISTCAM_HOST"


class WristcamRemoteControllerError(RuntimeError):
    """The wrist-camera NUC did not acknowledge a session-critical command."""


class WristcamRemoteController(object):
    """Main-PC client for :class:`src.camera.wristcam_daemon.WristcamServerDaemon`.

    This is a *new* client rather than a reuse of ``remote_camera_controller``:
    that class hardcodes ports 5480/5482 and fans out over every PC in
    ``system/current/pc.json``, whereas the wrist cameras live on one NUC on a
    separate port block.  The protocol frames are identical
    (``{"action", "controller_name", ...}`` -> ``{"status", "msg", ...}``), so the
    two are interchangeable from a caller's point of view.

    Usage (unit 12's rig manager)::

        # host defaults to $PARADEX_WRISTCAM_HOST; see docs/wristcam_nuc_deployment.md
        wc = WristcamRemoteController("openarm_teleop", host=nuc_ip)
        wc.start(save_path)       # prepare + activate, returns after the barrier
        ...
        wc.stop()
        wc.end()

    Construction registers with the agent and starts a 1 Hz heartbeat, which
    keeps the controller lock alive across a long silent episode and latches
    :meth:`is_error` if a camera dies mid-run.
    """

    def __init__(
        self,
        name,
        host=None,
        command_port=WRISTCAM_COMMAND_PORT,
        ping_port=WRISTCAM_PING_PORT,
        preview_port=WRISTCAM_PREVIEW_PORT,
        timeout_ms=30000,
        heartbeat_period=1.0,
        connect=True,
    ):
        import zmq
        from datetime import datetime

        host = host or os.environ.get(HOST_ENV_VAR)
        if not host:
            raise WristcamRemoteControllerError(
                "No wrist-camera NUC host. Pass host=... or set {}.".format(HOST_ENV_VAR)
            )
        self.name = "{}_{}".format(name, datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.host = host
        self.command_port = int(command_port)
        self.ping_port = int(ping_port)
        self.preview_port = int(preview_port)
        self.timeout_ms = int(timeout_ms)

        self._zmq = zmq
        self.ctx = zmq.Context.instance()
        self.socket = self.ctx.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect("tcp://{}:{}".format(self.host, self.command_port))
        self._lock = threading.Lock()
        self.error_event = threading.Event()
        self._closed = False
        self.heartbeat_period = float(heartbeat_period)
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = None

        print("[WristcamRemote] connected to {}:{}".format(self.host, self.command_port), flush=True)
        if connect:
            self.register()
            self.start_heartbeat()

    # -- transport ---------------------------------------------------------------

    def ping(self):
        zmq = self._zmq
        socket = self.ctx.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 5000)
        socket.setsockopt(zmq.SNDTIMEO, 5000)
        try:
            socket.connect("tcp://{}:{}".format(self.host, self.ping_port))
            socket.send_string("ping")
            return socket.recv_string() == "pong"
        except zmq.ZMQError:
            return False
        finally:
            socket.close(linger=0)

    def send_command(self, command):
        payload = dict(command)
        payload["controller_name"] = self.name
        with self._lock:
            if self._closed:
                raise WristcamRemoteControllerError("controller already ended")
            try:
                self.socket.send_json(payload)
                return self.socket.recv_json()
            except self._zmq.ZMQError as exc:
                self.error_event.set()
                # A REQ socket is unusable after a timeout; rebuild it.
                self._reset_socket()
                raise WristcamRemoteControllerError(
                    "wrist-camera NUC {} did not answer {!r}: {}".format(self.host, payload.get("action"), exc)
                )

    def _reset_socket(self):
        zmq = self._zmq
        try:
            self.socket.close(linger=0)
        except Exception:
            pass
        self.socket = self.ctx.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect("tcp://{}:{}".format(self.host, self.command_port))

    def _request(self, command):
        response = self.send_command(command)
        if response.get("status") != "ok":
            self.error_event.set()
            raise WristcamRemoteControllerError(
                "wrist-camera {!r} failed: {}".format(command.get("action"), response.get("msg"))
            )
        return response

    # -- lifecycle verbs ---------------------------------------------------------

    def start_heartbeat(self):
        """Keep the agent's controller lock alive during a long episode.

        Nothing else talks to the agent between ``start`` and ``stop``, and its
        watchdog releases a silent controller (stopping the recording with it),
        so an idle episode must be kept warm.  It doubles as the error channel:
        a camera that dies mid-episode flips :meth:`is_error` here.
        """

        if self.heartbeat_period <= 0 or self._heartbeat_thread is not None:
            return
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="wristcam-heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self):
        while not self._heartbeat_stop.wait(self.heartbeat_period):
            if self._closed:
                return
            try:
                self.heartbeat()
            except WristcamRemoteControllerError as exc:
                self.error_event.set()
                print("[WristcamRemote] heartbeat failed: {}".format(exc), flush=True)
            except Exception:
                self.error_event.set()
                traceback.print_exc()

    def stop_heartbeat(self):
        self._heartbeat_stop.set()
        thread, self._heartbeat_thread = self._heartbeat_thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=(self.timeout_ms / 1000.0) + 1.0)

    def register(self):
        return self._request({"action": "register"})

    def prepare(self, save_path):
        return self._request({"action": "prepare", "save_path": save_path})

    def start(self, save_path):
        try:
            self.prepare(save_path)
            return self._request({"action": "start", "save_path": save_path})
        except Exception:
            try:
                self.abort()
            except Exception:
                pass
            raise

    def stop(self):
        return self._request({"action": "stop"})

    def snapshot(self, save_path):
        return self._request({"action": "snapshot", "save_path": save_path})

    def validate(self, timeout=5.0):
        return self._request({"action": "validate", "timeout": timeout})

    def abort(self):
        return self._request({"action": "abort"})

    def heartbeat(self):
        response = self.send_command({"action": "heartbeat"})
        if response.get("status") != "ok":
            self.error_event.set()
        return response

    def get_status(self):
        return self.send_command({"action": "status"})

    def reload_cameras(self):
        return self._request({"action": "reload"})

    def preview_url(self, role):
        return "http://{}:{}/preview/{}".format(self.host, self.preview_port, role)

    def is_error(self):
        return self.error_event.is_set()

    def end(self):
        with self._lock:
            if self._closed:
                return
        self.stop_heartbeat()
        try:
            self.send_command({"action": "end"})
        except Exception as exc:
            print("[WristcamRemote] end() failed: {}".format(exc), flush=True)
        with self._lock:
            self._closed = True
            self.socket.close(linger=0)
        print("[WristcamRemote] closed.", flush=True)
