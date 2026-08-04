"""Multi-camera Stereolabs ZED recorder for Paradex teleoperation episodes.

Why this module exists
----------------------
The teleop rig records five cameras per episode: three ZEDs on the main PC
(2x ZED 2i + 1x ZED Mini) and two RealSense D405 wrist cameras on the NUC.
The ZEDs are *not* wired to the UTG hardware trigger that drives the FLIR
array at 30 Hz, so they free-run.  The only way to line a ZED frame up with a
FLIR frame afterwards is a per-frame timestamp, which is why this module
treats timestamping as the primary deliverable and the pixels as secondary.

Recording format
----------------
Native SVO2 (``camera.enable_recording``) is the default.  An SVO keeps both
rectified eyes, the factory calibration, the firmware/serial header and the
IMU stream in one replayable container, and when NVENC is available it is
encoded on the GPU so it costs almost nothing on the capture thread.  Depth is
therefore *not* computed during capture: replay the SVO offline with any
``DEPTH_MODE`` and you get full metric depth, at whatever quality you want,
without ever having paid for it during teleop.  An optional left-eye MP4 is
written alongside for quick human inspection.

Compression degrades automatically through ``DEFAULT_SVO_COMPRESSION``.  If
the hardware encoder refuses to initialize the recorder falls back to
``LOSSLESS``, which is CPU-side and always works but costs roughly 1 MB per
HD720 frame (~30 MB/s per camera) instead of a tenth of that.

If ``save_depth`` is enabled the depth frames are written as 16-bit PNGs in
millimetres (``MEASURE.DEPTH_U16_MM``).  They stay metric.  This module never
writes a colormapped depth video -- a JET-mapped 8-bit MP4 throws the
measurement away and cannot be undone.

On-disk layout (``start(save_path)``)::

    <save_path>/
        metadata.json                 # per-camera config, calibration, stats
        <name>/
            video.svo2                # native SVO2 recording
            preview.mp4               # optional left-eye preview
            timestamp.npy             # float64 [N]  host wall clock (time.time)
            timestamp_sdk_ns.npy      # int64   [N]  ZED SDK image timestamp, ns
            timestamp_monotonic.npy   # float64 [N]  time.monotonic()
            frame_index.npy           # int64   [N]  0..N-1
            depth_mm/000000.png       # optional, uint16 millimetres
            stats.json

Every one of those arrays has exactly N entries, and entry ``i`` describes SVO
frame ``i`` and preview frame ``i``.  That is enforced per grab against
``RecordingStatus.status``: the SDK recorder takes a frame or two to spin up
and silently omits them from the file, so a frame that was not ingested gets
no timestamp and no preview frame either.  ``stats()["svo_not_ingested"]``
counts them.

Timestamp alignment procedure
-----------------------------
The FLIR array writes ``<episode>/raw/timestamps/timestamp.npy``: one host
wall-clock stamp per UTG-triggered frame, index ``i`` <-> FLIR frame ``i``.
The ZED writes ``timestamp_sdk_ns.npy`` (nanoseconds since the Unix epoch,
stamped by the SDK close to the actual exposure) and ``timestamp.npy`` (host
``time.time()`` immediately after ``grab()`` returns).  Both live in the same
clock domain because both are produced on the main PC.

To align::

    flir = np.load(".../raw/timestamps/timestamp.npy")            # [F] seconds
    zed  = np.load(".../raw/zed/36150681/timestamp_sdk_ns.npy")   # [N] ns
    idx, delta, valid = align_indices(flir, zed / 1e9, max_delta=1.0 / 60)

``idx[i]`` is the ZED frame nearest in time to FLIR frame ``i``; ``delta[i]``
is the signed residual in seconds and ``valid[i]`` is False where no ZED
frame landed within ``max_delta`` (a dropped ZED frame, or the ZED stopped
early).  Use ``timestamp_sdk_ns`` in preference to ``timestamp``: the host
stamp includes the grab-return scheduling jitter, the SDK stamp does not.
Prefer ``max_delta = 1 / (2 * zed_fps)`` so a match can never be more than
half a ZED frame away.

Accuracy, honestly stated.  The ZEDs free-run, so even a perfect match is on
average a quarter of a ZED frame period away from the FLIR exposure -- about
8 ms at 30 fps, and up to 16.7 ms.  On top of that the two pipelines have
different, roughly constant end-to-end latencies: the FLIR stamp is taken
when the timestamp monitor receives the frame, while the ZED SDK stamp is
taken near exposure (measured on this rig, the ZED host stamp lags its own
SDK stamp by ~31 ms).  ``align_indices`` cannot know that offset.  If you
need better than tens of milliseconds, measure the constant offset once with
an event both cameras see -- an LED blink or a fast hand wave -- and pass
``reference_times + offset``.  Raising the ZED to 60 fps halves the
free-running term.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
import traceback
from threading import Event, Lock, Thread

import cv2
import numpy as np

from paradex.video.util import change_to_h264

# The three ZEDs bolted to the Paradex teleop rig.  Kept here so the rig
# manager and the validation script agree on a single source of truth; it is
# never used as an implicit default (see ZedController.__init__).
DEFAULT_ZED_SERIALS = ("15200224", "36150681", "38895052")

# SVO compression is tried in this order and the first mode the SDK accepts
# wins.  H264/H265 go through NVENC and are ~10x smaller, but the hardware
# encoder can refuse to initialize (ZED SDK / NVIDIA driver version skew shows
# up as "Failed to create encoder ... returned error 8"), so LOSSLESS is kept
# as a last resort: it is CPU-side and always available, at roughly 1 MB per
# HD720 frame.
DEFAULT_SVO_COMPRESSION = ("H264", "H265", "LOSSLESS")

ZED_USB_VENDOR_ID = "2b03"
USB3_MIN_SPEED_MBPS = 5000

# Resolution/fps combinations the SDK accepts per camera model.  Models that
# are not listed are treated permissively: the request is passed through and
# whatever the camera actually applied is verified after open().
ZED_MODEL_CAPABILITIES = {
    "ZED": {"HD2K": (15,), "HD1080": (30, 15), "HD720": (60, 30, 15), "VGA": (100, 60, 30, 15)},
    "ZEDM": {"HD2K": (15,), "HD1080": (30, 15), "HD720": (60, 30, 15), "VGA": (100, 60, 30, 15)},
    "ZED2": {"HD2K": (15,), "HD1080": (30, 15), "HD720": (60, 30, 15), "VGA": (100, 60, 30, 15)},
    "ZED2I": {"HD2K": (15,), "HD1080": (30, 15), "HD720": (60, 30, 15), "VGA": (100, 60, 30, 15)},
    "ZEDX": {"HD1200": (60, 30, 15), "HD1080": (60, 30, 15), "SVGA": (120, 60, 30, 15)},
    "ZEDXM": {"HD1200": (60, 30, 15), "HD1080": (60, 30, 15), "SVGA": (120, 60, 30, 15)},
}

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")


class ZedError(RuntimeError):
    """Base class for every ZED recorder failure."""


class ZedSdkUnavailable(ZedError):
    """Raised when ``pyzed`` cannot be imported in the running interpreter."""


class ZedDeviceNotFound(ZedError):
    """Raised when a requested serial number is not enumerated by the SDK."""


_SDK_OVERRIDE = None


def set_zed_sdk(module):
    """Install a stand-in for ``pyzed.sl``.

    Used by the unit tests (which run in ``flir_env``, where ``pyzed`` does
    not exist) and by anything that wants to drive the controller against a
    recorded SVO double.  Pass ``None`` to go back to the real SDK.
    """
    global _SDK_OVERRIDE
    _SDK_OVERRIDE = module


def load_zed_sdk():
    """Import ``pyzed.sl`` lazily, with an actionable error message.

    The rest of the repo runs in ``flir_env``, which has no ``pyzed``.  Only
    the ``zed`` conda env carries the ZED SDK Python bindings, so this module
    must stay importable (and unit-testable) everywhere and only demand the
    SDK at the moment a camera is actually opened.
    """
    if _SDK_OVERRIDE is not None:
        return _SDK_OVERRIDE
    try:
        import pyzed.sl as sl
    except Exception as exc:  # ImportError, or a broken libsl_zed .so
        raise ZedSdkUnavailable(
            "pyzed is not importable from {}.\n"
            "The ZED SDK Python bindings only exist in the 'zed' conda env:\n"
            "    /home/robot/miniconda3/envs/zed/bin/python\n"
            "Run the ZED recorder with that interpreter, or drive it out of "
            "process (see src/camera/server_daemon.py for the FLIR "
            "equivalent).\n"
            "Original error: {}".format(sys.executable, exc)
        ) from exc
    return sl


def _normalize_model(model):
    """``'ZED 2i'`` / ``'ZED-M'`` / ``MODEL.ZED2i`` -> ``'ZED2I'`` / ``'ZEDM'``."""
    return re.sub(r"[^A-Z0-9]", "", str(model).upper())


def zed_device_list():
    """Return the SDK's view of the attached ZEDs.

    Enumerating through the SDK is the only reliable way to identify a ZED:
    at the UVC layer both ZED 2i report the placeholder
    ``ID_SERIAL_SHORT=OV0001``, and ``/dev/video*`` numbering is not stable
    across reboots or replugs.
    """
    sl = load_zed_sdk()
    devices = []
    for device in sl.Camera.get_device_list():
        devices.append(
            {
                "id": int(getattr(device, "id", -1)),
                "serial": str(getattr(device, "serial_number", "")),
                "model": str(getattr(device, "camera_model", "")),
                "state": str(getattr(device, "camera_state", "")),
                "path": str(getattr(device, "path", "")),
            }
        )
    return devices


def scan_zed_usb():
    """Enumerate Stereolabs USB video interfaces from sysfs with link speeds.

    Used purely for diagnostics: the SDK silently omits any ZED that landed
    on a USB 2.0 port, and sysfs is the only place that says why.
    """
    found = []
    for device_dir in sorted(glob.glob("/sys/bus/usb/devices/*/")):
        vendor_file = os.path.join(device_dir, "idVendor")
        if not os.path.exists(vendor_file):
            continue
        try:
            with open(vendor_file) as handle:
                if handle.read().strip().lower() != ZED_USB_VENDOR_ID:
                    continue
            video_nodes = sorted(
                os.path.basename(node)
                for node in glob.glob(os.path.join(device_dir, "*", "video4linux", "video*"))
            )
            if not video_nodes:
                continue  # HID interface, not the camera's video interface
            with open(os.path.join(device_dir, "speed")) as handle:
                speed = int(float(handle.read().strip()))
            product = ""
            product_file = os.path.join(device_dir, "product")
            if os.path.exists(product_file):
                with open(product_file) as handle:
                    product = handle.read().strip()
        except (OSError, ValueError):
            continue
        found.append(
            {
                "usb_path": os.path.basename(device_dir.rstrip("/")),
                "product": product,
                "speed_mbps": speed,
                "video_nodes": video_nodes,
                "usb3": speed >= USB3_MIN_SPEED_MBPS,
            }
        )
    return found


def missing_serial_report(requested, devices):
    """Build the diagnostic for serials the SDK did not enumerate.

    Returns ``(missing, message)``.  ``message`` is empty when nothing is
    missing.
    """
    found = [device["serial"] for device in devices]
    missing = [serial for serial in requested if serial not in found]
    if not missing:
        return [], ""

    lines = [
        "ZED serial(s) not found by the SDK: {}".format(", ".join(missing)),
        "  requested : {}".format(", ".join(requested) if requested else "(none)"),
        "  SDK found : {}".format(
            ", ".join(
                "{} ({}, {})".format(d["serial"], d["model"], d["path"]) for d in devices
            )
            or "(no ZED enumerated at all)"
        ),
    ]

    usb = scan_zed_usb()
    slow = [entry for entry in usb if not entry["usb3"]]
    if slow:
        lines.append(
            "  A Stereolabs video interface is attached at USB 2.0 speed. The ZED "
            "SDK requires USB 3.0 (5000 Mb/s) and silently drops anything slower, "
            "so the camera never appears in sl.Camera.get_device_list():"
        )
        for entry in slow:
            lines.append(
                "    - {} at {} runs at {} Mb/s (nodes: {}) -> move it to a USB 3.x "
                "port / dedicated xHCI root hub".format(
                    entry["product"] or "ZED",
                    entry["usb_path"],
                    entry["speed_mbps"],
                    ", ".join(entry["video_nodes"]),
                )
            )
    else:
        lines.append(
            "  No Stereolabs video interface is attached at USB 2.0 speed either, so "
            "the camera is probably unplugged, powered down, or already opened by "
            "another process."
        )
    lines.append(
        "  Note: identify ZEDs by SDK serial, never by /dev/video* index -- both "
        "ZED 2i report the placeholder UVC serial OV0001 and node order is not "
        "stable."
    )
    return missing, "\n".join(lines)


def align_indices(reference_times, zed_times, max_delta=None):
    """Match every reference (FLIR) frame to the nearest free-running ZED frame.

    Args:
        reference_times: [F] host wall-clock seconds, one per triggered frame.
        zed_times: [N] host wall-clock seconds, one per ZED frame. Must be
            sorted ascending (which recorded ZED timestamps always are).
        max_delta: reject a match further away than this many seconds.
            ``1 / (2 * zed_fps)`` is the natural choice.

    Returns:
        ``(indices, deltas, valid)`` -- ``indices[i]`` indexes ``zed_times``,
        ``deltas[i] = zed_times[indices[i]] - reference_times[i]`` and
        ``valid[i]`` is False where the residual exceeds ``max_delta``.
    """
    reference_times = np.asarray(reference_times, dtype=np.float64)
    zed_times = np.asarray(zed_times, dtype=np.float64)
    if zed_times.size == 0:
        empty = np.zeros(reference_times.shape, dtype=np.int64)
        return empty, np.full(reference_times.shape, np.inf), np.zeros(reference_times.shape, dtype=bool)

    right = np.searchsorted(zed_times, reference_times)
    right = np.clip(right, 0, zed_times.size - 1)
    left = np.clip(right - 1, 0, zed_times.size - 1)

    take_left = np.abs(zed_times[left] - reference_times) <= np.abs(
        zed_times[right] - reference_times
    )
    indices = np.where(take_left, left, right).astype(np.int64)
    deltas = zed_times[indices] - reference_times
    if max_delta is None:
        valid = np.ones(reference_times.shape, dtype=bool)
    else:
        valid = np.abs(deltas) <= float(max_delta)
    return indices, deltas, valid


class ZedCameraConfig:
    """Per-camera recording configuration.

    ``resolution``/``fps``/``depth`` are per camera because a ZED Mini and a
    ZED 2i do not share a capability set (and a ZED X shares neither).
    """

    def __init__(
        self,
        serial,
        name=None,
        resolution="HD720",
        fps=30,
        depth=False,
        depth_mode="PERFORMANCE",
        record_svo=True,
        svo_compression=DEFAULT_SVO_COMPRESSION,
        svo_bitrate=0,
        preview_mp4=True,
        preview_scale=0.5,
        preview_codec="mp4v",
        preview_h264=False,
        preview_hz=10.0,
        save_depth=False,
        depth_stride=1,
        image_flip=False,
    ):
        self.serial = str(serial)
        self.name = str(name) if name is not None else self.serial
        self.resolution = str(resolution).upper()
        self.fps = int(fps)
        self.depth = bool(depth)
        self.depth_mode = str(depth_mode).upper()
        self.record_svo = bool(record_svo)
        if isinstance(svo_compression, str):
            svo_compression = (svo_compression,)
        self.svo_compression = tuple(str(mode).upper() for mode in svo_compression)
        if not self.svo_compression:
            raise ValueError("svo_compression must name at least one mode")
        self.svo_bitrate = int(svo_bitrate)
        self.preview_mp4 = bool(preview_mp4)
        self.preview_scale = float(preview_scale)
        self.preview_codec = str(preview_codec)
        self.preview_h264 = bool(preview_h264)
        self.preview_hz = float(preview_hz)
        self.save_depth = bool(save_depth)
        self.depth_stride = max(1, int(depth_stride))
        self.image_flip = bool(image_flip)

        if self.save_depth and not self.depth:
            raise ValueError(
                "save_depth=True requires depth=True for camera {}".format(self.name)
            )
        if not self.record_svo and not self.preview_mp4:
            raise ValueError(
                "camera {} would record nothing: enable record_svo or "
                "preview_mp4".format(self.name)
            )
        if not 0.0 < self.preview_scale <= 1.0:
            raise ValueError("preview_scale must be in (0, 1] for camera {}".format(self.name))

    def to_dict(self):
        return dict(self.__dict__)

    def __repr__(self):
        return "ZedCameraConfig(serial={!r}, name={!r}, {}@{}fps, depth={})".format(
            self.serial, self.name, self.resolution, self.fps, self.depth
        )


class _ZedCameraWorker:
    """One ZED, one daemon thread.

    The thread owns the camera for its whole life: it opens once, then grabs
    continuously.  ``arm()`` turns the free-running grab loop into a recording
    session, ``disarm()`` turns it back off.  Keeping the camera open between
    episodes avoids paying the ~1-2 s open cost on every ``CaptureSession``
    start and keeps ``get_data()`` live for the teleop preview.

    A failure here is contained: the thread flips into ``_dead_loop`` where it
    still answers arm/disarm so the controller never blocks on it, while the
    other cameras keep recording.
    """

    MAX_CONSECUTIVE_GRAB_FAILURES = 90  # ~3 s at 30 fps

    def __init__(self, config, open_timeout=20.0):
        self.config = config
        self.name = config.name
        self.serial = config.serial
        self.open_timeout = float(open_timeout)

        self.event = {
            "connected": Event(),
            "exit": Event(),
            "arm": Event(),
            "ready": Event(),
            "stopped": Event(),
            "error": Event(),
        }
        self.event["stopped"].set()

        self._sl = None
        self.camera = None
        self.runtime = None
        self._image_mat = None
        self._depth_mat = None

        self._lock = Lock()
        self._latest = None
        self.last_error = None
        self.last_traceback = None

        self.info = {}
        self.applied_resolution = (0, 0)
        self.applied_fps = float(config.fps)

        self.save_dir = None
        self._preview_writer = None
        self._preview_path = None
        self._preview_size = (0, 0)
        self._svo_path = None
        self._svo_enabled = False
        self._svo_compression = None
        self._unsafe_to_close = False

        self._total_frames = 0
        self._session_frames = 0
        self._svo_not_ingested = 0
        self._grab_failures = 0
        self._consecutive_failures = 0
        self._dropped_at_start = 0
        self._session_dropped = 0
        self._session_start_mono = 0.0
        self._session_duration = 0.0
        self._last_preview_mono = 0.0

        self._host_times = []
        self._sdk_times_ns = []
        self._monotonic_times = []

        self._last_stats = {}

        self.thread = Thread(target=self.run, daemon=True, name="zed-{}".format(self.name))
        self.thread.start()

    # ------------------------------------------------------------------ setup

    def _open(self):
        sl = load_zed_sdk()
        self._sl = sl

        init = sl.InitParameters()
        init.set_from_serial_number(int(self.serial))
        init.camera_resolution = self._resolution_enum(sl, self.config.resolution)
        init.camera_fps = self.config.fps
        init.depth_mode = (
            getattr(sl.DEPTH_MODE, self.config.depth_mode)
            if self.config.depth
            else sl.DEPTH_MODE.NONE
        )
        init.coordinate_units = sl.UNIT.METER
        if hasattr(sl, "FLIP_MODE"):
            init.camera_image_flip = (
                sl.FLIP_MODE.ON if self.config.image_flip else sl.FLIP_MODE.OFF
            )
        init.sdk_verbose = 0
        init.open_timeout_sec = self.open_timeout
        # Let grab() report a recoverable error instead of blocking forever
        # when a camera is yanked mid-episode.
        init.async_grab_camera_recovery = True

        self.camera = sl.Camera()
        status = self.camera.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise ZedError(
                "failed to open ZED {} ({}): {}".format(self.name, self.serial, status)
            )

        self.runtime = sl.RuntimeParameters()
        self.runtime.enable_depth = self.config.depth
        self._image_mat = sl.Mat()
        self._depth_mat = sl.Mat()

        self.info = self._camera_info()
        self.applied_resolution = tuple(self.info.get("resolution", (0, 0)))
        self.applied_fps = float(self.info.get("fps", self.config.fps))

        if self.applied_fps and abs(self.applied_fps - self.config.fps) > 0.5:
            print(
                "[ZedCamera {}] WARNING requested {} fps but the camera applied "
                "{} fps".format(self.name, self.config.fps, self.applied_fps)
            )
        print(
            "[ZedCamera {}] opened serial={} model={} {}x{} @{}fps depth={}".format(
                self.name,
                self.serial,
                self.info.get("model", "?"),
                self.applied_resolution[0],
                self.applied_resolution[1],
                self.applied_fps,
                self.config.depth,
            )
        )

    @staticmethod
    def _resolution_enum(sl, resolution):
        try:
            return getattr(sl.RESOLUTION, resolution)
        except AttributeError as exc:
            valid = [name for name in dir(sl.RESOLUTION) if name.isupper() and not name.startswith("_")]
            raise ZedError(
                "unknown ZED resolution {!r}; SDK offers {}".format(resolution, sorted(valid))
            ) from exc

    def _camera_info(self):
        info = {"serial": self.serial, "model": "", "firmware": 0, "resolution": (0, 0), "fps": 0.0}
        try:
            raw = self.camera.get_camera_information()
        except Exception:
            return info
        info["model"] = str(getattr(raw, "camera_model", ""))
        info["serial"] = str(getattr(raw, "serial_number", self.serial))
        config = getattr(raw, "camera_configuration", None)
        if config is None:
            return info
        info["firmware"] = int(getattr(config, "firmware_version", 0) or 0)
        info["fps"] = float(getattr(config, "fps", 0.0) or 0.0)
        resolution = getattr(config, "resolution", None)
        if resolution is not None:
            info["resolution"] = (int(resolution.width), int(resolution.height))
        calibration = getattr(config, "calibration_parameters", None)
        if calibration is not None:
            info["calibration"] = {
                "left": self._intrinsics(getattr(calibration, "left_cam", None)),
                "right": self._intrinsics(getattr(calibration, "right_cam", None)),
                # get_camera_baseline() answers in InitParameters.coordinate_units,
                # which _open sets to METER.
                "baseline_m": self._baseline(calibration),
            }
        return info

    @staticmethod
    def _intrinsics(cam):
        if cam is None:
            return None
        try:
            return {
                "fx": float(cam.fx),
                "fy": float(cam.fy),
                "cx": float(cam.cx),
                "cy": float(cam.cy),
                "disto": [float(value) for value in cam.disto],
                "image_size": [int(cam.image_size.width), int(cam.image_size.height)],
            }
        except Exception:
            return None

    @staticmethod
    def _baseline(calibration):
        try:
            return float(calibration.get_camera_baseline())
        except Exception:
            return None

    # ----------------------------------------------------------- thread entry

    def run(self):
        opened = False
        try:
            self._open()
            opened = True
        except BaseException as exc:
            self._fail(exc, "open")
        finally:
            self.event["connected"].set()

        if opened:
            self._capture_loop()
            self._close()

        self._dead_loop()

    def _capture_loop(self):
        recording = False
        while not self.event["exit"].is_set():
            try:
                if self.event["arm"].is_set() and not recording:
                    self._begin_session()
                    recording = True
                elif recording and not self.event["arm"].is_set():
                    self._end_session()
                    recording = False
                    self.event["stopped"].set()
                self._grab_once(recording)
            except BaseException as exc:
                self._fail(exc, "acquire")
                if recording:
                    try:
                        self._end_session()
                    except BaseException as inner:
                        print(
                            "[ZedCamera {}] failed to finalize the recording after an "
                            "error: {}".format(self.name, inner)
                        )
                    recording = False
                # Never leave the controller waiting on a camera that just died.
                self.event["ready"].set()
                self.event["stopped"].set()
                return

        if recording:
            try:
                self._end_session()
            except BaseException as exc:
                print("[ZedCamera {}] failed to finalize the recording: {}".format(self.name, exc))
            self.event["stopped"].set()

    def _dead_loop(self):
        """Keep answering arm/disarm after the camera is gone, so the rest of
        the rig can still start and stop episodes."""
        while not self.event["exit"].is_set():
            if self.event["arm"].is_set():
                self.event["ready"].set()
            else:
                self.event["stopped"].set()
            time.sleep(0.02)

    def _fail(self, exc, phase):
        self.last_error = "{}: {}".format(type(exc).__name__, exc)
        self.last_traceback = traceback.format_exc()
        self.event["error"].set()
        print("[ZedCamera {}] ERROR during {}: {}".format(self.name, phase, self.last_error))
        print(self.last_traceback)

    # -------------------------------------------------------------- recording

    def _enable_recording(self):
        """Turn on SVO recording, degrading through the compression fallbacks.

        The NVENC-backed modes can refuse to initialize when the ZED SDK and
        the NVIDIA driver disagree about the encoder API, and the SDK is not
        robust to that: closing a camera whose encoder failed to initialize
        segfaults the process, which would take the whole capture down.  So we
        try each mode in turn, and if every one fails we mark the camera as
        unsafe to close rather than crashing the episode.
        """
        sl = self._sl
        attempts = []
        for mode in self.config.svo_compression:
            try:
                compression = getattr(sl.SVO_COMPRESSION_MODE, mode)
            except AttributeError:
                attempts.append("{}: not offered by this SDK build".format(mode))
                continue

            params = sl.RecordingParameters()
            params.video_filename = self._svo_path
            params.compression_mode = compression
            params.target_framerate = self.config.fps
            if self.config.svo_bitrate:
                params.bitrate = self.config.svo_bitrate

            status = self.camera.enable_recording(params)
            if status == sl.ERROR_CODE.SUCCESS:
                self._svo_enabled = True
                self._svo_compression = mode
                if attempts:
                    print(
                        "[ZedCamera {}] WARNING fell back to SVO compression {} "
                        "after: {}".format(self.name, mode, "; ".join(attempts))
                    )
                return
            attempts.append("{}: {}".format(mode, status))

        self._unsafe_to_close = True
        raise ZedError(
            "could not start SVO recording for ZED {} -> {}; every compression "
            "mode was refused: {}. The camera will be left open rather than "
            "closed, because closing a ZED whose hardware encoder failed to "
            "initialize crashes the SDK.".format(
                self.name, self._svo_path, "; ".join(attempts)
            )
        )

    def _begin_session(self):
        os.makedirs(self.save_dir, exist_ok=True)

        # Cleared here, in the worker thread, as well as in arm(): that way a
        # late _end_session from the previous episode can never leave "stopped"
        # spuriously set for the episode that just started.
        self.event["stopped"].clear()

        self._host_times = []
        self._sdk_times_ns = []
        self._monotonic_times = []
        self._session_frames = 0
        self._svo_not_ingested = 0
        self._grab_failures = 0
        self._consecutive_failures = 0
        self._session_duration = 0.0
        self._session_dropped = 0
        self._dropped_at_start = self._dropped_count()
        self._svo_compression = None
        self._last_stats = {}

        try:
            if self.config.record_svo:
                self._svo_path = os.path.join(self.save_dir, "video.svo2")
                self._enable_recording()

            if self.config.preview_mp4:
                width = max(
                    2, int(self.applied_resolution[0] * self.config.preview_scale) // 2 * 2
                )
                height = max(
                    2, int(self.applied_resolution[1] * self.config.preview_scale) // 2 * 2
                )
                self._preview_size = (width, height)
                self._preview_path = os.path.join(self.save_dir, "preview.mp4")
                fourcc = cv2.VideoWriter_fourcc(*self.config.preview_codec)
                self._preview_writer = cv2.VideoWriter(
                    self._preview_path,
                    fourcc,
                    self.applied_fps or self.config.fps,
                    self._preview_size,
                )
                if not self._preview_writer.isOpened():
                    raise ZedError(
                        "failed to open the preview writer for ZED {} at {}".format(
                            self.name, self._preview_path
                        )
                    )

            if self.config.save_depth:
                os.makedirs(os.path.join(self.save_dir, "depth_mm"), exist_ok=True)
        except BaseException:
            # Half-armed is worse than not armed: release whatever did open so
            # the next episode starts from a clean slate.
            self._release_session_sinks()
            raise

        self._session_start_mono = time.monotonic()
        print("[ZedCamera {}] recording to {}".format(self.name, self.save_dir))

    def _release_session_sinks(self):
        """Tear down the SVO recorder and the preview writer. Idempotent."""
        if self._svo_enabled:
            try:
                self.camera.disable_recording()
            except Exception as exc:
                print("[ZedCamera {}] disable_recording raised: {}".format(self.name, exc))
            self._svo_enabled = False
        if self._preview_writer is not None:
            try:
                self._preview_writer.release()
            except Exception as exc:
                print("[ZedCamera {}] preview writer release raised: {}".format(self.name, exc))
            self._preview_writer = None

    def _end_session(self):
        self._session_duration = max(0.0, time.monotonic() - self._session_start_mono)
        self._session_dropped = max(0, self._dropped_count() - self._dropped_at_start)

        self._release_session_sinks()

        if self.save_dir is not None:
            self._flush_timestamps()
            stats = self.stats()
            with open(os.path.join(self.save_dir, "stats.json"), "w") as handle:
                json.dump(stats, handle, indent=2)
            if self.config.preview_mp4 and self.config.preview_h264 and self._preview_path:
                change_to_h264(self._preview_path, self._preview_path.replace(".mp4", "_h264.mp4"))

        print(
            "[ZedCamera {}] stopped: {} frames in {:.2f}s ({:.2f} fps achieved, "
            "{} dropped by the SDK)".format(
                self.name,
                self._session_frames,
                self._session_duration,
                self._session_frames / self._session_duration if self._session_duration else 0.0,
                self._session_dropped,
            )
        )

    def _flush_timestamps(self):
        np.save(
            os.path.join(self.save_dir, "timestamp.npy"),
            np.array(self._host_times, dtype=np.float64),
        )
        np.save(
            os.path.join(self.save_dir, "timestamp_sdk_ns.npy"),
            np.array(self._sdk_times_ns, dtype=np.int64),
        )
        np.save(
            os.path.join(self.save_dir, "timestamp_monotonic.npy"),
            np.array(self._monotonic_times, dtype=np.float64),
        )
        np.save(
            os.path.join(self.save_dir, "frame_index.npy"),
            np.arange(len(self._host_times), dtype=np.int64),
        )

    def _dropped_count(self):
        try:
            return int(self.camera.get_frame_dropped_count())
        except Exception:
            return 0

    def _grab_once(self, recording):
        sl = self._sl
        status = self.camera.grab(self.runtime)
        host_time = time.time()
        monotonic = time.monotonic()

        if status != sl.ERROR_CODE.SUCCESS:
            self._grab_failures += 1
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.MAX_CONSECUTIVE_GRAB_FAILURES:
                raise ZedError(
                    "ZED {} ({}) failed {} consecutive grabs, last status={}".format(
                        self.name, self.serial, self._consecutive_failures, status
                    )
                )
            time.sleep(0.005)
            return

        self._consecutive_failures = 0
        self._total_frames += 1
        sdk_ns = int(self.camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())

        # RecordingStatus.status reports whether *this* grab actually landed in
        # the SVO. The SDK recorder needs a frame or two to spin up and those
        # frames are simply absent from the file, so they must not get a
        # timestamp either -- otherwise every downstream index is off by the
        # warm-up count and the whole point of this module is lost.
        recorded = recording
        if recording and self._svo_enabled:
            recorded = bool(self.camera.get_recording_status().status)
            if not recorded:
                self._svo_not_ingested += 1

        if recorded:
            # Appended together and in this order so the four arrays stay 1:1
            # with the frames written into the SVO.
            self._host_times.append(host_time)
            self._sdk_times_ns.append(sdk_ns)
            self._monotonic_times.append(monotonic)
            self._session_frames += 1
            if self._session_frames % 15 == 0:
                self._session_dropped = max(0, self._dropped_count() - self._dropped_at_start)

        image = None
        depth = None
        want_image = recorded and self.config.preview_mp4
        preview_due = (
            self.config.preview_hz > 0
            and (monotonic - self._last_preview_mono) >= 1.0 / self.config.preview_hz
        )
        if want_image or preview_due:
            self.camera.retrieve_image(self._image_mat, sl.VIEW.LEFT)
            image = np.array(self._image_mat.get_data()[:, :, :3], copy=True)
            if self.config.depth and preview_due:
                self.camera.retrieve_measure(self._depth_mat, sl.MEASURE.DEPTH_U16_MM)
                depth = np.array(self._depth_mat.get_data(), copy=True)

        if want_image and self._preview_writer is not None and image is not None:
            self._preview_writer.write(cv2.resize(image, self._preview_size))

        if (
            recorded
            and self.config.save_depth
            and (self._session_frames - 1) % self.config.depth_stride == 0
        ):
            self.camera.retrieve_measure(self._depth_mat, sl.MEASURE.DEPTH_U16_MM)
            depth_mm = np.asarray(self._depth_mat.get_data())
            cv2.imwrite(
                os.path.join(
                    self.save_dir, "depth_mm", "{:06d}.png".format(self._session_frames - 1)
                ),
                depth_mm,
            )

        if image is not None or preview_due:
            with self._lock:
                self._latest = {
                    "frame_index": self._session_frames - 1 if recording else -1,
                    "total_frames": self._total_frames,
                    "timestamp": host_time,
                    "sdk_timestamp_ns": sdk_ns,
                    "monotonic": monotonic,
                    "image": image,
                    "depth_mm": depth,
                }
            if preview_due:
                self._last_preview_mono = monotonic

        if recorded and self._session_frames == 1:
            self.event["ready"].set()

    def _close(self):
        if self.camera is not None and self._unsafe_to_close:
            print(
                "[ZedCamera {}] NOT closing the SDK handle: the hardware encoder "
                "failed to initialize and sl.Camera.close() segfaults in that "
                "state. Restart the process to release the camera.".format(self.name)
            )
        elif self.camera is not None:
            try:
                self.camera.close()
            except Exception as exc:
                print("[ZedCamera {}] close() raised: {}".format(self.name, exc))
        self.camera = None

    # ------------------------------------------------------------ control API

    def arm(self, save_dir):
        self.save_dir = save_dir
        self.event["ready"].clear()
        self.event["stopped"].clear()
        self.event["arm"].set()

    def disarm(self):
        self.event["arm"].clear()

    def is_error(self):
        return self.event["error"].is_set()

    @property
    def frame_count(self):
        """Frames grabbed over the worker's whole life, recording or idle."""
        return self._total_frames

    def shutdown(self, timeout=5.0):
        self.event["exit"].set()
        self.thread.join(timeout=timeout)

    def state(self):
        if self.event["error"].is_set():
            return "ERROR"
        if self.event["exit"].is_set():
            return "STOPPED"
        if self.event["arm"].is_set():
            return "CAPTURING" if self.event["ready"].is_set() else "STARTING"
        if self.event["connected"].is_set():
            return "READY"
        return "CONNECTING"

    def get_data(self, include_image=True):
        with self._lock:
            latest = dict(self._latest) if self._latest is not None else {}
        if not include_image:
            latest.pop("image", None)
            latest.pop("depth_mm", None)
        latest.update(
            {
                "name": self.name,
                "serial": self.serial,
                "model": self.info.get("model", ""),
                "state": self.state(),
                "fps": self.applied_fps,
                "resolution": list(self.applied_resolution),
                "error": self.last_error,
            }
        )
        latest.setdefault("frame_index", -1)
        latest.setdefault("total_frames", self._total_frames)
        latest.setdefault("timestamp", None)
        latest.setdefault("sdk_timestamp_ns", None)
        return latest

    def latest_image(self):
        with self._lock:
            if self._latest is None:
                return None
            image = self._latest.get("image")
        return None if image is None else image.copy()

    def stats(self):
        duration = self._session_duration
        if duration <= 0.0 and self.event["arm"].is_set() and self._session_start_mono:
            duration = max(0.0, time.monotonic() - self._session_start_mono)
        achieved = self._session_frames / duration if duration > 0 else 0.0
        gap_drops = self._timestamp_gap_drops()
        stats = {
            "name": self.name,
            "serial": self.serial,
            "model": self.info.get("model", ""),
            "resolution": list(self.applied_resolution),
            "requested_fps": self.config.fps,
            "applied_fps": self.applied_fps,
            "frames": self._session_frames,
            "duration_s": round(duration, 4),
            "achieved_fps": round(achieved, 3),
            "sdk_dropped": self._session_dropped,
            "grab_failures": self._grab_failures,
            "svo_not_ingested": self._svo_not_ingested,
            "timestamp_gap_drops": gap_drops,
            "state": self.state(),
            "error": self.last_error,
            "svo_path": self._svo_path,
            "svo_compression": self._svo_compression,
            "preview_path": self._preview_path,
        }
        self._last_stats = stats
        return stats

    def _timestamp_gap_drops(self):
        """Frames the timestamps say are missing, independent of the SDK counter."""
        # stats() is called from the controller's thread while this worker may
        # still be appending. list() is a single atomic copy under the GIL;
        # handing the live list to numpy while it grows is not safe.
        snapshot = list(self._sdk_times_ns)
        if len(snapshot) < 3 or not self.applied_fps:
            return 0
        stamps = np.asarray(snapshot, dtype=np.float64) / 1e9
        deltas = np.diff(stamps)
        period = 1.0 / self.applied_fps
        return int(np.sum(np.maximum(0, np.round(deltas / period) - 1)))


class ZedController:
    """Multi-camera ZED recorder implementing the Paradex device contract.

    Contract: ``start(save_path)``, ``stop()``, ``end()``, ``get_data()``,
    ``is_error()``, plus ``validate(timeout)``, ``snapshot(path)`` and
    ``stats()``.  ``CaptureSession`` and the teleop rig manager drive it
    through exactly those methods.

    Cameras are always selected by SDK serial number.  Pass
    ``serials="auto"`` to explicitly opt into "record whatever is plugged in",
    or ``allow_missing=True`` to tolerate a subset of the requested serials.
    """

    def __init__(
        self,
        serials=None,
        configs=None,
        allow_missing=False,
        resolution="HD720",
        fps=30,
        depth=False,
        depth_mode="PERFORMANCE",
        record_svo=True,
        svo_compression=DEFAULT_SVO_COMPRESSION,
        preview_mp4=True,
        preview_scale=0.5,
        preview_hz=10.0,
        save_depth=False,
        open_timeout=20.0,
        start_timeout=20.0,
        stop_timeout=20.0,
    ):
        self.allow_missing = bool(allow_missing)
        self.open_timeout = float(open_timeout)
        self.start_timeout = float(start_timeout)
        self.stop_timeout = float(stop_timeout)

        self.save_path = None
        self._recording = False
        self._ended = False

        devices = zed_device_list()
        self.devices = devices
        device_by_serial = {device["serial"]: device for device in devices}

        if configs is not None:
            if serials is not None:
                raise ValueError("pass either serials or configs, not both")
            requested_configs = list(configs)
        else:
            if serials is None:
                raise ValueError(
                    "ZedController needs an explicit serial list. Pass "
                    "serials=[...] (recommended, e.g. "
                    "paradex.io.camera_system.zed_controller.DEFAULT_ZED_SERIALS) "
                    "or serials='auto' to opt into opening whatever is present."
                )
            if isinstance(serials, str) and serials.lower() == "auto":
                if not devices:
                    raise ZedDeviceNotFound(
                        "serials='auto' but the ZED SDK enumerated no cameras.\n"
                        + missing_serial_report([], devices)[1]
                    )
                serials = [device["serial"] for device in devices]
                print("[ZedController] auto mode selected serials: {}".format(", ".join(serials)))
            requested_configs = [
                ZedCameraConfig(
                    serial=serial,
                    resolution=resolution,
                    fps=fps,
                    depth=depth,
                    depth_mode=depth_mode,
                    record_svo=record_svo,
                    svo_compression=svo_compression,
                    preview_mp4=preview_mp4,
                    preview_scale=preview_scale,
                    preview_hz=preview_hz,
                    save_depth=save_depth,
                )
                for serial in serials
            ]

        requested_serials = [config.serial for config in requested_configs]
        self.requested_serials = list(requested_serials)
        self.missing_serials = []
        print(
            "[ZedController] requested serials: {}".format(", ".join(requested_serials))
        )
        print(
            "[ZedController] SDK reports {} device(s): {}".format(
                len(devices),
                ", ".join(
                    "{} ({}, {})".format(d["serial"], d["model"], d["path"]) for d in devices
                )
                or "(none)",
            )
        )

        missing, report = missing_serial_report(requested_serials, devices)
        self.missing_serials = list(missing)
        if missing:
            if not self.allow_missing:
                raise ZedDeviceNotFound(report)
            print("[ZedController] WARNING allow_missing=True, continuing without them:")
            print(report)
            requested_configs = [
                config for config in requested_configs if config.serial not in missing
            ]
        if not requested_configs:
            raise ZedDeviceNotFound(
                "no ZED camera left to record.\n" + (report or "no serials requested")
            )

        for config in requested_configs:
            self._check_capability(config, device_by_serial.get(config.serial))

        self.configs = requested_configs
        self.workers = [
            _ZedCameraWorker(config, open_timeout=self.open_timeout)
            for config in requested_configs
        ]

        failures = []
        for worker in self.workers:
            if not worker.event["connected"].wait(self.open_timeout):
                failures.append(
                    "{}: timed out opening after {}s".format(worker.name, self.open_timeout)
                )
            elif worker.is_error():
                failures.append("{}: {}".format(worker.name, worker.last_error))
        if failures and not self.allow_missing:
            self.end()
            raise ZedError("failed to open ZED camera(s):\n  " + "\n  ".join(failures))
        if failures:
            print("[ZedController] WARNING camera(s) failed to open:\n  " + "\n  ".join(failures))

        live = [worker.name for worker in self.workers if not worker.event["error"].is_set()]
        if not live:
            self.end()
            raise ZedError("no ZED camera opened successfully")
        print("[ZedController] ready: {}".format(", ".join(live)))

    @staticmethod
    def _check_capability(config, device):
        model = _normalize_model(device["model"]) if device else ""
        table = ZED_MODEL_CAPABILITIES.get(model)
        if table is None:
            return
        allowed_fps = table.get(config.resolution)
        if allowed_fps is None:
            raise ZedError(
                "{} ({}) does not support resolution {}; valid resolutions: {}".format(
                    config.name, device["model"], config.resolution, sorted(table)
                )
            )
        if config.fps not in allowed_fps:
            raise ZedError(
                "{} ({}) does not support {}@{}fps; valid fps for {}: {}".format(
                    config.name,
                    device["model"],
                    config.resolution,
                    config.fps,
                    config.resolution,
                    sorted(allowed_fps),
                )
            )

    @property
    def camera_names(self):
        return [worker.name for worker in self.workers]

    # ------------------------------------------------------- device contract

    def start(self, save_path):
        """Arm every camera and block until they are all producing frames."""
        if self._ended:
            raise ZedError("ZedController has been ended; construct a new one")
        if self._recording:
            raise ZedError("ZedController is already recording to {}".format(self.save_path))

        self.save_path = str(save_path)
        os.makedirs(self.save_path, exist_ok=True)

        for worker in self.workers:
            worker.arm(os.path.join(self.save_path, worker.name))
        self._recording = True

        deadline = time.monotonic() + self.start_timeout
        stalled = []
        for worker in self.workers:
            remaining = max(0.0, deadline - time.monotonic())
            if not worker.event["ready"].wait(remaining):
                stalled.append("{}: no frame within {}s".format(worker.name, self.start_timeout))

        failed = [
            "{}: {}".format(worker.name, worker.last_error)
            for worker in self.workers
            if worker.event["error"].is_set()
        ]
        problems = stalled + failed
        if problems and not self.allow_missing:
            self.stop()
            raise ZedError("ZED cameras failed to start:\n  " + "\n  ".join(problems))
        if problems:
            print("[ZedController] WARNING starting with degraded cameras:\n  " + "\n  ".join(problems))
            if len(problems) >= len(self.workers):
                self.stop()
                raise ZedError("no ZED camera started:\n  " + "\n  ".join(problems))

        self._write_metadata()
        print(
            "[ZedController] recording {} camera(s) to {}".format(
                len(self.workers), self.save_path
            )
        )

    def stop(self):
        """Finalize the SVO/preview/timestamps. Safe to call more than once."""
        if not self._recording:
            return
        self._recording = False

        for worker in self.workers:
            worker.disarm()

        deadline = time.monotonic() + self.stop_timeout
        for worker in self.workers:
            remaining = max(0.0, deadline - time.monotonic())
            if not worker.event["stopped"].wait(remaining):
                print(
                    "[ZedController] WARNING {} did not finish within {}s".format(
                        worker.name, self.stop_timeout
                    )
                )

        try:
            self._write_metadata()
        except Exception as exc:
            print("[ZedController] failed to write metadata.json: {}".format(exc))
        self.save_path = None
        print("[ZedController] stopped")

    def end(self):
        """Release every camera. Safe to call more than once, and safe when a
        camera vanished mid-run."""
        if self._ended:
            return
        try:
            self.stop()
        except Exception as exc:
            print("[ZedController] stop() during end() raised: {}".format(exc))
        for worker in getattr(self, "workers", []):
            try:
                worker.shutdown(timeout=self.stop_timeout)
            except Exception as exc:
                print("[ZedController] shutdown of {} raised: {}".format(worker.name, exc))
        self._ended = True
        print("[ZedController] ended")

    def get_data(self, include_image=True):
        """Latest frame + status per camera, keyed by camera name."""
        return {
            worker.name: worker.get_data(include_image=include_image)
            for worker in self.workers
        }

    def is_error(self):
        return any(worker.event["error"].is_set() for worker in self.workers)

    def get_errors(self):
        return {
            worker.name: (worker.last_error, worker.last_traceback)
            for worker in self.workers
            if worker.event["error"].is_set()
        }

    def validate(self, timeout=10.0):
        """Block until every live camera has advanced its frame counter.

        Mirrors ``RemoteCameraController.validate``: it is the caller's proof
        that the rig is genuinely streaming, not merely opened.
        """
        baseline = {worker.name: worker.frame_count for worker in self.workers}
        deadline = time.monotonic() + float(timeout)
        pending = [worker for worker in self.workers if not worker.is_error()]

        while pending and time.monotonic() < deadline:
            pending = [
                worker
                for worker in pending
                if worker.frame_count <= baseline[worker.name] and not worker.is_error()
            ]
            if pending:
                time.sleep(0.02)

        stalled = [worker.name for worker in pending]
        failed = [
            "{}: {}".format(worker.name, worker.last_error)
            for worker in self.workers
            if worker.event["error"].is_set()
        ]
        if stalled:
            failed.append("no new frame within {}s: {}".format(timeout, ", ".join(stalled)))
        if failed and not self.allow_missing:
            raise ZedError("ZED validation failed:\n  " + "\n  ".join(failed))
        if failed:
            print("[ZedController] WARNING validate: \n  " + "\n  ".join(failed))
        return {worker.name: worker.state() for worker in self.workers}

    def snapshot(self, save_path):
        """Write the newest left image of every camera as a PNG."""
        if save_path is None:
            raise ValueError("save_path is required for a ZED snapshot")
        save_path = str(save_path)
        single_file = save_path.lower().endswith(IMAGE_EXTENSIONS)
        if single_file and len(self.workers) != 1:
            raise ValueError(
                "snapshot() got a file path but manages {} cameras; pass a "
                "directory".format(len(self.workers))
            )

        directory = os.path.dirname(save_path) if single_file else save_path
        if directory:
            os.makedirs(directory, exist_ok=True)

        written = {}
        errors = []
        for worker in self.workers:
            image = worker.latest_image()
            if image is None:
                errors.append("{}: no frame available yet".format(worker.name))
                continue
            path = save_path if single_file else os.path.join(save_path, "{}.png".format(worker.name))
            if not cv2.imwrite(path, image):
                errors.append("{}: cv2.imwrite failed for {}".format(worker.name, path))
                continue
            written[worker.name] = path
        if errors and not written:
            raise ZedError("ZED snapshot failed:\n  " + "\n  ".join(errors))
        if errors:
            print("[ZedController] WARNING snapshot: \n  " + "\n  ".join(errors))
        return written

    def stats(self):
        """Per-camera achieved fps and dropped-frame counts."""
        return {worker.name: worker.stats() for worker in self.workers}

    # ------------------------------------------------------------- internals

    def _write_metadata(self):
        if self.save_path is None:
            return
        metadata = {
            "created": time.time(),
            "sdk_version": self._sdk_version(),
            "requested_serials": list(self.requested_serials),
            "recorded_serials": [config.serial for config in self.configs],
            "missing_serials": list(self.missing_serials),
            "enumerated_devices": self.devices,
            "cameras": {
                worker.name: {
                    "config": worker.config.to_dict(),
                    "info": worker.info,
                    "stats": worker.stats(),
                }
                for worker in self.workers
            },
            "timestamp_alignment": (
                "Align each camera's timestamp_sdk_ns.npy (nanoseconds, host "
                "epoch) against raw/timestamps/timestamp.npy with "
                "paradex.io.camera_system.zed_controller.align_indices; the "
                "ZEDs free-run and are not on the UTG trigger."
            ),
        }
        with open(os.path.join(self.save_path, "metadata.json"), "w") as handle:
            json.dump(metadata, handle, indent=2, default=str)

    @staticmethod
    def _sdk_version():
        try:
            return str(load_zed_sdk().Camera.get_sdk_version())
        except Exception:
            return "unknown"
