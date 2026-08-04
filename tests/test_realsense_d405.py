"""Device-double exercise for the dual D405 wrist-camera recorder.

No RealSense hardware is attached to the development machine, so everything here
runs against ``FakePyrealsense2`` -- a stand-in for the ``pyrealsense2`` module
that emits synthetic BGR color and **16-bit metric depth** with exactly known
values.  Because the fake is injected at the module seam, the real
``PyrealsenseSDK`` / ``PyrealsenseDeviceHandle`` adapter code (the code that will
actually run on the NUC) is exercised end to end.

The headline assertion is :meth:`DepthArchiveTests.test_depth_round_trips_bit_exactly`
-- the legacy ``realsense_controller`` fails it by design, because it archives
depth as an 8-bit ``COLORMAP_JET`` MP4.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import socket as socketlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import zmq

from paradex.io.camera_system.realsense_d405 import (
    DEFAULT_COLOR_SIZE,
    PyrealsenseSDK,
    RealsenseD405Recorder,
    WristcamConfigError,
    WristcamError,
    WristcamRemoteController,
    WristcamSerialNotFoundError,
    WristcamStartupError,
    load_wristcam_calibration,
    load_wristcam_metadata,
    load_wristcam_serials,
    load_wristcam_timestamps,
    parse_serial_spec,
    read_depth_frames,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DAEMON_PATH = REPO_ROOT / "src" / "camera" / "wristcam_daemon.py"


def _load_daemon_module():
    spec = importlib.util.spec_from_file_location("paradex_wristcam_daemon_under_test", DAEMON_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wristcam_daemon = _load_daemon_module()


# ---------------------------------------------------------------------------
# synthetic frame content -- deterministic, recomputable from the frame number
# ---------------------------------------------------------------------------

DEPTH_ANCHOR = 12345
LEFT_SERIAL = "128422270001"
RIGHT_SERIAL = "128422270002"


def expected_depth(width, height, frame_number):
    """A depth ramp spanning the full uint16 range plus known anchor values.

    ``x * 257`` guarantees neighbouring columns differ by more than one 8-bit
    step, so any 8-bit archival path (the legacy colormapped MP4) is provably
    lossy here.
    """

    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    depth = ((xx * 257 + yy * 31 + frame_number * 1013) % 65536).astype(np.uint16)
    depth[:4, :4] = DEPTH_ANCHOR  # exact known value: 12345 units
    depth[-1, -1] = 65535  # saturated
    depth[0, -1] = 0  # invalid / no return
    return depth


def expected_color(width, height, frame_number, tag=""):
    """A color pattern that is obvious to a human: gradients + a moving block."""

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    image[:, :, 2] = np.uint8((frame_number * 8) % 256)
    block = max(4, height // 6)
    x0 = (frame_number * block) % max(1, width - block)
    image[0:block, x0 : x0 + block] = (255, 255, 255)
    if tag and width >= 96:
        cv2.putText(
            image,
            "{} #{}".format(tag, frame_number),
            (4, height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.3, width / 1200.0),
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return image


# ---------------------------------------------------------------------------
# the pyrealsense2 double
# ---------------------------------------------------------------------------


class _Namespace(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeIntrinsics(object):
    def __init__(self, width, height, serial, stream):
        self.width = width
        self.height = height
        self.fx = 430.0 + (1.0 if stream == "stream.depth" else 0.0)
        self.fy = 431.0 + (1.0 if stream == "stream.depth" else 0.0)
        self.ppx = width / 2.0 - 0.5
        self.ppy = height / 2.0 + 0.25
        self.model = "distortion.brown_conrady"
        self.coeffs = [0.001 * int(serial[-1]), -0.002, 0.0003, 0.0004, 0.005]


class FakeExtrinsics(object):
    def __init__(self, serial):
        # A deliberately non-identity rotation so a transposed/mangled reload is
        # visible in the test.
        self.rotation = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.translation = [0.0001 * int(serial[-1]), 0.0, 0.0]


class FakeFrame(object):
    def __init__(self, data, timestamp_ms, frame_number, domain):
        self._data = data
        self._timestamp_ms = timestamp_ms
        self._frame_number = frame_number
        self._domain = domain

    def __bool__(self):
        return True

    def get_data(self):
        return self._data

    def get_timestamp(self):
        return self._timestamp_ms

    def get_frame_number(self):
        return self._frame_number

    def get_frame_timestamp_domain(self):
        return self._domain


class FakeFrameSet(object):
    def __init__(self, color, depth):
        self._color = color
        self._depth = depth

    def get_color_frame(self):
        return self._color

    def get_depth_frame(self):
        return self._depth


class FakeD405(object):
    """One synthetic D405.  Frames are handed out only when the test releases them."""

    def __init__(self, serial, tag="cam", width=64, height=48, depth_scale=0.0001, fps=30):
        self.serial = serial
        self.tag = tag
        self.width = width
        self.height = height
        self.depth_scale = depth_scale
        self.fps = fps
        self.name = "Intel RealSense D405"
        self.firmware = "5.16.0.1"

        self.gate = threading.Semaphore(0)
        self.frame_number = 0
        self.timestamp_ms = 1000.0
        self.skip_next = 0
        self.raise_next = None
        self.open_error = None
        self.opened = 0
        self.closed = 0
        self.stopped = False

    # -- test controls -------------------------------------------------------

    def release(self, count=1):
        for _ in range(count):
            self.gate.release()

    def inject_gap(self, missing):
        """Simulate ``missing`` dropped frames by advancing the frame number."""

        self.skip_next = int(missing)

    def fail_next(self, exc):
        self.raise_next = exc

    # -- pipeline behaviour --------------------------------------------------

    def next_frames(self, timeout_ms):
        if not self.gate.acquire(timeout=max(0.0, timeout_ms / 1000.0)):
            return None
        if self.raise_next is not None:
            error, self.raise_next = self.raise_next, None
            raise error
        self.frame_number += 1 + self.skip_next
        self.timestamp_ms += (1 + self.skip_next) * (1000.0 / self.fps)
        self.skip_next = 0
        color = FakeFrame(
            expected_color(self.width, self.height, self.frame_number, self.tag),
            self.timestamp_ms,
            self.frame_number,
            "timestamp_domain.hardware_clock",
        )
        depth = FakeFrame(
            expected_depth(self.width, self.height, self.frame_number),
            self.timestamp_ms,
            self.frame_number,
            "timestamp_domain.hardware_clock",
        )
        return FakeFrameSet(color, depth)


class FakeDeviceProxy(object):
    def __init__(self, device, rs):
        self._device = device
        self._rs = rs

    def get_info(self, key):
        if key == "serial_number":
            return self._device.serial
        if key == "name":
            return self._device.name
        if key == "firmware_version":
            return self._device.firmware
        raise KeyError(key)

    def first_depth_sensor(self):
        return _Namespace(get_depth_scale=lambda: self._device.depth_scale)


class FakeStreamProfile(object):
    def __init__(self, device, stream):
        self._device = device
        self._stream = stream

    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return FakeIntrinsics(self._device.width, self._device.height, self._device.serial, self._stream)

    def get_extrinsics_to(self, _other):
        return FakeExtrinsics(self._device.serial)


class FakePipelineProfile(object):
    def __init__(self, device, rs):
        self._device = device
        self._rs = rs

    def get_device(self):
        return FakeDeviceProxy(self._device, self._rs)

    def get_stream(self, stream):
        return FakeStreamProfile(self._device, stream)


class FakeConfig(object):
    def __init__(self):
        self.serial = None
        self.streams = []

    def enable_device(self, serial):
        self.serial = serial

    def enable_stream(self, stream, width, height, fmt, fps):
        self.streams.append((stream, width, height, fmt, fps))


class FakePipeline(object):
    def __init__(self, rs):
        self._rs = rs
        self._device = None

    def start(self, config):
        device = self._rs.devices.get(config.serial)
        if device is None:
            raise RuntimeError("no device {}".format(config.serial))
        if device.open_error is not None:
            raise device.open_error
        expected_streams = {("stream.color", device.width, device.height, "format.bgr8", device.fps),
                            ("stream.depth", device.width, device.height, "format.z16", device.fps)}
        if set(config.streams) != expected_streams:
            raise RuntimeError(
                "unsupported profile combination {} for {}".format(config.streams, config.serial)
            )
        device.opened += 1
        device.stopped = False
        self._device = device
        return FakePipelineProfile(device, self._rs)

    def try_wait_for_frames(self, timeout_ms=5000):
        frames = self._device.next_frames(timeout_ms)
        if frames is None:
            return False, None
        return True, frames

    def stop(self):
        if self._device is not None:
            self._device.closed += 1
            self._device.stopped = True


class FakeAlign(object):
    def __init__(self, stream):
        self.stream = stream
        self.calls = 0

    def process(self, frames):
        self.calls += 1
        return frames


class FakePyrealsense2(object):
    """Stand-in for the ``pyrealsense2`` module."""

    def __init__(self, devices):
        self.devices = {device.serial: device for device in devices}
        self.stream = _Namespace(color="stream.color", depth="stream.depth")
        self.format = _Namespace(bgr8="format.bgr8", z16="format.z16", rgb8="format.rgb8")
        self.camera_info = _Namespace(
            serial_number="serial_number", name="name", firmware_version="firmware_version"
        )
        self.aligns = []

    def context(self):
        registry = self

        class _Ctx(object):
            def query_devices(self):
                return [FakeDeviceProxy(device, registry) for device in registry.devices.values()]

        return _Ctx()

    def pipeline(self):
        return FakePipeline(self)

    def config(self):
        return FakeConfig()

    def align(self, stream):
        aligner = FakeAlign(stream)
        self.aligns.append(aligner)
        return aligner


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_recorder(tmpdir=None, width=64, height=48, devices=None, **kwargs):
    devices = devices or [
        FakeD405(LEFT_SERIAL, tag="left", width=width, height=height),
        FakeD405(RIGHT_SERIAL, tag="right", width=width, height=height),
    ]
    rs = FakePyrealsense2(devices)
    options = dict(
        serials={"left": LEFT_SERIAL, "right": RIGHT_SERIAL},
        color_size=(width, height),
        depth_size=(width, height),
        fps=30,
        frame_timeout_ms=100,
        startup_timeout=5.0,
        join_timeout=3.0,
        sdk=PyrealsenseSDK(rs_module=rs),
    )
    options.update(kwargs)
    recorder = RealsenseD405Recorder(**options)
    return recorder, rs, {device.tag: device for device in devices}


def wait_for(predicate, timeout=10.0, interval=0.005):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def record_frames(recorder, devices, count, timeout=5.0):
    """Release ``count`` more frames on every device and wait until archived.

    The target is cumulative, so back-to-back calls cannot be satisfied by frames
    that were already on disk before the call.
    """

    targets = {
        role: camera.status()["session_frames"] + count for role, camera in recorder.cameras.items()
    }
    for device in devices.values():
        device.release(count)
    return wait_for(
        lambda: all(
            recorder.cameras[role].status()["session_frames"] >= target
            for role, target in targets.items()
        ),
        timeout=timeout,
    )


@contextlib.contextmanager
def feeding(devices, period=0.002):
    """Free-run the given fake cameras for the duration of the block.

    ``validate()`` waits for a frame that arrives *after* it captured its
    baseline, so releasing a single frame beforehand is racy -- the worker may
    already have consumed it. Real D405s keep delivering at 30 Hz; this makes the
    doubles behave the same way while the block runs.
    """

    stop = threading.Event()

    def pump(device):
        while not stop.is_set():
            device.release(1)
            time.sleep(period)

    threads = [threading.Thread(target=pump, args=(d,), daemon=True) for d in devices]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2.0)
        time.sleep(0.05)  # let the workers drain the outstanding permits
        for device in devices:
            while device.gate.acquire(blocking=False):
                pass


def free_port():
    sock = socketlib.socket(socketlib.AF_INET, socketlib.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


# ---------------------------------------------------------------------------
# serial / role configuration
# ---------------------------------------------------------------------------


class SerialConfigTests(unittest.TestCase):
    def test_parse_serial_spec(self):
        self.assertEqual(
            parse_serial_spec(" left=111 , right=222 "), {"left": "111", "right": "222"}
        )

    def test_explicit_map_wins_over_environment(self):
        os.environ["PARADEX_WRISTCAM_SERIALS"] = "left=999,right=888"
        try:
            self.assertEqual(
                load_wristcam_serials({"left": "111", "right": "222"}),
                {"left": "111", "right": "222"},
            )
            self.assertEqual(load_wristcam_serials(), {"left": "999", "right": "888"})
        finally:
            del os.environ["PARADEX_WRISTCAM_SERIALS"]

    def test_config_file_is_the_lowest_precedence_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "wristcam.json")
            with open(path, "w") as handle:
                json.dump({"serials": {"left": "aaa", "right": "bbb"}}, handle)
            self.assertEqual(
                load_wristcam_serials(config_path=path), {"left": "aaa", "right": "bbb"}
            )

    def test_unknown_role_is_rejected(self):
        with self.assertRaises(WristcamConfigError) as ctx:
            load_wristcam_serials({"middle": "111"})
        self.assertIn("middle", str(ctx.exception))

    def test_duplicate_serial_is_rejected(self):
        with self.assertRaises(WristcamConfigError):
            load_wristcam_serials({"left": "111", "right": "111"})

    def test_missing_configuration_is_actionable(self):
        with self.assertRaises(WristcamConfigError) as ctx:
            load_wristcam_serials(config_path="/nonexistent/wristcam.json")
        message = str(ctx.exception)
        self.assertIn("PARADEX_WRISTCAM_SERIALS", message)
        self.assertIn("rs-enumerate-devices", message)


# ---------------------------------------------------------------------------
# the archival format
# ---------------------------------------------------------------------------


class DepthArchiveTests(unittest.TestCase):
    def _round_trip(self, depth_format):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(depth_format=depth_format)
            for device in devices.values():
                device.release(1)  # readiness frame, not recorded
            try:
                recorder.open()
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 6))
                recorder.stop()
            finally:
                recorder.end()

            for role, device in devices.items():
                cam_dir = os.path.join(tmpdir, "wrist_{}".format(role))
                frames = read_depth_frames(cam_dir)
                numbers = load_wristcam_timestamps(cam_dir)["frame_numbers"]
                self.assertGreaterEqual(len(frames), 6)
                self.assertEqual(len(frames), len(numbers))
                for archived, frame_number in zip(frames, numbers):
                    reference = expected_depth(device.width, device.height, int(frame_number))
                    self.assertEqual(archived.dtype, np.uint16)
                    # Bit-exact: this is what the legacy colormapped MP4 destroys.
                    self.assertTrue(
                        np.array_equal(archived, reference),
                        "depth mismatch on {} frame {}".format(role, frame_number),
                    )
                    self.assertEqual(int(archived[0, 0]), DEPTH_ANCHOR)
                    self.assertEqual(int(archived[-1, -1]), 65535)

    def test_depth_round_trips_bit_exactly(self):
        self._round_trip("png16")

    def test_depth_round_trips_bit_exactly_as_npy(self):
        self._round_trip("npy")

    def test_colormapping_would_destroy_the_depth(self):
        """Guard rail: prove the reference ramp is not 8-bit representable."""

        depth = expected_depth(64, 48, 3)
        lossy = cv2.convertScaleAbs(depth, alpha=0.03)
        recovered = (lossy.astype(np.float64) / 0.03).astype(np.uint16)
        self.assertFalse(np.array_equal(recovered, depth))

    def test_metric_depth_scale_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 2))
                recorder.stop()
            finally:
                recorder.end()

            meta = load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))
            self.assertAlmostEqual(meta["depth_scale_m_per_unit"], 0.0001)
            self.assertIn("metres", meta["depth_units"])
            self.assertTrue(meta["depth"]["lossless"])
            self.assertEqual(meta["depth"]["dtype"], "uint16")

            frames = read_depth_frames(os.path.join(tmpdir, "wrist_left"))
            metres = frames[0].astype(np.float64) * meta["depth_scale_m_per_unit"]
            self.assertAlmostEqual(float(metres[0, 0]), DEPTH_ANCHOR * 0.0001, places=9)


class ColorArchiveTests(unittest.TestCase):
    def test_color_png_round_trips_bit_exactly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(color_format="png")
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 4))
                recorder.stop()
            finally:
                recorder.end()

            cam_dir = os.path.join(tmpdir, "wrist_left")
            numbers = load_wristcam_timestamps(cam_dir)["frame_numbers"]
            files = sorted(os.listdir(os.path.join(cam_dir, "color")))
            self.assertEqual(len(files), len(numbers))
            for name, frame_number in zip(files, numbers):
                image = cv2.imread(os.path.join(cam_dir, "color", name), cv2.IMREAD_UNCHANGED)
                reference = expected_color(64, 48, int(frame_number), "left")
                self.assertTrue(np.array_equal(image, reference))

    def test_color_mp4_is_written_and_readable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(color_format="mp4")
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 5))
                recorder.stop()
            finally:
                recorder.end()

            video = os.path.join(tmpdir, "wrist_left", "color.mp4")
            self.assertTrue(os.path.exists(video))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "wrist_left", "color_raw.mp4")))
            capture = cv2.VideoCapture(video)
            read = 0
            while True:
                ok, _frame = capture.read()
                if not ok:
                    break
                read += 1
            capture.release()
            self.assertGreaterEqual(read, 5)


# ---------------------------------------------------------------------------
# timestamps and drop detection
# ---------------------------------------------------------------------------


class TimestampTests(unittest.TestCase):
    def test_timestamps_are_one_per_frame_and_monotonic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 8))
                recorder.stop()
            finally:
                recorder.end()

            for role in ("left", "right"):
                cam_dir = os.path.join(tmpdir, "wrist_{}".format(role))
                stamps = load_wristcam_timestamps(cam_dir)
                count = len(stamps["frame_numbers"])
                self.assertGreaterEqual(count, 8)
                for name in (
                    "timestamps_sdk_ms",
                    "timestamps_host",
                    "timestamps_monotonic",
                    "depth_frame_numbers",
                ):
                    self.assertEqual(len(stamps[name]), count, name)
                self.assertTrue(np.all(np.diff(stamps["timestamps_sdk_ms"]) > 0))
                self.assertTrue(np.all(np.diff(stamps["timestamps_monotonic"]) >= 0))
                self.assertTrue(np.all(np.diff(stamps["timestamps_host"]) >= 0))
                self.assertTrue(np.all(np.diff(stamps["frame_numbers"]) > 0))
                # Host wall clock must be a real epoch time so the episode can be
                # aligned against the hardware-triggered FLIR array afterwards.
                self.assertGreater(stamps["timestamps_host"][0], 1_600_000_000.0)

                meta = load_wristcam_metadata(cam_dir)
                self.assertEqual(meta["frame_count"], count)
                self.assertEqual(meta["timestamp_domain"], "timestamp_domain.hardware_clock")
                self.assertIn("free-run", meta["timestamp_note"])

    def test_drops_are_detectable_from_the_frame_numbers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 3))
                devices["left"].inject_gap(4)  # four frames vanish on the bus
                self.assertTrue(record_frames(recorder, devices, 5))
                recorder.stop()
            finally:
                recorder.end()

            left = load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))
            right = load_wristcam_metadata(os.path.join(tmpdir, "wrist_right"))
            self.assertEqual(left["dropped_frames"], 4)
            self.assertEqual(right["dropped_frames"], 0)

            numbers = load_wristcam_timestamps(os.path.join(tmpdir, "wrist_left"))["frame_numbers"]
            self.assertIn(5, np.diff(numbers).tolist())

    def test_stats_reports_fps_and_drops_per_camera(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 2))
                # The gap has to fall *inside* the recorded span to count as a drop.
                devices["right"].inject_gap(2)
                self.assertTrue(record_frames(recorder, devices, 2))
                stats = recorder.stats()
                self.assertEqual(set(stats), {"left", "right"})
                self.assertEqual(stats["left"]["serial"], LEFT_SERIAL)
                self.assertEqual(stats["right"]["serial"], RIGHT_SERIAL)
                self.assertEqual(stats["right"]["session_dropped"], 2)
                self.assertEqual(stats["left"]["session_dropped"], 0)
                self.assertGreater(stats["left"]["session_fps"], 0.0)
                self.assertTrue(stats["left"]["recording"])
                recorder.stop()
                after = recorder.stats()
                self.assertFalse(after["left"]["recording"])
                self.assertGreaterEqual(after["left"]["last_session"]["frame_count"], 4)
            finally:
                recorder.end()


# ---------------------------------------------------------------------------
# dual-camera behaviour
# ---------------------------------------------------------------------------


class DualCameraTests(unittest.TestCase):
    def test_roles_are_assigned_by_serial_not_enumeration_order(self):
        # Deliberately register the right camera first so USB order != role order.
        devices = [
            FakeD405(RIGHT_SERIAL, tag="right"),
            FakeD405(LEFT_SERIAL, tag="left"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, by_tag = make_recorder(devices=devices)
            for device in devices:
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, by_tag, 2))
                recorder.stop()
            finally:
                recorder.end()

            left_meta = load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))
            right_meta = load_wristcam_metadata(os.path.join(tmpdir, "wrist_right"))
            self.assertEqual(left_meta["serial"], LEFT_SERIAL)
            self.assertEqual(right_meta["serial"], RIGHT_SERIAL)

            session = json.load(open(os.path.join(tmpdir, "wristcam_session.json")))
            self.assertEqual(session["roles"], {"left": LEFT_SERIAL, "right": RIGHT_SERIAL})
            self.assertEqual(set(session["cameras"]), {"left", "right"})

    def test_missing_serial_raises_a_named_error_listing_what_is_present(self):
        devices = [FakeD405(LEFT_SERIAL, tag="left")]  # the right camera is unplugged
        recorder, _rs, by_tag = make_recorder(devices=devices, startup_timeout=1.0)
        by_tag["left"].release(1)
        try:
            with self.assertRaises(WristcamStartupError) as ctx:
                recorder.open()
            message = str(ctx.exception)
            self.assertIn("right", message)
            self.assertIn(RIGHT_SERIAL, message)
            self.assertIn(LEFT_SERIAL, message)
            self.assertIn("rs-enumerate-devices", message)
        finally:
            recorder.end()

    def test_missing_serial_error_type_from_the_sdk_seam(self):
        rs = FakePyrealsense2([FakeD405(LEFT_SERIAL, tag="left")])
        sdk = PyrealsenseSDK(rs_module=rs)
        with self.assertRaises(WristcamSerialNotFoundError):
            sdk.open(RIGHT_SERIAL, (64, 48), (64, 48), 30)

    def test_start_blocks_until_both_cameras_are_live(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            devices["left"].release(1)
            delay = 0.35
            timer = threading.Timer(delay, devices["right"].release)
            timer.start()
            try:
                t0 = time.perf_counter()
                recorder.start(tmpdir)
                elapsed = time.perf_counter() - t0
                self.assertGreaterEqual(elapsed, delay * 0.8)
                self.assertTrue(recorder.cameras["left"].ready_event.is_set())
                self.assertTrue(recorder.cameras["right"].ready_event.is_set())
                self.assertTrue(record_frames(recorder, devices, 2))
                recorder.stop()
            finally:
                timer.cancel()
                recorder.end()

            for role in ("left", "right"):
                meta = load_wristcam_metadata(os.path.join(tmpdir, "wrist_{}".format(role)))
                self.assertGreaterEqual(meta["frame_count"], 2)

    def test_camera_that_never_delivers_a_frame_fails_the_barrier(self):
        recorder, _rs, devices = make_recorder(startup_timeout=0.4, frame_timeout_ms=50)
        devices["left"].release(1)  # right is never released
        try:
            with self.assertRaises(WristcamStartupError) as ctx:
                recorder.open()
            self.assertIn("right", str(ctx.exception))
        finally:
            recorder.end()

    def test_degraded_start_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(
                startup_timeout=0.4, frame_timeout_ms=50, require_all=False
            )
            devices["left"].release(1)
            try:
                recorder.open()
                self.assertTrue(recorder.is_error())
                recorder.start(tmpdir)
                devices["left"].release(3)
                self.assertTrue(
                    wait_for(lambda: recorder.cameras["left"].status()["session_frames"] >= 3)
                )
                recorder.stop()
            finally:
                recorder.end()
            self.assertGreaterEqual(
                load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))["frame_count"], 3
            )

    def test_one_camera_failing_mid_run_does_not_stop_the_other(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 3))
                self.assertFalse(recorder.is_error())

                devices["right"].fail_next(RuntimeError("Frame didn't arrive within 5000: USB reset"))
                devices["right"].release(1)
                self.assertTrue(wait_for(lambda: recorder.cameras["right"].error_event.is_set()))
                self.assertTrue(recorder.is_error())

                # The left camera keeps recording through its partner's death.
                devices["left"].release(5)
                self.assertTrue(
                    wait_for(lambda: recorder.cameras["left"].status()["session_frames"] >= 8)
                )
                stats = recorder.stop()
            finally:
                recorder.end()

            self.assertGreaterEqual(stats["left"]["frame_count"], 8)
            self.assertEqual(stats["right"]["frame_count"], 3)
            session = json.load(open(os.path.join(tmpdir, "wristcam_session.json")))
            self.assertIn("right", session["errors"])
            self.assertIn("USB reset", session["errors"]["right"])
            # The healthy camera's archive is complete and still bit exact.
            frames = read_depth_frames(os.path.join(tmpdir, "wrist_left"))
            numbers = load_wristcam_timestamps(os.path.join(tmpdir, "wrist_left"))["frame_numbers"]
            self.assertEqual(len(frames), len(numbers))
            self.assertTrue(np.array_equal(frames[0], expected_depth(64, 48, int(numbers[0]))))

    def test_a_camera_that_goes_silent_mid_run_is_flagged(self):
        """A USB brownout can stop delivery without raising; that must not pass."""

        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(frame_timeout_ms=50, stall_timeout=0.3)
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 2))
                self.assertFalse(recorder.is_error())
                # The right camera simply stops delivering. No exception is raised.
                with feeding([devices["left"]]):
                    self.assertTrue(
                        wait_for(lambda: recorder.cameras["right"].error_event.is_set(), timeout=5.0)
                    )
                    self.assertTrue(recorder.is_error())
                    self.assertIn("stopped delivering", recorder.cameras["right"].error_message)
                    self.assertFalse(recorder.cameras["left"].error_event.is_set())
                stats = recorder.stop()
            finally:
                recorder.end()
            self.assertGreaterEqual(stats["left"]["frame_count"], stats["right"]["frame_count"])

    def test_open_failure_on_one_camera_is_reported_by_role(self):
        recorder, _rs, devices = make_recorder(startup_timeout=1.0)
        devices["left"].release(1)
        devices["right"].open_error = RuntimeError("failed to set power state")
        try:
            with self.assertRaises(WristcamStartupError) as ctx:
                recorder.open()
            self.assertIn("power state", str(ctx.exception))
        finally:
            recorder.end()


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------


class LifecycleTests(unittest.TestCase):
    def test_prepare_arms_without_recording_and_activate_starts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.open()
                recorder.prepare(tmpdir)
                for device in devices.values():
                    device.release(2)
                # Frames delivered between prepare() and activate() are discarded.
                self.assertTrue(
                    wait_for(lambda: devices["left"].frame_number >= 3)
                )
                time.sleep(0.05)
                self.assertEqual(recorder.cameras["left"].status()["session_frames"], 0)

                recorder.activate()
                self.assertTrue(record_frames(recorder, devices, 3))
                recorder.stop()
            finally:
                recorder.end()
            self.assertGreaterEqual(
                load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))["frame_count"], 3
            )

    def test_teardown_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            recorder.start(tmpdir)
            self.assertTrue(record_frames(recorder, devices, 2))

            first = recorder.stop()
            self.assertGreaterEqual(first["left"]["frame_count"], 2)
            # Every later stop() is a no-op and must not truncate the archive.
            self.assertEqual(recorder.stop(), {})
            self.assertEqual(recorder.stop(), {})
            frame_count = load_wristcam_metadata(os.path.join(tmpdir, "wrist_left"))["frame_count"]
            self.assertEqual(frame_count, first["left"]["frame_count"])

            recorder.end()
            recorder.end()
            recorder.end()
            for device in devices.values():
                self.assertTrue(device.stopped)
                self.assertEqual(device.closed, 1)
            with self.assertRaises(WristcamError):
                recorder.open()

    def test_stop_without_start_is_a_no_op(self):
        recorder, _rs, _devices = make_recorder()
        try:
            self.assertEqual(recorder.stop(), {})
        finally:
            recorder.end()

    def test_abort_drops_the_episode_but_keeps_streaming(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 2))
                recorder.abort()
                self.assertFalse(os.path.exists(os.path.join(tmpdir, "wrist_left", "metadata.json")))
                # Still live: a second episode can start straight away.
                second = os.path.join(tmpdir, "episode2")
                recorder.start(second)
                self.assertTrue(record_frames(recorder, devices, 2))
                recorder.stop()
            finally:
                recorder.end()
            self.assertTrue(os.path.exists(os.path.join(second, "wrist_left", "metadata.json")))

    def test_validate_and_get_data_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.open()
                with feeding(devices.values()):
                    recorder.validate(timeout=3.0)

                data = recorder.get_data()
                self.assertEqual(set(data), {"left", "right"})
                self.assertEqual(data["left"]["serial"], LEFT_SERIAL)
                self.assertNotIn("color", data["left"])  # images are opt-in
                self.assertAlmostEqual(data["left"]["depth_scale_m_per_unit"], 0.0001)

                rich = recorder.get_data(include_images=True)
                self.assertEqual(rich["left"]["depth"].dtype, np.uint16)
                self.assertEqual(rich["left"]["color"].shape, (48, 64, 3))

                snapshot_dir = os.path.join(tmpdir, "snap")
                written = recorder.snapshot(snapshot_dir)
                self.assertEqual(set(written), {"left", "right"})
                depth = cv2.imread(written["left"]["depth"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(depth.dtype, np.uint16)
                self.assertEqual(int(depth[0, 0]), DEPTH_ANCHOR)
                meta = json.load(open(os.path.join(snapshot_dir, "wrist_left_meta.json")))
                self.assertEqual(meta["serial"], LEFT_SERIAL)
            finally:
                recorder.end()

    def test_validate_raises_when_a_camera_is_dead(self):
        recorder, _rs, devices = make_recorder()
        for device in devices.values():
            device.release(1)
        try:
            recorder.open()
            devices["right"].fail_next(RuntimeError("device disconnected"))
            devices["right"].release(1)
            self.assertTrue(wait_for(lambda: recorder.cameras["right"].error_event.is_set()))
            with feeding([devices["left"]]):  # the healthy camera is still streaming
                with self.assertRaises(WristcamError) as ctx:
                    recorder.validate(timeout=0.5)
            message = str(ctx.exception)
            self.assertIn("disconnected", message)
            self.assertIn("right", message)
        finally:
            recorder.end()

    def test_validate_rejects_a_stalled_but_open_camera(self):
        """A cached last frame must not be mistaken for a live stream."""

        recorder, _rs, devices = make_recorder()
        for device in devices.values():
            device.release(1)
        try:
            recorder.open()
            self.assertIsNotNone(recorder.cameras["right"].latest())  # has an old frame
            with feeding([devices["left"]]):  # only the left camera still delivers
                with self.assertRaises(WristcamError) as ctx:
                    recorder.validate(timeout=0.3)
            self.assertIn("no new frame", str(ctx.exception))
            self.assertIn("right", str(ctx.exception))
        finally:
            recorder.end()

    def test_second_prepare_discards_the_first_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder(color_format="png")
            for device in devices.values():
                device.release(1)
            try:
                first = os.path.join(tmpdir, "aborted")
                recorder.start(first)
                self.assertTrue(record_frames(recorder, devices, 2))
                # A re-prepare (e.g. the main PC retrying) must not leak writers
                # or silently keep appending to the previous episode.
                second = os.path.join(tmpdir, "real")
                recorder.prepare(second)
                self.assertEqual(recorder.cameras["left"].status()["session_frames"], 0)
                recorder.activate()
                self.assertTrue(record_frames(recorder, devices, 3))
                recorder.stop()
            finally:
                recorder.end()

            self.assertFalse(os.path.exists(os.path.join(first, "wrist_left", "metadata.json")))
            meta = load_wristcam_metadata(os.path.join(second, "wrist_left"))
            self.assertEqual(meta["frame_count"], 3)
            self.assertEqual(
                len(os.listdir(os.path.join(second, "wrist_left", "color"))), 3
            )

    def test_preview_jpeg_is_produced_but_never_archived(self):
        recorder, _rs, devices = make_recorder(width=128, height=96)
        for device in devices.values():
            device.release(1)
        try:
            recorder.open()
            jpeg = recorder.preview_jpeg("left")
            self.assertIsNotNone(jpeg)
            self.assertEqual(jpeg[:2], b"\xff\xd8")
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.ndim, 3)
            self.assertIsNone(recorder.preview_jpeg("middle"))
        finally:
            recorder.end()

    def test_align_option_is_wired_to_the_sdk(self):
        recorder, rs, devices = make_recorder(align_depth_to_color=True)
        for device in devices.values():
            device.release(1)
        try:
            recorder.open()
            self.assertEqual(len(rs.aligns), 2)
            self.assertTrue(all(aligner.calls >= 1 for aligner in rs.aligns))
            meta = recorder.cameras["left"].metadata()
            self.assertTrue(meta["align_depth_to_color"])
        finally:
            recorder.end()

    def test_rejects_unknown_archive_formats(self):
        with self.assertRaises(ValueError):
            make_recorder(depth_format="jet_mp4")
        with self.assertRaises(ValueError):
            make_recorder(color_format="gif")


# ---------------------------------------------------------------------------
# calibration persistence
# ---------------------------------------------------------------------------


class CalibrationPersistenceTests(unittest.TestCase):
    def test_intrinsics_and_extrinsics_are_persisted_and_reloadable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 2))
                recorder.stop()
            finally:
                recorder.end()

            cam_dir = os.path.join(tmpdir, "wrist_left")
            meta = load_wristcam_metadata(cam_dir)
            self.assertEqual(meta["intrinsics"]["color"]["width"], 64)
            self.assertEqual(meta["intrinsics"]["depth"]["height"], 48)
            self.assertEqual(len(meta["intrinsics"]["color"]["coeffs"]), 5)
            self.assertEqual(len(meta["extrinsics"]["depth_to_color"]["rotation"]), 9)
            self.assertEqual(len(meta["extrinsics"]["depth_to_color"]["translation"]), 3)

            calib = load_wristcam_calibration(cam_dir)
            self.assertEqual(calib["serial"], LEFT_SERIAL)
            self.assertEqual(calib["color"]["K"].shape, (3, 3))
            np.testing.assert_allclose(calib["color"]["K"][0, 0], 430.0)
            np.testing.assert_allclose(calib["depth"]["K"][0, 0], 431.0)
            np.testing.assert_allclose(calib["color"]["K"][0, 2], 31.5)
            self.assertEqual(calib["color"]["dist"].shape, (5,))
            self.assertEqual(calib["depth"]["size"], (64, 48))

            transform = calib["depth_to_color"]
            self.assertEqual(transform.shape, (4, 4))
            # librealsense returns column-major; the reload must transpose it.
            np.testing.assert_allclose(
                transform[:3, :3], np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            )
            np.testing.assert_allclose(transform[:3, 3], [0.0001, 0.0, 0.0])
            np.testing.assert_allclose(transform[3], [0.0, 0.0, 0.0, 1.0])
            self.assertAlmostEqual(calib["depth_scale_m_per_unit"], 0.0001)

    def test_device_identity_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            try:
                recorder.start(tmpdir)
                self.assertTrue(record_frames(recorder, devices, 1))
                recorder.stop()
            finally:
                recorder.end()
            meta = load_wristcam_metadata(os.path.join(tmpdir, "wrist_right"))
            self.assertEqual(meta["device"]["name"], "Intel RealSense D405")
            self.assertEqual(meta["device"]["firmware"], "5.16.0.1")
            self.assertEqual(meta["device"]["serial"], RIGHT_SERIAL)


# ---------------------------------------------------------------------------
# the SDK seam itself
# ---------------------------------------------------------------------------


class SDKSeamTests(unittest.TestCase):
    def test_lazy_import_error_is_actionable(self):
        sdk = PyrealsenseSDK()
        try:
            import pyrealsense2  # noqa: F401

            self.skipTest("pyrealsense2 is installed on this machine")
        except ImportError:
            pass
        from paradex.io.camera_system.realsense_d405 import WristcamSDKUnavailableError

        with self.assertRaises(WristcamSDKUnavailableError) as ctx:
            sdk.list_devices()
        message = str(ctx.exception)
        self.assertIn("pip install pyrealsense2", message)
        self.assertIn("docs/wristcam_nuc_deployment.md", message)

    def test_module_imports_without_pyrealsense2(self):
        self.assertNotIn("pyrealsense2", sys.modules)
        self.assertEqual(DEFAULT_COLOR_SIZE, (848, 480))

    def test_handle_copies_frame_buffers(self):
        """librealsense recycles frame memory; the adapter must copy, not wrap."""

        device = FakeD405(LEFT_SERIAL, tag="left")
        rs = FakePyrealsense2([device])
        handle = PyrealsenseSDK(rs_module=rs).open(LEFT_SERIAL, (64, 48), (64, 48), 30)
        try:
            device.release(1)
            bundle = handle.wait_for_frames(500)
            self.assertIsNotNone(bundle)
            reference = expected_depth(64, 48, 1).copy()
            self.assertTrue(np.array_equal(bundle.depth, reference))
            self.assertEqual(bundle.depth.dtype, np.uint16)
            self.assertEqual(bundle.color.dtype, np.uint8)
            self.assertEqual(bundle.frame_number, 1)
            self.assertEqual(bundle.depth_frame_number, 1)
            self.assertEqual(bundle.timestamp_domain, "timestamp_domain.hardware_clock")
            self.assertGreater(bundle.host_time, 1_600_000_000.0)
        finally:
            handle.close()

    def test_handle_returns_none_on_timeout(self):
        device = FakeD405(LEFT_SERIAL, tag="left")
        rs = FakePyrealsense2([device])
        handle = PyrealsenseSDK(rs_module=rs).open(LEFT_SERIAL, (64, 48), (64, 48), 30)
        try:
            self.assertIsNone(handle.wait_for_frames(30))
        finally:
            handle.close()

    def test_handle_close_is_idempotent(self):
        device = FakeD405(LEFT_SERIAL, tag="left")
        rs = FakePyrealsense2([device])
        handle = PyrealsenseSDK(rs_module=rs).open(LEFT_SERIAL, (64, 48), (64, 48), 30)
        handle.close()
        handle.close()
        self.assertEqual(device.closed, 1)

    def test_list_devices_reports_serials(self):
        rs = FakePyrealsense2([FakeD405(LEFT_SERIAL), FakeD405(RIGHT_SERIAL)])
        devices = PyrealsenseSDK(rs_module=rs).list_devices()
        self.assertEqual({entry["serial"] for entry in devices}, {LEFT_SERIAL, RIGHT_SERIAL})
        self.assertEqual(devices[0]["name"], "Intel RealSense D405")


# ---------------------------------------------------------------------------
# the NUC agent over real ZMQ sockets
# ---------------------------------------------------------------------------


class WristcamDaemonTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.ports = {
            "ping_port": free_port(),
            "monitor_port": free_port(),
            "command_port": free_port(),
            "preview_port": 0,
        }
        self.recorder, self.rs, self.devices = make_recorder()
        for device in self.devices.values():
            device.release(1)

        def factory():
            recorder, _rs, devices = make_recorder()
            for device in devices.values():
                device.release(1)
            self.reloaded = (recorder, devices)
            return recorder

        self.reloaded = None
        self.daemon = wristcam_daemon.WristcamServerDaemon(
            recorder=self.recorder,
            recorder_factory=factory,
            command_timeout_ms=2000,
            monitor_period=0.02,
            preview_fps=1000.0,
            **self.ports
        )
        self.addCleanup(self.daemon.close)

        self.ctx = zmq.Context()
        self.addCleanup(self.ctx.destroy, 0)
        self.command = self.ctx.socket(zmq.REQ)
        self.command.setsockopt(zmq.LINGER, 0)
        self.command.setsockopt(zmq.RCVTIMEO, 8000)
        self.command.setsockopt(zmq.SNDTIMEO, 8000)
        self.command.connect("tcp://127.0.0.1:{}".format(self.ports["command_port"]))

    def send(self, **command):
        command.setdefault("controller_name", "unit-test")
        self.command.send_json(command)
        return self.command.recv_json()

    def test_ping_pong(self):
        socket = self.ctx.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 4000)
        socket.setsockopt(zmq.SNDTIMEO, 4000)
        socket.connect("tcp://127.0.0.1:{}".format(self.ports["ping_port"]))
        try:
            socket.send_string("ping")
            self.assertEqual(socket.recv_string(), "pong")
        finally:
            socket.close(linger=0)

    def test_every_lifecycle_verb_round_trips(self):
        save_path = os.path.join(self.tmpdir.name, "episode")

        self.assertEqual(self.send(action="register")["status"], "ok")
        self.assertEqual(self.send(action="heartbeat")["status"], "ok")
        with feeding(self.devices.values()):
            self.assertEqual(self.send(action="validate", timeout=3.0)["status"], "ok")
        self.assertEqual(self.send(action="prepare", save_path=save_path)["status"], "ok")

        start = self.send(action="start", save_path=save_path)
        self.assertEqual(start["status"], "ok")
        self.assertEqual(start["msg"], "ready")
        self.assertEqual(set(start["info"]), {"left", "right"})

        self.assertTrue(record_frames(self.recorder, self.devices, 4))

        snap = self.send(action="snapshot", save_path=os.path.join(self.tmpdir.name, "snap"))
        self.assertEqual(snap["status"], "ok")
        self.assertTrue(os.path.exists(os.path.join(self.tmpdir.name, "snap", "wrist_left_depth.png")))

        status = self.send(action="status")
        self.assertEqual(status["status"], "ok")
        self.assertEqual(status["info"]["backend"], "realsense-d405")
        self.assertEqual(status["info"]["state"], "capturing")

        stop = self.send(action="stop")
        self.assertEqual(stop["status"], "ok")
        self.assertGreaterEqual(stop["info"]["left"]["frame_count"], 4)

        self.assertEqual(self.send(action="end")["status"], "ok")
        self.assertEqual(self.daemon.current_controller, None)

        # Archived depth survived the whole round trip through the daemon.
        cam_dir = os.path.join(save_path, "wrist_left")
        frames = read_depth_frames(cam_dir)
        numbers = load_wristcam_timestamps(cam_dir)["frame_numbers"]
        self.assertEqual(len(frames), len(numbers))
        self.assertTrue(np.array_equal(frames[0], expected_depth(64, 48, int(numbers[0]))))

    def test_abort_and_reload_verbs(self):
        save_path = os.path.join(self.tmpdir.name, "episode")
        self.assertEqual(self.send(action="register")["status"], "ok")
        self.assertEqual(self.send(action="prepare", save_path=save_path)["status"], "ok")
        self.assertEqual(self.send(action="start", save_path=save_path)["status"], "ok")
        self.assertTrue(record_frames(self.recorder, self.devices, 2))
        self.assertEqual(self.send(action="abort")["status"], "ok")
        self.assertFalse(os.path.exists(os.path.join(save_path, "wrist_left", "metadata.json")))

        self.assertEqual(self.send(action="reload")["status"], "ok")
        self.assertIsNotNone(self.reloaded)
        self.assertIsNot(self.daemon.recorder, self.recorder)
        self.assertEqual(self.send(action="heartbeat")["status"], "ok")

    def test_unknown_action_and_lock(self):
        self.assertEqual(self.send(action="prepare", save_path="/tmp/x")["status"], "error")
        self.assertEqual(self.send(action="register")["status"], "ok")
        self.assertEqual(self.send(action="nonsense")["status"], "error")
        response = self.send(action="start", controller_name="somebody-else")
        self.assertEqual(response["status"], "error")
        self.assertIn("locked by", response["msg"])

    def test_heartbeat_reports_a_dead_camera(self):
        self.assertEqual(self.send(action="register")["status"], "ok")
        self.devices["right"].fail_next(RuntimeError("USB reset"))
        self.devices["right"].release(1)
        self.assertTrue(wait_for(lambda: self.recorder.cameras["right"].error_event.is_set()))
        response = self.send(action="heartbeat")
        self.assertEqual(response["status"], "error")
        self.assertIn("USB reset", response["msg"])

    def test_monitor_publishes_status(self):
        socket = self.ctx.socket(zmq.SUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.setsockopt(zmq.RCVTIMEO, 5000)
        socket.connect("tcp://127.0.0.1:{}".format(self.ports["monitor_port"]))
        try:
            payload = socket.recv_json()
            self.assertEqual(payload["backend"], "realsense-d405")
            self.assertEqual(set(payload["cameras"]), {"left", "right"})
            self.assertEqual(payload["cameras"]["left"]["serial"], LEFT_SERIAL)
        finally:
            socket.close(linger=0)

    def test_http_preview_endpoints(self):
        from urllib.request import urlopen

        base = "http://127.0.0.1:{}".format(self.daemon.preview_port)
        with urlopen(base + "/cameras", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertEqual(payload["backend"], "realsense-d405")
        self.assertEqual(set(payload["cameras"]), {"left", "right"})

        with urlopen(base + "/preview/left", timeout=5) as response:
            jpeg = response.read()
            self.assertEqual(response.headers["Content-Type"], "image/jpeg")
        self.assertEqual(jpeg[:2], b"\xff\xd8")

        try:
            urlopen(base + "/preview/middle", timeout=5)
            self.fail("expected 404 for an unknown role")
        except Exception as exc:
            self.assertIn("404", str(exc))

    def test_remote_controller_drives_the_daemon(self):
        save_path = os.path.join(self.tmpdir.name, "remote_episode")
        controller = WristcamRemoteController(
            "unit11_test",
            host="127.0.0.1",
            command_port=self.ports["command_port"],
            ping_port=self.ports["ping_port"],
            timeout_ms=8000,
        )
        try:
            self.assertTrue(controller.ping())
            for device in self.devices.values():
                device.release(1)
            controller.validate(timeout=3.0)
            controller.start(save_path)
            self.assertTrue(record_frames(self.recorder, self.devices, 3))
            controller.snapshot(os.path.join(self.tmpdir.name, "remote_snap"))
            stats = controller.stop()
            self.assertGreaterEqual(stats["info"]["right"]["frame_count"], 3)
            self.assertEqual(controller.heartbeat()["status"], "ok")
            self.assertFalse(controller.is_error())
            self.assertIn("/preview/left", controller.preview_url("left"))
        finally:
            controller.end()
            controller.end()  # idempotent

        self.assertGreaterEqual(
            load_wristcam_metadata(os.path.join(save_path, "wrist_right"))["frame_count"], 3
        )

    def test_remote_controller_surfaces_failures(self):
        from paradex.io.camera_system.realsense_d405 import WristcamRemoteControllerError

        controller = WristcamRemoteController(
            "unit11_fail",
            host="127.0.0.1",
            command_port=self.ports["command_port"],
            ping_port=self.ports["ping_port"],
            timeout_ms=8000,
        )
        try:
            # A protocol-level failure comes back as a status, not an exception...
            response = controller.send_command({"action": "start"})  # bypasses prepare
            self.assertEqual(response["status"], "error")
            # ...but the checked wrapper raises and latches is_error().
            with self.assertRaises(WristcamRemoteControllerError):
                controller._request({"action": "bogus"})
            self.assertTrue(controller.is_error())
        finally:
            controller.end()

    def test_malformed_command_does_not_wedge_the_rep_socket(self):
        self.command.send(b"this is not json")
        response = json.loads(self.command.recv().decode("utf-8"))
        self.assertEqual(response["status"], "error")
        # The REP socket owes exactly one reply per request; the next one must work.
        self.assertEqual(self.send(action="status")["status"], "ok")

        self.command.send_json(["not", "an", "object"])
        response = self.command.recv_json()
        self.assertEqual(response["status"], "error")
        self.assertEqual(self.send(action="status")["status"], "ok")

    def test_daemon_close_is_idempotent(self):
        self.daemon.close()
        self.daemon.close()
        for device in self.devices.values():
            self.assertTrue(device.stopped)


class ControllerWatchdogTests(unittest.TestCase):
    """A long episode sends no commands, so the lock has to be kept warm."""

    def build(self, controller_timeout):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        ports = {
            "ping_port": free_port(),
            "monitor_port": free_port(),
            "command_port": free_port(),
            "preview_port": 0,
        }
        recorder, _rs, devices = make_recorder()
        for device in devices.values():
            device.release(1)
        daemon = wristcam_daemon.WristcamServerDaemon(
            recorder=recorder,
            recorder_factory=lambda: recorder,
            command_timeout_ms=100,
            controller_timeout=controller_timeout,
            monitor_period=0.05,
            **ports
        )
        self.addCleanup(daemon.close)
        return tmpdir, ports, recorder, devices, daemon

    def test_heartbeat_keeps_a_silent_episode_alive(self):
        tmpdir, ports, recorder, devices, daemon = self.build(controller_timeout=0.4)
        controller = WristcamRemoteController(
            "watchdog_ok",
            host="127.0.0.1",
            command_port=ports["command_port"],
            ping_port=ports["ping_port"],
            timeout_ms=5000,
            heartbeat_period=0.05,
        )
        try:
            save_path = os.path.join(tmpdir.name, "long_episode")
            controller.start(save_path)
            # Far longer than controller_timeout, with no foreground traffic at all.
            time.sleep(1.2)
            self.assertIsNotNone(daemon.current_controller)
            self.assertEqual(daemon.state, "capturing")
            self.assertTrue(record_frames(recorder, devices, 3))
            controller.stop()
        finally:
            controller.end()
        self.assertGreaterEqual(
            load_wristcam_metadata(os.path.join(save_path, "wrist_left"))["frame_count"], 3
        )

    def test_a_silent_controller_is_released_and_the_episode_flushed(self):
        tmpdir, ports, recorder, devices, daemon = self.build(controller_timeout=0.3)
        controller = WristcamRemoteController(
            "watchdog_dead",
            host="127.0.0.1",
            command_port=ports["command_port"],
            ping_port=ports["ping_port"],
            timeout_ms=5000,
            heartbeat_period=0,  # simulate a main PC that dies mid-episode
        )
        try:
            save_path = os.path.join(tmpdir.name, "orphaned_episode")
            controller.start(save_path)
            self.assertTrue(record_frames(recorder, devices, 2))
            self.assertTrue(
                wait_for(
                    lambda: daemon.current_controller is None and daemon.state == "idle",
                    timeout=5.0,
                )
            )
        finally:
            controller.end()
        # The frames recorded before the timeout are still readable.
        meta = load_wristcam_metadata(os.path.join(save_path, "wrist_left"))
        self.assertGreaterEqual(meta["frame_count"], 2)
        frames = read_depth_frames(os.path.join(save_path, "wrist_left"))
        numbers = load_wristcam_timestamps(os.path.join(save_path, "wrist_left"))["frame_numbers"]
        self.assertEqual(len(frames), meta["frame_count"])
        self.assertTrue(np.array_equal(frames[0], expected_depth(64, 48, int(numbers[0]))))

    def test_heartbeat_thread_surfaces_a_dead_camera(self):
        _tmpdir, ports, recorder, devices, _daemon = self.build(controller_timeout=10.0)
        controller = WristcamRemoteController(
            "watchdog_error",
            host="127.0.0.1",
            command_port=ports["command_port"],
            ping_port=ports["ping_port"],
            timeout_ms=5000,
            heartbeat_period=0.05,
        )
        try:
            self.assertFalse(controller.is_error())
            devices["right"].fail_next(RuntimeError("USB reset"))
            devices["right"].release(1)
            self.assertTrue(wait_for(controller.is_error, timeout=5.0))
        finally:
            controller.end()


if __name__ == "__main__":
    unittest.main()
