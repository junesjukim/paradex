"""Unit tests for the multi-camera ZED recorder.

These run in ``flir_env``, which has no ``pyzed``: every test drives
``ZedController`` through a plain fake stand-in for ``pyzed.sl`` installed
with ``set_zed_sdk``.  That is deliberate -- the ZED SDK bindings only exist
in the separate ``zed`` conda env, so the module has to stay importable and
testable without them.
"""

import inspect
import json
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from paradex.io.camera_system import zed_controller
from paradex.io.camera_system.zed_controller import (
    DEFAULT_ZED_SERIALS,
    ZedCameraConfig,
    ZedController,
    ZedDeviceNotFound,
    ZedError,
    ZedSdkUnavailable,
    align_indices,
    load_zed_sdk,
    missing_serial_report,
    set_zed_sdk,
)


# --------------------------------------------------------------------------
# A hand-written stand-in for pyzed.sl.  No mock library, matching repo style.
# --------------------------------------------------------------------------


class FakeEnumValue:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name

    __str__ = __repr__


class FakeEnumGroup:
    def __init__(self, *names):
        for name in names:
            setattr(self, name, FakeEnumValue(name))


class FakeDevice:
    def __init__(self, serial, model="ZED 2i", path="/dev/video0", id=0):
        self.serial_number = serial
        self.camera_model = model
        self.camera_state = "AVAILABLE"
        self.path = path
        self.id = id


class FakePlan:
    """How one fake camera should behave during a test."""

    def __init__(
        self,
        size=(160, 120),
        fps=30,
        grab_period=0.01,
        open_error=False,
        first_frame_delay=0.0,
        always_fail_grab=False,
        raise_after=None,
        reject_compression=(),
        svo_warmup_frames=0,
    ):
        self.size = size
        self.fps = fps
        self.grab_period = grab_period
        self.open_error = open_error
        self.first_frame_delay = first_frame_delay
        self.always_fail_grab = always_fail_grab
        self.raise_after = raise_after
        self.reject_compression = tuple(reject_compression)
        # The real SDK recorder omits its first frames from the SVO; those
        # grabs come back with RecordingStatus.status == False.
        self.svo_warmup_frames = svo_warmup_frames


class FakeTimestamp:
    def __init__(self, nanoseconds):
        self._nanoseconds = int(nanoseconds)

    def get_nanoseconds(self):
        return self._nanoseconds


class FakeMat:
    def __init__(self):
        self._data = None

    def get_data(self, *args, **kwargs):
        return self._data


class FakeResolution:
    def __init__(self, width, height):
        self.width = width
        self.height = height


class FakeCameraParameters:
    def __init__(self, width, height):
        self.fx = 700.0
        self.fy = 700.0
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.disto = [0.0] * 5
        self.image_size = FakeResolution(width, height)


class FakeCalibration:
    def __init__(self, width, height):
        self.left_cam = FakeCameraParameters(width, height)
        self.right_cam = FakeCameraParameters(width, height)

    def get_camera_baseline(self):
        return 120.0


class FakeCameraConfiguration:
    def __init__(self, width, height, fps):
        self.resolution = FakeResolution(width, height)
        self.fps = fps
        self.firmware_version = 1523
        self.calibration_parameters = FakeCalibration(width, height)


class FakeRecordingStatus:
    def __init__(self, status):
        self.status = status
        self.number_frames_ingested = 0
        self.number_frames_encoded = 0


class FakeCameraInformation:
    def __init__(self, serial, model, width, height, fps):
        self.serial_number = serial
        self.camera_model = model
        self.camera_configuration = FakeCameraConfiguration(width, height, fps)


def make_fake_sl(devices, plans=None):
    """Build a module-shaped stand-in for ``pyzed.sl``."""
    sdk = type("FakeSl", (), {})()
    sdk.devices = list(devices)
    sdk.plans = dict(plans or {})
    sdk.opened_serials = []
    sdk.closed_serials = []
    sdk.cameras = []

    sdk.ERROR_CODE = FakeEnumGroup("SUCCESS", "FAILURE", "CAMERA_NOT_DETECTED")
    sdk.RESOLUTION = FakeEnumGroup("AUTO", "HD2K", "HD1080", "HD720", "VGA", "SVGA", "HD1200")
    sdk.DEPTH_MODE = FakeEnumGroup("NONE", "PERFORMANCE", "QUALITY", "ULTRA", "NEURAL")
    sdk.UNIT = FakeEnumGroup("METER", "MILLIMETER")
    sdk.SVO_COMPRESSION_MODE = FakeEnumGroup("LOSSLESS", "H264", "H265")
    sdk.VIEW = FakeEnumGroup("LEFT", "RIGHT", "DEPTH")
    sdk.MEASURE = FakeEnumGroup("DEPTH", "DEPTH_U16_MM")
    sdk.TIME_REFERENCE = FakeEnumGroup("IMAGE", "CURRENT")
    sdk.Mat = FakeMat

    class FakeInitParameters:
        def __init__(self):
            self.serial = None
            self.camera_resolution = None
            self.camera_fps = 30
            self.depth_mode = None
            self.coordinate_units = None
            self.sdk_verbose = 0
            self.open_timeout_sec = 5.0
            self.async_grab_camera_recovery = False

        def set_from_serial_number(self, serial):
            self.serial = str(serial)

    class FakeRuntimeParameters:
        def __init__(self):
            self.enable_depth = True

    class FakeRecordingParameters:
        def __init__(self):
            self.video_filename = ""
            self.compression_mode = None
            self.target_framerate = 0
            self.bitrate = 0

    class FakeCamera:
        def __init__(self):
            self.serial = None
            self.plan = FakePlan()
            self.model = "ZED 2i"
            self.width = 0
            self.height = 0
            self.fps = 30
            self.frames = 0
            self.recording = False
            self.svo_handle = None
            self.svo_path = None
            self.closed = False
            self.compression_mode = None
            self.ingested_this_grab = False
            self.svo_frames_seen = 0
            self.svo_frames_written = 0
            sdk.cameras.append(self)

        @staticmethod
        def get_device_list():
            return list(sdk.devices)

        @staticmethod
        def get_sdk_version():
            return "fake-4.2.5"

        def open(self, init):
            self.serial = init.serial
            device = next((d for d in sdk.devices if d.serial_number == self.serial), None)
            if device is None:
                return sdk.ERROR_CODE.CAMERA_NOT_DETECTED
            self.plan = sdk.plans.get(self.serial, FakePlan())
            if self.plan.open_error:
                return sdk.ERROR_CODE.FAILURE
            self.model = device.camera_model
            self.width, self.height = self.plan.size
            self.fps = self.plan.fps
            sdk.opened_serials.append(self.serial)
            return sdk.ERROR_CODE.SUCCESS

        def close(self):
            self.closed = True
            sdk.closed_serials.append(self.serial)

        def get_camera_information(self):
            return FakeCameraInformation(
                self.serial, self.model, self.width, self.height, self.fps
            )

        def get_frame_dropped_count(self):
            return 0

        def get_current_fps(self):
            return float(self.fps)

        def grab(self, runtime):
            plan = self.plan
            if plan.grab_period:
                time.sleep(plan.grab_period)
            if plan.always_fail_grab:
                return sdk.ERROR_CODE.FAILURE
            if plan.raise_after is not None and self.frames >= plan.raise_after:
                raise RuntimeError("fake ZED {} vanished mid-run".format(self.serial))
            if self.frames == 0 and plan.first_frame_delay:
                time.sleep(plan.first_frame_delay)
            self.frames += 1
            if self.recording and self.svo_handle is not None:
                self.ingested_this_grab = self.svo_frames_seen >= plan.svo_warmup_frames
                self.svo_frames_seen += 1
                if self.ingested_this_grab:
                    self.svo_handle.write(b"\x00" * 16)
                    self.svo_handle.flush()
                    self.svo_frames_written += 1
            return sdk.ERROR_CODE.SUCCESS

        def get_recording_status(self):
            return FakeRecordingStatus(self.ingested_this_grab)

        def get_timestamp(self, reference):
            return FakeTimestamp(time.time() * 1e9)

        def retrieve_image(self, mat, view=None, *args, **kwargs):
            frame = np.zeros((self.height, self.width, 4), dtype=np.uint8)
            frame[:, :, 0] = self.frames % 256
            frame[:, :, 1] = 128
            frame[:, :, 2] = 200
            frame[:, :, 3] = 255
            mat._data = frame
            return sdk.ERROR_CODE.SUCCESS

        def retrieve_measure(self, mat, measure=None, *args, **kwargs):
            mat._data = np.full((self.height, self.width), 1234, dtype=np.uint16)
            return sdk.ERROR_CODE.SUCCESS

        def enable_recording(self, params):
            if params.compression_mode.name in self.plan.reject_compression:
                return sdk.ERROR_CODE.FAILURE
            self.svo_path = params.video_filename
            self.svo_handle = open(self.svo_path, "wb")
            self.recording = True
            self.compression_mode = params.compression_mode.name
            self.ingested_this_grab = False
            self.svo_frames_seen = 0
            self.svo_frames_written = 0
            return sdk.ERROR_CODE.SUCCESS

        def disable_recording(self):
            self.recording = False
            self.ingested_this_grab = False
            if self.svo_handle is not None:
                self.svo_handle.close()
                self.svo_handle = None

    sdk.InitParameters = FakeInitParameters
    sdk.RuntimeParameters = FakeRuntimeParameters
    sdk.RecordingParameters = FakeRecordingParameters
    sdk.Camera = FakeCamera
    return sdk


ZED_MINI = "15200224"
ZED_2I_USB3 = "36150681"
ZED_2I_USB2 = "38895052"


def two_usb3_devices():
    return [
        FakeDevice(ZED_MINI, model="ZED-M", path="/dev/video0", id=0),
        FakeDevice(ZED_2I_USB3, model="ZED 2i", path="/dev/video2", id=1),
    ]


class ZedControllerTestCase(unittest.TestCase):
    """Shared plumbing: install the fake SDK and always tear the rig down."""

    def install_sdk(self, devices, plans=None):
        sdk = make_fake_sl(devices, plans)
        set_zed_sdk(sdk)
        self.addCleanup(set_zed_sdk, None)
        return sdk

    def make_controller(self, **kwargs):
        kwargs.setdefault("resolution", "VGA")
        kwargs.setdefault("fps", 30)
        kwargs.setdefault("preview_mp4", False)
        kwargs.setdefault("start_timeout", 5.0)
        kwargs.setdefault("stop_timeout", 5.0)
        kwargs.setdefault("open_timeout", 5.0)
        controller = ZedController(**kwargs)
        self.addCleanup(controller.end)
        return controller

    def tempdir(self):
        directory = tempfile.mkdtemp(prefix="zed-test-")
        return directory


class SdkAvailabilityTests(unittest.TestCase):
    def test_module_is_importable_without_pyzed(self):
        set_zed_sdk(None)
        with self.assertRaises(ZedSdkUnavailable) as ctx:
            load_zed_sdk()
        message = str(ctx.exception)
        self.assertIn("miniconda3/envs/zed/bin/python", message)
        self.assertIn("pyzed", message)

    def test_align_indices_matches_nearest_free_running_frame(self):
        reference = np.array([0.0, 0.1, 0.2, 0.3, 0.8, 5.0])
        zed = np.array([0.01, 0.09, 0.205, 0.9])
        indices, deltas, valid = align_indices(reference, zed, max_delta=0.02)
        # 0.3 is nearer 0.205 than 0.9; 0.8 is nearer 0.9; 5.0 clamps to the
        # last ZED frame but is rejected by max_delta.
        self.assertEqual(list(indices), [0, 1, 2, 2, 3, 3])
        self.assertTrue(np.allclose(deltas, [0.01, -0.01, 0.005, -0.095, 0.1, -4.1]))
        self.assertEqual(list(valid), [True, True, True, False, False, False])

    def test_align_indices_without_max_delta_accepts_every_match(self):
        indices, _deltas, valid = align_indices([0.0, 9.0], [1.0, 2.0])
        self.assertEqual(list(indices), [0, 1])
        self.assertTrue(valid.all())

    def test_align_indices_handles_empty_zed_stream(self):
        indices, deltas, valid = align_indices([0.0, 1.0], [], max_delta=0.1)
        self.assertEqual(list(indices), [0, 0])
        self.assertFalse(valid.any())
        self.assertTrue(np.isinf(deltas).all())

    def test_default_serials_cover_the_rig(self):
        self.assertEqual(set(DEFAULT_ZED_SERIALS), {ZED_MINI, ZED_2I_USB3, ZED_2I_USB2})


class SerialSelectionTests(ZedControllerTestCase):
    def test_opens_the_requested_serial_not_the_first_device(self):
        sdk = self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_2I_USB3])
        self.assertEqual(sdk.opened_serials, [ZED_2I_USB3])
        self.assertEqual(controller.camera_names, [ZED_2I_USB3])

    def test_opens_every_requested_serial(self):
        sdk = self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_2I_USB3, ZED_MINI])
        self.assertEqual(sorted(sdk.opened_serials), sorted([ZED_MINI, ZED_2I_USB3]))
        self.assertEqual(controller.camera_names, [ZED_2I_USB3, ZED_MINI])

    def test_missing_serial_names_the_missing_and_the_found(self):
        self.install_sdk(two_usb3_devices())
        with self.assertRaises(ZedDeviceNotFound) as ctx:
            ZedController(serials=list(DEFAULT_ZED_SERIALS), resolution="VGA", fps=30)
        message = str(ctx.exception)
        self.assertIn(ZED_2I_USB2, message)
        self.assertIn(ZED_MINI, message)
        self.assertIn(ZED_2I_USB3, message)
        self.assertIn("not found by the SDK", message)

    def test_missing_serial_reports_the_usb2_link(self):
        devices = [
            {"serial": ZED_MINI, "model": "ZED-M", "path": "/dev/video0"},
            {"serial": ZED_2I_USB3, "model": "ZED 2i", "path": "/dev/video2"},
        ]
        original_scan = zed_controller.scan_zed_usb
        zed_controller.scan_zed_usb = lambda: [
            {
                "usb_path": "1-3.2.1",
                "product": "ZED 2i",
                "speed_mbps": 480,
                "video_nodes": ["video4", "video5"],
                "usb3": False,
            }
        ]
        self.addCleanup(setattr, zed_controller, "scan_zed_usb", original_scan)

        missing, report = missing_serial_report(list(DEFAULT_ZED_SERIALS), devices)
        self.assertEqual(missing, [ZED_2I_USB2])
        self.assertIn("USB 2.0", report)
        self.assertIn("480 Mb/s", report)
        self.assertIn("1-3.2.1", report)
        self.assertIn("video4", report)

    def test_missing_serial_without_usb2_evidence_suggests_unplugged(self):
        original_scan = zed_controller.scan_zed_usb
        zed_controller.scan_zed_usb = lambda: []
        self.addCleanup(setattr, zed_controller, "scan_zed_usb", original_scan)
        _missing, report = missing_serial_report([ZED_2I_USB2], [])
        self.assertIn("unplugged", report)

    def test_allow_missing_records_the_cameras_that_are_present(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=list(DEFAULT_ZED_SERIALS), allow_missing=True
        )
        self.assertEqual(controller.camera_names, [ZED_MINI, ZED_2I_USB3])

    def test_open_everything_is_opt_in_not_the_default(self):
        self.install_sdk(two_usb3_devices())
        with self.assertRaises(ValueError) as ctx:
            ZedController(resolution="VGA", fps=30)
        self.assertIn("auto", str(ctx.exception))

        controller = self.make_controller(serials="auto")
        self.assertEqual(sorted(controller.camera_names), sorted([ZED_MINI, ZED_2I_USB3]))

    def test_capability_check_rejects_an_unsupported_rate(self):
        self.install_sdk(two_usb3_devices())
        with self.assertRaises(ZedError) as ctx:
            ZedController(serials=[ZED_MINI], resolution="HD2K", fps=30)
        message = str(ctx.exception)
        self.assertIn("HD2K", message)
        self.assertIn("15", message)

    def test_capability_check_rejects_an_unsupported_resolution(self):
        self.install_sdk(two_usb3_devices())
        with self.assertRaises(ZedError) as ctx:
            ZedController(serials=[ZED_2I_USB3], resolution="HD1200", fps=30)
        self.assertIn("does not support resolution HD1200", str(ctx.exception))

    def test_failed_open_is_reported_with_the_camera_name(self):
        self.install_sdk(
            two_usb3_devices(), plans={ZED_MINI: FakePlan(open_error=True)}
        )
        with self.assertRaises(ZedError) as ctx:
            ZedController(
                serials=[ZED_MINI, ZED_2I_USB3], resolution="VGA", fps=30, open_timeout=5.0
            )
        self.assertIn(ZED_MINI, str(ctx.exception))


class RecordingTests(ZedControllerTestCase):
    def test_start_blocks_until_every_camera_is_live(self):
        self.install_sdk(
            two_usb3_devices(),
            plans={
                ZED_MINI: FakePlan(first_frame_delay=0.4),
                ZED_2I_USB3: FakePlan(),
            },
        )
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        root = self.tempdir()

        began = time.monotonic()
        controller.start(root)
        elapsed = time.monotonic() - began
        try:
            self.assertGreaterEqual(elapsed, 0.4)
            for name, stats in controller.stats().items():
                self.assertGreaterEqual(stats["frames"], 1, name)
        finally:
            controller.stop()

    def test_start_fails_when_a_camera_never_produces_frames(self):
        self.install_sdk(
            two_usb3_devices(),
            plans={
                ZED_MINI: FakePlan(always_fail_grab=True, grab_period=0.0),
                ZED_2I_USB3: FakePlan(),
            },
        )
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        with self.assertRaises(ZedError) as ctx:
            controller.start(self.tempdir())
        self.assertIn(ZED_MINI, str(ctx.exception))
        self.assertTrue(controller.is_error())

    def test_timestamps_are_recorded_one_per_frame(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.35)
        controller.stop()

        stats = controller.stats()
        for name in controller.camera_names:
            directory = os.path.join(root, name)
            host = np.load(os.path.join(directory, "timestamp.npy"))
            sdk_ns = np.load(os.path.join(directory, "timestamp_sdk_ns.npy"))
            monotonic = np.load(os.path.join(directory, "timestamp_monotonic.npy"))
            index = np.load(os.path.join(directory, "frame_index.npy"))

            frames = stats[name]["frames"]
            self.assertGreater(frames, 1, name)
            self.assertEqual(len(host), frames, name)
            self.assertEqual(len(sdk_ns), frames, name)
            self.assertEqual(len(monotonic), frames, name)
            self.assertEqual(list(index), list(range(frames)), name)

            self.assertTrue(np.all(np.diff(host) > 0), name)
            self.assertTrue(np.all(np.diff(sdk_ns) > 0), name)
            self.assertTrue(np.all(np.diff(monotonic) > 0), name)
            self.assertEqual(sdk_ns.dtype, np.int64)
            # Same clock domain as the FLIR array's raw/timestamps/timestamp.npy.
            self.assertLess(abs(sdk_ns[0] / 1e9 - host[0]), 1.0, name)

    def test_frames_the_svo_recorder_skipped_get_no_timestamp(self):
        # The real SDK omits its first grabs from the SVO. If those frames
        # still got a timestamp every downstream index would be shifted.
        sdk = self.install_sdk(
            two_usb3_devices(),
            plans={ZED_2I_USB3: FakePlan(svo_warmup_frames=2)},
        )
        controller = self.make_controller(serials=[ZED_2I_USB3], preview_mp4=True)
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.3)
        controller.stop()

        camera = next(c for c in sdk.cameras if c.serial == ZED_2I_USB3)
        stats = controller.stats()[ZED_2I_USB3]
        stamps = np.load(os.path.join(root, ZED_2I_USB3, "timestamp.npy"))

        self.assertEqual(stats["svo_not_ingested"], 2)
        self.assertEqual(stats["frames"], camera.svo_frames_written)
        self.assertEqual(len(stamps), camera.svo_frames_written)
        self.assertEqual(camera.svo_frames_seen, camera.svo_frames_written + 2)

        capture = cv2.VideoCapture(os.path.join(root, ZED_2I_USB3, "preview.mp4"))
        try:
            self.assertEqual(
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), camera.svo_frames_written
            )
        finally:
            capture.release()

    def test_svo_and_metadata_are_written(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_2I_USB3])
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.2)
        controller.stop()

        svo = os.path.join(root, ZED_2I_USB3, "video.svo2")
        self.assertTrue(os.path.exists(svo))
        self.assertGreater(os.path.getsize(svo), 0)

        with open(os.path.join(root, "metadata.json")) as handle:
            metadata = json.load(handle)
        self.assertEqual(metadata["requested_serials"], [ZED_2I_USB3])
        self.assertEqual(metadata["recorded_serials"], [ZED_2I_USB3])
        self.assertEqual(metadata["missing_serials"], [])
        camera = metadata["cameras"][ZED_2I_USB3]
        self.assertEqual(camera["config"]["serial"], ZED_2I_USB3)
        self.assertEqual(camera["info"]["resolution"], [160, 120])
        self.assertIn("baseline_m", camera["info"]["calibration"])
        self.assertIn("align_indices", metadata["timestamp_alignment"])

        with open(os.path.join(root, ZED_2I_USB3, "stats.json")) as handle:
            stats = json.load(handle)
        self.assertGreater(stats["frames"], 0)

    def test_metadata_records_the_serials_the_sdk_could_not_see(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=list(DEFAULT_ZED_SERIALS), allow_missing=True
        )
        root = self.tempdir()
        controller.start(root)
        time.sleep(0.1)
        controller.stop()

        with open(os.path.join(root, "metadata.json")) as handle:
            metadata = json.load(handle)
        self.assertEqual(metadata["requested_serials"], list(DEFAULT_ZED_SERIALS))
        self.assertEqual(metadata["recorded_serials"], [ZED_MINI, ZED_2I_USB3])
        self.assertEqual(metadata["missing_serials"], [ZED_2I_USB2])

    def test_preview_only_mode_records_without_an_svo(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_2I_USB3], record_svo=False, preview_mp4=True
        )
        root = self.tempdir()
        controller.start(root)
        time.sleep(0.2)
        controller.stop()

        directory = os.path.join(root, ZED_2I_USB3)
        self.assertFalse(os.path.exists(os.path.join(directory, "video.svo2")))
        frames = controller.stats()[ZED_2I_USB3]["frames"]
        self.assertGreater(frames, 0)
        self.assertEqual(len(np.load(os.path.join(directory, "timestamp.npy"))), frames)
        capture = cv2.VideoCapture(os.path.join(directory, "preview.mp4"))
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), frames)
        finally:
            capture.release()

    def test_recording_nothing_at_all_is_rejected(self):
        with self.assertRaises(ValueError):
            ZedCameraConfig(serial=ZED_MINI, record_svo=False, preview_mp4=False)

    def test_preview_mp4_decodes_with_the_frame_count(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_2I_USB3], preview_mp4=True, preview_scale=0.5
        )
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.25)
        controller.stop()

        preview = os.path.join(root, ZED_2I_USB3, "preview.mp4")
        self.assertTrue(os.path.exists(preview))
        capture = cv2.VideoCapture(preview)
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 80)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 60)
            self.assertEqual(
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                controller.stats()[ZED_2I_USB3]["frames"],
            )
        finally:
            capture.release()

    def test_metric_depth_is_saved_as_16bit_millimetres(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_2I_USB3], depth=True, save_depth=True
        )
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.2)
        controller.stop()

        depth_dir = os.path.join(root, ZED_2I_USB3, "depth_mm")
        frames = sorted(os.listdir(depth_dir))
        self.assertTrue(frames)
        depth = cv2.imread(os.path.join(depth_dir, frames[0]), cv2.IMREAD_UNCHANGED)
        self.assertEqual(depth.dtype, np.uint16)
        self.assertEqual(int(depth[0, 0]), 1234)

    def test_save_depth_without_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            ZedCameraConfig(serial=ZED_MINI, depth=False, save_depth=True)

    def test_svo_compression_degrades_when_the_encoder_refuses(self):
        # NVENC really does refuse to initialize on some SDK/driver pairs.
        self.install_sdk(
            two_usb3_devices(),
            plans={ZED_2I_USB3: FakePlan(reject_compression=("H264", "H265"))},
        )
        controller = self.make_controller(serials=[ZED_2I_USB3])
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.15)
        controller.stop()

        self.assertEqual(controller.stats()[ZED_2I_USB3]["svo_compression"], "LOSSLESS")
        self.assertTrue(os.path.exists(os.path.join(root, ZED_2I_USB3, "video.svo2")))

    def test_svo_failure_when_every_compression_mode_is_refused(self):
        self.install_sdk(
            two_usb3_devices(),
            plans={
                ZED_2I_USB3: FakePlan(reject_compression=("H264", "H265", "LOSSLESS"))
            },
        )
        controller = self.make_controller(serials=[ZED_2I_USB3])
        with self.assertRaises(ZedError) as ctx:
            controller.start(self.tempdir())
        message = str(ctx.exception)
        self.assertIn("H264", message)
        self.assertIn("LOSSLESS", message)

    def test_a_single_compression_mode_can_be_pinned(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_2I_USB3], svo_compression="LOSSLESS"
        )
        root = self.tempdir()
        controller.start(root)
        time.sleep(0.1)
        controller.stop()
        self.assertEqual(controller.stats()[ZED_2I_USB3]["svo_compression"], "LOSSLESS")

    def test_stats_report_fps_and_drops(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.3)
        controller.stop()

        for name, stats in controller.stats().items():
            self.assertEqual(stats["name"], name)
            self.assertGreater(stats["frames"], 0)
            self.assertGreater(stats["duration_s"], 0.0)
            self.assertGreater(stats["achieved_fps"], 0.0)
            self.assertEqual(stats["sdk_dropped"], 0)
            self.assertEqual(stats["grab_failures"], 0)
            self.assertIn("timestamp_gap_drops", stats)
            self.assertEqual(stats["resolution"], [160, 120])

    def test_get_data_exposes_the_latest_frame_and_status(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_MINI, ZED_2I_USB3], preview_mp4=True
        )
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.15)
        data = controller.get_data()
        light = controller.get_data(include_image=False)
        controller.stop()

        self.assertEqual(sorted(data), sorted(controller.camera_names))
        for name, entry in data.items():
            self.assertEqual(entry["state"], "CAPTURING")
            self.assertEqual(entry["serial"], name)
            self.assertIsNotNone(entry["timestamp"])
            self.assertIsNotNone(entry["sdk_timestamp_ns"])
            self.assertEqual(entry["image"].shape, (120, 160, 3))
            self.assertNotIn("image", light[name])

    def test_snapshot_writes_one_png_per_camera(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(
            serials=[ZED_MINI, ZED_2I_USB3], preview_mp4=True
        )
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.15)
        written = controller.snapshot(os.path.join(root, "snapshots"))
        controller.stop()

        self.assertEqual(sorted(written), sorted(controller.camera_names))
        for path in written.values():
            self.assertTrue(os.path.exists(path))
            image = cv2.imread(path)
            self.assertEqual(image.shape, (120, 160, 3))

    def test_validate_confirms_frames_keep_arriving(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        states = controller.validate(timeout=3.0)
        self.assertEqual(sorted(states), sorted(controller.camera_names))


class FaultToleranceTests(ZedControllerTestCase):
    def test_a_camera_dying_midrun_does_not_kill_the_others(self):
        self.install_sdk(
            two_usb3_devices(),
            plans={
                ZED_MINI: FakePlan(raise_after=3),
                ZED_2I_USB3: FakePlan(),
            },
        )
        controller = self.make_controller(
            serials=[ZED_MINI, ZED_2I_USB3], allow_missing=True
        )
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.4)
        survivor_before = controller.stats()[ZED_2I_USB3]["frames"]
        time.sleep(0.2)
        survivor_after = controller.stats()[ZED_2I_USB3]["frames"]
        controller.stop()

        self.assertTrue(controller.is_error())
        self.assertIn(ZED_MINI, controller.get_errors())
        self.assertGreater(survivor_after, survivor_before)

        # The dead camera still flushed whatever it captured before dying.
        dead_stamps = np.load(os.path.join(root, ZED_MINI, "timestamp.npy"))
        self.assertEqual(len(dead_stamps), controller.stats()[ZED_MINI]["frames"])

        # The survivor recorded a complete, self-consistent episode.
        alive_stamps = np.load(os.path.join(root, ZED_2I_USB3, "timestamp.npy"))
        self.assertEqual(len(alive_stamps), controller.stats()[ZED_2I_USB3]["frames"])
        self.assertGreater(len(alive_stamps), len(dead_stamps))

    def test_a_dead_camera_does_not_block_later_episodes(self):
        self.install_sdk(
            two_usb3_devices(),
            plans={ZED_MINI: FakePlan(raise_after=1), ZED_2I_USB3: FakePlan()},
        )
        controller = self.make_controller(
            serials=[ZED_MINI, ZED_2I_USB3], allow_missing=True
        )
        first = self.tempdir()
        controller.start(first)
        time.sleep(0.2)
        controller.stop()

        second = self.tempdir()
        controller.start(second)
        time.sleep(0.2)
        controller.stop()

        self.assertGreater(controller.stats()[ZED_2I_USB3]["frames"], 0)
        self.assertTrue(
            os.path.exists(os.path.join(second, ZED_2I_USB3, "timestamp.npy"))
        )

    def test_teardown_is_idempotent(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_MINI, ZED_2I_USB3])
        root = self.tempdir()

        controller.start(root)
        time.sleep(0.15)
        controller.stop()
        controller.stop()  # second stop is a no-op
        controller.end()
        controller.end()  # second end is a no-op

        self.assertEqual(sorted(set(controller.camera_names)), sorted(controller.camera_names))
        with self.assertRaises(ZedError):
            controller.start(self.tempdir())

    def test_end_without_start_is_safe(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_2I_USB3])
        controller.end()
        controller.end()

    def test_double_start_is_rejected(self):
        self.install_sdk(two_usb3_devices())
        controller = self.make_controller(serials=[ZED_2I_USB3])
        root = self.tempdir()
        controller.start(root)
        try:
            with self.assertRaises(ZedError):
                controller.start(self.tempdir())
        finally:
            controller.stop()


class DeviceContractTests(unittest.TestCase):
    """Unit 12's rig manager and CaptureSession drive us through these."""

    def test_contract_methods_exist_with_the_expected_signatures(self):
        expected = {
            "start": ["self", "save_path"],
            "stop": ["self"],
            "end": ["self"],
            "get_data": ["self", "include_image"],
            "is_error": ["self"],
            "validate": ["self", "timeout"],
            "snapshot": ["self", "save_path"],
            "stats": ["self"],
        }
        for name, parameters in expected.items():
            method = getattr(ZedController, name, None)
            self.assertTrue(callable(method), "ZedController.{} is missing".format(name))
            self.assertEqual(
                list(inspect.signature(method).parameters), parameters, name
            )

    def test_optional_arguments_have_defaults(self):
        self.assertEqual(
            inspect.signature(ZedController.validate).parameters["timeout"].default, 10.0
        )
        self.assertIs(
            inspect.signature(ZedController.get_data).parameters["include_image"].default,
            True,
        )


if __name__ == "__main__":
    unittest.main()
