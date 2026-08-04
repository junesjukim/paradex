"""Live smoke test for the multi-camera ZED recorder.

Must run under the ZED env, which is the only interpreter carrying pyzed:

    /home/robot/miniconda3/envs/zed/bin/python src/validate/camera_system/zed.py --seconds 5

It enumerates the attached ZEDs, reports any serial the SDK cannot see (a ZED
on a USB 2.0 port is silently dropped by the SDK), records for N seconds,
prints per-camera stats and then verifies on disk that the SVO replays, the
preview MP4 decodes, and the timestamp arrays are 1:1 with the frames and
monotonic at a sane interval.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from paradex.io.camera_system.zed_controller import (
    DEFAULT_ZED_SERIALS,
    ZedController,
    ZedDeviceNotFound,
    align_indices,
    load_zed_sdk,
    missing_serial_report,
    scan_zed_usb,
    zed_device_list,
)

parser = argparse.ArgumentParser(description="Live ZED multi-camera recorder validation")
parser.add_argument("--seconds", type=float, default=5.0, help="recording length")
parser.add_argument(
    "--serials",
    nargs="*",
    default=list(DEFAULT_ZED_SERIALS),
    help="ZED serial numbers to record (default: the rig's three cameras)",
)
parser.add_argument("--resolution", default="HD720", help="HD2K|HD1080|HD720|VGA")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--depth", action="store_true", help="enable the depth pipeline")
parser.add_argument("--save-depth", action="store_true", help="write 16-bit mm depth PNGs")
parser.add_argument("--no-preview", action="store_true", help="skip the left-eye MP4")
parser.add_argument(
    "--no-svo",
    action="store_true",
    help="preview MP4 only -- the cheap mode to fall back to while NVENC is broken",
)
parser.add_argument("--preview-scale", type=float, default=0.5)
parser.add_argument(
    "--strict",
    action="store_true",
    help="fail instead of recording the subset of serials the SDK can see",
)
parser.add_argument(
    "--save-path",
    default=os.path.join("/tmp", "zed_validate"),
    help="where to write the recording",
)
parser.add_argument("--extract-png", action="store_true", default=True)
args = parser.parse_args()


def section(title):
    print("")
    print("=" * 72)
    print("[validate/zed] {}".format(title))
    print("=" * 72)


def enumerate_hardware(serials):
    section("enumeration")
    sl = load_zed_sdk()
    print("[validate/zed] ZED SDK version: {}".format(sl.Camera.get_sdk_version()))

    devices = zed_device_list()
    for device in devices:
        print(
            "[validate/zed]   id={} serial={} model={} state={} path={}".format(
                device["id"], device["serial"], device["model"], device["state"], device["path"]
            )
        )
    if not devices:
        print("[validate/zed]   (the SDK enumerated no ZED at all)")

    print("[validate/zed] Stereolabs USB video interfaces from sysfs:")
    for entry in scan_zed_usb():
        print(
            "[validate/zed]   {} {} at {} Mb/s ({}) nodes={}".format(
                entry["usb_path"],
                entry["product"],
                entry["speed_mbps"],
                "USB3 OK" if entry["usb3"] else "USB2 -- SDK WILL NOT SEE THIS CAMERA",
                ", ".join(entry["video_nodes"]),
            )
        )

    missing, report = missing_serial_report(serials, devices)
    if missing:
        section("missing camera diagnostic")
        print(report)
    return devices, missing


def verify_svo(path, expected_frames, expected_resolution):
    """Replay the SVO with the SDK and check the frame count and resolution."""
    sl = load_zed_sdk()
    init = sl.InitParameters()
    init.set_from_svo_file(path)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.sdk_verbose = 0

    camera = sl.Camera()
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        return False, "could not reopen {}: {}".format(path, status), None

    try:
        declared = int(camera.get_svo_number_of_frames())
        info = camera.get_camera_information().camera_configuration
        resolution = (int(info.resolution.width), int(info.resolution.height))

        mat = sl.Mat()
        decoded = 0
        first_frame = None
        while camera.grab() == sl.ERROR_CODE.SUCCESS:
            if first_frame is None:
                camera.retrieve_image(mat, sl.VIEW.LEFT)
                first_frame = np.array(mat.get_data()[:, :, :3], copy=True)
            decoded += 1
            if decoded > expected_frames + 50:
                break
    finally:
        camera.close()

    problems = []
    if resolution != tuple(expected_resolution):
        problems.append(
            "resolution {} != recorded {}".format(resolution, tuple(expected_resolution))
        )
    if declared != expected_frames:
        problems.append("SVO header says {} frames, recorder counted {}".format(declared, expected_frames))
    if decoded != expected_frames:
        problems.append("replayed {} frames, recorder counted {}".format(decoded, expected_frames))
    message = "{} frames at {}x{}".format(decoded, resolution[0], resolution[1])
    return not problems, "; ".join(problems) or message, first_frame


def verify_preview(path, expected_frames):
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return False, "cv2 could not open {}".format(path)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        return False, "no decodable frame in {}".format(path)
    if count != expected_frames:
        return False, "decoded {} frames, recorder counted {}".format(count, expected_frames)
    return True, "{} frames at {}x{}".format(count, width, height)


def verify_timestamps(directory, expected_frames, fps):
    host = np.load(os.path.join(directory, "timestamp.npy"))
    sdk_ns = np.load(os.path.join(directory, "timestamp_sdk_ns.npy"))
    monotonic = np.load(os.path.join(directory, "timestamp_monotonic.npy"))
    index = np.load(os.path.join(directory, "frame_index.npy"))

    problems = []
    for name, array in (
        ("timestamp.npy", host),
        ("timestamp_sdk_ns.npy", sdk_ns),
        ("timestamp_monotonic.npy", monotonic),
        ("frame_index.npy", index),
    ):
        if len(array) != expected_frames:
            problems.append("{} has {} entries, expected {}".format(name, len(array), expected_frames))

    if len(sdk_ns) > 1:
        sdk_s = sdk_ns.astype(np.float64) / 1e9
        deltas = np.diff(sdk_s)
        if np.any(deltas <= 0):
            problems.append("SDK timestamps are not strictly monotonic")
        if np.any(np.diff(host) <= 0):
            problems.append("host timestamps are not strictly monotonic")
        period = 1.0 / fps
        median = float(np.median(deltas))
        if abs(median - period) > 0.25 * period:
            problems.append(
                "median SDK interval {:.4f}s is not near 1/{} = {:.4f}s".format(median, fps, period)
            )
        skew = float(np.median(host - sdk_s))
        summary = (
            "n={} median dt={:.4f}s (target {:.4f}s) jitter p95={:.4f}s "
            "host-SDK skew={:.4f}s span={:.3f}s".format(
                len(sdk_ns),
                median,
                period,
                float(np.percentile(np.abs(deltas - period), 95)),
                skew,
                float(sdk_s[-1] - sdk_s[0]),
            )
        )
    else:
        summary = "n={}".format(len(sdk_ns))
    return not problems, "; ".join(problems) or summary, sdk_ns


def main():
    serials = [str(serial) for serial in args.serials]
    _devices, missing = enumerate_hardware(serials)

    section("open")
    try:
        controller = ZedController(
            serials=serials,
            allow_missing=not args.strict,
            resolution=args.resolution,
            fps=args.fps,
            depth=args.depth or args.save_depth,
            save_depth=args.save_depth,
            record_svo=not args.no_svo,
            preview_mp4=not args.no_preview,
            preview_scale=args.preview_scale,
        )
    except ZedDeviceNotFound as exc:
        print("[validate/zed] FAILED to open the rig:")
        print(exc)
        return 1

    save_path = os.path.join(args.save_path, time.strftime("%Y%m%d_%H%M%S"))
    failures = []
    try:
        section("record {}s -> {}".format(args.seconds, save_path))
        began = time.monotonic()
        controller.start(save_path)
        print("[validate/zed] start() returned after {:.2f}s".format(time.monotonic() - began))
        controller.validate(timeout=5.0)

        time.sleep(args.seconds)

        live = controller.get_data()
        for name, entry in live.items():
            image = entry.get("image")
            print(
                "[validate/zed] get_data {}: state={} frame_index={} image={}".format(
                    name,
                    entry["state"],
                    entry["frame_index"],
                    None if image is None else image.shape,
                )
            )
        controller.snapshot(os.path.join(save_path, "snapshots"))
        controller.stop()

        section("stats")
        stats = controller.stats()
        print(json.dumps(stats, indent=2))
    finally:
        controller.end()

    section("verification")
    for name, entry in stats.items():
        directory = os.path.join(save_path, name)
        frames = entry["frames"]
        print("[validate/zed] {} ({}): {} frames".format(name, entry["model"], frames))

        ok, message, sdk_ns = verify_timestamps(directory, frames, entry["applied_fps"] or args.fps)
        print("[validate/zed]   timestamps : {} {}".format("OK " if ok else "FAIL", message))
        if not ok:
            failures.append("{}: timestamps {}".format(name, message))

        svo_path = os.path.join(directory, "video.svo2")
        if os.path.exists(svo_path):
            ok, message, first_frame = verify_svo(svo_path, frames, entry["resolution"])
            print(
                "[validate/zed]   svo2       : {} {} ({:.1f} MB)".format(
                    "OK " if ok else "FAIL", message, os.path.getsize(svo_path) / 1e6
                )
            )
            if not ok:
                failures.append("{}: svo {}".format(name, message))
            if args.extract_png and first_frame is not None:
                png = os.path.join(save_path, "{}_svo_frame0.png".format(name))
                cv2.imwrite(png, first_frame)
                print(
                    "[validate/zed]   frame0 png : {} mean={:.1f} min={} max={}".format(
                        png, first_frame.mean(), first_frame.min(), first_frame.max()
                    )
                )

        preview_path = os.path.join(directory, "preview.mp4")
        if os.path.exists(preview_path):
            ok, message = verify_preview(preview_path, frames)
            print("[validate/zed]   preview.mp4: {} {}".format("OK " if ok else "FAIL", message))
            if not ok:
                failures.append("{}: preview {}".format(name, message))

        depth_dir = os.path.join(directory, "depth_mm")
        if os.path.isdir(depth_dir):
            depth_files = sorted(os.listdir(depth_dir))
            depth = cv2.imread(os.path.join(depth_dir, depth_files[0]), cv2.IMREAD_UNCHANGED)
            finite = depth[depth > 0]
            print(
                "[validate/zed]   depth_mm   : {} frames, dtype={}, range {}..{} mm".format(
                    len(depth_files),
                    depth.dtype,
                    int(finite.min()) if finite.size else 0,
                    int(finite.max()) if finite.size else 0,
                )
            )

    section("cross-camera alignment")
    reference_name = list(stats)[0]
    reference = np.load(
        os.path.join(save_path, reference_name, "timestamp_sdk_ns.npy")
    ).astype(np.float64) / 1e9
    for name in stats:
        if name == reference_name:
            continue
        other = np.load(os.path.join(save_path, name, "timestamp_sdk_ns.npy")).astype(np.float64) / 1e9
        _idx, deltas, valid = align_indices(reference, other, max_delta=1.0 / (2 * args.fps))
        print(
            "[validate/zed] {} -> {}: {}/{} frames matched within {:.1f} ms, "
            "median |dt|={:.2f} ms".format(
                reference_name,
                name,
                int(valid.sum()),
                len(reference),
                1000.0 / (2 * args.fps),
                float(np.median(np.abs(deltas))) * 1000.0,
            )
        )

    section("result")
    if missing:
        print(
            "[validate/zed] SETUP ITEM: serial(s) {} were never enumerated by the "
            "SDK (see the diagnostic above).".format(", ".join(missing))
        )
    if failures:
        print("[validate/zed] FAILED:")
        for failure in failures:
            print("[validate/zed]   - {}".format(failure))
        return 1
    print("[validate/zed] PASS -- recording at {}".format(save_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
