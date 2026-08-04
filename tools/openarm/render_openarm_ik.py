#!/usr/bin/env python3
"""Headless end-to-end exercise of the OpenArm DLS IK + arm controller.

Drives both wrists along a Cartesian trajectory (a circle plus a wrist-roll /
pitch sweep, so orientation tracking is exercised too) through
``OpenArmArmController`` with a :class:`MujocoBackend`, renders the result to an
MP4 and prints tracking statistics.

    export MUJOCO_GL=egl
    python tools/openarm/render_openarm_ik.py --render /tmp/u2.mp4 --stats

No ROS is involved: the controller talks to MuJoCo through the same
``RosBackend`` interface it uses for ``rclpy``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from threading import Event, Thread

import numpy as np

from paradex.io.robot_controller.openarm_arm_controller import (
    MujocoBackend,
    OpenArmArmController,
)
from paradex.robot.openarm.kinematics import (
    BIMANUAL_ARM_JOINT_NAMES,
    OpenArmKinematics,
    default_urdf_path,
    pose_error,
)

FFMPEG = "/usr/bin/ffmpeg"

#: A comfortable teleop start posture.  The documented ready pose parks joint5
#: exactly on its +-1.5708 limit, which leaves no room to roll the wrist in one
#: direction; this pose pulls joint5 and joint2 off their limits so the whole
#: demo circle stays inside the workspace.  Also used as the nullspace posture
#: target, which is what keeps the elbow parked.
DEMO_ARM_POSE = {
    "left": np.array([0.0, -0.6, 0.0, 1.6, 1.2, 0.0, 0.0], dtype=np.float64),
    "right": np.array([0.0, 0.6, 0.0, 1.6, -1.2, 0.0, 0.0], dtype=np.float64),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", default=None, help="OpenArm URDF (default: auto)")
    parser.add_argument("--render", default=None, help="output MP4 path")
    parser.add_argument("--stats", action="store_true", help="print tracking statistics")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds of motion")
    parser.add_argument("--fps", type=float, default=100.0, help="control rate (Hz)")
    parser.add_argument(
        "--leader-fps",
        type=float,
        default=50.0,
        help="rate at which Cartesian setpoints are pushed (emulates the teleop leader)",
    )
    parser.add_argument(
        "--start-pose",
        choices=("demo", "ready"),
        default="demo",
        help="'ready' parks joint5 on its limit; 'demo' backs it off (default)",
    )
    parser.add_argument("--video-fps", type=float, default=30.0, help="video frame rate")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--radius", type=float, default=0.10, help="circle radius (m)")
    parser.add_argument("--roll-amp", type=float, default=1.0, help="wrist roll amplitude (rad)")
    parser.add_argument("--pitch-amp", type=float, default=0.35, help="wrist pitch amplitude (rad)")
    parser.add_argument("--cycles", type=float, default=2.0, help="circles per run")
    parser.add_argument(
        "--tracking-alpha",
        type=float,
        default=0.5,
        help="MuJoCo first-order tracking lag (1.0 = perfect tracking)",
    )
    # Near-frontal by default: both arms stay visible and mirror symmetry is
    # obvious. A 3/4 view hides the far arm behind the torso.
    parser.add_argument("--camera-distance", type=float, default=1.75)
    parser.add_argument("--camera-azimuth", type=float, default=20.0)
    parser.add_argument("--camera-elevation", type=float, default=-12.0)
    parser.add_argument("--camera-height", type=float, default=0.62)
    return parser.parse_args()


def rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def trajectory(home: np.ndarray, phase: float, args: argparse.Namespace) -> np.ndarray:
    """Circle in the world XZ plane + a wrist roll/pitch sweep, anchored at ``home``."""
    target = home.copy()
    radius = args.radius
    target[0, 3] += radius * np.sin(phase)
    target[2, 3] += radius * (1.0 - np.cos(phase))
    target[1, 3] += 0.4 * radius * np.sin(0.5 * phase)
    # Rotate about the wrist's own axes so the sweep is frame-consistent for
    # both (mirrored) arms.
    target[:3, :3] = (
        home[:3, :3]
        @ rot_z(args.roll_amp * np.sin(phase))
        @ rot_x(args.pitch_amp * np.sin(2.0 * phase))
    )
    return target


class FfmpegWriter:
    """Pipe raw RGB frames into /usr/bin/ffmpeg (imageio-ffmpeg is not installed)."""

    def __init__(self, path: str, width: int, height: int, fps: float):
        command = [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps}",
            "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", path,
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        # ffmpeg may already be dead (broken pipe); reap it either way rather
        # than leaving a zombie or blocking forever on a wedged child.
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)


def main() -> int:
    args = parse_args()
    urdf_path = args.urdf or default_urdf_path()
    print(f"[render] urdf = {urdf_path}")

    backend = MujocoBackend(model_path=urdf_path, tracking_alpha=args.tracking_alpha)
    posture = None if args.start_pose == "ready" else DEMO_ARM_POSE
    controller = OpenArmArmController(
        side=None,
        backend=backend,
        urdf_path=urdf_path,
        fps=args.fps,
        record_fps=135.0,
        posture=posture,
    )
    # A private kinematics instance for the measurement thread so we never race
    # the controller on pinocchio's Data.
    kin = OpenArmKinematics(urdf_path=urdf_path)

    # Park at the start posture and let the (lagged) MuJoCo state settle.
    if args.start_pose == "ready":
        controller.reset()
    else:
        for side in ("left", "right"):
            controller.move(DEMO_ARM_POSE[side], side=side)
    time.sleep(1.5)

    home = {
        "left": controller.get_data(side="left")["position"].copy(),
        "right": controller.get_data(side="right")["position"].copy(),
    }
    print(f"[render] home left  = {np.round(home['left'][:3, 3], 4)}")
    print(f"[render] home right = {np.round(home['right'][:3, 3], 4)}")

    stop_event = Event()
    samples = {"pos": [], "rot": [], "nan": 0}
    joint_log: list = []

    def leader_loop() -> None:
        """Emulates the teleop leader: pushes Cartesian setpoints at ``leader_fps``.

        The leader runs slower than the control loop, so by the time we read the
        joint command back at the top of the next iteration the control thread
        has definitely consumed the previous setpoint.  That is why the error is
        measured against ``previous`` and not against the setpoint we are about
        to send -- otherwise we would just be measuring one tick of ZOH delay.
        """
        period = 1.0 / args.leader_fps
        start = time.perf_counter()
        previous = None
        try:
            while not stop_event.is_set():
                tick = time.perf_counter()
                elapsed = tick - start
                if elapsed >= args.duration:
                    break

                q14 = controller.commanded_joints()
                if not np.all(np.isfinite(q14)):
                    samples["nan"] += 1
                else:
                    joint_log.append(q14.copy())
                    if previous is not None:
                        for index, side in enumerate(("left", "right")):
                            achieved = kin.fk(q14[7 * index : 7 * (index + 1)], side)
                            pos_err, rot_err = pose_error(achieved, previous[side])
                            samples["pos"].append(pos_err)
                            samples["rot"].append(rot_err)

                phase = 2.0 * np.pi * args.cycles * elapsed / args.duration
                targets = {
                    side: trajectory(home[side], phase, args) for side in ("left", "right")
                }
                controller.move({"Left": targets["left"], "Right": targets["right"]})
                previous = targets

                time.sleep(max(0.0, period - (time.perf_counter() - tick)))
        except Exception as exc:
            print(f"[render] leader loop failed: {exc}", file=sys.stderr)
            samples["leader_error"] = str(exc)
        finally:
            # The render loop's only exit condition is this event; without the
            # finally an exception here would hang main() forever.
            stop_event.set()

    leader = Thread(target=leader_loop, daemon=True)
    leader.start()

    # Built before the try so the ffmpeg child and the GL context are always
    # reachable by the teardown, even if the frame loop raises immediately.
    writer, renderer, scene = setup_render(args, backend)
    try:
        run_capture(args, backend, stop_event, writer, renderer, scene)
    finally:
        stop_event.set()
        leader.join(timeout=2.0)
        stats = controller.stats
        rate = controller.command_rate_hz()
        for label, close in (
            ("controller", controller.end),
            ("writer", writer.close if writer is not None else None),
            ("renderer", renderer.close if renderer is not None else None),
        ):
            if close is None:
                continue
            try:
                close()
            except Exception as exc:
                print(f"[render] {label} teardown failed: {exc}", file=sys.stderr)

    if writer is not None:
        print(f"[render] wrote {writer.frames} frames -> {args.render}")
    if args.stats:
        print_stats(args, stats, rate, samples, joint_log)

    problems = (
        samples["nan"]
        + stats["nan_rejects"]
        + stats["state_errors"]
        + stats["solve_errors"]
        + stats["record_errors"]
    )
    if problems or "leader_error" in samples:
        print(f"[render] FAILED: {problems} rejected/erroring samples", file=sys.stderr)
        return 1
    return 0


def setup_render(args, backend):
    """Create the ffmpeg writer, the GL renderer and the scene camera/data."""
    if not args.render:
        return None, None, None

    import mujoco

    # The URDF carries no <visual><global offwidth=...> clause, so the
    # offscreen framebuffer defaults to 640x480. Widen it before the GL context
    # is created.
    backend.model.vis.global_.offwidth = max(
        int(backend.model.vis.global_.offwidth), args.width
    )
    backend.model.vis.global_.offheight = max(
        int(backend.model.vis.global_.offheight), args.height
    )
    # The URDF declares no lights, so the (dim) default headlight is all we get.
    # Brighten it or the video is a black rectangle.
    backend.model.vis.headlight.ambient[:] = 0.55
    backend.model.vis.headlight.diffuse[:] = 0.75
    backend.model.vis.headlight.specular[:] = 0.15

    renderer = mujoco.Renderer(backend.model, args.height, args.width)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, args.camera_height]
    camera.distance = args.camera_distance
    camera.azimuth = args.camera_azimuth
    camera.elevation = args.camera_elevation
    scene_data = mujoco.MjData(backend.model)
    writer = FfmpegWriter(args.render, args.width, args.height, args.video_fps)
    return writer, renderer, (camera, scene_data, mujoco)


def run_capture(args, backend, stop_event, writer, renderer, scene) -> None:
    """Render frames until ``stop_event`` is set."""
    if writer is None:
        stop_event.wait(timeout=args.duration + 2.0)
        return

    camera, scene_data, mujoco = scene
    frame_period = 1.0 / args.video_fps
    next_frame = time.perf_counter()
    while not stop_event.is_set():
        with backend.lock:
            scene_data.qpos[:] = backend.data.qpos
        mujoco.mj_forward(backend.model, scene_data)
        renderer.update_scene(scene_data, camera)
        writer.write(renderer.render())
        # Clamp instead of letting next_frame fall arbitrarily behind: if
        # rendering is slower than the frame period, an unclamped schedule
        # never sleeps and the MP4 comes out time-compressed.
        next_frame = max(next_frame + frame_period, time.perf_counter())
        time.sleep(max(0.0, next_frame - time.perf_counter()))


def print_stats(args, stats, rate, samples, joint_log) -> None:
    print("\n================ OpenArm IK / controller stats ================")
    if joint_log:
        joints = np.asarray(joint_log, dtype=np.float64)
        print(f"joint samples: {joints.shape[0]}")
        print(f"{'joint':<24}{'min':>10}{'max':>10}{'mean':>10}")
        for index, name in enumerate(BIMANUAL_ARM_JOINT_NAMES):
            column = joints[:, index]
            print(
                f"{name:<24}{column.min():>10.4f}{column.max():>10.4f}{column.mean():>10.4f}"
            )
    else:
        print("joint samples: 0")

    print(f"\nachieved command rate      : {rate:.2f} Hz (target {args.fps:.1f} Hz)")
    print(f"control ticks / publishes  : {stats['ticks']} / {stats['publishes']}")
    print(f"joint-limit clip count     : {stats['limit_clips']} (controller post-clamp)")
    print(f"joint-limit saturations    : {stats['ik_limit_saturations']} (joints on a limit after IK)")
    print(f"velocity-clamp count       : {stats['velocity_clamps']}")

    solves = max(1, stats["ik_solves"])
    # The authoritative Cartesian tracking error: the residual of the IK solve
    # itself, accumulated inside the control loop. Immune to GIL contention
    # from the renderer, unlike anything sampled from another thread.
    pos_mean = stats["ik_pos_err_sum"] / solves
    rot_mean = stats["ik_rot_err_sum"] / solves
    print(
        f"cartesian pos error (IK)   : mean {pos_mean * 1000:.4f} mm "
        f"({pos_mean:.6f} m), max {stats['ik_pos_err_max'] * 1000:.4f} mm "
        f"({stats['ik_pos_err_max']:.6f} m)"
    )
    print(
        f"cartesian rot error (IK)   : mean {np.degrees(rot_mean):.4f} deg "
        f"({rot_mean:.6f} rad), max {np.degrees(stats['ik_rot_err_max']):.4f} deg "
        f"({stats['ik_rot_err_max']:.6f} rad)"
    )

    if samples["pos"]:
        pos = np.asarray(samples["pos"], dtype=np.float64)
        rot = np.asarray(samples["rot"], dtype=np.float64)
        # Secondary: command vs setpoint sampled from the leader thread. This
        # additionally contains the zero-order hold and any scheduling jitter
        # caused by the renderer, so it is always >= the IK residual.
        print(
            f"end-to-end pos error       : mean {pos.mean() * 1000:.4f} mm, "
            f"max {pos.max() * 1000:.4f} mm"
        )
        print(
            f"end-to-end rot error       : mean {np.degrees(rot.mean()):.4f} deg, "
            f"max {np.degrees(rot.max()):.4f} deg"
        )
    else:
        print("end-to-end error           : no samples")

    print(
        f"IK iterations              : mean {stats['ik_iters_sum'] / solves:.2f}, "
        f"max {stats['ik_iters_max']}"
    )
    print(f"IK solves / failures       : {stats['ik_solves']} / {stats['ik_failures']}")
    print(f"NaN count                  : {samples['nan'] + stats['nan_rejects']}")
    print(f"joint-state decode errors  : {stats['state_errors']}")
    print("===============================================================\n")


if __name__ == "__main__":
    raise SystemExit(main())
