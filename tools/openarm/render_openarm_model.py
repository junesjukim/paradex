#!/usr/bin/env python3
"""Sweep every actuated OpenArm v10 joint through its range and render an MP4.

This is the smoke test for the vendored ``rsc/robot/openarm_v10`` asset and for
``paradex.robot.openarm.model``: it loads the canonical URDF in MuJoCo, drives
each of the 28 actuated joints from its lower to its upper limit (with the 12
``<mimic>`` couplings applied through :func:`expand_mimic`, because MuJoCo does
not implement them), and writes the offscreen frames to a video.

Usage::

    export MUJOCO_GL=egl PYTHONPATH=$PWD
    python tools/openarm/render_openarm_model.py --render /tmp/u1.mp4 --stats
"""

import argparse
import subprocess
import sys

import numpy as np

from paradex.robot.openarm import model as openarm

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--render", type=str, default=None, help="Output .mp4 path (omit to only run the sweep)")
parser.add_argument("--stats", action="store_true", help="Print per-joint statistics and health checks")
parser.add_argument("--fps", type=int, default=30, help="Output frame rate")
parser.add_argument("--frames-per-joint", type=int, default=20, help="Frames spent sweeping each joint")
parser.add_argument("--width", type=int, default=960, help="Render width")
parser.add_argument("--height", type=int, default=720, help="Render height")
parser.add_argument("--azimuth", type=float, default=200.0, help="Camera azimuth (deg)")
parser.add_argument("--elevation", type=float, default=-10.0, help="Camera elevation (deg)")
parser.add_argument(
    "--zoom",
    type=float,
    default=1.15,
    help="Camera distance as a multiple of the model extent (smaller = closer)",
)
parser.add_argument("--ffmpeg", type=str, default="/usr/bin/ffmpeg", help="ffmpeg binary")


def _smoothstep(count: int) -> np.ndarray:
    """``count`` samples of a 0 -> 1 ease, endpoints exact."""
    u = np.linspace(0.0, 1.0, count)
    return u * u * (3.0 - 2.0 * u)


def build_sweep(frames_per_joint: int) -> np.ndarray:
    """Actuated trajectory that walks each joint over its full range in turn.

    Every other joint is held at :func:`~paradex.robot.openarm.model.home_pose`,
    so each segment isolates one joint.  The moving joint eases lower -> upper ->
    lower; both limits are hit exactly for any ``frames_per_joint >= 4``.

    Returns:
        ``(28 * frames_per_joint, 28)`` array in ``ACTUATED_JOINTS`` order.
    """
    if frames_per_joint < 4:
        raise ValueError("--frames-per-joint must be at least 4")
    home = openarm.home_pose()
    lower, upper = openarm.joint_limits_array()

    half = frames_per_joint // 2
    rise = _smoothstep(half + 1)  # 0 .. 1, ends exactly at the upper limit
    fall = _smoothstep(frames_per_joint - half + 1)[::-1][1:]  # 1 .. 0
    ramp = np.concatenate([rise, fall])[:frames_per_joint]

    segments = []
    for j in range(openarm.N_ACTUATED):
        segment = np.tile(home, (frames_per_joint, 1))
        segment[:, j] = lower[j] + ramp * (upper[j] - lower[j])
        segments.append(segment)
    return np.concatenate(segments, axis=0)


def render_frames(q_full: np.ndarray, args):
    """Yield one ``(H, W, 3)`` uint8 RGB frame per row of ``q_full``.

    A generator rather than a stacked array: a 560-frame 960x720 sweep would
    otherwise cost about 1.2 GB of RAM for no reason.
    """
    import mujoco

    mj_model = openarm.load_mujoco()
    # A URDF carries no <visual><global offwidth=.../>, so MuJoCo defaults the
    # offscreen framebuffer to 640x480 and refuses anything larger.
    mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, args.width)
    mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, args.height)
    # A URDF also carries no lights; without this the dark default materials
    # render as an almost black silhouette.
    mj_model.vis.headlight.ambient[:] = 0.55
    mj_model.vis.headlight.diffuse[:] = 0.85
    mj_model.vis.headlight.specular[:] = 0.3
    mj_data = mujoco.MjData(mj_model)
    qpos_addr = openarm.mujoco_qpos_indices(mj_model, openarm.FULL_JOINTS)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.zoom * float(mj_model.stat.extent)
    camera.lookat[:] = np.asarray(mj_model.stat.center, dtype=float)

    with mujoco.Renderer(mj_model, height=args.height, width=args.width) as renderer:
        for t in range(q_full.shape[0]):
            mj_data.qpos[qpos_addr] = q_full[t]
            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=camera)
            yield renderer.render()


def write_mp4(frames, path: str, args) -> dict:
    """Pipe raw RGB frames into ffmpeg and encode H.264.

    Args:
        frames: iterable of ``(H, W, 3)`` uint8 arrays.
        path: output ``.mp4``.
        args: parsed command line (uses ``width``, ``height``, ``fps``, ``ffmpeg``).

    Returns:
        ``{"count", "pixel_min", "pixel_max"}`` accumulated while streaming.
    """
    command = [
        args.ffmpeg,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}",
        "-r", str(args.fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        path,
    ]
    stats = {"count": 0, "pixel_min": 255, "pixel_max": 0}
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            stats["count"] += 1
            stats["pixel_min"] = min(stats["pixel_min"], int(frame.min()))
            stats["pixel_max"] = max(stats["pixel_max"], int(frame.max()))
            process.stdin.write(frame.tobytes())
    except BrokenPipeError:
        pass  # ffmpeg died early; the return code below is the real diagnosis
    finally:
        process.stdin.close()
        returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(f"ffmpeg exited with code {returncode}")
    print(f"Wrote {stats['count']} frames at {args.fps} fps -> {path}")
    return stats


def print_stats(trajectory: np.ndarray, q_full: np.ndarray, frame_stats) -> int:
    """Print per-joint statistics and health checks. Returns a process exit code."""
    lower, upper = openarm.joint_limits_array()
    residual = openarm.mimic_residual(q_full)
    nan_count = int(np.isnan(trajectory).sum() + np.isnan(q_full).sum())

    print(f"URDF                : {openarm.URDF_PATH}")
    print(f"frames              : {trajectory.shape[0]}")
    print(f"joints driven       : {openarm.N_ACTUATED} actuated -> {openarm.N_FULL} full")
    print(f"mimic couplings     : {len(openarm.MIMIC_JOINTS)}")
    print()
    print(f"{'joint':32s} {'min':>10s} {'max':>10s} {'mean':>10s} {'lower':>10s} {'upper':>10s}  ok")
    out_of_range = []
    unswept = []
    for j, name in enumerate(openarm.ACTUATED_JOINTS):
        column = trajectory[:, j]
        lo, hi = float(column.min()), float(column.max())
        inside = lo >= lower[j] - 1e-9 and hi <= upper[j] + 1e-9
        # Each joint must actually visit both of its limits during its segment.
        swept = np.isclose(lo, lower[j], atol=1e-6) and np.isclose(hi, upper[j], atol=1e-6)
        if not inside:
            out_of_range.append(name)
        if not swept:
            unswept.append(name)
        print(
            f"{name:32s} {lo:10.5f} {hi:10.5f} {column.mean():10.5f} "
            f"{lower[j]:10.5f} {upper[j]:10.5f}  {'y' if inside and swept else 'N'}"
        )

    print()
    print(f"max |mimic residual|: {np.max(np.abs(residual)):.3e}")
    print(f"NaN count           : {nan_count}")
    if frame_stats is not None:
        print(f"frames rendered     : {frame_stats['count']}")
        print(f"frame pixel range   : {frame_stats['pixel_min']} .. {frame_stats['pixel_max']}")

    status = 0
    if out_of_range:
        print(f"FAIL: joints left their limits: {out_of_range}")
        status = 1
    if unswept:
        print(f"FAIL: joints not swept to both limits: {unswept}")
        status = 1
    if np.max(np.abs(residual)) > 1e-9:
        print("FAIL: mimic coupling residual is non-zero")
        status = 1
    if nan_count:
        print("FAIL: NaNs in the trajectory")
        status = 1
    if frame_stats is not None:
        if frame_stats["count"] != trajectory.shape[0]:
            print("FAIL: rendered fewer frames than the trajectory has")
            status = 1
        if frame_stats["pixel_min"] == frame_stats["pixel_max"]:
            print("FAIL: rendered frames are uniform, the scene is probably empty")
            status = 1
    if status == 0:
        print("OK: all checks passed")
    return status


def main() -> int:
    args = parser.parse_args()
    trajectory = build_sweep(args.frames_per_joint)
    # MuJoCo ignores <mimic>, so the coupling has to be baked in here.
    q_full = openarm.expand_mimic(trajectory)

    frame_stats = None
    if args.render:
        frame_stats = write_mp4(render_frames(q_full, args), args.render, args)

    if args.stats:
        return print_stats(trajectory, q_full, frame_stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
