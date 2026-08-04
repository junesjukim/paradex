#!/usr/bin/env python3
"""Drive a full pseudo teleop session: fake VIVE/MANUS -> OpenArm -> video.

Everything runs offline: no ROS, no trackers, no gloves, no robot.  The point is
to exercise the whole command path the way live hardware would -- including
noise, dropouts, pose pops and the pause/clutch gesture -- and then report
hardware-like statistics plus a rendered video you can actually look at.

    tools/openarm/pseudo_signal_demo.py \
        --motion reach_and_grasp --duration 20 --rate 100 \
        --noise 0.002 --dropouts --pops --seed 0 --render /tmp/u6.mp4 --stats

Pipeline per tick:
    PseudoViveManusSource.get_data()
      -> get_state() gate (0 go / 1 pause / None unknown)
      -> _PoseCommandLimiter (the same limiter CaptureSession uses)
      -> PseudoOpenArmController.move(pose)   [damped least-squares IK]
      -> inspire_f1() -> PseudoOpenArmController.move_hand()
      -> PseudoOpenArmController.step()
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from paradex.dataset_acqusition.capture import _PoseCommandLimiter
from paradex.io.robot_controller.pseudo_openarm import (
    ACTUATED_JOINT_NAMES,
    ARM_JOINT_NAMES,
    DEFAULT_OPENARM_URDF,
    HAND_JOINT_NAMES,
    PseudoOpenArmController,
    actuated_to_dict,
    apply_mimic,
)
from paradex.io.teleop.vive.pseudo import (
    HAND_MOTIONS,
    MOTIONS,
    PseudoViveManusSource,
)
from paradex.retargetor.hand_regargetor import inspire_f1


parser = argparse.ArgumentParser(
    description="Run a pseudo VIVE/MANUS -> OpenArm teleop session with no hardware."
)
parser.add_argument("--motion", default="reach_and_grasp", choices=MOTIONS)
parser.add_argument("--hand-motion", default="auto", choices=HAND_MOTIONS)
parser.add_argument(
    "--left-hand-motion",
    default="open",
    choices=HAND_MOTIONS,
    help="Left glove drives the pause gesture; keep it open unless --pause says otherwise.",
)
parser.add_argument("--hand-side", default="right", choices=("right", "bimanual"))
parser.add_argument("--side", default="right", choices=("left", "right"))
parser.add_argument("--duration", type=float, default=20.0)
parser.add_argument("--rate", type=float, default=100.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--noise", type=float, default=0.0, help="VIVE position sigma (m)")
parser.add_argument("--orientation-noise", type=float, default=None,
                    help="VIVE orientation sigma (deg), default 100*--noise")
parser.add_argument("--dropouts", action="store_true", help="Inject tracking dropouts")
parser.add_argument("--dropout-probability", type=float, default=0.004)
parser.add_argument("--dropout-duration", type=float, default=0.40)
parser.add_argument("--pops", action="store_true", help="Inject pose pops/jumps")
parser.add_argument("--pop-probability", type=float, default=0.004)
parser.add_argument("--jitter", type=float, default=0.0, help="Sample timing sigma (s)")
parser.add_argument("--invalid-orientations", type=float, default=0.0,
                    help="Probability MANUS ships NaN quaternions on a tick")
parser.add_argument("--pause", default="auto",
                    help="'auto', 'none', or 'start:end,start:end' seconds")
parser.add_argument("--period", type=float, default=10.0, help="Motion period (s)")
parser.add_argument("--amplitude", type=float, default=0.10)
parser.add_argument("--tracking-tau", type=float, default=0.06,
                    help="First-order lag between command and sensed state (s)")
parser.add_argument("--urdf", default=DEFAULT_OPENARM_URDF)
parser.add_argument("--save-dir", default=None, help="Write teleop/ and arm/ logs here")
parser.add_argument("--render", default=None, help="Write an mp4 of the robot motion")
parser.add_argument("--render-fps", type=int, default=25)
parser.add_argument("--render-width", type=int, default=960)
parser.add_argument("--render-height", type=int, default=720)
parser.add_argument("--stats", action="store_true", help="Print the statistics table")
parser.add_argument("--realtime", action="store_true",
                    help="Use the wall clock instead of the reproducible virtual clock")


# Inspire RH56F1 raw command ranges -> OpenArm hand joint radians.
_F1_FINGER_OPEN = 1740.0
_F1_FINGER_CLOSED = 900.0
_F1_THUMB_BEND_OPEN = 1350.0
_F1_THUMB_BEND_CLOSED = 1100.0
_F1_THUMB_ROTATE_OPEN = 1800.0
_F1_THUMB_ROTATE_CLOSED = 600.0
_HAND_JOINT_UPPER = {
    "thumb_1": 2.0944,
    "thumb_2": 0.47456,
    "index_1": 1.52856,
    "middle_1": 1.52856,
    "ring_1": 1.52856,
    "little_1": 1.52856,
}


def inspire_f1_to_openarm_hand(raw):
    """Map an inspire_f1() command to the 6 actuated OpenArm hand joints.

    Order matches HAND_JOINT_NAMES: thumb_1, thumb_2, index_1, middle_1,
    ring_1, little_1.  Demo-level glue only -- the production retargeting for
    the OpenArm hand is not part of this module.
    """
    raw = np.asarray(raw, dtype=np.float64).reshape(6)
    span = _F1_FINGER_OPEN - _F1_FINGER_CLOSED
    fingers = np.clip((_F1_FINGER_OPEN - raw[:4]) / span, 0.0, 1.0)
    pinky, ring, middle, index = fingers
    thumb_bend = np.clip(
        (_F1_THUMB_BEND_OPEN - raw[4]) / (_F1_THUMB_BEND_OPEN - _F1_THUMB_BEND_CLOSED),
        0.0,
        1.0,
    )
    thumb_rotate = np.clip(
        (_F1_THUMB_ROTATE_OPEN - raw[5])
        / (_F1_THUMB_ROTATE_OPEN - _F1_THUMB_ROTATE_CLOSED),
        0.0,
        1.0,
    )
    fractions = np.array(
        [thumb_rotate, thumb_bend, index, middle, ring, pinky], dtype=np.float64
    )
    upper = np.array(
        [_HAND_JOINT_UPPER[name] for name in
         ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")],
        dtype=np.float64,
    )
    return fractions * upper


def parse_pause_schedule(spec, duration):
    if spec is None or str(spec).strip().lower() in ("", "none"):
        return ()
    if str(spec).strip().lower() == "auto":
        return (
            (0.30 * duration, 0.30 * duration + 1.5),
            (0.72 * duration, 0.72 * duration + 1.5),
        )
    windows = []
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        start, _, end = chunk.partition(":")
        windows.append((float(start), float(end)))
    return tuple(windows)


def run_session(args):
    """Drive the pseudo pipeline and return (records, source, controller, counters)."""
    pause_schedule = parse_pause_schedule(args.pause, args.duration)
    orientation_noise = (
        100.0 * args.noise if args.orientation_noise is None else args.orientation_noise
    )
    clock = "wall" if args.realtime else "virtual"

    source = PseudoViveManusSource(
        motion=args.motion,
        hand_motion=args.hand_motion,
        left_hand_motion=args.left_hand_motion,
        hand_side=args.hand_side,
        rate=args.rate,
        seed=args.seed,
        clock=clock,
        period=args.period,
        amplitude=args.amplitude,
        position_noise_m=args.noise,
        orientation_noise_deg=orientation_noise,
        dropouts=args.dropouts,
        dropout_probability=args.dropout_probability,
        dropout_duration_s=args.dropout_duration,
        pops=args.pops,
        pop_probability=args.pop_probability,
        timing_jitter_s=args.jitter,
        invalid_orientation_probability=args.invalid_orientations,
        pause_schedule=pause_schedule,
    )
    controller = PseudoOpenArmController(
        side=args.side,
        urdf_path=args.urdf,
        rate=args.rate,
        clock=clock,
        seed=args.seed,
        tracking_time_constant=args.tracking_tau,
    )

    if args.save_dir is not None:
        source.start(os.path.join(args.save_dir, "teleop"))
        controller.start(os.path.join(args.save_dir, "arm"))

    counters = {
        "ticks": 0,
        "fresh": 0,
        "stale": 0,
        "state_0": 0,
        "state_1": 0,
        "state_none": 0,
        "limiter_rejected": 0,
        "clutch_reanchors": 0,
        "hand_retarget_failures": 0,
    }
    records = {"time": [], "qpos": [], "wrist": [], "command": []}

    home_pose = controller.get_data()["position"]
    limiter = _PoseCommandLimiter(home_pose, 0.0)
    resume_pending = True
    total_ticks = int(round(args.duration * args.rate))
    loop_start = time.perf_counter()

    for _ in range(total_ticks):
        counters["ticks"] += 1
        data = source.get_data()
        state = source.get_state()

        if data["Right"] is None:
            counters["stale"] += 1
            controller.step()
            resume_pending = True
        elif state is None:
            counters["state_none"] += 1
            controller.step()
        elif state == 1:
            counters["state_1"] += 1
            controller.step()
            resume_pending = True
        else:
            counters["state_0"] += 1
            counters["fresh"] += 1
            wrist = data["Right"]["wrist"]
            if resume_pending:
                # Clutch re-engaged.  Keep last_sent_pose (the pose the robot was
                # last commanded to) and only re-reference the operator's hand,
                # so re-engaging never produces a command jump -- the operator is
                # free to have moved their hand while the clutch was out.
                limiter.last_raw_pose = np.asarray(wrist, dtype=float).copy()
                limiter.last_sample_time = float(data["time"])
                resume_pending = False
                counters["clutch_reanchors"] += 1
            filtered, _translation, _rotation = limiter.filter(wrist, data["time"])
            if filtered is None:
                counters["limiter_rejected"] += 1
            else:
                controller.move(filtered)
            hand_action = inspire_f1(data["Right"], is_right=(args.side == "right"))
            if hand_action is None:
                counters["hand_retarget_failures"] += 1
            else:
                controller.move_hand(inspire_f1_to_openarm_hand(hand_action))
            controller.step()

        robot = controller.get_data()
        records["time"].append(data["time"])
        records["qpos"].append(robot["full_qpos"].copy())
        records["wrist"].append(robot["position"].copy())
        records["command"].append(robot["command_qpos"].copy())

    counters["wall_seconds"] = time.perf_counter() - loop_start

    if args.save_dir is not None:
        source.stop()
        controller.stop()
    source.end()
    controller.end()
    for key in ("time", "qpos", "wrist", "command"):
        records[key] = np.asarray(records[key], dtype=np.float64)
    return records, source, controller, counters


def render_video(records, path, urdf_path, fps=25, width=960, height=720):
    """Render the logged joint trajectory with MuJoCo and mux it with ffmpeg."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(urdf_path)
    # The URDF carries no <visual><global offwidth/> clause, so the offscreen
    # framebuffer defaults to 640x480 and anything larger is refused.
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    # A bare URDF ships no lights, so the default headlight renders almost black.
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.75
    model.vis.headlight.specular[:] = 0.20
    data = mujoco.MjData(model)
    qpos_address = {}
    for name in list(ACTUATED_JOINT_NAMES) + [
        f"{side}_hand_{joint}_joint"
        for side in ("left", "right")
        for joint in ("thumb_3", "thumb_4", "index_2", "middle_2", "ring_2", "little_2")
    ]:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"MuJoCo model has no joint '{name}'")
        qpos_address[name] = model.jnt_qposadr[joint_id]

    sample_times = records["time"]
    duration = float(sample_times[-1] - sample_times[0]) if len(sample_times) > 1 else 0.0
    frame_count = max(1, int(round(duration * fps)))
    indices = np.clip(
        np.round(np.linspace(0, len(sample_times) - 1, frame_count)).astype(int),
        0,
        len(sample_times) - 1,
    )

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = [0.15, 0.0, 0.30]
    camera.distance = 1.7
    camera.azimuth = 140.0
    camera.elevation = -12.0

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", path,
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for index in indices:
            values = apply_mimic(actuated_to_dict(records["qpos"][index]))
            for name, value in values.items():
                data.qpos[qpos_address[name]] = value
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            process.stdin.write(renderer.render().astype(np.uint8).tobytes())
    finally:
        renderer.close()
        process.stdin.close()
        process.wait()
    print(f"Rendered {len(indices)} frames at {fps} fps -> {path}")
    return len(indices)


def describe_saved_files(save_dir):
    inventory = []
    for root, _dirs, files in os.walk(save_dir):
        for name in sorted(files):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, save_dir)
            if not name.endswith(".npy"):
                inventory.append((relative, "-", "-", os.path.getsize(path)))
                continue
            array = np.load(path, allow_pickle=True)
            inventory.append(
                (relative, str(array.shape), str(array.dtype), os.path.getsize(path))
            )
    return inventory


def print_stats(args, records, source, controller, counters, save_dir, frame_count):
    source_stats = source.get_stats()
    controller_stats = controller.get_stats()
    times = records["time"]
    deltas = np.diff(times)
    achieved_rate = 1.0 / float(np.mean(deltas)) if deltas.size else float("nan")

    print()
    print("=" * 72)
    print("PSEUDO TELEOP SESSION STATS")
    print("=" * 72)
    print(f"  motion                  {args.motion} (period {args.period:.1f} s)")
    print(f"  hand motion             {args.hand_motion} / left {args.left_hand_motion}")
    print(f"  seed                    {args.seed}")
    print(f"  samples                 {counters['ticks']}")
    print(f"  nominal rate            {args.rate:.2f} Hz")
    print(f"  achieved rate           {achieved_rate:.2f} Hz "
          f"(dt mean {np.mean(deltas) * 1e3:.3f} ms, sd {np.std(deltas) * 1e3:.3f} ms)")
    print(f"  wall time in loop       {counters['wall_seconds']:.2f} s")
    print()
    print("  -- injected imperfections --")
    print(f"  dropout bursts          {source_stats['dropout_bursts']}")
    print(f"  dropout ticks           {source_stats['dropout_ticks']}")
    print(f"  injected pops           {source_stats['pop_count']}")
    print(f"  NaN-quaternion ticks    {source_stats['nan_orientation_ticks']}")
    print(f"  staleness suppressions  {counters['stale']} "
          f"(source counter {source_stats['stale_suppressions']})")
    print(f"  limiter rejections      {counters['limiter_rejected']}")
    print(f"  clutch re-anchors       {counters['clutch_reanchors']}")
    print(f"  hand retarget failures  {counters['hand_retarget_failures']}")
    print()
    print("  -- get_state() distribution --")
    total = max(1, counters["ticks"])
    for label, key in (("0 (go)", "state_0"), ("1 (pause)", "state_1"),
                       ("None (unknown)", "state_none")):
        print(f"  {label:<22}{counters[key]:>7}  ({100.0 * counters[key] / total:5.1f} %)")
    print()
    print("  -- robot --")
    print(f"  control steps           {controller_stats['steps']}")
    print(f"  IK steps                {controller_stats['ik_steps']}")
    print(f"  velocity clamps         {controller_stats['velocity_clamps']}")
    print(f"  joint-limit clips       {controller_stats['joint_limit_clips']}")
    print(f"  NaN commands            {controller_stats['nan_commands']}")
    print(f"  NaN in logged qpos      {int(np.count_nonzero(~np.isfinite(records['qpos'])))}")
    print(f"  NaN in logged wrist     {int(np.count_nonzero(~np.isfinite(records['wrist'])))}")
    print(f"  is_error()              {controller.is_error()}")
    print()
    print("  -- per-joint sensed qpos (rad) --")
    print(f"  {'joint':<28}{'min':>9}{'max':>9}{'mean':>9}{'clips':>7}")
    clips = controller_stats["joint_limit_clips_per_joint"]
    qpos = records["qpos"]
    for index, name in enumerate(ACTUATED_JOINT_NAMES):
        column = qpos[:, index]
        print(f"  {name:<28}{column.min():>9.4f}{column.max():>9.4f}"
              f"{column.mean():>9.4f}{int(clips[index]):>7}")
    print()
    print("  -- wrist pose travelled (m) --")
    positions = records["wrist"][:, :3, 3]
    for axis, label in enumerate("xyz"):
        print(f"  {label}: min {positions[:, axis].min():+.4f}  "
              f"max {positions[:, axis].max():+.4f}  "
              f"range {np.ptp(positions[:, axis]):.4f}")

    if save_dir is not None:
        print()
        print("  -- saved files --")
        print(f"  {'file':<34}{'shape':>16}{'dtype':>12}{'bytes':>12}")
        for relative, shape, dtype, size in describe_saved_files(save_dir):
            print(f"  {relative:<34}{shape:>16}{dtype:>12}{size:>12}")
    if frame_count is not None:
        print()
        print(f"  -- rendered {frame_count} frames -> {args.render}")
    print("=" * 72)


def main():
    args = parser.parse_args()
    save_dir = args.save_dir
    temporary_dir = None
    if save_dir is None:
        import tempfile

        temporary_dir = tempfile.mkdtemp(prefix="pseudo_signal_demo_")
        save_dir = temporary_dir
        args.save_dir = save_dir

    records, source, controller, counters = run_session(args)

    frame_count = None
    if args.render:
        frame_count = render_video(
            records,
            args.render,
            args.urdf,
            fps=args.render_fps,
            width=args.render_width,
            height=args.render_height,
        )

    if args.stats:
        print_stats(args, records, source, controller, counters, save_dir, frame_count)
    else:
        print(
            f"{counters['ticks']} ticks, {counters['stale']} stale, "
            f"{counters['limiter_rejected']} limiter rejections, logs in {save_dir}"
        )
    if temporary_dir is not None:
        print(f"(logs kept in {temporary_dir}; pass --save-dir to choose the location)")


if __name__ == "__main__":
    main()
