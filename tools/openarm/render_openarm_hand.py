#!/usr/bin/env python3
"""Render the MANUS -> RH56F1 mapping on both OpenArm hands in MuJoCo.

Synthesises a MANUS ergonomics sequence (open hand -> fist -> individual finger
curls -> pinch -> thumb opposition), pushes it through
``manus_to_rh56f1`` + ``expand_rh56f1``, drives both hands, and writes an MP4
with one close-up panel per hand.

    export MUJOCO_GL=egl
    python tools/openarm/render_openarm_hand.py --render /tmp/u4.mp4 --stats
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from paradex.retargetor.openarm_hand import (  # noqa: E402
    ACTUATED_JOINTS,
    JOINT_LIMITS,
    MIMIC_JOINTS,
    MODEL_JOINTS,
    default_config,
    expand_rh56f1,
    manus_to_rh56f1,
    model_joint_names,
)

# Absolute path that is always present on the rig; the vendored copy wins when
# it exists (unit 1 lands it in parallel).
BUNDLE_URDF = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/"
    "urdf/robot/v10_complete_mujoco.urdf"
)
VENDORED_URDF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "rsc", "robot", "openarm", "v10_complete_mujoco.urdf",
)

MANUS_FINGERS = ("Index", "Middle", "Ring", "Pinky")
FLEX_JOINTS = ("MCP", "PIP", "DIP")

FULL_FINGER_DEG = (176.7 - 19.0) / 3.0
FULL_THUMB_BEND_DEG = 53.6 - (-13.0)
FULL_THUMB_SPREAD_DEG = 165.0 - 90.0


def make_ergonomics(finger_deg, thumb_bend_deg, thumb_spread_deg):
    """A name -> degrees dict shaped exactly like receiver.get_data()["ergonomics"]."""
    values = {}
    for finger in MANUS_FINGERS:
        deg = float(finger_deg.get(finger, 0.0)) if isinstance(finger_deg, dict) else float(finger_deg)
        for joint in FLEX_JOINTS:
            values[f"{finger}{joint}Stretch"] = deg
    values["ThumbMCPStretch"] = float(thumb_bend_deg)
    values["ThumbMCPSpread"] = float(thumb_spread_deg)
    return values


def _ramp(count):
    """0 -> 1 -> hold -> 0, so a 1 fps sample still lands on the held extreme."""
    third = max(count // 3, 1)
    up = np.linspace(0.0, 1.0, third, endpoint=False)
    hold = np.ones(third)
    down = np.linspace(1.0, 0.0, max(count - 2 * third, 1))
    return np.concatenate([up, hold, down])


def build_sequence(frames_per_gesture=24):
    """open -> fist -> per-finger curls -> pinch -> thumb opposition."""
    sequence = []
    labels = []

    def push(label, alpha, fingers=None, thumb_bend=0.0, thumb_spread=0.0):
        per_finger = {
            finger: (FULL_FINGER_DEG * alpha if fingers is None or finger in fingers else 0.0)
            for finger in MANUS_FINGERS
        }
        sequence.append(
            make_ergonomics(
                per_finger,
                FULL_THUMB_BEND_DEG * thumb_bend,
                FULL_THUMB_SPREAD_DEG * thumb_spread,
            )
        )
        labels.append(label)

    # 1. open hand, held
    for _ in range(frames_per_gesture // 2):
        push("open", 0.0)
    # 2. full fist (all fingers + thumb)
    for alpha in _ramp(frames_per_gesture):
        push("fist", alpha, thumb_bend=alpha, thumb_spread=alpha)
    # 3. individual finger curls
    for finger in MANUS_FINGERS:
        for alpha in _ramp(frames_per_gesture):
            push(f"curl:{finger}", alpha, fingers=(finger,))
    # 4. pinch: index + thumb only
    for alpha in _ramp(frames_per_gesture):
        push("pinch", alpha, fingers=("Index",), thumb_bend=alpha, thumb_spread=0.6 * alpha)
    # 5. thumb opposition sweep (spread only, fingers open)
    for alpha in _ramp(frames_per_gesture):
        push("thumb_opposition", 0.0, thumb_spread=alpha, thumb_bend=0.35 * alpha)
    return sequence, labels


def resolve_urdf(explicit=None):
    for candidate in (explicit, VENDORED_URDF, BUNDLE_URDF):
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"no OpenArm URDF found (looked at {VENDORED_URDF} and {BUNDLE_URDF})"
    )


def _body_id(mujoco, model, name):
    """mj_name2id returns -1 for a miss, and -1 silently indexes the last body.

    That would frame the camera on a plausible-looking but wrong part of the
    robot, so a miss has to be loud.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise ValueError(f"body {name!r} is not in the model")
    return body_id


def _hand_camera(mujoco, model, data, side, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    base = _body_id(mujoco, model, f"{side}_hand_base_link")
    tip = _body_id(mujoco, model, f"{side}_hand_middle_tip")
    center = 0.5 * (data.xpos[base] + data.xpos[tip])
    camera.lookat[:] = center
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", default=None, help="output MP4 path")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames-per-gesture", type=int, default=36)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-distance", type=float, default=0.30)
    parser.add_argument("--left-azimuth", type=float, default=200.0)
    parser.add_argument("--right-azimuth", type=float, default=160.0)
    parser.add_argument("--elevation", type=float, default=-12.0)
    parser.add_argument("--ambient", type=float, default=0.55,
                        help="headlight ambient (a bare URDF has no lights)")
    parser.add_argument("--diffuse", type=float, default=0.75,
                        help="headlight diffuse")
    args = parser.parse_args()

    sequence, labels = build_sequence(args.frames_per_gesture)
    configs = {side: default_config(side) for side in ("left", "right")}

    q6 = {side: np.zeros((len(sequence), len(ACTUATED_JOINTS))) for side in configs}
    q12 = {side: np.zeros((len(sequence), len(MODEL_JOINTS))) for side in configs}
    clip_count = {side: 0 for side in configs}
    degraded = {side: 0 for side in configs}
    previous = {side: None for side in configs}

    for index, ergonomics in enumerate(sequence):
        for side in configs:
            command, status = manus_to_rh56f1(
                ergonomics,
                side=side,
                config=configs[side],
                previous=previous[side],
                return_status=True,
            )
            if not status["ok"]:
                degraded[side] += 1
            previous[side] = command
            q6[side][index] = command
            q12[side][index] = expand_rh56f1(command)
            # status["clipped"] is measured on the raw pre-clip value.  Running
            # limit_clip_mask() on the returned command instead would measure
            # the output of the clip, which can never report anything else.
            clip_count[side] += len(status["clipped"])

    if args.stats:
        print_stats(q6, q12, clip_count, degraded, len(sequence))

    if args.render:
        render(args, sequence, labels, q12)


def print_stats(q6, q12, clip_count, degraded, frame_count):
    print(f"frames: {frame_count}")
    for side in ("left", "right"):
        print(f"\n=== {side} hand ===")
        print(f"{'joint':<28}{'min':>10}{'max':>10}{'mean':>10}"
              f"{'lower':>10}{'upper':>10}")
        names = model_joint_names(side)
        for index, short in enumerate(MODEL_JOINTS):
            column = q12[side][:, index]
            lower, upper = JOINT_LIMITS[short]
            print(f"{names[index]:<28}{column.min():>10.4f}{column.max():>10.4f}"
                  f"{column.mean():>10.4f}{lower:>10.4f}{upper:>10.4f}")
        print(f"limit-clip count (actuated joint-frames): {clip_count[side]}")
        print(f"degraded frames (held previous command): {degraded[side]}")

        residual = {}
        index_of = {name: i for i, name in enumerate(MODEL_JOINTS)}
        for name, (parent, ratio) in MIMIC_JOINTS.items():
            residual[name] = float(np.max(np.abs(
                q12[side][:, index_of[name]] - ratio * q12[side][:, index_of[parent]]
            )))
        print("mimic residual (max |child - ratio*parent|):")
        for name, value in residual.items():
            parent, ratio = MIMIC_JOINTS[name]
            print(f"  |{name} - {ratio}*{parent}| = {value:.3e}")

        nan_count = int(np.count_nonzero(~np.isfinite(q12[side])))
        print(f"NaN/non-finite count: {nan_count}")
        # thumb_4 is the chained mimic; prove it actually moves.
        thumb_4 = q12[side][:, index_of["thumb_4"]]
        print(f"thumb_4 (chained mimic) range: "
              f"{thumb_4.min():.4f} .. {thumb_4.max():.4f}")
        assert nan_count == 0, "mapping emitted non-finite values"


class Mp4Writer:
    """Pipe RGB frames straight into ffmpeg.

    ``imageio`` has no ffmpeg backend in this environment, but ``/usr/bin/ffmpeg``
    is there, so we feed it rawvideo on stdin.
    """

    def __init__(self, path, fps, width, height, ffmpeg="/usr/bin/ffmpeg"):
        import subprocess

        self.path = str(path)
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{int(width)}x{int(height)}", "-r", str(int(fps)),
            "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            self.path,
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def append_data(self, frame):
        self.process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        code = self.process.wait()
        self.process = None
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with {code}")


def render(args, sequence, labels, q12):
    import mujoco

    urdf = resolve_urdf(args.urdf)
    print(f"[render] urdf = {urdf}")
    model = mujoco.MjModel.from_xml_path(urdf)
    # A bare URDF carries no <light> and a small offscreen buffer, so offscreen
    # renders come out near-black and clipped.  Fix both before the Renderer is
    # built (mjr_makeContext reads offwidth/offheight once).
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), args.width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), args.height)
    model.vis.headlight.ambient[:] = args.ambient
    model.vis.headlight.diffuse[:] = args.diffuse
    model.vis.headlight.specular[:] = 0.2
    model.vis.headlight.active = 1
    data = mujoco.MjData(model)

    qpos_adr = {}
    for side in ("left", "right"):
        addresses = []
        for name in model_joint_names(side):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"joint {name} is not in {urdf}")
            addresses.append(int(model.jnt_qposadr[joint_id]))
        qpos_adr[side] = np.asarray(addresses, dtype=int)

    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cameras = {
        "left": _hand_camera(mujoco, model, data, "left", args.camera_distance,
                             args.left_azimuth, args.elevation),
        "right": _hand_camera(mujoco, model, data, "right", args.camera_distance,
                              args.right_azimuth, args.elevation),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.render)) or ".", exist_ok=True)
    writer = Mp4Writer(args.render, args.fps, 2 * args.width, args.height)
    try:
        for index in range(len(sequence)):
            for side in ("left", "right"):
                data.qpos[qpos_adr[side]] = q12[side][index]
            mujoco.mj_forward(model, data)
            panels = []
            for side in ("left", "right"):
                renderer.update_scene(data, camera=cameras[side])
                panels.append(renderer.render())
            writer.append_data(np.concatenate(panels, axis=1))
    finally:
        writer.close()
        renderer.close()
    print(f"[render] wrote {args.render} "
          f"({len(sequence)} frames @ {args.fps} fps, labels: "
          f"{sorted(set(labels))})")


if __name__ == "__main__":
    main()
