"""Push a synthetic human wrist trajectory through the real OpenArm Retargetor.

No hardware, no IK. This script fabricates a VIVE-tracker-shaped 4x4 trajectory
(including large rotation sweeps of at least +-90 deg about two different axes),
feeds it to ``paradex.retargetor.unimanual.Retargetor`` with ``arm_name="openarm"``,
and then

* ``--stats``  prints the numeric evidence that nothing on the arm path is
  clamped, scaled, filtered or smoothed, and
* ``--render`` writes a video of the input human frames next to the commanded
  robot wrist frames, both drawn as coordinate triads, so the 1:1 rotation
  pass-through is visible rather than merely asserted.

Usage:
    export PYTHONPATH=$PWD
    python tools/openarm/render_openarm_retarget.py --render /tmp/u3.mp4 --stats
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from paradex.retargetor.unimanual import Retargetor  # noqa: E402

AXIS_COLORS = ("#e23b3b", "#2fa84f", "#3b6fe2")  # X red, Y green, Z blue
AXIS_LABELS = ("X", "Y", "Z")


def rotation_x(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])


def rotation_y(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


def rotation_z(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def rotation_angle(rotation):
    """Geodesic angle of a rotation matrix, in radians (stable near 0 and pi)."""
    cos_term = (np.trace(rotation) - 1.0) / 2.0
    sin_term = 0.5 * np.linalg.norm(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    return float(np.arctan2(sin_term, cos_term))


def make_human_trajectory(frame_count):
    """Synthesise a VIVE-tracker-shaped wrist trajectory.

    Phase 1: a +-120 deg sweep about the tracker X axis (hand pitch).
    Phase 2: a +-120 deg sweep about the tracker Z axis (hand roll).
    Phase 3: both at once, plus a Y twist, to exercise compound rotation.
    Translation runs throughout so the 1:1 translation claim is also exercised.
    """
    poses = []
    for index in range(frame_count):
        phase = index / max(frame_count - 1, 1)
        sweep = np.deg2rad(120.0)

        if phase < 1.0 / 3.0:
            local = phase * 3.0
            rotation = rotation_x(sweep * np.sin(2.0 * np.pi * local))
        elif phase < 2.0 / 3.0:
            local = (phase - 1.0 / 3.0) * 3.0
            rotation = rotation_z(sweep * np.sin(2.0 * np.pi * local))
        else:
            local = (phase - 2.0 / 3.0) * 3.0
            rotation = (
                rotation_x(sweep * np.sin(2.0 * np.pi * local))
                @ rotation_z(sweep * np.cos(2.0 * np.pi * local))
                @ rotation_y(np.deg2rad(70.0) * local)
            )

        translation = np.array(
            [
                0.25 * np.sin(2.0 * np.pi * phase),
                0.18 * np.cos(2.0 * np.pi * phase) - 0.18,
                0.30 * phase,
            ]
        )
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        poses.append(pose)
    return poses


def run_retargetor(human_poses, hand_side="Right", home_pose=None, pause_at=None):
    """Stream the trajectory through the real Retargetor.

    ``pause_at`` is a frame index at which stop() is called several times (the
    way capture.py does on every paused tick) before streaming resumes.
    """
    retargetor = Retargetor(
        arm_name="openarm",
        hand_name=None,
        hand_side=hand_side,
        teleop_name="vive",
    )
    if home_pose is None:
        home_pose = np.eye(4)
        home_pose[:3, :3] = rotation_z(np.deg2rad(25.0))
        home_pose[:3, 3] = [0.0, -0.1535, 0.2065]  # openarm right_hand_base_link, q=0
    retargetor.start(home_pose)

    commanded = []
    paused_flags = []
    # The live anchor pair after each tick. stop() re-anchors, so this is the
    # only correct reference for checking the pass-through across a pause.
    anchors = []
    for index, pose in enumerate(human_poses):
        if pause_at is not None and pause_at <= index < pause_at + 20:
            # Paused tick: capture.py calls stop() and sends no command.
            retargetor.stop()
            commanded.append(commanded[-1].copy() if commanded else home_pose.copy())
            paused_flags.append(True)
            anchors.append(anchors[-1] if anchors else (pose.copy(), home_pose.copy()))
            continue
        action, _ = retargetor.get_action({hand_side: {"wrist": pose}})
        commanded.append(action)
        paused_flags.append(False)
        anchors.append(
            (
                retargetor.init_human_pose[hand_side].copy(),
                retargetor.init_robot_pose[hand_side].copy(),
            )
        )

    return retargetor, home_pose, commanded, paused_flags, anchors


def print_stats(human_poses, retargetor, home_pose, commanded,
                paused_commanded, paused_flags):
    """Checks [1]-[3] use the uninterrupted run; check [4] uses the paused run.

    They have to be separate runs: stop() deliberately re-anchors both the human
    and the robot pose, so after a resume the commanded pose is no longer
    ``home + (human - human_0)`` for the *original* anchor pair. Mixing the two
    would make the clutch look like a pass-through violation.
    """
    device2wrist = retargetor.device2wrist[:3, :3]
    human = np.array(human_poses)
    robot = np.array(commanded)
    anchor = human_poses[0]

    print("=" * 72)
    print("OpenArm retargeting stats  (arm_name='openarm', teleop_name='vive')")
    print("=" * 72)
    print(f"frames: {len(commanded)}   device2wrist det: "
          f"{np.linalg.det(device2wrist):+.12f}")

    # --- translation: must be 1:1, unscaled -------------------------------
    print("\n[1] translation range per axis (metres) -- must match exactly")
    human_t = human[:, :3, 3] - anchor[:3, 3]
    robot_t = robot[:, :3, 3] - home_pose[:3, 3]
    # Per-FRAME error, not a min/max range comparison: a symmetric range would
    # hide a sign flip or an axis swap entirely.
    per_frame_error = np.abs(robot_t - human_t)
    worst_translation = float(per_frame_error.max())
    for axis in range(3):
        h_lo, h_hi = human_t[:, axis].min(), human_t[:, axis].max()
        r_lo, r_hi = robot_t[:, axis].min(), robot_t[:, axis].max()
        print(f"    {AXIS_LABELS[axis]}: human [{h_lo:+.6f}, {h_hi:+.6f}]   "
              f"robot [{r_lo:+.6f}, {r_hi:+.6f}]   "
              f"max per-frame err {per_frame_error[:, axis].max():.3e}")
    print(f"    worst per-frame translation error: {worst_translation:.3e}"
          f"   {'OK' if worst_translation < 1e-12 else 'FAIL'}")

    # --- rotation: undo the conjugation, must recover the input exactly ---
    print("\n[2] rotation delta round-trip (undo the D2W conjugation)")
    max_residual_deg = 0.0
    max_input_angle_deg = 0.0
    max_magnitude_error_deg = 0.0
    for human_pose, robot_pose in zip(human_poses, commanded):
        input_delta = np.linalg.inv(anchor[:3, :3]) @ human_pose[:3, :3]
        commanded_delta = np.linalg.inv(home_pose[:3, :3]) @ robot_pose[:3, :3]
        recovered = device2wrist @ commanded_delta @ device2wrist.T
        residual = np.rad2deg(rotation_angle(recovered.T @ input_delta))
        max_residual_deg = max(max_residual_deg, residual)
        max_input_angle_deg = max(
            max_input_angle_deg, np.rad2deg(rotation_angle(input_delta))
        )
        max_magnitude_error_deg = max(
            max_magnitude_error_deg,
            abs(np.rad2deg(rotation_angle(commanded_delta))
                - np.rad2deg(rotation_angle(input_delta))),
        )
    print(f"    max input rotation delta magnitude : {max_input_angle_deg:9.4f} deg")
    print(f"    max |commanded| - |input| magnitude: {max_magnitude_error_deg:.3e} deg")
    print(f"    max angular difference (residual)  : {max_residual_deg:.3e} deg"
          f"   {'OK -- nothing clamped' if max_residual_deg < 1e-6 else 'FAIL'}")

    # --- determinants and NaN --------------------------------------------
    print("\n[3] commanded rotation validity")
    dets = np.array([np.linalg.det(pose[:3, :3]) for pose in commanded])
    det_error = float(np.abs(dets - 1.0).max())
    nan_count = int(np.count_nonzero(~np.isfinite(robot)))
    orth_error = float(
        max(np.abs(pose[:3, :3].T @ pose[:3, :3] - np.eye(3)).max()
            for pose in commanded)
    )
    print(f"    max |det - 1|      : {det_error:.3e}"
          f"   {'OK' if det_error < 1e-9 else 'FAIL'}")
    print(f"    max |R^T R - I|    : {orth_error:.3e}")
    print(f"    NaN / inf count    : {nan_count}"
          f"   {'OK' if nan_count == 0 else 'FAIL'}")

    # --- clutch -----------------------------------------------------------
    print("\n[4] clutch (pause -> resume must not jump)")
    pause_indices = [i for i, flag in enumerate(paused_flags) if flag]
    clutch_ok = False
    if not pause_indices:
        # Not a pass: the clutch was never exercised, so nothing was proven.
        print("    FAIL: no pause in this run -- lower --pause-at or raise --frames")
        jump_t = jump_r = float("inf")
    elif pause_indices[0] == 0 or pause_indices[-1] + 1 >= len(paused_commanded):
        print("    FAIL: the pause window touches an end of the run, so there is"
              " no before/after pair -- adjust --pause-at / --frames")
        jump_t = jump_r = float("inf")
    else:
        clutch_ok = True
        last_paused = pause_indices[-1]
        before = paused_commanded[pause_indices[0] - 1]
        after = paused_commanded[last_paused + 1]
        jump_t = float(np.linalg.norm(after[:3, 3] - before[:3, 3]))
        jump_r = np.rad2deg(
            rotation_angle(before[:3, :3].T @ after[:3, :3])
        )
        human_drift = float(
            np.linalg.norm(
                human_poses[last_paused + 1][:3, 3]
                - human_poses[pause_indices[0] - 1][:3, 3]
            )
        )
        human_spin = np.rad2deg(
            rotation_angle(
                human_poses[pause_indices[0] - 1][:3, :3].T
                @ human_poses[last_paused + 1][:3, :3]
            )
        )
        print(f"    paused frames             : {len(pause_indices)}")
        print(f"    human drift while paused  : {human_drift:.6f} m,"
              f" {human_spin:.2f} deg")
        print(f"    commanded translation jump: {jump_t:.3e} m"
              f"   {'OK' if jump_t < 1e-12 else 'FAIL'}")
        print(f"    commanded rotation jump   : {jump_r:.3e} deg"
              f"   {'OK' if jump_r < 1e-9 else 'FAIL'}")

    ok = (
        worst_translation < 1e-12
        and max_residual_deg < 1e-6
        and det_error < 1e-9
        and nan_count == 0
        and clutch_ok
        and jump_t < 1e-12
        and jump_r < 1e-9
    )
    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    print("=" * 72)
    return ok


def draw_triad(axis, origin, rotation, scale, alpha=1.0, linewidth=2.4):
    for index in range(3):
        direction = rotation[:, index] * scale
        axis.plot(
            [origin[0], origin[0] + direction[0]],
            [origin[1], origin[1] + direction[1]],
            [origin[2], origin[2] + direction[2]],
            color=AXIS_COLORS[index],
            linewidth=linewidth,
            alpha=alpha,
        )


def write_video(frames, out_path, fps):
    """Pipe raw RGB frames straight into ffmpeg.

    imageio's ffmpeg/pyav backends are not installed in this environment, but
    /usr/bin/ffmpeg is, so talk to it directly instead of adding a dependency.
    """
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    height, width = frames[0].shape[:2]
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        out_path,
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_path}")


def render(human_poses, commanded, paused_flags, anchors, out_path, fps=20,
           device2wrist=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    human = np.array(human_poses)
    robot = np.array(commanded)

    def limits(points):
        center = (points.max(axis=0) + points.min(axis=0)) / 2.0
        span = max(float((points.max(axis=0) - points.min(axis=0)).max()), 0.2) * 0.60
        return center, span + 0.05

    human_center, human_span = limits(human[:, :3, 3])
    robot_center, robot_span = limits(robot[:, :3, 3])

    frames = []
    figure = plt.figure(figsize=(12.8, 6.4), dpi=100)
    for index in range(len(commanded)):
        figure.clf()
        paused = paused_flags[index]
        panels = (
            ("human wrist  (VIVE tracker input)", human, human_center, human_span),
            ("commanded robot wrist  (hand_base_link)", robot, robot_center, robot_span),
        )
        for panel_index, (title, data, center, span) in enumerate(panels):
            axis = figure.add_subplot(1, 2, panel_index + 1, projection="3d")
            path = data[: index + 1, :3, 3]
            axis.plot(path[:, 0], path[:, 1], path[:, 2],
                      color="#999999", linewidth=1.0)
            # Fading trail of past orientations shows whether rotation snaps.
            for back, alpha in ((30, 0.18), (20, 0.28), (10, 0.42)):
                if index - back >= 0:
                    draw_triad(axis, data[index - back][:3, 3],
                               data[index - back][:3, :3], span * 0.32,
                               alpha=alpha, linewidth=1.6)
            draw_triad(axis, data[index][:3, 3], data[index][:3, :3],
                       span * 0.62, linewidth=3.4)
            axis.set_xlim(center[0] - span, center[0] + span)
            axis.set_ylim(center[1] - span, center[1] + span)
            axis.set_zlim(center[2] - span, center[2] + span)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_zlabel("z")
            axis.set_title(title, fontsize=11)
            axis.view_init(elev=22, azim=-58)

        state = "PAUSED (clutch open)" if paused else "engaged"
        figure.suptitle(
            f"OpenArm retargeting  frame {index + 1}/{len(commanded)}   [{state}]"
            "     axes: X red, Y green, Z blue",
            fontsize=13,
        )

        # Per-frame numeric proof that the rotation passes through unchanged.
        if device2wrist is not None and not paused:
            human_anchor, robot_anchor = anchors[index]
            input_delta = np.linalg.inv(human_anchor[:3, :3]) @ human[index][:3, :3]
            commanded_delta = np.linalg.inv(robot_anchor[:3, :3]) @ robot[index][:3, :3]
            recovered = device2wrist @ commanded_delta @ device2wrist.T
            caption = (
                f"|input rotation delta| = "
                f"{np.rad2deg(rotation_angle(input_delta)):7.2f} deg     "
                f"|commanded delta| = "
                f"{np.rad2deg(rotation_angle(commanded_delta)):7.2f} deg     "
                f"round-trip residual = "
                f"{np.rad2deg(rotation_angle(recovered.T @ input_delta)):.2e} deg"
            )
        else:
            caption = "clutch open: stop() re-anchors every tick, robot holds still"
        figure.text(0.5, 0.045, caption, ha="center", fontsize=11,
                    family="monospace",
                    color="#b03030" if paused else "#202020")

        figure.canvas.draw()
        image = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
        frames.append(image)
    plt.close(figure)

    write_video(frames, out_path, fps)
    print(f"wrote {len(frames)} frames to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", default=None, help="output video path (.mp4)")
    parser.add_argument("--stats", action="store_true", help="print numeric checks")
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--hand-side", default="Right", choices=["Right", "Left"])
    parser.add_argument("--pause-at", type=int, default=110,
                        help="frame index where the clutch opens; -1 to disable")
    args = parser.parse_args()

    human_poses = make_human_trajectory(args.frames)
    pause_at = None if args.pause_at < 0 else args.pause_at

    # Uninterrupted run: proves the 1:1 pass-through.
    retargetor, home_pose, commanded, _, _ = run_retargetor(
        human_poses, hand_side=args.hand_side, pause_at=None
    )
    # Clutched run: proves pause -> resume is a zero-magnitude step.
    _, _, paused_commanded, paused_flags, paused_anchors = run_retargetor(
        human_poses, hand_side=args.hand_side, pause_at=pause_at
    )

    ok = True
    if args.stats:
        ok = print_stats(
            human_poses, retargetor, home_pose, commanded,
            paused_commanded, paused_flags,
        )
    if args.render:
        render(
            human_poses, paused_commanded, paused_flags, paused_anchors,
            args.render, fps=args.fps,
            device2wrist=retargetor.device2wrist[:3, :3],
        )

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
