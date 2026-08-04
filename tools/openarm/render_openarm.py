#!/usr/bin/env python
"""Render an OpenArm v10 motion to an mp4 with MuJoCo (headless / EGL).

Typical uses::

    # built-in synthetic motion, 2x2 multi-view grid
    python tools/openarm/render_openarm.py --demo sweep --render /tmp/sweep.mp4 --stats

    # a recorded (N, 28) trajectory through the right wrist camera
    python tools/openarm/render_openarm.py --traj traj.npy --camera wrist_right \
        --render /tmp/wrist.mp4 --fps 30

    # sanity-check a trajectory without writing a video
    python tools/openarm/render_openarm.py --traj traj.npy --stats --strict

Exit codes
    0  success
    1  unexpected failure
    2  bad command line (argparse)
    3  MuJoCo could not create an offscreen render context (see MUJOCO_GL)
    4  --strict and the trajectory had NaNs or joint-limit violations
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from paradex.simulator.openarm_mujoco import (  # noqa: E402
    ACTUATED_JOINT_NAMES,
    JOINT_GROUPS,
    N_ACTUATED,
    OpenArmMujoco,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_RENDER_BACKEND = 3
EXIT_VALIDATION = 4

DEMOS = ("sweep", "home", "reach", "wave")

#: cap on the number of individual limit violations kept for reporting
MAX_REPORTED_VIOLATIONS = 200


# --------------------------------------------------------------------------- #
# trajectory sources
# --------------------------------------------------------------------------- #


def _lerp(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)[:, None]
    s = 0.5 - 0.5 * np.cos(np.pi * s)  # ease in / out
    return a[None, :] * (1 - s) + b[None, :] * s


def _idx(name: str) -> int:
    return ACTUATED_JOINT_NAMES.index(name)


def make_demo(
    name: str, n_frames: int, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Build an ``(n_frames, 28)`` synthetic trajectory inside the joint limits."""
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError(f"--frames must be >= 1, got {n_frames}")
    mid = 0.5 * (lower + upper)
    span = 0.5 * (upper - lower)
    home = OpenArmMujoco.home_qpos()
    t = np.linspace(0.0, 1.0, n_frames)

    if name == "home":
        traj = _lerp(np.zeros(N_ACTUATED), home, n_frames)

    elif name == "sweep":
        # every joint sweeps its own range, phase-shifted so nothing moves in
        # lockstep -- the harshest smoke test for the renderer.
        traj = np.zeros((n_frames, N_ACTUATED))
        for j in range(N_ACTUATED):
            phase = 2.0 * np.pi * j / N_ACTUATED
            traj[:, j] = mid[j] + 0.85 * span[j] * np.sin(2.0 * np.pi * t + phase)

    elif name == "reach":
        # both arms swing forward and the hands close on the way out
        target = home.copy()
        target[_idx("openarm_left_joint1")] = -0.9
        target[_idx("openarm_right_joint1")] = 0.9
        target[_idx("openarm_left_joint2")] = -0.6
        target[_idx("openarm_right_joint2")] = 0.6
        target[_idx("openarm_left_joint4")] = 1.1
        target[_idx("openarm_right_joint4")] = 1.1
        target[_idx("openarm_head_pitch")] = 0.55
        for side in ("left", "right"):
            target[_idx(f"{side}_hand_thumb_1_joint")] = 1.0
            target[_idx(f"{side}_hand_thumb_2_joint")] = 0.45
            for finger in ("index", "middle", "ring", "little"):
                target[_idx(f"{side}_hand_{finger}_1_joint")] = 1.4
        half = max(1, n_frames // 2)
        out = _lerp(home, target, half)
        # drop back's duplicate first row so the apex is not held for 2 frames
        back = _lerp(target, home, n_frames - half + 1)[1:]
        traj = np.vstack([out, back])

    elif name == "wave":
        traj = np.tile(home, (n_frames, 1))
        traj[:, _idx("openarm_right_joint1")] = 0.9
        traj[:, _idx("openarm_right_joint2")] = 0.7
        traj[:, _idx("openarm_right_joint4")] = 1.3
        traj[:, _idx("openarm_right_joint6")] = 0.6 * np.sin(6.0 * np.pi * t)
        traj[:, _idx("openarm_head_yaw")] = 0.8 * np.sin(2.0 * np.pi * t)
        traj[:, _idx("openarm_head_pitch")] = 0.35 + 0.25 * np.sin(4.0 * np.pi * t)
        for finger in ("index", "middle", "ring", "little"):
            traj[:, _idx(f"right_hand_{finger}_1_joint")] = 0.7 + 0.7 * np.sin(
                6.0 * np.pi * t + 1.0
            )

    else:  # pragma: no cover - argparse restricts the choices
        raise ValueError(f"unknown demo {name!r}, expected one of {DEMOS}")

    return np.clip(traj, lower, upper)


def load_trajectory(path: str) -> np.ndarray:
    """Load an ``(N, 28)`` trajectory from ``.npy``.

    Accepted layouts:

    * a plain ``(N, 28)`` float array in :data:`ACTUATED_JOINT_NAMES` order,
    * a pickled ``dict`` of ``joint_name -> (N,)`` (missing joints default to 0),
    * a pickled list/array of per-frame ``dict``s.
    """
    raw = np.load(path, allow_pickle=True)

    # A single (28,) frame is a legal degenerate trajectory.
    if isinstance(raw, np.ndarray) and raw.dtype != object and raw.ndim == 1:
        raw = raw.reshape(1, -1)

    if isinstance(raw, np.ndarray) and raw.ndim == 2:
        # object-dtype 2-D arrays happen when a list of equal-length rows is
        # pickled; they are still a numeric trajectory.
        try:
            arr = np.asarray(raw.tolist() if raw.dtype == object else raw, dtype=float)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.ndim == 2:
            if arr.shape[1] != N_ACTUATED:
                raise ValueError(
                    f"{path}: expected (N, {N_ACTUATED}) joint array, got "
                    f"{arr.shape}. Joint order: {ACTUATED_JOINT_NAMES}"
                )
            return arr

    obj = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else raw

    if isinstance(obj, dict):
        lengths = {len(np.atleast_1d(v)) for v in obj.values()}
        if len(lengths) != 1:
            raise ValueError(f"{path}: named arrays have inconsistent lengths {lengths}")
        n = lengths.pop()
        unknown = [k for k in obj if k not in ACTUATED_JOINT_NAMES]
        if unknown:
            print(f"[render_openarm] ignoring non-actuated key(s): {unknown}")
        arr = np.zeros((n, N_ACTUATED))
        for name, values in obj.items():
            if name in ACTUATED_JOINT_NAMES:
                arr[:, _idx(name)] = np.asarray(values, dtype=float).reshape(n)
        return arr

    if isinstance(obj, (list, tuple, np.ndarray)) and len(obj) and isinstance(
        obj[0], dict
    ):
        arr = np.zeros((len(obj), N_ACTUATED))
        unknown = sorted(
            {k for frame in obj for k in frame if k not in ACTUATED_JOINT_NAMES}
        )
        if unknown:
            print(f"[render_openarm] ignoring non-actuated key(s): {unknown}")
        for i, frame in enumerate(obj):
            for name, value in frame.items():
                if name in ACTUATED_JOINT_NAMES:
                    arr[i, _idx(name)] = float(value)
        return arr

    raise ValueError(
        f"{path}: unsupported .npy layout (type={type(obj)}). Expected an "
        f"(N, {N_ACTUATED}) array or a dict of joint_name -> (N,)."
    )


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #


def print_stats(
    traj: np.ndarray,
    applied: np.ndarray,
    report: Dict[str, object],
    render_seconds: float,
    n_frames: int,
    max_mimic_residual: float,
) -> None:
    print("")
    print("=" * 78)
    print("OpenArm trajectory statistics")
    print("=" * 78)
    print(f"frames                 : {n_frames}")
    print(f"commanded shape        : {traj.shape}")
    if render_seconds > 0:
        print(
            f"render wall time       : {render_seconds:.2f} s "
            f"({n_frames / render_seconds:.1f} fps achieved)"
        )
    print(f"NaN / non-finite values: {report['n_nan']}")
    print(f"joint-limit violations : {report['n_violations']}")
    print(f"max mimic residual     : {max_mimic_residual:.3e} rad")
    if report["violations"]:
        print("  first violations:")
        for name, value, lo, hi in report["violations"][:10]:
            print(f"    {name:<28} {value:+.4f} not in [{lo:+.4f}, {hi:+.4f}]")
    print("")
    print(f"{'joint':<30}{'min':>10}{'max':>10}{'mean':>10}{'range':>10}")
    print("-" * 78)
    group_of = {}
    for group, sl in JOINT_GROUPS.items():
        for name in ACTUATED_JOINT_NAMES[sl]:
            group_of[name] = group
    last_group = None
    with warnings.catch_warnings():
        # an all-NaN joint column is expected on the NaN-rejection path
        warnings.simplefilter("ignore", RuntimeWarning)
        for j, name in enumerate(ACTUATED_JOINT_NAMES):
            group = group_of[name]
            if group != last_group:
                print(f"[{group}]")
                last_group = group
            col = traj[:, j]
            print(
                f"  {name:<28}{np.nanmin(col):>10.4f}{np.nanmax(col):>10.4f}"
                f"{np.nanmean(col):>10.4f}{np.nanmax(col) - np.nanmin(col):>10.4f}"
            )
    if applied.size and applied.shape == traj.shape:
        err = np.abs(applied - traj)
        print("-" * 78)
        print(
            f"achieved vs commanded  : max |err| = {err.max():.5f} rad "
            f"({ACTUATED_JOINT_NAMES[int(np.argmax(err.max(axis=0)))]})"
        )
    print("=" * 78)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_openarm.py",
        description="Render an OpenArm v10 joint trajectory to video with MuJoCo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--urdf",
        default=None,
        help="OpenArm URDF; defaults to rsc/robot/openarm_v10/... then the "
             "absolute openarm_wristcam_bundle path",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--traj", default=None,
                        help="recorded trajectory .npy: (N,28) or dict of named arrays")
    source.add_argument("--demo", default=None, choices=DEMOS,
                        help="built-in synthetic motion")
    parser.add_argument("--frames", type=int, default=120,
                        help="number of frames for --demo")
    parser.add_argument(
        "--camera",
        default="grid",
        help="front|side|top|shoulder|closeup|wrist_left|wrist_right|grid, or a "
             "comma-separated list to tile",
    )
    parser.add_argument("--render", default=None, help="output .mp4 path")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--mode", default="kinematic",
                        choices=("kinematic", "position"))
    parser.add_argument("--settle", type=float, default=0.05,
                        help="seconds of physics per frame in --mode position")
    parser.add_argument("--stats", action="store_true",
                        help="print per-joint statistics and health counters")
    parser.add_argument(
        "--strict", action="store_true",
        help=f"exit {EXIT_VALIDATION} if the trajectory has NaNs or leaves the "
             "joint limits (default: clamp and warn)",
    )
    parser.add_argument("--no-annotate", action="store_true",
                        help="do not draw the camera name on each tile")
    parser.add_argument("--self-collision", action="store_true",
                        help="enable contacts (off by default; the shipped "
                             "collision meshes self-intersect in legal poses)")
    parser.add_argument("--dump-frames", default=None,
                        help="also write every rendered frame as PNG into this dir")
    parser.add_argument("--list-cameras", action="store_true",
                        help="print the available camera names and exit")
    return parser


def _parse_camera(spec: str) -> object:
    if "," in spec:
        return [c.strip() for c in spec.split(",") if c.strip()]
    return spec


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.traj is not None and not args.traj.strip():
        print("[render_openarm] --traj was empty; pass a path or use --demo")
        return EXIT_ERROR
    if args.frames < 1:
        print(f"[render_openarm] --frames must be >= 1, got {args.frames}")
        return EXIT_ERROR

    t_load = time.time()
    try:
        sim = OpenArmMujoco(
            urdf_path=args.urdf,
            mode=args.mode,
            self_collision=args.self_collision,
            offwidth=max(1920, args.width),
            offheight=max(1080, args.height),
        )
    except FileNotFoundError as exc:
        print(f"[render_openarm] {exc}")
        return EXIT_ERROR
    except Exception as exc:  # compile failure, missing joints, ...
        print(f"[render_openarm] could not build the model: "
              f"{type(exc).__name__}: {exc}")
        return EXIT_ERROR
    print(f"[render_openarm] model ready in {time.time() - t_load:.2f} s")

    if args.list_cameras:
        print("cameras:", ", ".join(sim.camera_names), "+ 'grid'", "(grid =",
              ", ".join(sim.grid_cameras) + ")")
        sim.close()
        return EXIT_OK

    # ---- camera (validated up front, even without --render) -------------- #
    camera = _parse_camera(args.camera)
    wanted = camera if isinstance(camera, list) else ([] if camera == "grid"
                                                      else [camera])
    unknown_cams = [c for c in wanted if c not in sim.camera_names]
    if not wanted and camera != "grid":
        unknown_cams = [args.camera]
    if unknown_cams:
        print(f"[render_openarm] unknown camera(s) {unknown_cams}; available: "
              f"{sim.camera_names + ['grid']}")
        sim.close()
        return EXIT_ERROR

    # ---- trajectory --------------------------------------------------- #
    if args.traj:
        try:
            traj = load_trajectory(args.traj)
        except Exception as exc:
            print(f"[render_openarm] failed to load {args.traj}: {exc}")
            sim.close()
            return EXIT_ERROR
        print(f"[render_openarm] loaded {args.traj} -> {traj.shape}")
    else:
        demo = args.demo or "sweep"
        try:
            traj = make_demo(demo, args.frames, sim.joint_lower, sim.joint_upper)
        except Exception as exc:
            print(f"[render_openarm] could not build demo {demo!r}: {exc}")
            sim.close()
            return EXIT_ERROR
        print(f"[render_openarm] demo '{demo}' -> {traj.shape}")

    if traj.shape[0] == 0:
        print("[render_openarm] empty trajectory, nothing to do")
        sim.close()
        return EXIT_ERROR

    # ---- validation ---------------------------------------------------- #
    # Only the first MAX_REPORTED_VIOLATIONS are retained; a long bad trajectory
    # would otherwise build a multi-hundred-MB list nobody ever reads.
    n_nan = 0
    n_violations = 0
    violations: List[Tuple[str, float, float, float]] = []
    for row in traj:
        rep = sim.check_qpos(row)
        n_nan += int(rep["n_nan"])
        n_violations += int(rep["n_violations"])
        if len(violations) < MAX_REPORTED_VIOLATIONS:
            violations.extend(rep["violations"][:MAX_REPORTED_VIOLATIONS])
    report: Dict[str, object] = {
        "n_nan": n_nan,
        "n_violations": n_violations,
        "violations": violations,
    }
    if n_nan:
        # NaN/Inf is always fatal -- rendering it would silently produce garbage.
        print(f"[render_openarm] ERROR: {n_nan} non-finite joint value(s)")
        if args.stats:
            print_stats(traj, np.zeros((0, 0)), report, 0.0, 0, float("nan"))
        sim.close()
        return EXIT_VALIDATION
    if n_violations:
        print(
            f"[render_openarm] WARNING: {n_violations} joint-limit violation(s); "
            f"{'aborting (--strict)' if args.strict else 'clamping'}"
        )
        for name, value, lo, hi in violations[:10]:
            print(f"    {name} {value:+.4f} not in [{lo:+.4f}, {hi:+.4f}]")
        if args.strict:
            if args.stats:
                print_stats(traj, np.zeros((0, 0)), report, 0.0, 0, float("nan"))
            sim.close()
            return EXIT_VALIDATION
    # violations are already reported above; keep the render loop quiet
    sim.verbose = False

    if args.mode == "position":
        # Start *at* the first commanded pose, otherwise the whole clip is the
        # controller catching up from zero (the arm wrist joints only get 7 Nm).
        sim.reset(traj[0], on_violation="clamp")
        sim.settle(2.0)

    # ---- render --------------------------------------------------------- #
    applied = np.zeros_like(traj)
    max_residual = 0.0
    n_frames = 0
    render_seconds = 0.0
    dump_dir = args.dump_frames
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)

    def _dump(index: int, frame: np.ndarray) -> None:
        if not dump_dir:
            return
        png = os.path.join(dump_dir, f"frame_{index:05d}.png")
        if not cv2.imwrite(png, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
            print(f"[render_openarm] WARNING: could not write {png}")

    written_path = None
    try:
        if args.render:
            with sim.recorder(
                args.render,
                fps=args.fps,
                camera=camera,
                width=args.width,
                height=args.height,
                annotate=not args.no_annotate,
            ) as rec:
                for i, q in enumerate(traj):
                    applied[i] = sim.set_qpos(q, on_violation="clamp")
                    if args.mode == "position":
                        sim.settle(args.settle)
                        applied[i] = sim.get_qpos()
                    max_residual = max(max_residual, sim.mimic_residual())
                    _dump(i, rec.grab())
                n_frames = rec.n_frames
            # rec.elapsed excludes the ffmpeg re-encode done by close()
            render_seconds = rec.elapsed
            written_path = rec.result_path
            if written_path is None:
                print("[render_openarm] ERROR: no video was produced")
                sim.close()
                return EXIT_ERROR
        else:
            t0 = time.time()
            for i, q in enumerate(traj):
                applied[i] = sim.set_qpos(q, on_violation="clamp")
                if args.mode == "position":
                    sim.settle(args.settle)
                    applied[i] = sim.get_qpos()
                max_residual = max(max_residual, sim.mimic_residual())
                if dump_dir:
                    _dump(i, sim.render(camera=camera, width=args.width,
                                        height=args.height,
                                        annotate=not args.no_annotate))
            n_frames = len(traj)
            render_seconds = time.time() - t0
            print("[render_openarm] no --render given: simulated only, no video")
    except RuntimeError as exc:
        msg = str(exc)
        print(f"[render_openarm] ERROR: {msg}")
        sim.close()
        if "render context" in msg or "EGL" in msg or "MUJOCO_GL" in msg:
            return EXIT_RENDER_BACKEND
        return EXIT_ERROR
    except Exception as exc:
        print(f"[render_openarm] ERROR: {type(exc).__name__}: {exc}")
        sim.close()
        return EXIT_ERROR

    if args.stats:
        print_stats(traj, applied, report, render_seconds, n_frames, max_residual)

    sim.close()
    if written_path:
        print(f"[render_openarm] done -> {written_path}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
