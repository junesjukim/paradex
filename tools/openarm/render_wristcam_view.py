#!/usr/bin/env python3
"""Render what the OpenArm wrist cameras see, next to a third-person view.

This is the visual proof that ``paradex/robot/openarm/wristcam.py`` composes the
``link7 -> *_wrist_camera_link -> optical`` chain correctly.  A MuJoCo camera is
planted at the *computed* optical frame and flown over a scripted arm
trajectory.  If the composed pose were wrong, the wrist pane would obviously not
be looking at the hand.

What to look for
----------------
The camera and the hand are both rigidly bolted to ``link7``, so as the **arm**
moves the hand stays put in the wrist pane and the *world* swings behind it.
What must move in the wrist pane is the **fingers**, when the hand joints are
driven.  A wrist view staring at empty space, or at the back of the arm, means
the transform chain is wrong.

Usage
-----
::

    python tools/openarm/render_wristcam_view.py --side both --demo \\
        --render /tmp/u14.mp4 --stats

    python tools/openarm/render_wristcam_view.py --side left \\
        --traj my_traj.npy --roll-180 --render /tmp/rolled.mp4

``--traj`` takes a ``(T, N)`` ``.npy`` with ``N`` in ``{14, 16, 40}``; see
``paradex.robot.openarm.wristcam.resolve_qpos`` for the layouts.

Notes
-----
* MuJoCo silently ignores the URDF's 12 ``<mimic>`` joints, so this tool applies
  the mimic law itself before writing ``qpos``.
* MuJoCo's ``qpos`` order is URDF declaration order, which is **not** pinocchio's
  order (pinocchio sorts a body's child joints alphabetically).  Every index here
  is resolved by joint name.
* A bare URDF carries no lights and caps offscreen rendering at 640x480, so this
  tool adds lights and raises ``visual.global_.offwidth/offheight`` before
  compiling.  Without that the wrist pane comes out a near-black silhouette.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from paradex.robot.openarm import wristcam as wc  # noqa: E402


# --------------------------------------------------------------------------- #
# Quaternion helpers (MuJoCo order: w, x, y, z)
# --------------------------------------------------------------------------- #


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> MuJoCo ``(w, x, y, z)`` quaternion."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera quaternion looking from ``eye`` at ``target``.

    A MuJoCo camera looks down its own **-Z**, with +X right and +Y up.
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    R = np.column_stack([right, true_up, -fwd])  # camera looks down -Z
    return mat_to_quat(R)


# --------------------------------------------------------------------------- #
# Model assembly
# --------------------------------------------------------------------------- #

WRIST_CAM_PREFIX = "u14_wristcam"
THIRD_PERSON_CAM = "u14_third_person"


def mujoco_cam_in_camera_link(
    side: str,
    *,
    optical: bool,
    subframe: str,
    roll_180: bool,
    urdf_path: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Pose of the MuJoCo camera relative to the ``*_wrist_camera_link`` body.

    MuJoCo cameras look down **-Z** with +Y up (OpenGL); our optical frame looks
    down **+Z** with +Y down (OpenCV).  The two differ by ``Rx(pi)``, so::

        camera_link_from_mujoco_cam = camera_link_from_optical @ Rx(pi)

    With ``optical=False`` the MuJoCo camera is planted on the raw REP-103 frame
    instead -- a deliberately wrong placement, kept as a diagnostic: it looks
    along ``link -Z``, i.e. sideways, which is exactly what a forgotten optical
    rotation looks like.
    """
    body_from_cam = wc.wrist_camera_pose_in_link7(
        side, optical=optical, subframe=subframe, roll_180=roll_180, urdf_path=urdf_path
    )
    # Re-express relative to the camera_link body (the MuJoCo parent), not link7.
    link7_from_body = wc.wrist_camera_pose_in_link7(side, urdf_path=urdf_path)
    rel = wc.invert_transform(link7_from_body) @ body_from_cam
    rel = rel @ wc.T_OPTICAL_FROM_MUJOCO_CAM
    return rel[:3, 3].copy(), mat_to_quat(rel[:3, :3])


def build_model(
    sides: Sequence[str],
    *,
    urdf_path: str,
    width: int,
    height: int,
    fovy_deg: float,
    optical: bool,
    subframe: str,
    roll_180: bool,
    third_person_size: Tuple[int, int],
):
    """Compile a MuJoCo model with wrist cameras, a third-person camera and lights."""
    import mujoco

    spec = mujoco.MjSpec.from_file(urdf_path)

    # Offscreen framebuffer: a bare URDF defaults to 640x480 and Renderer()
    # refuses anything larger.
    spec.visual.global_.offwidth = max(width, third_person_size[0], 640)
    spec.visual.global_.offheight = max(height, third_person_size[1], 480)

    # A bare URDF has no lights at all -> near-black silhouettes.
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.specular = [0.2, 0.2, 0.2]
    world = spec.worldbody
    for i, (pos, direction) in enumerate(
        [
            ((1.5, 1.0, 2.5), (-0.4, -0.3, -1.0)),
            ((-1.5, -1.0, 2.0), (0.5, 0.4, -1.0)),
            ((0.0, -2.0, 1.0), (0.0, 1.0, -0.3)),
        ]
    ):
        d = np.asarray(direction, dtype=float)
        world.add_light(
            name=f"u14_light_{i}",
            pos=list(pos),
            dir=list(d / np.linalg.norm(d)),
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            castshadow=1 if i == 0 else 0,
            diffuse=[0.55, 0.55, 0.55],
            specular=[0.15, 0.15, 0.15],
        )

    # A textured floor. It is not decoration: a static camera over a moving arm
    # and a moving camera over a static world look identical without a textured
    # background, so the checkerboard is what makes the wrist pane's motion
    # readable.
    spec.add_texture(
        name="u14_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.32, 0.38, 0.48],
        rgb2=[0.06, 0.07, 0.10],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="u14_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.24, 0.26, 0.30],
        rgb2=[0.36, 0.39, 0.44],
        width=300,
        height=300,
    )
    mat = spec.add_material(name="u14_floor_mat", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "u14_floor_tex"
    world.add_geom(
        name="u14_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        material="u14_floor_mat",
        contype=0,
        conaffinity=0,
    )

    for side in sides:
        pos, quat = mujoco_cam_in_camera_link(
            side,
            optical=optical,
            subframe=subframe,
            roll_180=roll_180,
            urdf_path=urdf_path,
        )
        body = spec.body(wc.camera_link_frame(side))
        body.add_camera(
            name=f"{WRIST_CAM_PREFIX}_{side}",
            pos=list(pos),
            quat=list(quat),
            fovy=fovy_deg,
        )

    eye = (0.95, -0.88, 0.88)
    target = (0.16, 0.0, 0.52)
    world.add_camera(
        name=THIRD_PERSON_CAM,
        pos=list(eye),
        quat=list(look_at_quat(eye, target)),
        fovy=52.0,
    )

    model = spec.compile()
    return model


# --------------------------------------------------------------------------- #
# Trajectories
# --------------------------------------------------------------------------- #


def _ramp(t: np.ndarray, start: float, span: float) -> np.ndarray:
    """Raised-cosine bump: 0 -> 1 -> 0 across ``[start, start + span]``."""
    u = np.clip((t - start) / span, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * u))


def demo_trajectory(n_frames: int) -> List[Dict[str, float]]:
    """A scripted bimanual motion designed to exercise the wrist view.

    Three overlapping phases: the elbow/shoulder swing the arm through the
    workspace, then the wrist rolls (``joint7``) so the world spins behind a
    stationary hand, then the fingers close and open inside the wrist frame.
    """
    t = np.linspace(0.0, 1.0, max(2, n_frames))
    a = _ramp(t, 0.00, 0.42)  # shoulder + elbow
    b = _ramp(t, 0.30, 0.42)  # wrist roll
    c = _ramp(t, 0.58, 0.42)  # fingers

    frames: List[Dict[str, float]] = []
    for i in range(len(t)):
        q: Dict[str, float] = {}
        q["openarm_head_pitch"] = 0.35 * a[i]
        q["openarm_head_yaw"] = 0.0
        for side, sign in (("left", 1.0), ("right", -1.0)):
            p = f"openarm_{side}_"
            q[p + "joint1"] = -0.45 * c[i]
            q[p + "joint2"] = -0.75 * a[i]
            q[p + "joint3"] = 0.35 * sign * b[i]
            q[p + "joint4"] = 1.57 + 0.60 * a[i] - 0.35 * c[i]
            q[p + "joint5"] = sign * 1.57
            q[p + "joint6"] = 0.45 * sign * b[i]
            q[p + "joint7"] = 1.30 * sign * b[i]

            h = f"{side}_hand_"
            grip = c[i]
            for finger in ("index", "middle", "ring", "little"):
                q[h + f"{finger}_1_joint"] = 1.35 * grip
            q[h + "thumb_1_joint"] = 1.10 * grip
            q[h + "thumb_2_joint"] = 0.45 * grip
        frames.append(wc.apply_mimic_joints(q))
    return frames


def load_trajectory(path: str, urdf_path: Optional[str]) -> List[Dict[str, float]]:
    """Load a ``(T, N)`` joint trajectory as a list of ``{joint_name: value}``.

    ``N`` may be 14, 16 or ``model.nq`` -- see
    :func:`paradex.robot.openarm.wristcam.resolve_qpos`.

    The mimic law is applied here even for a full-width vector, which
    ``resolve_qpos`` deliberately trusts verbatim. MuJoCo ignores ``<mimic>``
    entirely, so an uncorrected full-width vector renders a physically
    impossible hand; for a tool whose whole job is to show what the camera sees,
    that is worse than overriding the caller.
    """
    arr = np.load(path)
    arr = np.atleast_2d(np.asarray(arr, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected a (T, N) array, got shape {arr.shape}")
    out = []
    for row in arr:
        q = wc.resolve_qpos(row, urdf_path=urdf_path)
        out.append(wc.apply_mimic_joints(pin_vector_to_named(q, urdf_path)))
    return out


# --------------------------------------------------------------------------- #
# qpos plumbing
# --------------------------------------------------------------------------- #


def mujoco_qpos_addresses(model) -> Dict[str, int]:
    """Joint name -> ``qpos`` address.  Resolve by name; MuJoCo order != pinocchio order."""
    import mujoco

    out = {}
    for jid in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if name is not None:
            out[name] = int(model.jnt_qposadr[jid])
    return out


def set_qpos(model, data, addresses: Dict[str, int], qmap: Dict[str, float]) -> None:
    data.qpos[:] = 0.0
    for name, value in qmap.items():
        adr = addresses.get(name)
        if adr is None:
            raise KeyError(f"MuJoCo model has no joint named {name!r}")
        data.qpos[adr] = value


def pin_vector_to_named(q: np.ndarray, urdf_path: Optional[str]) -> Dict[str, float]:
    names = wc.joint_order(urdf_path)
    return {n: float(v) for n, v in zip(names, np.asarray(q).reshape(-1))}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def draw_view_axes(scene, poses: Dict[str, np.ndarray], length: float = 0.16) -> None:
    """Draw an arrow along each wrist camera's optical axis, in the third-person view."""
    import mujoco

    colors = {"left": (0.20, 0.85, 1.00, 0.9), "right": (1.00, 0.55, 0.15, 0.9)}
    for side, T in poses.items():
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            int(mujoco.mjtGeom.mjGEOM_ARROW),
            np.array([0.004, 0.004, length]),
            np.zeros(3),
            np.eye(3).reshape(9),
            np.asarray(colors.get(side, (1, 1, 1, 1)), dtype=np.float32),
        )
        scene.ngeom += 1
        mujoco.mjv_connector(
            g,
            int(mujoco.mjtGeom.mjGEOM_ARROW),
            0.004,
            T[:3, 3],
            T[:3, 3] + length * T[:3, 2],  # optical +Z is the view direction
        )


def annotate(img: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(img)
    for i, text in enumerate(lines):
        y = 22 + 22 * i
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(
            out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
    return out


HAND_KEYPOINT_SUFFIXES = ("_tip", "_force_sensor", "_base_link")


def hand_keypoint_bodies(model, side: str) -> List[int]:
    """Body ids of the hand landmarks we overlay (fingertips, sensors, palm)."""
    import mujoco

    ids = []
    for bid in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if name and name.startswith(f"{side}_hand") and name.endswith(HAND_KEYPOINT_SUFFIXES):
            ids.append(bid)
    return ids


def overlay_projected_keypoints(
    img, data, body_ids, qmap, side, *, intrinsics, subframe, roll_180, urdf_path
):
    """Draw ``project_points`` output on top of the MuJoCo render.

    This is the tightest check in the tool.  The dot positions come from *our*
    transform chain plus *our* intrinsics; the pixels underneath come from
    MuJoCo's renderer driving its own camera.  Two independent paths -- if the
    dots sit on the rendered fingertips, extrinsics, intrinsics and FOV all
    agree.  If the chain were wrong the dots would drift off the hand.
    """
    import cv2

    if not body_ids:
        return img, 0
    pts_world = np.array([data.xpos[bid] for bid in body_ids], dtype=np.float64)
    out = wc.project_points(
        pts_world,
        qmap,
        side,
        intrinsics=intrinsics,
        frame="world",
        subframe=subframe,
        roll_180=roll_180,
        urdf_path=urdf_path,
    )
    canvas = np.ascontiguousarray(img)
    n = 0
    for uv, ok in zip(np.atleast_2d(out["uv"]), np.atleast_1d(out["valid"])):
        if not ok:
            continue
        n += 1
        c = (int(round(uv[0])), int(round(uv[1])))
        cv2.circle(canvas, c, 6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, c, 5, (60, 255, 120), 2, cv2.LINE_AA)
    return canvas, n


def crosshair(img: np.ndarray) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(img)
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(out, (cx - 14, cy), (cx + 14, cy), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.line(out, (cx, cy - 14), (cx, cy + 14), (0, 255, 255), 1, cv2.LINE_AA)
    return out


def hstack_pad(images: Sequence[np.ndarray]) -> np.ndarray:
    h = max(im.shape[0] for im in images)
    padded = []
    for im in images:
        if im.shape[0] != h:
            pad = np.zeros((h - im.shape[0], im.shape[1], 3), dtype=im.dtype)
            im = np.vstack([im, pad])
        padded.append(im)
    return np.hstack(padded)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


@dataclass
class RenderContext:
    """Everything ``_compose_frame`` needs, bundled so the call stays readable."""

    model: object
    data: object
    addresses: Dict[str, int]
    sides: Sequence[str]
    wrist_renderer: object
    tp_renderer: object
    urdf_path: str
    optical: bool
    subframe: str
    roll_180: bool
    intrinsics: "wc.D405Intrinsics"
    total: int
    keypoint_bodies: Optional[Dict[str, List[int]]] = None


def run(args) -> int:
    import mujoco

    urdf_path = args.urdf or wc.default_urdf_path()
    sides = list(wc.SIDES) if args.side == "both" else [args.side]
    optical = not args.link

    intrinsics = wc.d405_nominal_intrinsics(args.width, args.height)
    fovy = intrinsics.vfov_deg

    print(f"[u14] urdf        : {urdf_path}")
    print(f"[u14] sides       : {sides}")
    print(f"[u14] camera frame: {'optical (OpenCV, +Z forward)' if optical else 'REP-103 camera_link (DIAGNOSTIC)'}")
    print(f"[u14] subframe    : {args.subframe}   roll_180: {args.roll_180}")
    print(f"[u14] wrist view  : {args.width}x{args.height}  fovy={fovy:.2f} deg "
          f"(D405 {intrinsics.source} intrinsics, fx={intrinsics.fx:.1f})")

    tp_size = (args.third_person_width, args.third_person_height)
    model = build_model(
        sides,
        urdf_path=urdf_path,
        width=args.width,
        height=args.height,
        fovy_deg=fovy,
        optical=optical,
        subframe=args.subframe,
        roll_180=args.roll_180,
        third_person_size=tp_size,
    )
    data = mujoco.MjData(model)
    addresses = mujoco_qpos_addresses(model)

    # ---- trajectory --------------------------------------------------------
    if args.traj:
        qmaps = load_trajectory(args.traj, urdf_path)
        print(f"[u14] trajectory  : {args.traj}  ({len(qmaps)} frames)")
    else:
        qmaps = demo_trajectory(args.frames)
        print(f"[u14] trajectory  : --demo  ({len(qmaps)} frames)")

    # ---- renderers ---------------------------------------------------------
    wrist_renderer = mujoco.Renderer(model, args.height, args.width)
    tp_renderer = mujoco.Renderer(model, tp_size[1], tp_size[0])

    ctx = RenderContext(
        model=model,
        data=data,
        addresses=addresses,
        sides=sides,
        wrist_renderer=wrist_renderer,
        tp_renderer=tp_renderer,
        urdf_path=urdf_path,
        optical=optical,
        subframe=args.subframe,
        roll_180=args.roll_180,
        intrinsics=intrinsics,
        total=len(qmaps),
        keypoint_bodies=(
            None
            if args.no_keypoints
            else {s: hand_keypoint_bodies(model, s) for s in sides}
        ),
    )

    writer = None
    if args.render:
        import cv2

        os.makedirs(os.path.dirname(os.path.abspath(args.render)) or ".", exist_ok=True)
        probe = _compose_frame(ctx, qmaps[0], 0)[0]
        writer = cv2.VideoWriter(
            args.render,
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps,
            (probe.shape[1], probe.shape[0]),
        )
        if not writer.isOpened():
            raise RuntimeError(f"could not open VideoWriter for {args.render}")
        print(f"[u14] output      : {args.render}  {probe.shape[1]}x{probe.shape[0]} @ {args.fps} fps")

    max_err = 0.0
    stats_rows = []
    for idx, qmap in enumerate(qmaps):
        frame, poses, err = _compose_frame(ctx, qmap, idx)
        max_err = max(max_err, err)
        if writer is not None:
            import cv2

            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if args.stats:
            stats_rows.append((idx, {s: poses[s][:3, 3].copy() for s in sides}, err))

    if writer is not None:
        writer.release()
        print(f"[u14] wrote {len(qmaps)} frames to {args.render}")

    wrist_renderer.close()
    tp_renderer.close()

    print(
        f"[u14] MuJoCo-vs-module camera pose agreement: max error {max_err:.3e} m/rad "
        f"({'OK' if max_err < 1e-6 else 'MISMATCH -- the chain is inconsistent!'})"
    )
    if max_err >= 1e-6:
        return 1

    if args.stats:
        _print_stats(stats_rows, sides, urdf_path, optical, args.subframe, args.roll_180, intrinsics)
    return 0


def _compose_frame(ctx: "RenderContext", qmap: Dict[str, float], idx: int):
    import mujoco

    model, data = ctx.model, ctx.data
    set_qpos(model, data, ctx.addresses, qmap)
    mujoco.mj_forward(model, data)

    # Independent check: the MuJoCo camera's *rendered* world pose must equal
    # the pose our own module computes from pinocchio FK. Two engines, one
    # answer -- if they disagree the composition is wrong somewhere.
    poses = {}
    max_err = 0.0
    for side in ctx.sides:
        expected = wc.wrist_camera_pose(
            qmap, side, frame="world", optical=ctx.optical, subframe=ctx.subframe,
            roll_180=ctx.roll_180, urdf_path=ctx.urdf_path,
        )
        poses[side] = expected
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{WRIST_CAM_PREFIX}_{side}")
        got_pos = data.cam_xpos[cid]
        got_R = data.cam_xmat[cid].reshape(3, 3) @ wc.T_OPTICAL_FROM_MUJOCO_CAM[:3, :3]
        max_err = max(
            max_err,
            float(np.abs(got_pos - expected[:3, 3]).max()),
            float(np.abs(got_R - expected[:3, :3]).max()),
        )

    panes = []
    for side in ctx.sides:
        ctx.wrist_renderer.update_scene(data, camera=f"{WRIST_CAM_PREFIX}_{side}")
        img = ctx.wrist_renderer.render()
        kp_line = "keypoint overlay off"
        if ctx.keypoint_bodies is not None and ctx.optical:
            img, n_kp = overlay_projected_keypoints(
                img, data, ctx.keypoint_bodies.get(side, []), qmap, side,
                intrinsics=ctx.intrinsics, subframe=ctx.subframe, roll_180=ctx.roll_180,
                urdf_path=ctx.urdf_path,
            )
            kp_line = f"green dots = project_points() of {n_kp} hand landmarks"
        img = crosshair(img)
        panes.append(
            annotate(
                img,
                [
                    f"{side} WRIST CAM  ({'optical' if ctx.optical else 'camera_link DIAGNOSTIC'})",
                    f"{ctx.subframe}  roll_180={ctx.roll_180}  fovy={ctx.intrinsics.vfov_deg:.1f}deg",
                    kp_line,
                ],
            )
        )

    ctx.tp_renderer.update_scene(data, camera=THIRD_PERSON_CAM)
    draw_view_axes(ctx.tp_renderer.scene, poses)
    tp = annotate(
        ctx.tp_renderer.render(),
        [
            f"third person   frame {idx + 1}/{ctx.total}",
            "arrows = wrist optical axes (cyan=left, orange=right)",
        ],
    )
    panes.append(tp)
    return hstack_pad(panes), poses, max_err


def _print_stats(rows, sides, urdf_path, optical, subframe, roll_180, intrinsics):
    print()
    print("=" * 78)
    print("wrist-camera geometry")
    print("=" * 78)
    for side in sides:
        chain = wc.load_wristcam_chain(side, urdf_path)
        print(f"\n[{side}]  chain from {wc.link7_frame(side)}")
        for name, T in chain.joint_origins:
            print(f"    {name:34s} xyz={np.round(T[:3,3],6)} rpy={np.round(wc.matrix_to_rpy(T[:3,:3]),6)}")
        print(f"    composed link7_from_camera_link  xyz={np.round(chain.xyz,6)} "
              f"rpy={np.round(chain.rpy,6)}")
        print(f"    optical axis in link7            {np.round(chain.forward_axis_in_link7,5)} "
              f"({chain.tilt_deg:.4f} deg off link7 +Z)")
        opt = wc.wrist_camera_optical_in_link7(side, subframe=subframe, roll_180=roll_180,
                                               urdf_path=urdf_path)
        print(f"    optical frame in link7           xyz={np.round(opt[:3,3],6)} "
              f"rpy={np.round(wc.matrix_to_rpy(opt[:3,:3]),6)}")
        print(f"    frame id                         {wc.optical_frame_name(side, subframe)}")

    print(f"\nintrinsics: {intrinsics.source}  {intrinsics.width}x{intrinsics.height}  "
          f"fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f} cx={intrinsics.cx:.1f} cy={intrinsics.cy:.1f}"
          f"  hfov={intrinsics.hfov_deg:.2f} vfov={intrinsics.vfov_deg:.2f} deg")

    print("\ncamera position in the world frame over the trajectory (m):")
    n = len(rows)
    picks = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    header = "  frame " + "".join(f"{('%s wrist cam' % s):>34s}" for s in sides)
    print(header)
    for i in picks:
        idx, pos, _ = rows[i]
        line = f"  {idx:5d} "
        for s in sides:
            line += f"{np.array2string(np.round(pos[s], 4), precision=4):>34s}"
        print(line)

    travel = {s: 0.0 for s in sides}
    for a, b in zip(rows[:-1], rows[1:]):
        for s in sides:
            travel[s] += float(np.linalg.norm(b[1][s] - a[1][s]))
    for s in sides:
        print(f"  {s} wrist camera path length over the clip: {travel[s]:.3f} m")
    print(f"  max MuJoCo-vs-module disagreement: {max(r[2] for r in rows):.3e}")
    print("=" * 78)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--side", choices=["left", "right", "both"], default="both")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--traj", type=str, default=None, help="(T, N) .npy of joint values, N in {14, 16, 40}")
    g.add_argument("--demo", action="store_true", help="use the built-in scripted trajectory")
    frame_group = p.add_mutually_exclusive_group()
    frame_group.add_argument(
        "--optical", dest="link", action="store_false",
        help="place the MuJoCo camera at the computed optical frame (default)",
    )
    frame_group.add_argument(
        "--link", dest="link", action="store_true",
        help="place it at the raw REP-103 camera_link frame instead (diagnostic: "
             "this is what a forgotten optical rotation looks like)",
    )
    p.set_defaults(link=False)
    p.add_argument("--roll-180", dest="roll_180", action="store_true",
                   help="apply the UNVERIFIED camera_roll_180 correction")
    p.add_argument("--subframe", choices=list(wc.D405_SUBFRAMES), default="color")
    p.add_argument("--render", type=str, default=None, help="output .mp4 path")
    p.add_argument("--stats", action="store_true", help="print the composed geometry and camera track")
    p.add_argument("--no-keypoints", action="store_true",
                   help="do not overlay project_points() of the hand landmarks on the wrist panes")
    p.add_argument("--frames", type=int, default=120, help="frame count for --demo")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=848, help="wrist view width (D405 native 848)")
    p.add_argument("--height", type=int, default=480, help="wrist view height (D405 native 480)")
    p.add_argument("--third-person-width", type=int, default=848)
    p.add_argument("--third-person-height", type=int, default=480)
    p.add_argument("--urdf", type=str, default=None)
    args = p.parse_args(argv)

    if not args.traj and not args.demo:
        p.error("pass --demo or --traj <npy>")
    if args.frames < 2:
        p.error("--frames must be at least 2")

    os.environ.setdefault("MUJOCO_GL", "egl")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
