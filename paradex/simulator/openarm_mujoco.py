"""MuJoCo backend for the OpenArm v10 bimanual robot (7+7 DOF arms + 2 head DOF
+ two Inspire RH56F1 hands).

The shipped URDF (``v10_complete_mujoco.urdf``) compiles in MuJoCo but is *bare*:

* ``nu = 0``   -- no actuators at all,
* ``neq = 0``  -- the 12 ``<mimic>`` couplings of the two Inspire hands are
  silently dropped by the URDF importer,
* no floor, no lights, no cameras, no materials.

This module wraps the URDF in a generated MJCF that adds all of the above, and
exposes a tiny API that is meant to be shared by every motion / teleop unit of
the project::

    from paradex.simulator.openarm_mujoco import OpenArmMujoco

    sim = OpenArmMujoco()                       # kinematic visualiser
    with sim.recorder("/tmp/out.mp4", fps=30) as rec:
        for q in trajectory:                    # (N, 28)
            sim.set_qpos(q)
            rec.grab()

Two execution modes are supported:

``mode="kinematic"``
    ``set_qpos`` writes ``data.qpos`` directly and calls ``mj_forward``.  The 12
    mimic couplings are resolved in software (the thumb chain
    ``thumb_4 <- thumb_3 <- thumb_2`` is resolved in topological order).

``mode="position"``
    The generated MJCF carries 28 position actuators and 12
    ``<equality><joint>`` constraints implementing the mimic law.  ``set_qpos``
    writes ``data.ctrl`` and ``step()`` integrates the physics.

Both modes converge to the same static pose for the same command (see
``tests/test_openarm_mujoco.py``).
"""

from __future__ import annotations

import os

# MuJoCo picks its GL backend at context-creation time from ``MUJOCO_GL``.  This
# box is headless, so default to EGL unless the caller asked for something else.
_MUJOCO_GL_DEFAULTED = "MUJOCO_GL" not in os.environ
if _MUJOCO_GL_DEFAULTED:
    os.environ["MUJOCO_GL"] = "egl"

import atexit
import time
import weakref
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import mujoco
import numpy as np

from paradex.video.util import change_to_h264

__all__ = [
    "OpenArmMujoco",
    "VideoRecorder",
    "ACTUATED_JOINT_NAMES",
    "ARM_JOINT_NAMES",
    "HAND_JOINT_NAMES",
    "HEAD_JOINT_NAMES",
    "MIMIC_LAW",
    "HOME_QPOS_NAMED",
    "resolve_urdf_path",
    "expand_mimic",
]

# --------------------------------------------------------------------------- #
# Model constants (verified against the shipped v10_complete_mujoco.urdf)
# --------------------------------------------------------------------------- #

HEAD_JOINT_NAMES: List[str] = ["openarm_head_pitch", "openarm_head_yaw"]

ARM_JOINT_NAMES: Dict[str, List[str]] = {
    "left": [f"openarm_left_joint{i}" for i in range(1, 8)],
    "right": [f"openarm_right_joint{i}" for i in range(1, 8)],
}

#: The 6 *actuated* Inspire RH56F1 joints per hand.  The remaining 6 joints per
#: hand are ``<mimic>`` followers (see :data:`MIMIC_LAW`).
HAND_JOINT_NAMES: Dict[str, List[str]] = {
    side: [
        f"{side}_hand_thumb_1_joint",
        f"{side}_hand_thumb_2_joint",
        f"{side}_hand_index_1_joint",
        f"{side}_hand_middle_1_joint",
        f"{side}_hand_ring_1_joint",
        f"{side}_hand_little_1_joint",
    ]
    for side in ("left", "right")
}

#: Canonical 28-DOF command order: head(2) | left arm(7) | right arm(7)
#: | left hand(6) | right hand(6).
ACTUATED_JOINT_NAMES: List[str] = (
    HEAD_JOINT_NAMES
    + ARM_JOINT_NAMES["left"]
    + ARM_JOINT_NAMES["right"]
    + HAND_JOINT_NAMES["left"]
    + HAND_JOINT_NAMES["right"]
)

N_ACTUATED = len(ACTUATED_JOINT_NAMES)  # 28
N_MIMIC = 12
N_DOF = N_ACTUATED + N_MIMIC  # 40 == model.nq

#: Slice of :data:`ACTUATED_JOINT_NAMES` occupied by each logical group.
JOINT_GROUPS: Dict[str, slice] = {
    "head": slice(0, 2),
    "left_arm": slice(2, 9),
    "right_arm": slice(9, 16),
    "left_hand": slice(16, 22),
    "right_hand": slice(22, 28),
}


def _mimic_law() -> Dict[str, Tuple[str, float]]:
    law: Dict[str, Tuple[str, float]] = {}
    for side in ("left", "right"):
        # NOTE: chained -- thumb_4 follows thumb_3 which itself follows thumb_2.
        law[f"{side}_hand_thumb_3_joint"] = (f"{side}_hand_thumb_2_joint", 1.2953)
        law[f"{side}_hand_thumb_4_joint"] = (f"{side}_hand_thumb_3_joint", 0.8962)
        for finger in ("index", "middle", "ring", "little"):
            law[f"{side}_hand_{finger}_2_joint"] = (
                f"{side}_hand_{finger}_1_joint",
                1.1545,
            )
    return law


#: ``follower -> (driver, multiplier)``.  Offsets are all zero in this URDF.
MIMIC_LAW: Dict[str, Tuple[str, float]] = _mimic_law()

#: Topologically sorted follower list (drivers always resolved first).
_MIMIC_ORDER: List[str] = sorted(
    MIMIC_LAW, key=lambda f: 1 if MIMIC_LAW[f][0] in MIMIC_LAW else 0
)

#: "ready" pose -- elbows folded, wrists rotated outwards.
HOME_QPOS_NAMED: Dict[str, float] = {
    "openarm_left_joint4": 1.57,
    "openarm_right_joint4": 1.57,
    "openarm_left_joint5": 1.57,
    "openarm_right_joint5": -1.57,
}

#: Fallback location of the OpenArm description bundle (absolute, always present
#: on the lab machine).  ``rsc/robot/openarm_v10/...`` is preferred when vendored.
_BUNDLE_URDF = (
    "/home/robot/workspace/openarm_wristcam_bundle/openarm_description/"
    "urdf/robot/v10_complete_mujoco.urdf"
)
_VENDORED_REL = "rsc/robot/openarm_v10/urdf/robot/v10_complete_mujoco.urdf"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

#: Wrist camera (Intel D405) frame, fixed inside ``openarm_{side}_link7``.
WRIST_CAMERA_LINK = {side: f"{side}_wrist_camera_link" for side in ("left", "right")}


def resolve_urdf_path(urdf_path: Optional[str] = None) -> str:
    """Return an existing OpenArm MuJoCo-compatible URDF path.

    Resolution order: explicit argument, vendored ``rsc/robot/openarm_v10/...``
    (unit 1), then the absolute bundle path.
    """
    candidates: List[str] = []
    if urdf_path is not None:
        candidates.append(os.path.abspath(os.path.expanduser(urdf_path)))
    candidates.append(os.path.join(_REPO_ROOT, _VENDORED_REL))
    candidates.append(_BUNDLE_URDF)

    for cand in candidates:
        if os.path.isfile(cand):
            return cand

    raise FileNotFoundError(
        "Could not find an OpenArm URDF.  Tried:\n  "
        + "\n  ".join(candidates)
        + "\nPass urdf_path=... explicitly.  NOTE: only the '_mujoco' URDF "
        "variant loads in MuJoCo -- 'v10_complete_relative.urdf' fails because "
        "it lacks <compiler strippath=\"false\"/>."
    )


def expand_mimic(named: Dict[str, float]) -> Dict[str, float]:
    """Add the 12 mimic follower angles to a dict of driver angles.

    The thumb chain is resolved in topological order so that
    ``thumb_4 = 0.8962 * 1.2953 * thumb_2`` (a naive one-pass expansion leaves
    ``thumb_4`` at zero).
    """
    out = dict(named)
    for follower in _MIMIC_ORDER:
        driver, mult = MIMIC_LAW[follower]
        out[follower] = mult * out.get(driver, 0.0)
    return out


# --------------------------------------------------------------------------- #
# Scene augmentation
# --------------------------------------------------------------------------- #

# name -> (eye position, look-at point, vertical fov [deg])
_VIEWPOINTS: Dict[str, Tuple[Tuple[float, float, float],
                             Tuple[float, float, float], float]] = {
    "front": ((1.75, 0.0, 0.60), (0.0, 0.0, 0.45), 45.0),
    "side": ((0.0, -1.75, 0.60), (0.0, 0.0, 0.45), 45.0),
    "top": ((0.60, 0.0, 1.60), (0.05, 0.0, 0.45), 55.0),
    "shoulder": ((-0.55, 0.80, 1.30), (0.15, 0.0, 0.35), 60.0),
    "closeup": ((0.80, 0.0, 0.55), (0.0, 0.0, 0.30), 50.0),
}

#: Default camera set used by the ``"grid"`` pseudo-camera.
DEFAULT_GRID_CAMERAS: Tuple[str, ...] = ("front", "side", "top", "wrist_right")

#: Body pairs whose coarse convex collision meshes overlap in legal poses.
_CONTACT_EXCLUDE: Tuple[Tuple[str, str], ...] = (
    ("openarm_left_link5", "openarm_left_link7"),
    ("openarm_right_link5", "openarm_right_link7"),
    ("pitch_motor_case_1", "pitch_motor_rotor_1"),
    ("pitch_motor_case_2", "pitch_motor_rotor_2"),
)

# Rotation from the wrist ``*_camera_link`` frame to the MuJoCo camera frame.
# T_link->optical = Rz(-pi/2) @ Rx(-pi/2)  (ROS optical: +Z forward, +Y down)
# MuJoCo cameras look down -Z with +Y up  =>  R_link->mjcam = R_link->optical @ Rx(pi)
_R_LINK_TO_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
_RX_PI = np.diag([1.0, -1.0, -1.0])
_R_LINK_TO_MJCAM = _R_LINK_TO_OPTICAL @ _RX_PI


# Live instances, closed on interpreter exit.  Without this, MuJoCo's Renderer
# __del__ runs after the EGL module has been torn down and spews
# "Exception ignored in ... EGLError" on every script exit.
_LIVE_SIMS: "weakref.WeakSet" = weakref.WeakSet()


@atexit.register
def _close_live_sims() -> None:  # pragma: no cover - shutdown hook
    for sim in list(_LIVE_SIMS):
        try:
            sim.close()
        except Exception:
            pass


def _mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).reshape(9))
    return quat


def _lookat_quat(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """wxyz quaternion for a MuJoCo camera at ``eye`` looking at ``target``.

    MuJoCo cameras look down their local -Z with +Y up.
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    z_axis = eye - target
    norm = np.linalg.norm(z_axis)
    if norm < 1e-9:
        raise ValueError("camera eye and target coincide")
    z_axis /= norm
    up_v = np.asarray(up, dtype=float)
    if abs(float(np.dot(up_v, z_axis))) > 0.999:  # looking straight up/down
        up_v = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up_v, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return _mat_to_quat_wxyz(np.column_stack([x_axis, y_axis, z_axis]))


def _build_spec(
    urdf_path: str,
    mode: str,
    add_wrist_cameras: bool,
    kp: Dict[str, float],
    damping: Dict[str, float],
    armature: float,
    offwidth: int,
    offheight: int,
) -> "mujoco.MjSpec":
    """Load the bare URDF and inject floor / lights / cameras / actuators / eq."""
    spec = mujoco.MjSpec.from_file(urdf_path)
    spec.modelname = "openarm_v10_scene"

    # --- visual settings -------------------------------------------------- #
    spec.visual.global_.offwidth = int(offwidth)
    spec.visual.global_.offheight = int(offheight)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.47]
    spec.visual.headlight.diffuse = [0.62, 0.62, 0.62]
    spec.visual.headlight.specular = [0.18, 0.18, 0.18]
    spec.visual.quality.shadowsize = 4096

    # --- sky / floor ------------------------------------------------------- #
    spec.add_texture(
        name="sky_tex",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.34, 0.42, 0.55],
        rgb2=[0.08, 0.09, 0.12],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="grid_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.24, 0.26, 0.30],
        rgb2=[0.32, 0.34, 0.39],
        width=512,
        height=512,
    )
    tex_slots = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
    tex_slots[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "grid_tex"
    spec.add_material(
        name="grid_mat",
        texrepeat=[6.0, 6.0],
        texuniform=True,
        reflectance=0.0,
        textures=tex_slots,
    )
    spec.worldbody.add_geom(
        name="openarm_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        material="grid_mat",
        contype=1,
        conaffinity=1,
    )

    # --- lights ----------------------------------------------------------- #
    spec.worldbody.add_light(
        name="key_light",
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        pos=[1.4, 1.0, 2.6],
        dir=[-0.45, -0.35, -0.82],
        cutoff=60.0,
        exponent=10.0,
        diffuse=[0.55, 0.55, 0.55],
        specular=[0.2, 0.2, 0.2],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        pos=[-1.6, -1.2, 2.2],
        dir=[0.55, 0.4, -0.73],
        cutoff=75.0,
        exponent=5.0,
        diffuse=[0.35, 0.35, 0.35],
        specular=[0.05, 0.05, 0.05],
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="rim_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0.0, 0.0, 3.0],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.25, 0.25, 0.25],
        specular=[0.0, 0.0, 0.0],
        castshadow=False,
    )

    # --- named viewpoints -------------------------------------------------- #
    body_map = {b.name: b for b in spec.bodies}
    for name, (eye, target, fovy) in _VIEWPOINTS.items():
        spec.worldbody.add_camera(
            name=name,
            pos=list(eye),
            quat=_lookat_quat(eye, target).tolist(),
            fovy=fovy,
        )

    # --- wrist cameras (Intel D405 optical frames) ------------------------- #
    if add_wrist_cameras:
        quat = _mat_to_quat_wxyz(_R_LINK_TO_MJCAM)
        for side, link in WRIST_CAMERA_LINK.items():
            body = body_map.get(link)
            if body is None:
                print(f"[openarm_mujoco] WARNING: body '{link}' not in model, "
                      f"skipping wrist_{side} camera")
                continue
            body.add_camera(
                name=f"wrist_{side}",
                pos=[0.0, 0.0, 0.0],
                quat=quat.tolist(),
                fovy=58.0,  # D405 vertical FOV
            )

    # --- contact exclusions ------------------------------------------------ #
    # The shipped *collision* meshes are coarse convex stand-ins ("*_symp.stl")
    # and self-intersect in perfectly legal poses (e.g. link5 vs link7 with the
    # elbow folded at the home pose).  Exclude the offending non-adjacent pairs
    # so contact-enabled runs are not fighting phantom collisions.
    for b1, b2 in _CONTACT_EXCLUDE:
        if b1 in body_map and b2 in body_map:
            spec.add_exclude(name=f"exclude_{b1}__{b2}", bodyname1=b1, bodyname2=b2)

    # --- joint dynamics ---------------------------------------------------- #
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        joint.armature = armature
        joint.damping = _group_value(joint.name, damping)

    if mode == "position":
        _add_equality_and_actuators(spec, kp)

    return spec


def _group_of(joint_name: str) -> str:
    if joint_name in HEAD_JOINT_NAMES:
        return "head"
    if joint_name in ARM_JOINT_NAMES["left"] or joint_name in ARM_JOINT_NAMES["right"]:
        return "arm"
    return "hand"


def _group_value(joint_name: str, table: Dict[str, float]) -> float:
    return float(table[_group_of(joint_name)])


def _add_equality_and_actuators(spec: "mujoco.MjSpec", kp: Dict[str, float]) -> None:
    """Inject the 12 mimic equalities + 28 position actuators."""
    for follower, (driver, mult) in MIMIC_LAW.items():
        eq = spec.add_equality()
        eq.name = f"mimic_{follower}"
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
        eq.name1 = follower
        eq.name2 = driver
        # y = a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4  (deviations from qpos0)
        eq.data = np.array([0.0, mult, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        eq.active = True

    joint_map = {j.name: j for j in spec.joints}
    for name in ACTUATED_JOINT_NAMES:
        joint = joint_map[name]
        act = spec.add_actuator()
        act.name = f"act_{name}"
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(_group_value(name, kp), dampratio=1.0)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [float(joint.range[0]), float(joint.range[1])]


# --------------------------------------------------------------------------- #
# Video recorder
# --------------------------------------------------------------------------- #


class VideoRecorder:
    """Context manager that renders the current sim state into an H.264 mp4.

    ::

        with sim.recorder("/tmp/out.mp4", fps=30) as rec:
            for q in traj:
                sim.set_qpos(q)
                rec.grab()
        print(rec.n_frames)
    """

    def __init__(
        self,
        sim: "OpenArmMujoco",
        out_path: str,
        fps: int = 30,
        camera: Union[str, Sequence[str], None] = "grid",
        width: Optional[int] = None,
        height: Optional[int] = None,
        annotate: bool = True,
    ) -> None:
        self.sim = sim
        self.out_path = os.path.abspath(os.path.expanduser(out_path))
        self.fps = int(fps)
        self.camera = camera
        self.width = width
        self.height = height
        self.annotate = annotate

        self.n_frames = 0
        self._writer: Optional[cv2.VideoWriter] = None
        self._tmp_path: Optional[str] = None
        self._size: Optional[Tuple[int, int]] = None
        self._closed = False
        self._t0: Optional[float] = None
        self.elapsed = 0.0

        out_dir = os.path.dirname(self.out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    # -- context manager -------------------------------------------------- #
    def __enter__(self) -> "VideoRecorder":
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    # -- api --------------------------------------------------------------- #
    def grab(self, frame: Optional[np.ndarray] = None) -> np.ndarray:
        """Render (or accept) one RGB frame and append it to the video."""
        if self._closed:
            raise RuntimeError("VideoRecorder is already closed")
        if self._t0 is None:
            self._t0 = time.time()
        if frame is None:
            frame = self.sim.render(
                camera=self.camera,
                width=self.width,
                height=self.height,
                annotate=self.annotate,
            )
        frame = np.ascontiguousarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected HxWx3 frame, got shape {frame.shape}")

        h, w = frame.shape[:2]
        if self._writer is None:
            self._size = (w, h)
            self._tmp_path = self.out_path.replace(".mp4", "") + "_mp4v_tmp.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self._tmp_path, fourcc, self.fps, self._size)
            if not self._writer.isOpened():
                raise RuntimeError(f"cv2.VideoWriter failed to open {self._tmp_path}")
        elif (w, h) != self._size:
            raise ValueError(
                f"frame size changed mid-recording: {self._size} -> {(w, h)}"
            )

        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.n_frames += 1
        return frame

    def close(self) -> Optional[str]:
        if self._closed:
            return self.out_path
        self._closed = True
        if self._t0 is not None:
            self.elapsed = time.time() - self._t0
        if self._writer is None:
            print("[openarm_mujoco] no frames grabbed; no video written")
            return None
        self._writer.release()
        self._writer = None
        # Re-encode with paradex.video.util (libx264 / yuv420p) so the mp4 plays
        # everywhere, then drop the intermediate mp4v file.
        change_to_h264(self._tmp_path, self.out_path)
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.remove(self._tmp_path)
            except OSError:
                pass
        if not os.path.exists(self.out_path):
            raise RuntimeError(
                f"ffmpeg did not produce {self.out_path} (is ffmpeg installed?)"
            )
        print(
            f"[openarm_mujoco] wrote {self.out_path} "
            f"({self.n_frames} frames @ {self.fps} fps, {self._size})"
        )
        return self.out_path


# --------------------------------------------------------------------------- #
# Main backend
# --------------------------------------------------------------------------- #


class OpenArmMujoco:
    """MuJoCo backend for OpenArm v10 -- physics sim *and* kinematic visualiser."""

    #: exposed as class attributes so callers do not need the module-level names
    actuated_joint_names = ACTUATED_JOINT_NAMES
    mimic_law = MIMIC_LAW
    joint_groups = JOINT_GROUPS

    def __init__(
        self,
        urdf_path: Optional[str] = None,
        mode: str = "kinematic",
        timestep: float = 0.002,
        add_wrist_cameras: bool = True,
        kp: Optional[Dict[str, float]] = None,
        damping: Optional[Dict[str, float]] = None,
        armature: float = 0.01,
        gravity: bool = True,
        self_collision: bool = False,
        offwidth: int = 1920,
        offheight: int = 1080,
        cache_dir: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        if mode not in ("kinematic", "position"):
            raise ValueError(f"mode must be 'kinematic' or 'position', got {mode!r}")

        self.mode = mode
        self.verbose = verbose
        self.urdf_path = resolve_urdf_path(urdf_path)
        # Gains tuned against the URDF effort limits (arm joint5-7 saturate at
        # 7 Nm) -- these settle the home pose to < 2e-3 rad with zero residual
        # velocity under the implicitfast integrator.
        self.kp = {"head": 300.0, "arm": 4000.0, "hand": 50.0}
        if kp:
            self.kp.update(kp)
        self.damping = {"head": 1.0, "arm": 2.0, "hand": 0.1}
        if damping:
            self.damping.update(damping)

        if verbose:
            if _MUJOCO_GL_DEFAULTED:
                print("[openarm_mujoco] MUJOCO_GL was unset -> defaulted to 'egl' "
                      "(headless offscreen rendering)")
            print(f"[openarm_mujoco] urdf: {self.urdf_path}")

        self.spec = _build_spec(
            self.urdf_path,
            mode=mode,
            add_wrist_cameras=add_wrist_cameras,
            kp=self.kp,
            damping=self.damping,
            armature=armature,
            offwidth=offwidth,
            offheight=offheight,
        )
        try:
            self.model = self.spec.compile()
        except Exception as exc:  # pragma: no cover - depends on local assets
            raise RuntimeError(
                f"failed to compile the augmented OpenArm MJCF from "
                f"{self.urdf_path}: {exc}"
            ) from exc

        self.model.opt.timestep = float(timestep)
        # implicitfast keeps the stiff position controllers stable at dt=2 ms;
        # plain Euler limit-cycles around the target at kp >= 2000.
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if not gravity:
            self.model.opt.gravity[:] = 0.0
        self.self_collision = bool(self_collision)
        if not self_collision:
            # The base is fixed and the collision meshes are coarse; contacts add
            # nothing to a teleop visualiser and only inject jitter.
            self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.data = mujoco.MjData(self.model)

        self._cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self.xml_path = os.path.join(cache_dir, "openarm_v10_scene.xml")
            with open(self.xml_path, "w") as fp:
                fp.write(self.spec.to_xml())
        else:
            self.xml_path = None

        # --- index tables ------------------------------------------------- #
        self._jid = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i): i
            for i in range(self.model.njnt)
        }
        missing = [n for n in ACTUATED_JOINT_NAMES if n not in self._jid]
        if missing:
            raise RuntimeError(f"URDF is missing expected joints: {missing}")
        self._qadr = np.array(
            [self.model.jnt_qposadr[self._jid[n]] for n in ACTUATED_JOINT_NAMES],
            dtype=int,
        )
        self._mimic_qadr = [
            (
                self.model.jnt_qposadr[self._jid[f]],
                self.model.jnt_qposadr[self._jid[MIMIC_LAW[f][0]]],
                MIMIC_LAW[f][1],
            )
            for f in _MIMIC_ORDER
        ]
        lim = np.array(
            [self.model.jnt_range[self._jid[n]] for n in ACTUATED_JOINT_NAMES],
            dtype=float,
        )
        self.joint_lower = lim[:, 0].copy()
        self.joint_upper = lim[:, 1].copy()

        self._body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(self.model.nbody)
        ]
        self.camera_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(self.model.ncam)
        ]

        if mode == "position":
            aid = {
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
                for i in range(self.model.nu)
            }
            self._act_idx = np.array(
                [aid[f"act_{n}"] for n in ACTUATED_JOINT_NAMES], dtype=int
            )
        else:
            self._act_idx = None

        self._renderers: Dict[Tuple[int, int], "mujoco.Renderer"] = {}
        self._max_offscreen = (int(offwidth), int(offheight))

        _LIVE_SIMS.add(self)
        self.reset()
        if verbose:
            print(
                f"[openarm_mujoco] mode={mode} nq={self.model.nq} nu={self.model.nu} "
                f"neq={self.model.neq} ncam={self.model.ncam} "
                f"nlight={self.model.nlight}"
            )

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    def reset(self, q: Optional[np.ndarray] = None) -> None:
        """Zero the state (optionally to ``q``) and run forward kinematics."""
        mujoco.mj_resetData(self.model, self.data)
        if q is None:
            q = np.zeros(N_ACTUATED)
        self.set_qpos(q, force_qpos=True)
        if self.mode == "position":
            self.data.ctrl[self._act_idx] = np.asarray(q, dtype=float)
        self.forward()

    @staticmethod
    def zero_qpos() -> np.ndarray:
        return np.zeros(N_ACTUATED)

    @classmethod
    def home_qpos(cls) -> np.ndarray:
        """The 'ready' pose: zeros except joint4 = 1.57 and joint5 = +-1.57."""
        q = np.zeros(N_ACTUATED)
        for name, val in HOME_QPOS_NAMED.items():
            q[ACTUATED_JOINT_NAMES.index(name)] = val
        return q

    def check_qpos(self, q: Sequence[float]) -> Dict[str, object]:
        """Validate a 28-DOF command without writing it.

        Returns ``{"n_nan", "n_violations", "violations": [(name, v, lo, hi)]}``.
        """
        arr = np.asarray(q, dtype=float).reshape(-1)
        if arr.size != N_ACTUATED:
            raise ValueError(
                f"expected {N_ACTUATED} joint values, got {arr.size}. "
                f"Order: {ACTUATED_JOINT_NAMES}"
            )
        nan_mask = ~np.isfinite(arr)
        viol: List[Tuple[str, float, float, float]] = []
        for i, val in enumerate(arr):
            if nan_mask[i]:
                continue
            lo, hi = self.joint_lower[i], self.joint_upper[i]
            if lo < hi and (val < lo - 1e-9 or val > hi + 1e-9):
                viol.append((ACTUATED_JOINT_NAMES[i], float(val), float(lo), float(hi)))
        return {
            "n_nan": int(nan_mask.sum()),
            "nan_joints": [ACTUATED_JOINT_NAMES[i] for i in np.flatnonzero(nan_mask)],
            "n_violations": len(viol),
            "violations": viol,
        }

    def set_qpos(
        self,
        q: Sequence[float],
        on_violation: str = "raise",
        force_qpos: bool = False,
    ) -> np.ndarray:
        """Command the 28 actuated joints.

        Args:
            q: length-28 vector in :data:`ACTUATED_JOINT_NAMES` order.
            on_violation: ``"raise"`` (default), ``"clamp"`` or ``"warn"`` --
                what to do when ``q`` leaves the joint limits.  NaN/Inf always
                raises.
            force_qpos: write ``data.qpos`` even in ``"position"`` mode (used by
                :meth:`reset` to teleport the robot).

        Returns:
            The command actually applied (clamped if requested).
        """
        arr = np.asarray(q, dtype=float).reshape(-1).copy()
        report = self.check_qpos(arr)
        if report["n_nan"]:
            raise ValueError(
                f"command contains {report['n_nan']} non-finite values "
                f"({report['nan_joints']}); refusing to write"
            )
        if report["n_violations"]:
            msg = "joint limit violation(s): " + ", ".join(
                f"{n}={v:.4f} not in [{lo:.4f}, {hi:.4f}]"
                for n, v, lo, hi in report["violations"][:8]
            )
            if on_violation == "raise":
                raise ValueError(
                    msg + "  (pass on_violation='clamp' to clip instead)"
                )
            if on_violation == "clamp":
                arr = np.clip(arr, self.joint_lower, self.joint_upper)
                if self.verbose:
                    print(f"[openarm_mujoco] clamped -- {msg}")
            elif on_violation == "warn":
                print(f"[openarm_mujoco] WARNING {msg}")
            else:
                raise ValueError(f"unknown on_violation={on_violation!r}")

        if self.mode == "position" and not force_qpos:
            self.data.ctrl[self._act_idx] = arr
        else:
            self.data.qpos[self._qadr] = arr
            self._apply_mimic()
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        return arr

    def set_named(
        self, cfg: Dict[str, float], on_violation: str = "raise"
    ) -> np.ndarray:
        """Command a subset of joints by name; unspecified joints keep their value."""
        q = self.get_qpos() if self.mode != "position" else self.get_ctrl()
        unknown = [k for k in cfg if k not in ACTUATED_JOINT_NAMES]
        if unknown:
            raise KeyError(
                f"unknown / non-actuated joint(s) {unknown}. "
                f"Actuated joints: {ACTUATED_JOINT_NAMES}"
            )
        for name, val in cfg.items():
            q[ACTUATED_JOINT_NAMES.index(name)] = float(val)
        return self.set_qpos(q, on_violation=on_violation)

    def get_qpos(self) -> np.ndarray:
        """Current *measured* angles of the 28 actuated joints."""
        return self.data.qpos[self._qadr].copy()

    def get_ctrl(self) -> np.ndarray:
        """Last commanded position (``position`` mode only)."""
        if self.mode != "position":
            return self.get_qpos()
        return self.data.ctrl[self._act_idx].copy()

    def get_full_qpos(self) -> np.ndarray:
        """All 40 joint angles, mimic followers included."""
        return self.data.qpos.copy()

    def get_named_qpos(self) -> Dict[str, float]:
        return {
            name: float(self.data.qpos[self.model.jnt_qposadr[jid]])
            for name, jid in self._jid.items()
        }

    def _apply_mimic(self) -> None:
        qpos = self.data.qpos
        for f_adr, d_adr, mult in self._mimic_qadr:
            qpos[f_adr] = mult * qpos[d_adr]

    def mimic_residual(self) -> float:
        """Max absolute violation of the mimic law in the current state."""
        qpos = self.data.qpos
        res = 0.0
        for f_adr, d_adr, mult in self._mimic_qadr:
            res = max(res, abs(qpos[f_adr] - mult * qpos[d_adr]))
        return float(res)

    # ------------------------------------------------------------------ #
    # dynamics / kinematics
    # ------------------------------------------------------------------ #
    def forward(self) -> None:
        """Recompute kinematics without advancing time."""
        if self.mode == "kinematic":
            self._apply_mimic()
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        """Advance the simulation.

        In ``kinematic`` mode this is just :meth:`forward` (no integration), so
        callers can use the same loop in either mode.
        """
        if self.mode == "kinematic":
            self.forward()
            return
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)

    def settle(self, seconds: float = 2.0) -> None:
        """Step the physics until the position controllers converge."""
        if self.mode == "kinematic":
            self.forward()
            return
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        self.step(n)

    def get_link_pose(self, name: str) -> np.ndarray:
        """World-frame 4x4 homogeneous pose of a body/link."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            close = [b for b in self._body_names if name in (b or "")]
            raise KeyError(
                f"unknown link {name!r}."
                + (f" Did you mean one of {close[:6]}?" if close else "")
            )
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[bid].reshape(3, 3)
        T[:3, 3] = self.data.xpos[bid]
        return T

    def get_link_positions(self, names: Sequence[str]) -> Dict[str, np.ndarray]:
        return {n: self.get_link_pose(n)[:3, 3] for n in names}

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def _renderer(self, width: int, height: int) -> "mujoco.Renderer":
        key = (int(width), int(height))
        if key not in self._renderers:
            if width > self._max_offscreen[0] or height > self._max_offscreen[1]:
                raise ValueError(
                    f"requested {width}x{height} exceeds the offscreen framebuffer "
                    f"{self._max_offscreen}; construct OpenArmMujoco("
                    f"offwidth={width}, offheight={height})"
                )
            try:
                self._renderers[key] = mujoco.Renderer(self.model, height, width)
            except Exception as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "MuJoCo could not create an offscreen render context "
                    f"(MUJOCO_GL={os.environ.get('MUJOCO_GL')!r}): {exc}\n"
                    "On a headless machine export MUJOCO_GL=egl (needs libEGL + an "
                    "NVIDIA/Mesa EGL device); MUJOCO_GL=osmesa is the CPU fallback."
                ) from exc
        return self._renderers[key]

    def render(
        self,
        camera: Union[str, Sequence[str], None] = None,
        width: int = 640,
        height: int = 480,
        annotate: bool = False,
        depth: bool = False,
    ) -> np.ndarray:
        """Render one RGB uint8 frame.

        Args:
            camera: a camera name (see :attr:`camera_names`), ``"grid"`` for the
                default multi-view tile, a list of camera names to tile, or
                ``None`` for the free camera.
        """
        width = int(width or 640)
        height = int(height or 480)

        if camera == "grid":
            camera = list(DEFAULT_GRID_CAMERAS)
        if isinstance(camera, (list, tuple)):
            return self.render_tiled(camera, width=width, height=height,
                                     annotate=annotate)

        if isinstance(camera, str):
            if camera not in self.camera_names:
                raise KeyError(
                    f"unknown camera {camera!r}; available: "
                    f"{self.camera_names + ['grid']}"
                )
            cam_arg: Union[str, int] = camera
        else:
            cam_arg = -1  # free camera

        renderer = self._renderer(width, height)
        if depth:
            renderer.enable_depth_rendering()
        else:
            renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=cam_arg)
        frame = renderer.render()
        if depth:
            return frame
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if annotate and isinstance(camera, str):
            frame = _label(frame, camera)
        return frame

    def render_tiled(
        self,
        cameras: Sequence[str],
        width: int = 1280,
        height: int = 720,
        annotate: bool = True,
    ) -> np.ndarray:
        """Render several cameras and tile them into a single frame."""
        cams = [c for c in cameras]
        if not cams:
            raise ValueError("render_tiled() needs at least one camera")
        unknown = [c for c in cams if c not in self.camera_names]
        if unknown:
            raise KeyError(
                f"unknown camera(s) {unknown}; available: {self.camera_names}"
            )
        n = len(cams)
        cols = 1 if n == 1 else 2
        rows = int(np.ceil(n / cols))
        tile_w = int(width) // cols
        tile_h = int(height) // rows

        tiles = [
            self.render(c, width=tile_w, height=tile_h, annotate=annotate)
            for c in cams
        ]
        blank = np.zeros_like(tiles[0])
        while len(tiles) < rows * cols:
            tiles.append(blank)
        grid = np.vstack(
            [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
        )
        return np.ascontiguousarray(grid, dtype=np.uint8)

    # ------------------------------------------------------------------ #
    # video
    # ------------------------------------------------------------------ #
    def recorder(
        self,
        out_path: str,
        fps: int = 30,
        camera: Union[str, Sequence[str], None] = "grid",
        width: Optional[int] = 1280,
        height: Optional[int] = 720,
        annotate: bool = True,
    ) -> VideoRecorder:
        """``with sim.recorder("/tmp/x.mp4") as rec: ... rec.grab()``"""
        return VideoRecorder(
            self,
            out_path,
            fps=fps,
            camera=camera,
            width=width,
            height=height,
            annotate=annotate,
        )

    def record(
        self,
        source: Union[Iterable[Sequence[float]], Callable[[int], Optional[np.ndarray]]],
        out_path: str,
        fps: int = 30,
        camera: Union[str, Sequence[str], None] = "grid",
        width: int = 1280,
        height: int = 720,
        annotate: bool = True,
        on_violation: str = "clamp",
        settle_seconds: float = 0.0,
        n_frames: Optional[int] = None,
    ) -> Dict[str, object]:
        """Render a whole trajectory to ``out_path`` and return summary stats.

        ``source`` may be an iterable of 28-DOF vectors, or a callable
        ``f(i) -> q28 | None`` (return ``None`` to stop, needs ``n_frames`` or a
        ``None`` sentinel).
        """
        if callable(source):
            iterator = _callable_iter(source, n_frames)
        else:
            iterator = iter(source)

        applied: List[np.ndarray] = []
        n_nan = 0
        n_viol = 0
        max_residual = 0.0
        t0 = time.time()
        with self.recorder(
            out_path, fps=fps, camera=camera, width=width, height=height,
            annotate=annotate,
        ) as rec:
            for q in iterator:
                arr = np.asarray(q, dtype=float).reshape(-1)
                report = self.check_qpos(arr)
                n_nan += int(report["n_nan"])
                n_viol += int(report["n_violations"])
                if report["n_nan"]:
                    raise ValueError(
                        f"frame {rec.n_frames}: non-finite joint values "
                        f"{report['nan_joints']}"
                    )
                self.set_qpos(arr, on_violation=on_violation)
                if settle_seconds > 0:
                    self.settle(settle_seconds)
                else:
                    self.step()
                max_residual = max(max_residual, self.mimic_residual())
                applied.append(self.get_qpos())
                rec.grab()
        elapsed = time.time() - t0
        traj = np.array(applied) if applied else np.zeros((0, N_ACTUATED))
        return {
            "path": out_path,
            "n_frames": rec.n_frames,
            "elapsed_sec": elapsed,
            "achieved_fps": rec.n_frames / elapsed if elapsed > 0 else float("nan"),
            "n_nan": n_nan,
            "n_limit_violations": n_viol,
            "max_mimic_residual": max_residual,
            "qpos": traj,
        }

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        for renderer in self._renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()

    def __enter__(self) -> "OpenArmMujoco":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"OpenArmMujoco(mode={self.mode!r}, nq={self.model.nq}, "
            f"nu={self.model.nu}, neq={self.model.neq}, "
            f"cameras={self.camera_names})"
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _callable_iter(fn: Callable[[int], Optional[np.ndarray]], n: Optional[int]):
    i = 0
    while n is None or i < n:
        q = fn(i)
        if q is None:
            return
        yield q
        i += 1


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    out = np.ascontiguousarray(frame)
    scale = max(0.4, out.shape[1] / 1400.0)
    cv2.putText(out, text, (8, int(22 * scale) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (8, int(22 * scale) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_scene_xml(out_path: str, urdf_path: Optional[str] = None,
                   mode: str = "position") -> str:
    """Dump the generated (augmented) MJCF -- handy for debugging in the viewer.

    The result is large (mesh-heavy); it is a build artefact, never commit it.
    """
    sim = OpenArmMujoco(urdf_path=urdf_path, mode=mode, verbose=False)
    xml = sim.spec.to_xml()
    with open(out_path, "w") as fp:
        fp.write(xml)
    sim.close()
    print(f"[openarm_mujoco] scene xml -> {out_path}")
    return out_path
