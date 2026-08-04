# OpenArm wrist cameras (RealSense D405)

Two Intel RealSense D405s are bolted to 3D-printed brackets on the OpenArm v10
wrists. Their images are only useful once we can say *where the camera was, in
the robot frame, at the instant the frame was grabbed*. This document is the
reference for that: the frame chain, every convention, the verified numbers, and
how to check it on the real rig.

Code: [`paradex/robot/openarm/wristcam.py`](../paradex/robot/openarm/wristcam.py)
Tool: [`tools/openarm/render_wristcam_view.py`](../tools/openarm/render_wristcam_view.py)
Tests: [`tests/test_openarm_wristcam.py`](../tests/test_openarm_wristcam.py)

---

## 1. The frame chain

Per side (`<side>` ∈ `left`, `right`), every joint is **fixed**:

```
openarm_<side>_link7                          ← wrist flange, the arm's last link
  │
  ├─ <side>_wrist_camera_mount_joint          fixed
  │    └─ <side>_wrist_camera_mount_link      ← 3D-printed bracket (28.4 g)
  │         │
  │         ├─ <side>_wrist_camera_joint      fixed
  │         │    └─ <side>_wrist_camera_bottom_screw_frame
  │         │         │
  │         │         ├─ <side>_wrist_camera_link_joint   fixed
  │         │         │    └─ <side>_wrist_camera_link    ← D405 body, REP-103
  │         │         │         │
  │         │         │         ├─ +(0,0,0)      → color / depth / infra1 frame
  │         │         │         └─ +(0,-0.018,0) → infra2 frame
  │         │         │              │
  │         │         │              └─ rpy(-π/2, 0, -π/2) → *_optical_frame
```

The `*_optical_frame` layer is **computed by this module, not read from the
URDF** — see §4.

### Raw joint origins (as they appear in the URDF)

| joint | xyz (m) | rpy (rad) |
|---|---|---|
| `left_wrist_camera_mount_joint`  | `-0.032023  0.079987  0.034948` | `0  0  4.712388980384690` |
| `left_wrist_camera_joint`        | `0.079908  0.121130  0.018064` | `0  -1.2217304763960306  -1.5707963267948966` |
| `left_wrist_camera_link_joint`   | `0.01085  0.009  0.021`        | `0  0  0` |
| `right_wrist_camera_mount_joint` | `-0.031907  0.034564  0.037151` | `0  0  4.712388980384690` |
| `right_wrist_camera_joint`       | `0.034650  0.121015  0.015861` | `0  -1.2217304763960306  -1.5707963267948966` |
| `right_wrist_camera_link_joint`  | `0.01085  0.009  0.021`        | `0  0  0` |

**These are not hardcoded in the module.** `load_wristcam_chain()` parses them
out of the URDF at load time and composes them; the table above lives only in
the test file, as the fixture the parse is checked against. If the URDF changes,
the code follows and `tests/test_openarm_wristcam.py` is what tells you.

### Composed result

`link7_from_camera_link` — the D405 body frame in its own arm's `link7` frame:

| side | xyz (m) | rpy (rad) |
|---|---|---|
| left  | `(0.105130, -0.008921, 0.070390)` | `(0, -1.221730, π)` |
| right | `(0.105131, -0.009086, 0.070390)` | `(0, -1.221730, π)` |

The two agree to **0.17 mm**. Both arms carry the same rig; the arms only look
mirrored because the `link7` frames themselves are mirrored by the ±1.5708
arm-base roll. Compare them in their own `link7` frames, never in the world
frame.

Derived quantities:

- `camera_link` **+X** (the optical axis) in `link7` coordinates: `(-0.34202, 0, 0.93969)`
- optical axis tilt off `link7` **+Z**: **exactly 20.00°**
- nominal optical frame in `link7`: `rpy ≈ (-0.349066, 0, 1.570796)`, whose +Z (the
  view axis) is again `(-0.34202, 0, 0.93969)`

### Zero-pose forward kinematics (world frame)

Verified independently with both pinocchio and MuJoCo; used as regression fixtures.

| frame | position (m) |
|---|---|
| `left_wrist_camera_link`  | `[0.1051,  0.1624, 0.1916]` |
| `right_wrist_camera_link` | `[0.1051, -0.1444, 0.1916]` |
| `openarm_left_link7`      | `[0,       0.1535, 0.2620]` |
| `openarm_right_link7`     | `[0,      -0.1535, 0.2620]` |
| `left_hand_base_link`     | `[0,       0.1535, 0.2065]` |

---

## 2. Direction convention — read this before using any matrix

Every 4×4 in this module is named **`<to>_from_<from>`** and maps column vectors
*from* the second frame *to* the first:

```
p_to = T_to_from_from @ p_from        (p homogeneous, metres)
```

So `base_from_camera` takes a point in camera coordinates and returns it in
robot-base coordinates. There is deliberately no matrix here whose name does not
say which way it points. This is the single most common source of sign errors in
this kind of code, so if you are ever unsure: the name is the answer.

| name | maps | typical use |
|---|---|---|
| `link7_from_camera` | camera → `openarm_<side>_link7` | the fixed mount offset |
| `base_from_camera`  | camera → robot base | place a wrist-cam observation on the robot |
| `camera_from_base`  | robot base → camera | project robot geometry into the wrist image |
| `world_from_camera` | camera → camera-rig world | the wrist-cam analogue of `C2R.npy` |
| `camera_from_world` | camera-rig world → camera | the rig's `extrinsics.json` direction |

### Relation to `C2R.npy`

`C2R.npy` is **`world_from_robot`**: it maps points in the **robot base** frame
into the **camera-rig / COLMAP world** frame.

```
p_world = C2R @ p_robot
```

The `C2R` name reads "camera-to-robot", which is the opposite of what the matrix
does — it is a legacy misnomer. The repo consistently uses it the way above; see
`src/planner/taeksoo_xarm_ik.py:202` (`# C2R: world_from_robot`),
`src/util/robot/project/project_all_openarm.py` (`cam_from_robot = cam_from_world @ c2r`,
`robot_from_world = np.linalg.inv(c2r)`). This module matches that usage and
never redefines it.

Given `C2R` and a joint configuration `q`:

```
world_from_camera = C2R @ base_from_camera(q)
camera_from_world = inv(world_from_camera)          # = the extrinsics.json direction
```

`world_from_camera` is therefore the exact wrist-camera analogue of `C2R.npy`:
same direction, same world frame, camera in place of robot base. That is what
`save_wristcam_extrinsics()` writes.

---

## 3. REP-103 vs optical, OpenCV vs OpenGL

Two rotation conventions live side by side. Mixing them is the classic failure.

### `*_wrist_camera_link` — REP-103 body frame

**+X forward** (out of the lens), **+Y left**, **+Z up**. This is what the URDF
publishes and what ROS TF will carry. It is *not* the frame an intrinsics matrix
belongs to.

### `*_wrist_camera_<stream>_optical_frame` — optical / OpenCV frame

**+Z forward** (out of the lens), **+X right**, **+Y down**. This is the frame a
pinhole projection is written in, and the frame every `K` in this repo belongs
to. Get it with `optical=True`, or `wrist_camera_optical_in_link7()`.

```
camera_link_from_optical = rpy(-π/2, 0, -π/2)
```

Explicitly, that rotation maps: optical +X → link −Y, optical +Y → link −Z,
optical +Z → link +X.

### Image convention (OpenCV)

`project_points()` is pure OpenCV: `u = fx·X/Z + cx`, `v = fy·Y/Z + cy`, `u`
grows right, `v` grows down, the pixel origin is the **centre of the top-left
pixel**, all lengths in **metres**. The returned `z` is **depth along the optical
+Z axis** — the quantity a RealSense depth frame reports — **not** ray length.
`unproject(uv, depth, …)` takes the same quantity, so the two round-trip exactly.

### OpenGL / nvdiffrast

`BatchRenderer` in `paradex/image/projection.py` wants a different projection.
Do **not** hand it an OpenCV `K` directly. Either:

- pass `D405Intrinsics.to_paradex_dict()` as the `intrinsics` argument and a
  `(3,4)` **world→camera** matrix as the `extrinsics` argument — `BatchRenderer`
  applies `intr_opencv_to_opengl_proj` *and* a `diag(1,-1,-1,1)` z-flip
  internally, plus a final vertical flip on the output; or
- if you drive nvdiffrast yourself, call `D405Intrinsics.opengl_projection(near, far)`,
  which is a thin wrapper over the repo's existing `intr_opencv_to_opengl_proj`.

The `(3,4)` matrix to give `BatchRenderer` is `wristcam_extrinsics(...)["extrinsic_3x4"]`
when the meshes are in the world frame, or `camera_from_base[:3,:]` when they are
in the robot-base frame (which is what `project_all_openarm.py` does for the
static rig).

### MuJoCo

MuJoCo cameras look down their own **−Z** with **+Y up** (OpenGL). The optical
frame looks down **+Z** with **+Y down**. They differ by `Rx(π)`:

```
camera_link_from_mujoco_cam = camera_link_from_optical @ Rx(π)
```

`wristcam.T_OPTICAL_FROM_MUJOCO_CAM` is that constant, and
`render_wristcam_view.py` uses it to plant its cameras.

---

## 4. The optical frames are not in the shipped URDF

Upstream gates them behind the xacro arg `wrist_camera_nominal_extrinsics`,
which **defaults to `false`**. `xacro` is not installed in this environment, so
the URDF cannot be regenerated here. This module computes the optical frames
instead — which is exactly why `OPTICAL_RPY` is asserted in the test suite
rather than trusted.

If `wrist_camera_nominal_extrinsics:=true` were enabled, the generated frames
would be `<side>_wrist_camera_{depth,infra1,infra2,color}_frame` and their
`_optical_frame` counterparts, with these offsets from `*_wrist_camera_link`:

| sub-frame | offset from `*_wrist_camera_link` (m) |
|---|---|
| `color`  | `(0, 0, 0)` |
| `depth`  | `(0, 0, 0)` |
| `infra1` | `(0, 0, 0)` |
| `infra2` | `(0, -0.018, 0)` |

**On a D405 the colour imager *is* the left infrared imager**, so `color ==
depth == infra1` *exactly*. Only `infra2` (the right IR imager) differs, by the
18 mm stereo baseline. `wristcam.D405_SUBFRAME_OFFSETS` carries these, and the
`subframe=` argument on every entry point selects between them.

Frame names are produced by `optical_frame_name(side, subframe)` /
`subframe_name(side, subframe)` so exports and any future TF publisher agree on
spelling even though the frames do not exist in the URDF today.

---

## 5. ⚠ The `camera_roll_180` caveat

The bundle README flags the xacro arg **`camera_roll_180` as UNVERIFIED**. Every
other mount option was confirmed against photographs of the real robot on
2026-07-27; this one was not. If the URDF is wrong here, the live D405 feed will
come out **upside down** — rotated 180° about the optical axis.

The "proper" fix is rebuilding the URDF with
`left_wrist_camera_roll_180:=true right_wrist_camera_roll_180:=true`. That needs
`xacro`, which is not installed here, and it invalidates every cached copy of the
URDF.

So this module exposes it as a **runtime flag** instead. Every entry point takes
`roll_180: bool = False`:

```python
T = wristcam.wrist_camera_pose(q, "left", frame="world", optical=True, roll_180=True)
uv = wristcam.project_points(pts, q, "left", intrinsics=K, roll_180=True)["uv"]
```

and the render tool takes `--roll-180`. Properties, all asserted in the tests:

- it is **exactly** a 180° rotation, about the camera-link +X axis (= the optical
  axis, = optical +Z), so the camera **position and view direction do not
  change** — only the image orientation
- it is **involutive**: applying it twice is the identity
- in image terms it maps `(u, v) → (2·cx − u, 2·cy − v)`

**If the live feed turns out upside down, set `roll_180=True` everywhere and
record it in the capture metadata** (`wristcam_extrinsics()` carries a
`roll_180` key into its export and its JSON sidecar, precisely so a downstream
reader can tell). Then, when convenient, rebuild the URDF and flip the default —
at which point `roll_180=False` becomes correct again and the flag can be
retired.

To see what the two look like:

```bash
python tools/openarm/render_wristcam_view.py --side left --demo --render /tmp/a.mp4
python tools/openarm/render_wristcam_view.py --side left --demo --roll-180 --render /tmp/b.mp4
```

---

## 6. Intrinsics: measured vs nominal

Silently substituting nominal intrinsics for measured ones is exactly how
projection code goes quietly wrong, so `D405Intrinsics` carries a required
`source` field that is either `'measured'` or `'nominal'`, and:

- `project_points()` / `camera_rays()` have **no default intrinsics** — you must
  pass them, so the choice is always visible at the call site;
- they emit a `RuntimeWarning` (once per process, per stream/resolution) when
  handed nominal intrinsics;
- `to_paradex_dict()` and `wristcam_extrinsics()` carry `source` into the export,
  so a recorded clip says which was used.

### Swapping in measured intrinsics

Unit 11's D405 recorder writes the camera's own calibration alongside each clip.
Feed it straight in:

```python
from paradex.robot.openarm import wristcam

# from pyrealsense2: profile.as_video_stream_profile().get_intrinsics()
K = wristcam.D405Intrinsics.from_realsense(rs_intrinsics, stream="color", serial="123456")
assert K.is_measured

uv = wristcam.project_points(points_world, q, "left", intrinsics=K)["uv"]
```

`from_realsense` accepts either a `pyrealsense2.intrinsics` object or a plain
dict with `fx, fy, ppx/cx, ppy/cy, width, height` (and optionally `coeffs`). Or
build one by hand with `D405Intrinsics.from_measured(K, width, height, dist)`.

Use `.scaled(w, h)` if you calibrated at one resolution and stream at another.

### The nominal fallback, and how it was derived

`d405_nominal_intrinsics(width=848, height=480)` is a **datasheet estimate, not a
calibration**:

- the D405 imager is `1280 × 720` with a nominal **87° horizontal FOV**, so
  `f = (1280/2) / tan(87°/2) = 674.4 px` at native resolution;
- `848 × 480` is the same field scaled down, so `f` scales with width:
  `fx = fy = 674.4 × 848/1280 = 446.8 px` (square pixels, hence `fy == fx`);
- principal point at the image centre: `cx = 424.0`, `cy = 240.0`;
- vertical FOV ≈ **56.2°**;
- distortion **zero**, because the D405 colour/depth streams come out already
  rectified.

Expect a few percent of error against a real unit — a real D405 has its principal
point a few pixels off centre and `f` a few px off nominal. Use it for
sanity-checking and simulation, not for anything you will publish a number from.

---

## 7. API

```python
from paradex.robot.openarm import wristcam
```

### Geometry

| call | returns |
|---|---|
| `default_urdf_path()` | the URDF that has the wrist-cam chain (see below) |
| `load_wristcam_chain(side, urdf_path=None)` | `WristCamChain` — parsed origins, composed pose, `tilt_deg` |
| `wrist_camera_pose_in_link7(side, *, optical=False, subframe=None, roll_180=False, urdf_path=None)` | `link7_from_camera`, 4×4 |
| `wrist_camera_optical_in_link7(side, *, subframe="color", roll_180=False, …)` | `link7_from_optical`, 4×4 |
| `wrist_camera_pose(q, side, *, frame="world"\|"base"\|"link7", optical=False, subframe=None, roll_180=False, world_from_base=None, …)` | `<frame>_from_camera`, 4×4 |
| `link7_pose(q, side, *, world_from_base=None, …)` | `base_from_link7`, 4×4 |

`frame="base"` and `frame="world"` are the same thing (the URDF root link at the
robot base) unless you pass `world_from_base=C2R`, which left-multiplies to land
in the camera-rig world frame.

### Joint configurations

`q` may be `None` (zero pose), a `{joint_name: value}` mapping, a length-14
vector in `ARM_JOINT_ORDER_14` (the repo's `TARGET_QPOS_ORDER`), a length-16
vector (head pitch/yaw + the 14), or a full length-40 vector already in
pinocchio order.

- `resolve_qpos(q, …)` normalises any of those into pinocchio's `q`.
- `apply_mimic_joints(qmap)` fills in the 12 `<mimic>` joints. **Both pinocchio
  and MuJoCo silently ignore `<mimic>`** (`nq == 40`, `neq == 0`), so anything
  that poses the hands must apply them itself. `thumb_4 = 0.8962 · thumb_3` and
  `thumb_3 = 1.2953 · thumb_2` are **chained**; `{index,middle,ring,little}_2 =
  1.1545 · {…}_1`.
- `joint_order(urdf_path=None)` gives pinocchio's `q` order, which is **not**
  URDF/MuJoCo order — pinocchio sorts a body's child joints alphabetically, so
  the hand joints are permuted. **Always index by name.**
- `READY_POSE` / `ready_qpos()` is the home pose: zeros except `joint4 = 1.57`
  on both arms and `joint5 = +1.57` (left) / `−1.57` (right).

### Projection

| call | returns |
|---|---|
| `project_points(points, q, side, *, intrinsics, frame="world", subframe="color", roll_180=False, world_from_base=None, distort=False)` | dict: `uv`, `z`, `in_front`, `valid`, `points_camera`, `camera_from_frame`, `intrinsics_source` |
| `camera_rays(uv, q, side, *, intrinsics, …)` | dict: `origin`, `direction` (unit, in `frame`), `direction_camera` (z-normalised), `frame_from_camera` |
| `unproject(uv, depth, q, side, *, intrinsics, …)` | `(N,3)` points in `frame` |

`depth` is Z-depth along the optical axis, matching `project_points`' `z`.
With `distort=False` (the default — RealSense streams are rectified) the
round-trip is exact.

### Extrinsics export

```python
info = wristcam.wristcam_extrinsics(q, "left", c2r=np.load(".../C2R.npy"),
                                    intrinsics=K, roll_180=False)
info["base_from_camera"]    # camera → robot base
info["camera_from_base"]    # robot base → camera
info["world_from_camera"]   # camera → rig world   (the C2R analogue)
info["camera_from_world"]   # rig world → camera
info["extrinsic_3x4"]       # camera_from_world[:3,:] — drops into BatchRenderer
info["frame_id"]            # "left_wrist_camera_color_optical_frame"
info["roll_180"], info["intrinsics_source"], info["urdf_path"]

wristcam.save_wristcam_extrinsics(capture_dir, q, "left", c2r=c2r, intrinsics=K)
# -> capture_dir/wristcam_C2R_left.npy          (world_from_camera, 4x4)
# -> capture_dir/wristcam_extrinsics_left.json  (convention, frame id, provenance)
```

The `.npy` is always the "place the camera in the reference frame" direction,
matching `C2R.npy`'s `world_from_robot`. The JSON sidecar records which matrix
was saved, which direction it maps, the URDF used, the `roll_180` flag and the
intrinsics source — so a reader never has to guess.

### URDF discovery

`default_urdf_path()` searches, in order:

1. `$PARADEX_OPENARM_URDF`
2. the vendored copy under `rsc/robot/openarm_v10/` (or `rsc/robot/openarm/`)
3. the absolute bundle path
   `/home/robot/workspace/openarm_wristcam_bundle/openarm_description/urdf/robot/v10_complete_mujoco.urdf`

A candidate is only accepted if it actually contains all six wrist-camera
joints, so a partial vendoring cannot silently win.

---

## 8. Seeing it: `render_wristcam_view.py`

```bash
export PYTHONPATH=$PWD
export MUJOCO_GL=egl
python tools/openarm/render_wristcam_view.py --side both --demo --render /tmp/u14.mp4 --stats
```

Plants a MuJoCo camera at the computed optical frame and flies it over a scripted
trajectory, side by side with a third-person view.

Flags: `--side left|right|both`, `--demo` or `--traj <npy>`, `--optical`/`--link`,
`--roll-180`, `--subframe`, `--render out.mp4`, `--stats`, `--no-keypoints`,
`--frames`, `--fps`, `--width`/`--height`, `--urdf`.

Three checks are built in:

1. **Cross-engine pose check.** Every frame, the MuJoCo camera's rendered world
   pose is compared against the pose the module computes from pinocchio FK.
   Agreement is ~1e-15; a mismatch prints `MISMATCH` and exits non-zero.
2. **Projection overlay.** Green dots on the wrist panes are
   `project_points()` of the hand landmarks. Their positions come from *our*
   transform chain and *our* intrinsics; the pixels underneath come from
   MuJoCo's renderer driving its own camera. If the dots sit on the rendered
   fingertips, extrinsics, intrinsics and FOV all agree. Turn off with
   `--no-keypoints`.
3. **`--link` negative control.** Places the camera on the raw REP-103 frame
   with the optical rotation omitted. The view swings 90° sideways and loses the
   hand — that is what a forgotten optical rotation looks like.

**What you should see.** The camera and the hand are both rigidly bolted to
`link7`, so as the *arm* moves the hand stays put in the wrist pane and the
*world* swings behind it. What must move in the wrist pane is the **fingers**,
when the hand joints are driven. A wrist view staring at empty space, or at the
back of the arm, means the chain is wrong.

---

## 9. Verifying on the real rig

The simulation above proves the chain is *self-consistent*. It cannot prove the
URDF matches the hardware. Do these on the real robot:

1. **Is it upside down?** Stream the D405 with the arm in the ready pose and look
   at the raw image. The fingers should point the same way in the image as they
   do in the render. If they are inverted, the `camera_roll_180` caveat (§5) has
   bitten you: set `roll_180=True`, re-check, and record it.

2. **Reprojection against a charuco board.** Put the charuco board the hand-eye
   pipeline already uses (`src/calibration/handeye/openarm/`) somewhere the wrist
   camera can see it. Triangulate its corners in the rig world frame with the
   static cameras, then project them into the wrist image:

   ```python
   info = wristcam.wristcam_extrinsics(q, side, c2r=c2r, intrinsics=K)
   out = wristcam.project_points(corners_world, q, side, intrinsics=K,
                                 frame="world", world_from_base=c2r)
   ```

   Compare `out["uv"]` against the corners detected directly in the wrist image.
   A few pixels of residual is the mount and the FK; tens of pixels means a
   frame or a sign is wrong. Do it at several arm poses — a constant offset is a
   mount error, an offset that grows with arm extension is an FK or `C2R` error.

3. **Depth cross-check.** The D405 depth at a detected corner should match
   `out["z"]` for that corner to a few mm. This catches a units or a
   depth-vs-ray-length mistake, which reprojection alone will not.

4. **Hand-in-frame check.** Close the hand. The fingers should sweep through the
   wrist image the same way they do in `--demo`. This is a cheap, powerful check
   because it needs no calibration at all — the hand and the camera are rigid to
   the same link, so the geometry is fixed and any discrepancy is a mount error.

5. **Left/right consistency.** Run 2–4 on both arms. The residuals should be
   similar; the two brackets are the same rig (0.17 mm apart in their own `link7`
   frames). A large asymmetry means one bracket is mounted differently from the
   CAD — `wrist_camera_parts_swapped`, the yaw, or the z-offset.

If step 2 shows a consistent offset you cannot explain, the honest fix is a
proper hand-eye calibration of the wrist camera against `link7` — the same
Tsai-Lenz machinery in `src/calibration/handeye/openarm/calculate.py`, with the
wrist camera in place of the static rig. Feed the result in as a corrected
`link7_from_camera` rather than editing the URDF numbers by hand, and record
which one a clip used.

---

## 10. Hardware reference

| item | value |
|---|---|
| camera | Intel RealSense **D405** |
| camera mass | 0.072 kg |
| camera collision box | 0.023 × 0.042 × 0.042 m |
| bracket | 3D-printed, 0.0284 kg |
| stereo baseline (infra1→infra2) | 0.018 m |
| native resolution | 1280 × 720 |
| nominal HFOV | 87° |
| capture resolution used here | 848 × 480 |

Confirmed against hardware (left wrist photographed 2026-07-27, per the bundle
header): `wrist_camera_parts_swapped false`, `wrist_camera_yaw 3π/2` (boom up
over the back of the hand), `mount_flip false` (camera looks toward the
fingers), `z_offset 0.009 m`, camera plate face inner. **`roll_180` NOT
verified.**
