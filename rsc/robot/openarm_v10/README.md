# openarm_description — OpenArm v10, complete

Bimanual OpenArm v10 with the ZED head, a wrist-mounted RealSense D405 on each
arm, and Inspire RH56F1 hands. **Self-contained** — unpack and load; nothing
else to install.

86 links (102 with the D405 optical frames enabled), 40 revolute joints,
12 mimic joints.

## Which file to open

| file | use it when |
|---|---|
| `urdf/robot/v10_complete.urdf.xacro` | ROS 2. The source; every pose is a xacro arg. |
| `urdf/robot/v10_complete.urdf` | ROS 2, pre-flattened. `package://` mesh paths. |
| `urdf/robot/v10_complete_relative.urdf` | cuRobo, PyBullet, Isaac — mesh paths relative to the URDF, works straight out of the folder. |
| `urdf/robot/v10_complete_mujoco.urdf` | MuJoCo. STL instead of COLLADA plus the compiler block; loads as-is. |

    xacro urdf/robot/v10_complete.urdf.xacro > robot.urdf
    xacro urdf/robot/v10_complete.urdf.xacro wrist_camera_nominal_extrinsics:=true > robot.urdf

## Options

| arg | default | |
|---|---|---|
| `has_hands` | `true` | Inspire RH56F1 on both wrists |
| `has_wrist_camera` | `true` | bracket + D405 on both wrists |
| `has_head` | `true` | ZED head with pitch and yaw |
| `bimanual` | `true` | both arms |
| `wrist_camera_nominal_extrinsics` | `false` | emit the D405 optical frames yourself |
| `ros2_control` | `false` | ros2_control hardware interfaces |

Leave `wrist_camera_nominal_extrinsics` false on hardware and let
`realsense2_camera` publish the calibrated extrinsics. Turn it on for sim or
offline TF; that is what produces `*_color_optical_frame` and friends.

Do **not** set `ee_type:=rh56f1`. That is `openarm_robot.xacro`'s own branch and
it needs the `inspire_hand_description` package, which is not here. Use
`has_hands` instead — it drives the copy vendored in `urdf/ee/`.

## Frames

    openarm_<side>_link7
      ├─ <side>_hand_mount ─ <side>_hand_base_link ─ … fingers
      └─ <side>_wrist_camera_mount_link
           └─ <side>_wrist_camera_bottom_screw_frame
                └─ <side>_wrist_camera_link      REP-103: +X fwd, +Y left, +Z up
                     ├─ ..._depth_frame  / ..._depth_optical_frame
                     ├─ ..._infra1_frame / ..._infra1_optical_frame
                     ├─ ..._infra2_frame / ..._infra2_optical_frame
                     └─ ..._color_frame  / ..._color_optical_frame

Camera pose in each arm's own `link7` frame: **(105.1, ∓9.0, 70.4) mm**, optical
axis **20°** off `link7` +Z, both arms symmetric.

On the D405 the colour image comes off the left IR imager, so depth→colour is
zero and `color_optical_frame` coincides with `depth_optical_frame`. That is
upstream RealSense behaviour, not a shortcut here.

## There are no textures

Deliberate, not an omission. The visual meshes are COLLADA with flat per-part
colours and an empty `<library_images>` — no texture maps are referenced. The
upstream sources (`enactic/openarm_description` and the internal v10 description)
ship no image files either. The `.stl` copies beside each `.dae` carry no colour
at all, which is why the MuJoCo variant looks plainer.

## Two things to know

**`camera_roll_180` is unverified.** The D405 can bolt into its seat either way
up; the default `false` has not been checked against a live image. If the wrist
camera feed comes out upside down, pass
`left_wrist_camera_roll_180:=true right_wrist_camera_roll_180:=true`.

**`right_hand_index_force_sensor` does not exist.** The left hand has it, the
right does not. That gap is in the upstream model this hand was converted from,
and it was left alone rather than invented — it is a massless leaf frame, so
nothing kinematic depends on it, but do not expect to look it up by name.

## Provenance

* Arms, body, head — internal OpenArm v10 description (not public).
* Wrist bracket — SolidWorks parts `wrist_camera_mount_{left,right}_1cm`,
  registered onto link7's Ø57 flange. The poses the CAD could not fix (clocking,
  which way round, axial position) were measured off photographs of the
  assembled robot. See `urdf/sensor/README.md`.
* D405 — vendored from `realsense2_description` (RealSense Inc., Apache-2.0).
* Hands — generated from an internal MuJoCo RH56F1 model; the generator is not
  vendored here (see `VENDORING.md`).
  Coupled finger segments become URDF `<mimic>` joints; a loader that ignores
  `<mimic>` will show distal segments not following the proximal ones.

## Licence

Apache-2.0.
