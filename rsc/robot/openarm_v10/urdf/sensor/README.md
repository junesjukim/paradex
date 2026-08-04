# Wrist camera (bracket + RealSense D405)

Adds a 3D-printed wrist bracket and an Intel RealSense D405 to each arm, on top
of the existing v10 bimanual + ZED-head description.

    urdf/robot/v10_complete.urdf.xacro     FROZEN FINAL - use this one
    urdf/robot/v10_complete.urdf           flattened, package:// paths
    urdf/robot/v10_complete_abs.urdf       flattened, absolute paths + optical frames
    urdf/robot/v10_wrist_cam.urdf.xacro    working source (identical today)
    urdf/sensor/wrist_camera_macro.xacro   the bracket + camera macro
    urdf/sensor/_d405.urdf.xacro           D405, vendored from realsense2_description
    meshes/sensor/wrist_camera_mount/      the two printed brackets
    meshes/sensor/d405/                    the camera body
    dev/preview_mujoco.py                  MuJoCo preview / clocking sweep

`v10.urdf.xacro` is untouched; these are siblings, not replacements.

**Use `v10_complete`.** It is the snapshot taken once every pose had been checked
against photographs of the real robot, and it carries those values in its header.
`v10_wrist_cam` is the working source it was cut from — structurally identical
today (the generated URDFs differ only in comments), but it is the one that will
move if anything is retuned. If the two ever disagree, `v10_complete` is the one
that was verified.

## Usage

    xacro urdf/robot/v10_wrist_cam.urdf.xacro                     # both wrist cams
    xacro urdf/robot/v10_wrist_cam.urdf.xacro ee_type:=rh56f1     # + Inspire hands
    xacro urdf/robot/v10_wrist_cam.urdf.xacro has_wrist_camera:=false

Every pose is a xacro arg, so nothing here needs editing to retune. The ones
that matter:

| arg | default | meaning |
|---|---|---|
| `has_wrist_camera` | `true` | master switch |
| `wrist_camera_parts_swapped` | `false` | CAD-"left" bracket on the left arm |
| `{left,right}_wrist_camera_yaw` | `3*pi/2` | bracket clocking about the wrist axis |
| `{left,right}_wrist_camera_mount_flip` | `false` | which way round the bracket slides onto the wrist |
| `{left,right}_wrist_camera_z_offset` | `0.009` | slide along the wrist axis, m; + = toward the hand |
| `{left,right}_wrist_camera_roll_180` | `false` | flip the D405 in its seat |
| `wrist_camera_mount_mass` | `0.0284` | kg; 45.9 cm³ at 620 kg/m³ (PLA ~40% infill) |
| `wrist_camera_mount_collision` | `true` | use the bracket mesh as collision geometry |
| `wrist_camera_nominal_extrinsics` | `false` | emit the optical frames yourself |

Leave `wrist_camera_nominal_extrinsics` false on hardware and let
`realsense2_camera` publish the calibrated extrinsics. Turn it on for sim or
offline TF, which is what produces `*_color_optical_frame` and friends.

## Which part on which arm

The macro separates two ideas that are easy to conflate:

* **`side`** — which arm. Drives the link names, so `left_wrist_camera_*` is
  always the camera on the left arm, whatever part is on it.
* **`part`** — which physical bracket. Drives the mesh, the collision hull and
  the measured constants.

`wrist_camera_parts_swapped` wires them crosswise. Default `false`: the
CAD-"left" bracket on the left arm, matching the hardware.

Worth knowing: the swap moves the camera by only **0.17 mm**, because on both
parts the camera sits essentially *on* the mirror plane — its X offset from the
collar axis is +0.09 mm on the right part and −0.08 mm on the left. So the swap
matters for the drawn mesh and the collision hull, not for kinematics. Do not
"fix" a 0.17 mm left/right asymmetry in the numbers; it is real, and it is the
two parts not being perfect mirrors of each other.

## How the assembly was pinned down

Three things were settled against photographs of the real left wrist, because a
single part cannot tell you how it was assembled:

1. **Which plate face the camera bolts to.** The M3 counterbores open on the
   plate's outer face, so the screw heads are there and the D405 is clamped to
   the **inner** face, looking away from it. Getting this backwards points the
   camera 160° the wrong way, which is exactly what the first version did.
2. **`mount_flip`** — which way round the bracket slides onto the wrist. The
   collar bore is a plain cylinder, so both fit. It matters because the plate's
   20° tilt always leans the same way as the boom; yaw rotates the two together
   and cannot separate them. `false` is correct.
3. **`mount_yaw` = 3π/2** — runs the boom up over the back of the hand with the
   camera at the top looking into the grasp.
4. **`mount_z_offset` = 9 mm** — how far along the wrist axis the collar sits.
   The bore is a plain cylinder, so nothing in the CAD pins this down; on the
   robot the collar is pushed up against the wrist shoulder. At this offset it
   straddles the flange / hand-mount joint rather than sitting purely on the
   flange, which is what the photographs show.

The resulting aim error (angle between the view direction and the fingertips, in
the ready pose) is **8.4° left / 5.9° right**. The alternatives are 15–23°, and
every `mount_flip=true` variant is 120°+.

Camera pose in each arm's own link7 frame: **(105.1, ∓9.0, 70.4) mm**, optical
axis **20°** off link7 +Z.

`camera_roll_180` (the D405 seated either way up) is still unverified; it only
rotates the image 180° and mirrors the 9 mm optical-axis offset, so it is
obvious in a live image.

`dev/preview_mujoco.py` can add an optical-axis marker to the render
(`axis_marker=True`) — a bare D405 is a featureless box and you cannot otherwise
tell which way it is looking.

## Frames

    openarm_<side>_link7
      └─ <side>_wrist_camera_mount_link          the printed bracket
           └─ <side>_wrist_camera_bottom_screw_frame
                └─ <side>_wrist_camera_link      REP-103: +X fwd, +Y left, +Z up
                     ├─ ..._depth_frame  / ..._depth_optical_frame
                     ├─ ..._infra1_frame / ..._infra1_optical_frame
                     ├─ ..._infra2_frame / ..._infra2_optical_frame
                     └─ ..._color_frame  / ..._color_optical_frame

On the D405 the colour image comes off the left IR imager, so depth→colour is
zero and `color_optical_frame` coincides with `depth_optical_frame` and
`infra1_optical_frame`. That is upstream RealSense behaviour, not a shortcut.

## Where the numbers came from

Measured off the supplied SolidWorks exports, not guessed:

* The bracket's **Ø56.9 collar bore** is a least-squares fit, matching link7's
  **Ø57 flange** (link7 Z = 40.501–49.501 mm). The bore is a plain cylinder, so
  it fixes the axis but neither the axial position nor which way round — those
  came from photographs, see above.
* The **camera plate is exactly 20.00°** off the wrist axis and carries two M3
  through-holes **20.000 mm** apart, centred on the collar-axis plane. The D405's
  own two M3 holes are also 20.000 mm apart, so seating its back face on the
  plate fully determines the camera pose.
* The left part was verified to be the exact **X-mirror** of the right about the
  collar axis (mean nearest-neighbour deviation 0.51 mm).
* Mass and inertia come from the mesh volume at 620 kg/m³, about the CoM.

Checks: the collar axis stays concentric with the wrist axis to **0.0000 mm**
and **0.0000°** at any clocking or offset, and both arms come out symmetric.

Both are visible side by side with:

    python dev/preview_mujoco.py --sweep out/ --sweep-yaws 0,90,180,270

## Previewing

`dev/preview_mujoco.py` converts the xacro into a MuJoCo scene (absolute mesh
paths, STL instead of COLLADA, `discardvisual="false"`), optionally splices in
the Inspire RH56F1 hands from an internal MJCF — `ee_type:=rh56f1` needs the
`inspire_hand_description` ROS package, which is not vendored here — and adds a
real `<camera>` at each optical frame so you can see the actual camera POV.

    python dev/preview_mujoco.py --viewer
    python dev/preview_mujoco.py --render out/
    python dev/preview_mujoco.py --sweep out/

Needs `mujoco`, `numpy`, `matplotlib`, and `xacro` on the path; set
`MUJOCO_GL=egl` for headless rendering.

## Note on the upstream project

`enactic/openarm_description` has no wrist-camera URDF as of this writing — only
the ZED head wrapper (`assets/sensor/zed/`). The camera mount was requested in
enactic/openarm#307 and the CAD lives in their Drive, so there was nothing to
copy; the macro here follows the shape of their `openarm_zed_wrapper` (a sensor
wrapper macro plus a mount-origin joint).
