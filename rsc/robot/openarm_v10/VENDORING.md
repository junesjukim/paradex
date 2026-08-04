# Vendoring notes — `openarm_description` v10

Source: `openarm_wristcam_bundle/openarm_description` (ours, Apache-2.0,
maintainer junesjukim@gmail.com). This is a **STL-only** copy; see
`README.md` for the upstream description of the model itself and
`urdf/sensor/README.md` for the wrist-camera geometry.

Load it through `paradex.robot.openarm.model`, or
`paradex.robot.utils.get_robot_urdf_path("openarm_v10")`.

## Canonical file

`urdf/robot/v10_complete_mujoco.urdf` — relative mesh paths, STL only, plus one
extra element:

```xml
<mujoco><compiler discardvisual="false" strippath="false" balanceinertia="true" fusestatic="false"/></mujoco>
```

It loads in pinocchio (kinematics + visual + collision geometry), yourdfpy and
MuJoCo (`nq=40 nv=40 nbody=86 njnt=40 nmesh=82 ngeom=166 neq=0`).

`urdf/robot/v10_complete_relative.urdf` is the same kinematics without the
`<mujoco>` element. It does **not** load in MuJoCo — without
`strippath="false"` MuJoCo flattens `../../meshes/head/visual/head_base_link.stl`
to `head_base_link.stl` and cannot find it.

pinocchio needs the mesh search path spelled out:

```python
pin.buildGeomFromUrdf(model, urdf_path, pin.GeometryType.VISUAL,
                      package_dirs=[os.path.dirname(urdf_path)])
```

## What was changed relative to upstream

1. **All 9 `.dae` files dropped** (~56 MB). Every one has an `.stl` sibling in
   the same directory, and the canonical URDF already references the `.stl`.
   Two of them — `meshes/arm/v10/visual/link0.dae` and `link7.dae` — break
   pinocchio's coal/assimp COLLADA parser ("Not enough data for accessor").
2. `urdf/robot/v10_complete_relative.urdf`, `urdf/arm/openarm_macro.xacro` and
   `urdf/body/openarm_body_macro.xacro` had their `.dae` mesh references
   rewritten to `.stl`, so the vendored tree stays self-consistent and the flat
   URDFs remain regenerable from the xacro sources.
3. **`urdf/robot/v10_complete.urdf` dropped.** It is the `package://` variant:
   it would need both the `.dae` files and a ROS package-path resolver, and
   nothing in paradex resolves `package://`. The other two flat URDFs carry the
   same kinematics.
4. **`dev/` not copied.** Those scripts hardcode absolute paths outside this
   repository, so `README.md` and `urdf/sensor/README.md` still describe tools
   (`dev/build_inspire_hand.py`, `dev/preview_mujoco.py`) that are not here.
5. **Prose references to non-public internal repositories were generalised** in
   `README.md`, `urdf/sensor/README.md`, `urdf/ee/inspire_rh56f1.xacro` and
   `urdf/robot/v10_complete.urdf.xacro`. paradex is a public repository. No
   geometry, joint value or transform was touched.

## Gotchas

- **`<mimic>` is not enforced by anything.** pinocchio and MuJoCo both report
  `nq=40` / `neq=0` and silently ignore the 12 couplings. Always go through
  `paradex.robot.openarm.model.expand_mimic()`. `{side}_hand_thumb_4_joint`
  mimics `..._thumb_3_joint`, which is itself a mimic — a one-pass expansion
  freezes it at zero.
- **14 mesh references use a negative Y scale** (`0.001 -0.001 0.001`),
  exclusively on the left arm: it reuses the right arm's meshes X-mirrored.
  This flips triangle winding, so convex-hull / signed-volume code must take
  `abs(det)`.
- **`right_hand_index_force_sensor` does not exist** even though the left hand
  has one. Massless leaf, kinematically irrelevant, but do not assume left/right
  link-name symmetry.
- A URDF has no `<visual><global offwidth=.../>` and no lights, so MuJoCo caps
  the offscreen framebuffer at 640x480 and renders an almost black silhouette.
  `tools/openarm/render_openarm_model.py` shows how to fix both.
