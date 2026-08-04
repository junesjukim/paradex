# OpenArm VIVE + Manus teleoperation — operator runbook

Bimanual OpenArm (7 + 7 DOF) teleoperation driven by two VIVE trackers and two
Manus gloves, recording to the standard Paradex `raw/` layout.

Entry point: `src/dataset_acquisition/hri/capture_openarm_vive.py`.

> **Verified vs. not verified.** Everything under [Simulation rehearsal](#simulation-rehearsal)
> was run end to end on the dev box and the numbers quoted are measured. Everything
> under [Hardware bring-up](#hardware-bring-up) is written from the interfaces in
> this repo and has **not** been run against the real robot — there is no ROS on
> the dev box. Treat the hardware section as a checklist to validate on the rig,
> not as a tested procedure. See [Known gaps](#known-gaps).

---

## The one property that must not be broken

The existing VIVE path is smooth, and that smoothness is **not** the product of a
filter. It comes from four things, all of which this integration preserves:

1. `ΔR = D2W.ᵀ · inv(H₀) · H · D2W` — a body-frame rotation delta, fully
   unclamped, unprojected, uninterpolated (`paradex/retargetor/unimanual.py`).
   Because we use Manus gloves we want **full rotation**; nothing restricts it.
2. `Δt = h − h₀` — 1:1 metres, unscaled.
3. **The clutch**: `Retargetor.stop()` re-anchors on every paused tick, so
   re-engagement is always a zero-magnitude step.
4. `_PoseCommandLimiter` is a **binary accept/reject** outlier gate. On accept it
   applies the exact raw delta; on reject it sends nothing that tick and still
   updates `last_raw_pose`, so the sent pose never chases the outlier.

**Do not add filtering, smoothing, slerp, EMA, low-pass, dead-band or scaling to
the arm command path.** If a future change makes motion feel different, suspect a
new filter first.

---

## Prerequisites

### 1. `system/current` symlink (required, even for `--dry-run`)

`paradex/utils/system.py` does a module-level `json.load` of
`system/current/{pc,network}.json`. Without the symlink, `capture.py` cannot even
be imported.

```bash
cd <repo>
ln -sfn paradex1 system/current     # or paradex2, whichever machine you are on
```

This symlink is gitignored. Do not commit it.

### 2. Python environment

```bash
export PYTHONPATH=$PWD
```

Use the `flir_env` conda environment. Do **not** `pip install -e .`.

```bash
/home/robot/miniconda3/envs/flir_env/bin/python --version
```

`qpsolvers`, `osqp`, `rclpy`, `pyrealsense2` and `pyzed` are **not** installed in
`flir_env` on the dev box. Simulation does not need them; hardware does.

### 3. ROS 2 workspace (hardware only)

```bash
source /opt/ros/humble/setup.bash
source ~/openarm_ws/install/setup.bash
export ROS_DOMAIN_ID=200
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

Every machine in the session — robot NUC, teleop PC, camera PCs — must agree on
`ROS_DOMAIN_ID=200` and on cyclonedds. A mismatched `RMW_IMPLEMENTATION` shows up
as "No data from teleop device..." printed forever, not as an error.

Topics used:

| Purpose | Topic | Type |
|---|---|---|
| Arm command | `/openarm/arm_controller/joint_trajectory` | `JointTrajectory`, 14 joints (left 1-7 then right 1-7) |
| Arm state | `/openarm/joint_states` | `JointState`, 16 joints — **scrambled, reorder by name** |
| Hand command | `/{left,right}_hand/position_controller/commands` | `Float64MultiArray`, 6 values |

### 4. Rendering (simulation only)

```bash
export MUJOCO_GL=egl
```

---

## Bring-up order

Order matters. The camera sync contract is: every trigger consumer is armed
**before** the first UTG edge is emitted.

1. **Robot.** Power the OpenArm, release e-stop, bring up the ROS control stack.
   Confirm `/openarm/joint_states` is publishing at rate.
2. **Hands.** Bring up both RH56F1 controllers. Confirm both
   `/{left,right}_hand/position_controller/commands` subscribers exist.
3. **Trackers and gloves.** Start SteamVR / the VIVE tracker bridge and the Manus
   node. Confirm both wrist poses and both glove frames are arriving; a stale
   source silently degrades to "No data from teleop device...".
4. **Cameras.** Start the camera daemons on the camera PCs. The FLIR rig and the
   sync generator are driven by the script; do not start them by hand.
5. **Lichtblick** (optional). Start the GUI and connect it to the bridge.
6. **This script.** It arms the camera rig, then the FLIR cameras, then the
   timestamp monitor, then fires the UTG generator at 30 fps, then validates.

Teardown is the exact reverse and is handled by `stop()` / `end()`. If `start()`
raises part-way through, the session tears down in reverse automatically.

---

## Command lines

### Simulation rehearsal

No ROS, no robot, no cameras. This is the way to check the whole path — synthetic
VIVE/Manus stream → retargetor → VIVE limiter → recording — before touching
hardware.

```bash
export PYTHONPATH=$PWD MUJOCO_GL=egl
PY=/home/robot/miniconda3/envs/flir_env/bin/python

# Resolve and print the configuration, touch nothing:
$PY src/dataset_acquisition/hri/capture_openarm_vive.py --sim --dry-run --name smoke

# Full simulated session (MuJoCo OpenArm, damped-least-squares wrist IK):
$PY src/dataset_acquisition/hri/capture_openarm_vive.py --sim --name smoke
```

`--sim` implies `--no-camera` and `--no-camera-rig`.

### Hardware

```bash
# Bimanual, everything on:
$PY src/dataset_acquisition/hri/capture_openarm_vive.py \
    --arm openarm_v10 --hand openarm_rh56f1 --hand-side bimanual \
    --capture_root openarm/vive_teleop --name pick_place_v1

# Arms only, no hands:
$PY src/dataset_acquisition/hri/capture_openarm_vive.py \
    --arm openarm_v10 --hand none --hand-side bimanual --name arms_only

# FLIR only, no ZED/RealSense rig:
$PY ... --no-camera-rig

# Driven from the Lichtblick GUI as well as the keyboard:
$PY ... --lichtblick
```

### Flags worth knowing

| Flag | Default | Notes |
|---|---|---|
| `--device` | `vive` | `xsens` also accepted. |
| `--hand-side` | `bimanual` | VIVE supports `right` or `bimanual` only; `left` is rejected. |
| `--arm` | `openarm_v10` | `openarm` and `openarm_v10` share the `openarm` retargeting frames. `none` disables arm control. |
| `--hand` | `openarm_rh56f1` | `none` for arm-only. |
| `--camera` / `--no-camera` | on | FLIR rig + sync generator + timestamp monitor. |
| `--camera-rig` / `--no-camera-rig` | on | 2× ZED 2i + 1× ZED Mini + 2× RealSense D405. |
| `--lichtblick` / `--no-lichtblick` | **off** | Opt-in until the GUI bridge lands; see [Known gaps](#known-gaps). |
| `--state-policy` | `keyboard_control` | `gesture_control` lets held gestures stop/exit. |
| `--loop-hz` | unset | Unset keeps the historical `time.sleep(0.01)` pacing. See [Loop rate](#loop-rate). |
| `--prompt-paired-episode` | off | Re-enables the blocking stdin prompt. Leave off for GUI sessions. |
| `--sim` | off | MuJoCo stand-in for the hardware. |
| `--dry-run` | off | Print the resolved plan and exit. |

---

## Controls

### Keyboard

Keys are read from stdin — type the letter and press Enter.

| Key | Effect |
|---|---|
| `c` | Start recording an episode (leaves the idle phase). |
| `s` | Stop recording the current episode. |
| `q` | Exit the session. |
| `y` | Mark the just-finished episode a grasp **success**. |
| `n` | Mark it a **failure**. |

### Gestures (only with `--state-policy gesture_control`)

Driven by the operator's non-dominant hand, via `HandStateExtractor`:

| State | Gesture | Effect |
|---|---|---|
| 0 | neutral | Retarget and move. |
| 1 | fist | **Pause / clutch.** Re-anchors every tick, so resuming never jumps. |
| 2 | V | Stop-hold — held ~90 ticks stops the episode. |
| 3 | spider | Exit-hold — held ~90 ticks exits. |

In `keyboard_control` (the default) states 2 and 3 do **not** control the
session; only `c`/`s`/`q` do. State 1 still clutches.

### Pedal

In bimanual mode the StreamDeck middle pedal supplies the state directly
(0 = move, 1 = pause). It is the bimanual clutch.

### Lichtblick

With `--lichtblick`, the GUI bridge is passed to `teleop()` as an
`episode_manager`. Its events are **merged** with the keyboard's, so either can
drive the session — the keyboard never stops working. Buttons map onto the same
start / pause / resume / success / fail / discard semantics as the keys above.

---

## Where the data lands

Root is `shared_dir` (from `paradex/utils/path.py`), then
`capture/<capture_root>/<name>/<episode index>/`. Episode indices are integers
that continue from the highest existing one.

```
capture/openarm/vive_teleop/pick_place_v1/7/
├── raw/
│   ├── arm_left/          # left arm state (time.npy, position.npy, ...)
│   ├── arm_right/
│   ├── hand_left/
│   ├── hand_right/
│   ├── teleop/            # raw VIVE + Manus stream
│   │   ├── time.npy  left.npy  right.npy
│   │   ├── vive_left_time.npy  vive_right_time.npy
│   │   ├── manus_left_time.npy manus_right_time.npy
│   │   └── metadata.json
│   ├── state/
│   │   ├── state_hist.npy # per-tick teleop state (0 move, 1 pause, ...)
│   │   └── state_time.npy
│   ├── timestamps/        # timestamp.npy — camera trigger timeline
│   ├── camera_rig/        # ZED / RealSense, when --camera-rig is on
│   └── videos/            # FLIR
├── cam_param/             # calibration snapshot taken at stop()
├── C2R/                   # camera-to-robot, saved for openarm
└── grasp_result.json
```

Each episode carries the calibration it was shot with; do not re-derive it later.

---

## Verifying a good episode

1. **It stopped cleanly.** `stop()` printed "Camera stopped." and no traceback.
2. **Timestamps.** The script prints `timestamp.npy length` after each episode.
   Expect ≈ `30 × duration_seconds`. A short count means cameras dropped frames.
3. **State histogram.**
   ```bash
   python -c "
   import numpy as np, collections
   s = np.load('.../raw/state/state_hist.npy')
   print(len(s), collections.Counter(s.tolist()))"
   ```
   Mostly 0 with pauses where you clutched. All-0 in a run where you did clutch
   means the pedal/gesture never reached the loop.
4. **Loop rate.**
   ```bash
   python -c "
   import numpy as np
   t = np.load('.../raw/state/state_time.npy')
   print(f'{len(t)/(t[-1]-t[0]):.1f} Hz')"
   ```
   Expect 70–95 Hz (see [Loop rate](#loop-rate)). Well under 60 Hz means a device
   is blocking the tick.
5. **No NaNs and no jumps.**
   ```bash
   python -c "
   import numpy as np
   p = np.load('.../raw/arm_left/position.npy')
   print('NaN:', int(np.isnan(p).sum()))
   d = np.linalg.norm(np.diff(p[:,:3,3],axis=0),axis=1)
   print(f'per-tick step: median {np.median(d)*1000:.2f} mm, max {d.max()*1000:.2f} mm')"
   ```
   NaN must be 0. Max step should be single-digit millimetres. A large max step
   at a clutch boundary would mean the re-anchor broke — that is a bug, report it.
6. **Limiter rejections.** Rejections print to the console as
   `Rejected Left VIVE arm command: translation=… mm, rotation=… deg`. A handful
   is normal (one outlier costs two rejections, because the tick after an outlier
   is measured against the outlier before the limiter resyncs). Continuous
   rejection means a tracker is glitching.

---

## Loop rate

The teleop loop historically ends with an unconditional, **additive**
`time.sleep(0.01)`, so the achieved rate is 100 Hz minus the tick's own work.
Measured on the dev box:

| Configuration | Achieved |
|---|---|
| Legacy `time.sleep(0.01)`, trivial tick | **97.9 Hz** |
| Legacy `time.sleep(0.01)`, `--sim` tick (MuJoCo IK on both arms) | **73.5 Hz** |
| `--loop-hz 100` | **100.0 Hz** |
| `--loop-hz 120` | **120.0 Hz** |

The default is **unchanged**: without `--loop-hz` the pacing is byte-for-byte the
historical sleep. `--loop-hz` opts into `perf_counter` deadline pacing, which
subtracts the tick's work and holds the requested rate. It changes only timing —
never the command path.

Use `--loop-hz` only if you have a reason to; the legacy pacing is what the
existing smooth sessions were recorded with.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `ModuleNotFoundError` / `FileNotFoundError` on `system/current/pc.json` | The `system/current` symlink is missing. |
| `Cannot build a Retargetor for arm='openarm_v10' …` | The OpenArm retargeting frames are not registered yet. The message names the exact `DEVICE2WRIST` / `DEVICE2GLOBAL` keys required. |
| `get_arm('openarm_v10') returned None …` | No controller registered for that arm name in `paradex/io/robot_controller/__init__.py`. |
| `… is not available: cannot import …` | An optional component (camera rig, Lichtblick bridge) is not on this branch. Run with `--no-camera-rig` / `--no-lichtblick`. |
| "No data from teleop device..." forever | A VIVE or Manus source is stale or absent. Bimanual needs **all four** sources fresh. Check `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION` on every machine. |
| `ValueError: invalid literal for int()` on start | A non-numeric directory inside the episode folder. `find_latest_index` does `max(dirs, key=int)`. This script works around it and continues from the highest numeric entry, but clean the folder. |
| Robot lurches on resume after a pause | The clutch re-anchor is broken. Stop and report — this is the invariant above. |

---

## Known gaps

Be aware of these before planning a session:

- **No ROS on the dev box.** `rclpy` is not installed in `flir_env`. Everything
  ROS-facing — the OpenArm controller, the VIVE/Manus receiver, the hand
  controllers — is unexercised here and is only verified in `--sim`, which
  bypasses them via injected controllers.
- **The D405s live on the NUC**, not on the teleop PC. The RealSense half of the
  teleop camera rig records over the network; expect the rig's `is_error()` to be
  the first thing that trips if that link is down. The script warns once per
  session when the rig reports an error, but does not abort the episode.
- **`--lichtblick` defaults to off.** The GUI bridge
  (`paradex.io.teleop.lichtblick_bridge.LichtblickBridge`) is a separate change.
  Passing `--lichtblick` before it lands fails immediately with a message naming
  the missing module. Flip the default once it is merged.
- **`--camera-rig` needs `paradex.io.camera_system.teleop_rig.TeleopCameraRig`.**
  Same story: actionable error if absent, so run `--no-camera-rig` until then.
- **OpenArm retargeting frames.** Hardware runs need
  `DEVICE2WRIST['openarm_vive_Left'/'openarm_vive_Right']` and
  `DEVICE2GLOBAL['openarm']` registered, plus `Retargetor` accepting
  `arm_name='openarm'`. `--sim` installs clearly-labelled placeholders derived
  from the URDF (`{side}_hand_base_link` at `xyz (0,0,0.0555)`, `rpy (0,0,±π/2)`
  in `openarm_{side}_link7`) and prints that it did so. **The placeholders are
  for simulation only and are never installed on a hardware run** — they are not
  calibrated against the real mounting.
- **`--sim` IK is not the robot's IK.** The simulation solves the wrist pose with
  damped least squares on MuJoCo's Jacobian. It shows that commands are sane and
  continuous; it says nothing about the real controller's tracking, joint limits
  or singularity behaviour.
- **The hand path is untested end to end.** `--hand openarm_rh56f1` requires a
  hand retargetor registered for that name; without it, construction fails with
  an actionable error.
