# D405 wrist-camera NUC deployment

The two Intel RealSense D405 wrist cameras of the bimanual OpenArm rig hang off a
dedicated NUC, not off the main PC. This document covers installing the SDK on
that NUC, binding the two cameras to a `left`/`right` role, running
`src/camera/wristcam_daemon.py` under systemd, and verifying the whole path from
the main PC.

> **Not tested on hardware.** Everything below was written and reviewed on a
> development machine with **no D405 attached, no librealsense installed and no
> `pyrealsense2` in any conda environment**. The recorder and the ZMQ agent were
> exercised end to end against a `pyrealsense2` device double
> (`tests/test_realsense_d405.py`, 50 tests), which covers the adapter code in
> `PyrealsenseSDK`/`PyrealsenseDeviceHandle` but obviously not librealsense
> itself, USB bandwidth, or real D405 stream-profile support. Treat the first run
> on the NUC as a bring-up, and work through the [checklist](#first-run-checklist).

Related code:

| File | Role |
| --- | --- |
| `paradex/io/camera_system/realsense_d405.py` | `RealsenseD405Recorder` (the recorder) and `WristcamRemoteController` (main-PC client) |
| `src/camera/wristcam_daemon.py` | `WristcamServerDaemon`, the agent that runs on the NUC |
| `tests/test_realsense_d405.py` | device-double exercise |

---

## 1. Hardware

* 2× Intel RealSense **D405** — short-range stereo depth, **no IMU**, color and
  depth share one optical origin (so `rs.align` is off by default).
* Mounted on `{side}_wrist_camera_link`, inside `openarm_{side}_link7` at
  `xyz (0.105130, -0.008921, 0.070390)`, `rpy (0, -1.221730, pi)`; the optical
  axis sits 20.00° off the link7 `+Z`. The extrinsics module is unit 14's — this
  agent only records frames and stamps them.
* Each D405 needs a **USB 3.x** port. At 848×480@30 with both color and depth
  enabled, two cameras on one shared USB3 root hub is the single most likely
  cause of dropped frames. Check the topology:

  ```bash
  lsusb -t | grep -A2 -i 'xhci\|5000M'
  ```

  If both cameras land under the same 5000M hub and you see drops in
  `dropped_frames`, move one to a port on a different controller.

---

## 2. Install librealsense + `pyrealsense2` on the NUC

### 2a. The quick path (preferred)

`pyrealsense2` ships manylinux wheels for x86-64 CPython:

```bash
python -m pip install pyrealsense2
python -c "import pyrealsense2 as rs; print(rs.__version__)"
```

Also install the udev rules so the cameras are reachable without root:

```bash
sudo apt-get install -y librealsense2-udev-rules   # or, from a source build:
# sudo cp config/99-realsense-libusb.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger
```

The wheel bundles its own libusb backend, so **no kernel patching is required**.

### 2b. If no wheel matches your Python

Build librealsense with the user-space (RSUSB) backend — this also avoids kernel
patching, which matters on a NUC running a realtime kernel:

```bash
sudo apt-get install -y git cmake build-essential libssl-dev libusb-1.0-0-dev \
    pkg-config libgtk-3-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev python3-dev

git clone https://github.com/IntelRealSense/librealsense.git
cd librealsense && git checkout v2.55.1     # or the newest tag that still lists D405
./scripts/setup_udev_rules.sh
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DFORCE_RSUSB_BACKEND=ON \
         -DBUILD_PYTHON_BINDINGS=ON \
         -DBUILD_EXAMPLES=ON \
         -DPYTHON_EXECUTABLE=$(which python3)
make -j"$(nproc)" && sudo make install
```

Then put the bindings on the path (adjust for your prefix / Python version):

```bash
export PYTHONPATH=$PYTHONPATH:/usr/local/lib/python3/dist-packages/pyrealsense2
```

### 2c. Verify

```bash
rs-enumerate-devices -s
python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])"
```

Both D405s must appear. If a camera shows up but streaming fails, check the
firmware — D405 wants **5.13.0.50 or newer**; `rs-fw-update -l` lists it.

---

## 3. Discover the serials and assign left/right

USB enumeration order is **not** physical placement and is not stable across
reboots, which is exactly why the legacy `realsense_controller` — which takes the
first device `query_devices()` returns — cannot drive two cameras. The role map
here is always explicit.

```bash
rs-enumerate-devices -s
# Device Name     Serial Number   Firmware
# Intel RealSense D405  128422270001  5.16.0.1
# Intel RealSense D405  128422270002  5.16.0.1
```

To find out **which physical arm** a serial belongs to, stream one at a time and
look at the picture:

```bash
realsense-viewer          # select one device, wave a hand in front of the left wrist
```

or, without a GUI, use the agent's own preview after a provisional assignment
(§6) and swap if the images are the wrong way round.

### Where the map lives

Precedence, highest first:

1. the `serials=` argument / `--serials` flag,
2. the `PARADEX_WRISTCAM_SERIALS` environment variable — **the deployment override**,
3. a JSON file: `--config <path>`, else `$PARADEX_WRISTCAM_CONFIG`, else
   `system/current/wristcam.json`.

```bash
# option 2 -- what the systemd unit below uses
export PARADEX_WRISTCAM_SERIALS='left=128422270001,right=128422270002'
```

```jsonc
// option 3 -- system/current/wristcam.json
{
  "serials": {
    "left":  "128422270001",
    "right": "128422270002"
  }
}
```

If a configured serial is not on the bus you get a named
`WristcamSerialNotFoundError` that lists what *is* connected, e.g.

```
D405 serial '128422270002' is not on the USB bus. Connected RealSense devices: ['128422270001'].
  Re-check the role map (see load_wristcam_serials) and the USB3 cabling; run 'rs-enumerate-devices -s' on the NUC.
```

The agent refuses to start if either camera fails the readiness barrier
(`WristcamStartupError`), so a half-configured rig never reaches a recording.

---

## 4. Ports

The capture-PC camera agent already owns 5480–5484, and 5563 / 5564 / 5567 /
5572 are taken by `remote_camera`, `remote_data`, `remote_command` and viser.
The wrist-camera agent therefore uses its own block:

| Port | Socket | Purpose |
| --- | --- | --- |
| 5490 | ZMQ REP | ping — `"ping"` → `"pong"` |
| 5491 | ZMQ PUB | monitor — status JSON at 10 Hz |
| 5492 | ZMQ REP | command — `{"action", "controller_name", …}` → `{"status", "msg"}` |
| 5493 | — | connection; reserved, mirrors the capture-PC agent's spare port |
| 5494 | HTTP | preview — `/cameras`, `/stats`, `/preview/<role>` (JPEG) |

The NUC could in principle reuse 5480–5484 since it is a different host, but a
distinct block means a capture-PC agent and a wrist-camera agent can coexist on
one machine and that a misdirected command can never hit the wrong backend.

Firewall (the lab network is flat; adjust the source range to your subnet):

```bash
sudo ufw allow from 10.10.0.0/24 to any port 5490:5494 proto tcp
sudo ufw reload
```

Nothing is bound to `localhost` only — all four listeners bind `0.0.0.0`, so if
the NUC is reachable from outside the lab, restrict with `ufw` rather than
relying on the ports being obscure.

---

## 5. systemd unit

Modelled on `systemd/paradex-camera-agent@.service`. Write it to
`/etc/systemd/system/paradex-wristcam-agent@.service` on the NUC:

```ini
[Unit]
Description=Paradex OpenArm D405 wrist-camera agent for %i
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=%i
Group=%i
WorkingDirectory=/opt/paradex
Environment=PYTHONUNBUFFERED=1
# The role map. Replace with the serials from 'rs-enumerate-devices -s'.
Environment=PARADEX_WRISTCAM_SERIALS=left=128422270001,right=128422270002
# Only needed for a source build of the python bindings:
# Environment=PYTHONPATH=/usr/local/lib/python3/dist-packages/pyrealsense2
ExecStart=/opt/paradex/.venv/bin/python /opt/paradex/src/camera/wristcam_daemon.py \
    --width 848 --height 480 --fps 30 --depth-format png16 --color-format mp4
Restart=on-failure
RestartSec=2
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now paradex-wristcam-agent@robot
journalctl -u paradex-wristcam-agent@robot -f
```

A healthy start logs:

```
[Wristcam:left] opened serial=128422270001 depth_scale=0.0001 m/unit
[Wristcam:right] opened serial=128422270002 depth_scale=0.0001 m/unit
[Wristcam] live cameras: ['left', 'right']
[Wristcam] preview API listening on port 5494.
```

`TimeoutStopSec=30` matters: on SIGTERM the agent raises `KeyboardInterrupt`,
finalizes the in-flight episode (closing writers and flushing the timestamp
`.npy` files) and only then stops the pipelines. Killing it with SIGKILL loses
the timestamp arrays for the current episode, though the depth frames already on
disk stay valid — they are individual files, not a container.

The `paradex` checkout does **not** need `system/current` on the NUC: the
recorder and the agent never import `paradex.utils.system`, so no `pc.json` or
`network.json` is required there.

---

## 6. Run it by hand first

```bash
cd /opt/paradex
export PYTHONPATH=$PWD
python src/camera/wristcam_daemon.py --serials left=128422270001,right=128422270002
```

Useful flags: `--width/--height/--fps` (default 848×480@30, a sensible D405
mode), `--depth-format {png16,npy}`, `--color-format {mp4,png}`,
`--align-depth-to-color` (off by default — the D405's color and depth share an
optical origin), `--transcode-h264` (costs a few seconds at every `stop()`).

Then, on the NUC or from the main PC:

```bash
curl -s http://10.10.0.1:5494/cameras | python -m json.tool
curl -s http://10.10.0.1:5494/preview/left  > /tmp/left.jpg
curl -s http://10.10.0.1:5494/preview/right > /tmp/right.jpg
```

Open the two JPEGs. Each is the color frame beside a colormapped depth
thumbnail. **This is how you confirm the role assignment**: if `left` shows the
right arm, swap the two serials in `PARADEX_WRISTCAM_SERIALS` and restart.

The colormap exists only in this preview. The archive on disk is always the raw
16-bit depth.

---

## 7. Verify from the main PC

```python
from paradex.io.camera_system.realsense_d405 import WristcamRemoteController

# host defaults to $PARADEX_WRISTCAM_HOST when omitted
wc = WristcamRemoteController("bringup", host="10.10.0.1")   # registers + starts heartbeat
assert wc.ping()
wc.validate(timeout=5.0)                 # both cameras have delivered a frame
wc.snapshot("/tmp/wristcam_snapshot")    # one color + one 16-bit depth per camera
wc.start("/data/episode_0000")           # prepare + activate; returns after the barrier
...
stats = wc.stop()
print(stats["info"]["left"]["frame_count"], stats["info"]["left"]["dropped_frames"])
wc.end()
```

`WristcamRemoteController` is a new client rather than a reuse of
`remote_camera_controller`: that class hardcodes ports 5480/5482 and fans out
over every PC in `system/current/pc.json`, whereas the wrist cameras are one host
on a separate port block. The wire protocol is identical
(`{"action", "controller_name", …}` → `{"status", "msg", "info"}`), so the two
are interchangeable from a caller's point of view, and adding the NUC to
`pc.json` with the ping/command ports overridden would also work if you ever want
one controller to drive both.

Verbs accepted by the agent: `register`, `prepare`, `start`, `stop`, `snapshot`,
`validate`, `abort`, `heartbeat`, `status`, `reload`, `end`. `prepare` creates
the directories and arms the writers; `start` flips them on and only replies once
both pipelines are streaming, which is the barrier the main PC waits on before
enabling the UTG trigger for the FLIR array. `validate` demands a **new** frame
from each camera, not merely a cached one, so it genuinely proves the streams are
live.

### Keeping the lock warm

The agent releases a controller that has been silent for `controller_timeout`
(default **15 s**), stopping and flushing the episode with it, so a crashed main
PC cannot leave the cameras locked forever. A normal episode sends no commands
at all between `start` and `stop`, so `WristcamRemoteController` runs a
background heartbeat at 1 Hz to stay inside that window — it is started
automatically on construction. Two consequences:

* If you drive the agent with your own client, **you must heartbeat**, or raise
  `--controller-timeout` past your longest episode.
* The heartbeat is also the error channel: a camera that dies mid-episode flips
  `controller.is_error()` within a second, without the caller polling anything.

---

## 8. Output layout

```
<save_path>/
  wristcam_session.json               roles, config, per-camera stats, per-camera errors
  wrist_left/
    color.mp4                         (or color/color_%06d.png with --color-format png)
    depth/depth_000000.png            16-bit, lossless, one file per frame
    timestamps_sdk_ms.npy             float64 (N,)  librealsense frame timestamp, ms
    timestamps_host.npy               float64 (N,)  time.time() at receipt
    timestamps_monotonic.npy          float64 (N,)  time.perf_counter() at receipt
    frame_numbers.npy                 int64   (N,)  SDK color frame number
    depth_frame_numbers.npy           int64   (N,)  SDK depth frame number
    metadata.json                     intrinsics, depth->color extrinsic, depth scale,
                                      frame_count, dropped_frames, achieved_fps, domain
  wrist_right/ ...
```

All five per-frame arrays have exactly `frame_count` entries.

```python
from paradex.io.camera_system.realsense_d405 import (
    read_depth_frames, load_wristcam_timestamps, load_wristcam_calibration, load_wristcam_metadata)

meta   = load_wristcam_metadata("/data/episode_0000/wrist_left")
depth  = read_depth_frames("/data/episode_0000/wrist_left")      # list of uint16 arrays
metres = depth[0].astype(float) * meta["depth_scale_m_per_unit"] # 0.0001 m/unit on a D405
calib  = load_wristcam_calibration("/data/episode_0000/wrist_left")
calib["color"]["K"], calib["color"]["dist"], calib["depth_to_color"]  # 3x3, (5,), 4x4
```

`depth_scale_m_per_unit` is read from the device at open time
(`first_depth_sensor().get_depth_scale()`), not assumed — do not hardcode 0.0001,
read it from `metadata.json`.

Depth is **never** colormapped on the archival path. The legacy
`realsense_controller` wrote `cv2.convertScaleAbs(depth, alpha=0.03)` →
`COLORMAP_JET` → 8-bit MP4, which on a representative frame collapses ~64 000
distinct depth values to 256 and introduces up to 5.7 m of error. That is the
regression this module exists to prevent, and
`tests/test_realsense_d405.py::DepthArchiveTests::test_depth_round_trips_bit_exactly`
is the assertion that guards it.

---

## 9. Timestamp alignment — how the wrist cams line up with everything else

**The D405s free-run.** They are *not* wired to the 30 Hz UTG900E hardware
trigger that syncs the FLIR array, and D405 has no external-sync input worth
using here. Software alignment against the episode timestamps is therefore the
only sync path, and it is why every frame carries three clocks.

Which clock to use:

| Array | Clock | Use it for |
| --- | --- | --- |
| `timestamps_host.npy` | `time.time()` on the NUC | **cross-machine alignment** — the only clock comparable with the main PC |
| `timestamps_monotonic.npy` | `time.perf_counter()` on the NUC | jitter/rate analysis; immune to NTP steps but meaningless across machines |
| `timestamps_sdk_ms.npy` | librealsense frame timestamp | intra-camera ordering and true inter-frame spacing |

`metadata.json["timestamp_domain"]` records which SDK domain you got. With
`hardware_clock` the SDK stamps come from the camera itself (best jitter, but an
arbitrary epoch); with `system_time` librealsense stamps on arrival and the value
is already host-relative. Either way the SDK stamp is **not** comparable across
machines — always align on `timestamps_host`.

### Procedure

1. **Discipline the clocks.** The NUC and the main PC must run the same NTP/PTP
   source. Verify before every session:

   ```bash
   # on the NUC
   timedatectl show -p NTPSynchronized -p TimeUSec
   chronyc tracking | grep -E 'System time|Last offset'
   ```

   Aim for a residual offset well under one frame period (33 ms at 30 Hz). If
   `chronyc` reports more, fix that before trusting any alignment.

2. **Measure the residual offset** rather than assuming it is zero. From the main
   PC, time a ping round trip against the agent and take half of it as the upper
   bound on the one-way offset:

   ```python
   import time
   from paradex.io.camera_system.realsense_d405 import WristcamRemoteController
   wc = WristcamRemoteController("clockcheck", host="10.10.0.1")
   t0 = time.time(); wc.heartbeat(); rtt = time.time() - t0
   print("rtt %.1f ms -> one-way bound %.1f ms" % (rtt * 1e3, rtt * 500))
   ```

3. **Resample onto the episode timeline.** For every FLIR/episode timestamp `t`,
   pick the wrist frame with the nearest `timestamps_host`, and record the
   residual so a bad alignment is visible rather than silent:

   ```python
   import numpy as np
   host = np.load("/data/episode_0000/wrist_left/timestamps_host.npy")
   idx  = np.searchsorted(host, episode_times)
   idx  = np.clip(idx, 1, len(host) - 1)
   left, right = host[idx - 1], host[idx]
   idx  = np.where(np.abs(episode_times - left) <= np.abs(right - episode_times), idx - 1, idx)
   residual = np.abs(host[idx] - episode_times)
   assert residual.max() < 0.033, "wrist-cam alignment worse than one frame"
   ```

4. **Check for drops before trusting the mapping.** A nearest-neighbour match
   happily bridges a hole. `frame_numbers.npy` makes the hole explicit:

   ```python
   nums = np.load("/data/episode_0000/wrist_left/frame_numbers.npy")
   gaps = np.diff(nums) - 1                 # 0 everywhere on a clean run
   print("dropped:", int(gaps.sum()), "largest gap:", int(gaps.max(initial=0)))
   ```

   The same number is precomputed as `metadata.json["dropped_frames"]` and
   returned from `stop()`. `desync_frames` counts framesets whose color and depth
   frame numbers disagreed — it should be 0.

5. **Sanity-check the rate.** `metadata.json["achieved_fps"]` should sit within a
   few percent of the configured fps. A low value with `dropped_frames == 0`
   means the NUC could not keep up with encoding (see §10); a low value *with*
   drops means USB bandwidth.

---

## 10. First-run checklist

1. `rs-enumerate-devices -s` lists both D405s with firmware ≥ 5.13.0.50.
2. `lsusb -t` shows the two cameras on USB3 (5000M), ideally not on one hub.
3. `PARADEX_WRISTCAM_SERIALS` set; agent starts and logs `live cameras: ['left', 'right']`.
4. `curl http://10.10.0.1:5494/preview/left` shows the **left** arm's view. Swap serials if not.
5. `WristcamRemoteController(...).validate(timeout=5)` succeeds from the main PC.
6. Record a 30 s episode. Then check, on the recorded data:
   * `metadata.json["achieved_fps"]` ≈ 30 for both cameras,
   * `metadata.json["dropped_frames"]` small and `desync_frames == 0`,
   * `len(read_depth_frames(dir)) == len(np.load(".../frame_numbers.npy")) == metadata["frame_count"]`,
   * a depth frame's plausible range in metres, e.g. `depth * depth_scale` between
     0.07 m and 0.5 m for a wrist camera looking at a grasped object (D405's usable
     range starts around 7 cm),
   * `chronyc tracking` offset still under a frame period.
7. Confirm `timestamps_host[0]` on the NUC is within a few ms of the main PC's
   episode start time.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `WristcamSDKUnavailableError` on start | `pyrealsense2` not importable by *that* interpreter | §2; check the venv in `ExecStart`, and `PYTHONPATH` for a source build |
| `WristcamSerialNotFoundError` | wrong serial, or the camera did not enumerate | `rs-enumerate-devices -s`; reseat the USB3 cable; check `dmesg -w` for resets |
| `WristcamStartupError: … did not produce a frame` | the requested profile is unsupported, or the camera is held by another process | try `--width 640 --height 480`; make sure no `realsense-viewer` or a second agent is running |
| Preview shows the wrong arm | serials swapped | swap them in `PARADEX_WRISTCAM_SERIALS`, restart the unit |
| `dropped_frames` grows steadily | USB3 bandwidth shared between the two cameras | move one camera to another controller (`lsusb -t`), or drop to 640×480 / 15 fps |
| `achieved_fps` low, `dropped_frames` 0 | the NUC cannot encode fast enough | use `--depth-format npy` (no PNG compression), leave `--transcode-h264` off |
| A camera dies mid-episode | USB reset | the partner keeps recording; the failure lands in `wristcam_session.json["errors"]` and `is_error()` / `heartbeat` report it. Re-arm with the `reload` verb |
| A camera goes quiet without any error | USB brownout — delivery stops without raising | after `--stall-timeout` (3 s) the camera is declared failed rather than silently truncating the episode; check the cabling and the port's power budget |
| `locked by <controller>` | a previous controller never called `end` | wait `--controller-timeout` (15 s) for the watchdog to release it, or restart the unit |
| The episode stops on its own after ~15 s | your client does not heartbeat | use `WristcamRemoteController` (heartbeats at 1 Hz) or raise `--controller-timeout` |
| Episode aligns badly against the FLIR array | NTP drift between NUC and main PC | §9 step 1; re-check `chronyc tracking` on both |

---

## 12. What is still unverified

Everything in this document that touches real hardware. Specifically, the
following have **never executed against a D405**:

* librealsense installation and udev rules on the NUC,
* that a D405 actually offers `848×480 bgr8 @30` **and** `848×480 z16 @30`
  simultaneously (the fallback is `640×480`),
* the real values from `get_depth_scale()`, `get_intrinsics()` and
  `get_extrinsics_to()` (the code reads them; only the plumbing is tested),
* `pipeline.try_wait_for_frames` behaviour and the real timestamp domain,
* USB3 bandwidth for two simultaneous D405 color+depth streams,
* achievable fps for PNG16 encoding of two 848×480 depth streams on the NUC's CPU,
* NTP/PTP offset between the NUC and the main PC, and hence the true alignment
  accuracy in §9,
* the systemd unit paths (`/opt/paradex`, `/opt/paradex/.venv`) — adjust to the
  NUC's actual layout.
