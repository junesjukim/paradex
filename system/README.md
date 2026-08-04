# System (site) configuration

This directory holds one **site profile** per lab. A profile describes the
machines, cameras and devices of that lab, and code reads it through
`paradex.utils.system`.

```
system/
├── paradex1/            # site profile
├── paradex2/
├── paraoffice/          # OpenArm + Vive + Manus lab
├── robothome/
└── current -> paradex1  # symlink to the active profile (gitignored)
```

## Selecting the active profile

`system/current` is gitignored, so it **does not exist in a fresh clone**.
There are two ways to select a profile:

```bash
# 1. persistently, via the symlink
bash script/set_system.sh paraoffice
bash script/set_system.sh              # list profiles, show the active one

# 2. for a single run, no working-tree changes
PARADEX_SITE=paraoffice python src/...
```

`PARADEX_SITE` takes precedence over the symlink. Its value is either a
profile name (`paraoffice`) or a path to a profile directory, which lets CI,
tests and parallel worktrees select a profile without creating the symlink.

Importing `paradex` never requires a profile: `paradex.utils.system` loads
lazily and only raises when configuration is actually *used*, naming
`script/set_system.sh` and listing the available profiles.

```python
from paradex.utils.system import network_info, pc_info, get_camera_config
from paradex.utils.system import list_sites, active_site, get_config_dir
```

`pc_info` and `network_info` behave like the plain dicts they replaced —
subscripting, `in`, `.get()`, `.keys()/.items()/.values()`, iteration,
`len()`, `dict(...)` and `**` unpacking all work.

## Files in a profile

| File | Required | Contents |
| --- | --- | --- |
| `pc.json` | yes | Capture PCs: name → `{ip, cam_list}` |
| `network.json` | yes | Devices, hosts and ports |
| `camera.json` | no | Per-serial `{gain, exposure}` overrides |
| `charuco_info.json` | no | ChArUco calibration board definitions |
| `hecalib/<arm>/` | no | Recorded hand-eye calibration poses (`*_aa.npy`, `*_qpos.npy`) |

### `pc.json`

Keyed by PC name, which for the local machine is the unix account name
(`paradex.utils.system.pc_name` is the basename of `$HOME`).

```json
{
    "capture12": {
        "ip": "192.168.0.12",
        "cam_list": ["23022639", "22684737"]
    }
}
```

`cam_list` is the list of machine-vision (PySpin/Aravis) camera serials that
PC's capture daemon owns. Read via `get_pc_list()`, `get_pc_ip(pc)` and
`get_camera_list(pc)`. Extra keys are ignored, so profiles may carry
documentation fields.

### `network.json`

Two schema generations exist and **both are accepted** — they are normalised
to the first form on load, so `network_info["xsens"]["param"]` works on every
profile.

Current form:

```json
{
    "xsens": {"name": "xsens", "param": {"port": 9763}},
    "signal_generator": {"name": "UTG900", "param": {"addr": "/dev/usbtmc1"}},
    "remote_camera": 5563
}
```

Legacy flat form:

```json
{
    "xsens": 9763,
    "metaquest": {"ip": "192.168.0.2", "port": 8088},
    "signal_generator": "/dev/usbtmc1",
    "remote_camera": 5563
}
```

Normalisation rules:

- A dict that already has `param` is kept as-is; a missing `name` is filled in
  from the entry key.
- A dict without `param` was itself the parameter block, and becomes
  `{"name": <key>, "param": <the dict>}`.
- A bare scalar becomes `{"name": <key>, "param": {<keyword>: <scalar>}}` for
  the entries whose keyword is known: `xsens`→`port`, `signal_generator`→`addr`,
  `xarm`→`ip`, `franka`→`ip`.
- Any other bare scalar (the ZMQ port numbers such as `remote_camera`) is left
  untouched rather than being given an invented parameter name.

Entries are consumed as constructor kwargs, e.g.
`UTGE900(**network_info["signal_generator"]["param"])` and
`TimestampMonitor(**network_info["timestamp"]["param"])`. Asking for an entry a
profile does not define raises an error that names the file, lists the entries
that *are* defined, and points at `script/set_system.sh` — not a bare
`KeyError`.

### `camera.json`

Per-serial overrides, looked up by serial and read with `get_camera_config()`.
Serials that are absent simply use the driver defaults, and a profile with no
`camera.json` yields `{}`.

```json
{
    "25305460": {"gain": 9.0, "exposure": 2500.0}
}
```

## Profiles

| Profile | Notes |
| --- | --- |
| `paradex1` | 6 capture PCs, xArm, Inspire, XSens, UTG900 sync generator. Uses the current `network.json` form and is the only profile that defines `timestamp`. No `camera.json`. |
| `paradex2` | 6 capture PCs. Legacy flat `network.json`; no `timestamp` entry, so `TimestampMonitor` cannot be configured from it. |
| `robothome` | 11 capture PCs. Legacy flat `network.json`; no `timestamp` entry. Also carries a stray zero-byte `camera_config.json` that nothing reads — the file the code looks for is `camera.json`. |
| `paraoffice` | OpenArm bimanual teleop lab: OpenArm NUC, Vive trackers, Manus gloves, ZED cameras. Current `network.json` form. Values that are not yet known (sync-camera serial, signal-generator address, RealSense serials) are explicit `null`/empty placeholders carrying a `comment`, never plausible-looking guesses. |

## Adding a profile

1. `mkdir system/<name>` and write `pc.json` + `network.json` in the current
   `{"name", "param"}` form.
2. Add `camera.json` / `charuco_info.json` if the site needs them.
3. `bash script/set_system.sh <name>`.

`tests/test_system_config.py` loads every profile in this directory, so a new
profile is checked by the test suite automatically.
