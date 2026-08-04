# Lichtblick teleop operator GUI

Operator runbook for the OpenArm bimanual teleop GUI: episode start / pause /
resume, episode number and name, and success / fail / discard — driven from
Lichtblick, backed by a small ROS 2 bridge node.

- Layout: `tools/lichtblick/openarm_teleop_layout.json`
- Deploy script: `tools/lichtblick/deploy_layout.sh`
- Bridge node: `paradex/io/teleop/lichtblick_bridge.py`
- Tests: `tests/test_lichtblick_bridge.py`

---

## 1. How it fits together

```
   browser  http://10.10.0.1:8081
      |
      |  Lichtblick web app (docker container on the NUC)
      |  built-in panels only
      v
  [ START ] [ PAUSE ] [ RESUME ]                 Publish panels
  [ SUCCESS ] [ FAIL ] [ DISCARD ]         --->  /paradex/teleop/cmd     std_msgs/String
  [ SET EPISODE NAME ] [ REFRESH STATUS ]
      ^
      |  Indicator + RawMessages panels
      |
      +--------------------------------------    /paradex/teleop/status  std_msgs/String (JSON)
                                                 /paradex/teleop/state   std_msgs/String (one word)
                                                 /paradex/teleop/summary std_msgs/String (one line)
                                                          ^
                                                          |
                                    foxglove_bridge ws://10.10.0.1:8765
                                                          ^
                                                          |
                                            LichtblickBridge (python)
                                                          |
                                                          v
                                                  EpisodeHandler
                                            (the episode/recording manager)
```

### Why a bridge instead of a custom panel

Three constraints forced this shape, all of them verified on the real
deployment:

1. **The NUC serves the Lichtblick *web* build**, not the Electron desktop app.
   Custom extension panels (`.foxe`) install into per-browser IndexedDB, so every
   operator would have to install one into their own browser profile. They cannot
   be baked into the image without forking the web bundle. **Built-in panels only.**
2. **Native ROS 2 connection is desktop-only.** The web build talks to the robot
   through `foxglove_bridge` over a WebSocket.
3. **The built-in `Publish` panel sends a static payload.** It parses its
   configured JSON once and publishes it verbatim. So a button cannot carry a
   dynamic value — instead each button publishes a fixed *command word* and the
   bridge does the work.

---

## 2. Quick start

```bash
# 1. On the machine that owns the recorder (once per session):
export ROS_DOMAIN_ID=200
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python -m paradex.io.teleop.lichtblick_bridge

# 2. On your workstation, if the layout changed (or the first time ever):
tools/lichtblick/deploy_layout.sh --host 10.10.0.1

# 3. Open the GUI. This URL also auto-connects to foxglove_bridge:
#    http://10.10.0.1:8081/?ds=foxglove-websocket&ds.url=ws://10.10.0.1:8765
#    Use Ctrl+Shift+R or an incognito window the first time.
```

You are ready when the coloured state banner reads **IDLE - ready to start**
instead of **NO STATUS - BRIDGE OFFLINE?**.

---

## 3. Deploying the layout

`tools/lichtblick/deploy_layout.sh` copies the layout to the NUC and recreates
the container so the layout is baked into `index.html`.

```bash
tools/lichtblick/deploy_layout.sh --dry-run           # show every command first
tools/lichtblick/deploy_layout.sh --host 10.10.0.1    # asks before destroying
tools/lichtblick/deploy_layout.sh --host 10.10.0.1 -y # non-interactive
tools/lichtblick/deploy_layout.sh --local --container lichtblick-test --port 18081
```

Everything is parameterised: `--host --user --port --container-port
--bridge-port --container --image --layout --remote-path --local --yes
--dry-run`. See `--help`.

### GOTCHA 1 — the layout substitution is ONE-SHOT. `docker restart` does nothing.

The container's `/entrypoint.sh` replaces the token
`/*LICHTBLICK_SUITE_DEFAULT_LAYOUT_PLACEHOLDER*/` inside `index.html` with the
contents of `/lichtblick/default-layout.json` **at container start**. Once
substituted the token is gone from `index.html`, so restarting the same
container can never pick up a changed layout.

```bash
docker restart lichtblick      # WRONG - silently keeps the old layout
docker rm -f lichtblick && docker run ...   # right - this is what the script does
```

You can confirm the substitution happened (the script does this for you):

```bash
docker exec lichtblick sh -lc \
  'wc -c index.html; grep -c LICHTBLICK_SUITE_DEFAULT_LAYOUT_PLACEHOLDER index.html'
# index.html grows from ~900 bytes to ~8.6 kB, placeholder count must be 0
```

If the mounted layout file is empty or unreadable, the placeholder is replaced
with *nothing* and you get a blank Lichtblick with no panels at all.

### GOTCHA 2 — the browser caches the selected layout in localStorage.

Lichtblick remembers which layout you had selected. After deploying a new
default, a normal refresh still shows the old one. Every operator must:

- hard-reload with **`Ctrl+Shift+R`**, or
- open the URL in a **private / incognito window**.

### GOTCHA 3 — the data source must be `foxglove_bridge`, and DDS must match.

`foxglove_bridge` listens on `0.0.0.0:8765` on the NUC. Use the auto-connect
URL, or *Open connection -> Foxglove WebSocket -> `ws://10.10.0.1:8765`*.

The OpenArm stack runs **cyclonedds** with **`ROS_DOMAIN_ID=200`**. Any process
that talks to it — including this bridge and any `ros2` CLI you run — must use
the same settings, otherwise topics appear to work but service calls and
discovery silently fail:

```bash
export ROS_DOMAIN_ID=200
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

(A FastDDS/cyclonedds mismatch has already bitten us once: it produced
`RTPS_READER_HISTORY` errors and services that never answered.)

---

## 4. The GUI, panel by panel

The window is split left/right at roughly 48 % / 52 %.

### Left — 3D (`3D!openarm_scene`)

The robot. A URDF layer subscribed to `/robot_description` plus a 10 x 10 m
grid. Nothing to configure; it fills in once `robot_state_publisher` is up.

### Right, top block — episode controls

Top of the block is the **editable** panel; below it are two rows of one-click
buttons.

| Panel | Reads | Sends | Colour |
|---|---|---|---|
| `Publish!ep_name` | **SET EPISODE NAME** (with a JSON text box above it) | `set_name:<what you typed>` | purple |
| `Publish!ep_start` | **START** | `start` | blue |
| `Publish!ep_pause` | **PAUSE** | `pause` | orange |
| `Publish!ep_resume` | **RESUME** | `resume` | teal |
| `Publish!ep_success` | **SUCCESS** | `success` | green |
| `Publish!ep_fail` | **FAIL** | `fail` | red |
| `Publish!ep_discard` | **DISCARD** | `discard` | grey |
| `Publish!ep_refresh` | **REFRESH STATUS** | `status` | dark slate |

Layout of the two button rows:

```
[      START      ] [      PAUSE      ] [     RESUME     ]
[  SUCCESS  ] [   FAIL   ] [  DISCARD  ] [ REFRESH STATUS ]
```

The six action buttons are configured with `advancedView: false`, so each one
is a single click with no JSON editor in the way. Only the episode-name panel
has `advancedView: true` — it shows a small text area containing:

```json
{
  "data": "set_name:<type here>"
}
```

**You must edit the text between the quotes before clicking**; the literal
placeholder `<type here>` is deliberately rejected by the bridge so an
un-edited click cannot silently name an episode `<type here>`.

### Right, bottom block — status

**`Indicator!ep_state`** — a wide coloured banner driven by
`/paradex/teleop/state`:

| Banner text | Colour | Meaning |
|---|---|---|
| `IDLE - ready to start` | slate | no episode open; START is the only useful button |
| `RECORDING` | green | an episode is open and the clock is running |
| `PAUSED` | orange | an episode is open, the clock is stopped |
| `ERROR - read status` | red | the handler's `status()` raised; read the panel below |
| `NO STATUS - BRIDGE OFFLINE?` | grey | **no message has ever arrived** — see section 7 |

**`RawMessages!ep_status`** — the full status JSON from
`/paradex/teleop/status.data`, e.g.

```
{"seq": 512, "stamp": 1754301234.5, "state": "recording", "episode_index": 7,
 "episode_name": "pick_cup", "elapsed": 12.3,
 "tally": {"total": 6, "success": 4, "fail": 1, "discard": 1},
 "last_result": "success", "message": "episode 7 'pick_cup' started",
 "bridge_uptime": 903.4}
```

That single line carries the episode number, the episode name and the
success / fail / discard tally.

> Prefer a shorter line? Open the panel's settings and change **Message path**
> to `/paradex/teleop/summary.data`. The bridge publishes a pre-formatted
> one-liner there:
> `[RECORDING] | ep 7 'pick_cup' | 12.3s | ok 4 / fail 1 / discard 1 (total 6) | seq 512 | episode 7 'pick_cup' started`

### What is deliberately absent

No joint-state panel, no Plot, no Log/RosOut, no diagnostics — as requested.
`tests/test_lichtblick_bridge.py::TestLayoutStructure::test_no_banned_panels`
enforces this so nobody quietly adds one back.

### Camera panels (placeholder — not shipped)

Camera `Image` panels are **not** in the layout because the OpenArm image topic
names were not confirmed at the time of writing. To add one once you know them:

1. Connect to `foxglove_bridge` and look in the **Topics** sidebar for the
   `sensor_msgs/msg/Image` or `CompressedImage` topics.
2. Add an **Image** panel and point it at the topic.
3. Save the layout (*Layouts -> ... -> Export*), replace
   `tools/lichtblick/openarm_teleop_layout.json` with the export, run
   `pytest tests/test_lichtblick_bridge.py -q`, then redeploy.

Use panel IDs of the form `Image!cam_wrist_left` so the JSON stays readable.

---

## 5. Command grammar

Topic `/paradex/teleop/cmd`, type `std_msgs/msg/String`, payload
`{"data": "<command>"}`.

```
command  := verb | verb ":" argument
verb     := start | pause | resume | success | fail | discard | status | set_name
```

- The verb is **case-insensitive** and `-` is accepted for `_`
  (`Set-Name:foo` works).
- Only the **first** `:` splits, so an episode name may itself contain `:`.
- Surrounding whitespace is stripped everywhere.
- A trailing colon with nothing after it (`start:`) is tolerated.

| Command | Effect |
|---|---|
| `start` | open a new episode. Valid only from `idle`. |
| `pause` | stop the clock. Valid only from `recording`. |
| `resume` | restart the clock. Valid only from `paused`. |
| `success` | close the episode, keep it, tally a success. Valid from `recording` or `paused`. |
| `fail` | close the episode, keep it, tally a failure. |
| `discard` | close the episode, throw it away, tally a discard. |
| `status` | do nothing but publish one status message immediately (liveness probe). |
| `set_name:NAME` | name the next episode (when idle) or rename the current one (when recording/paused). |

Episode names are validated before they reach the handler, because a name may
end up as a directory: non-empty, at most 128 characters, no `/` `\` NUL or
other control characters, not `.`/`..`, and not a `<...>` placeholder.

**Anything else is rejected, never fatal.** An unknown verb, an empty payload,
a non-string payload, an argument on a verb that takes none, or a handler that
raises all produce a status `message` beginning with `REJECTED:` that names the
problem. The bridge keeps running and the state does not change.

---

## 6. Status JSON schema

Published on `/paradex/teleop/status` as `std_msgs/msg/String` whose `data` is
a JSON object, at 4 Hz **and immediately after every command**.

| Field | Type | Meaning |
|---|---|---|
| `seq` | int | monotonically increasing, starts at 1. **A frozen `seq` means a stale display or a dead bridge.** |
| `stamp` | float | UNIX time the status was built. |
| `state` | str | `idle` / `recording` / `paused` / `error`. |
| `episode_index` | int | index of the current or most recent episode; `-1` before the first one. |
| `episode_name` | str | name of that episode; `""` if none yet. |
| `elapsed` | float | seconds of *recording* time in the current episode (does not advance while paused). |
| `tally` | object | `{"total": n, "success": n, "fail": n, "discard": n}` for the session. |
| `last_result` | str/null | `success` / `fail` / `discard` of the last closed episode. |
| `message` | str | human-readable result of the last command; starts with `REJECTED:` if it was refused. |
| `bridge_uptime` | float | seconds since the bridge started. |

Two convenience topics carry the same information in simpler form:

- `/paradex/teleop/state` — just the `state` word, so the `Indicator` panel can
  colour-map it. (Its rule matching is an exact string comparison, first
  matching rule wins.)
- `/paradex/teleop/summary` — one pre-formatted human-readable line.

---

## 7. Telling whether the bridge is running

Fire-and-forget buttons have a real failure mode: **if the bridge is not
running, clicking a button publishes a message that nobody consumes and nothing
happens, with no error anywhere.** The status topic exists precisely to make
that visible. In increasing order of certainty:

1. **The state banner reads `NO STATUS - BRIDGE OFFLINE?` (grey).** No status
   message has ever arrived. Either the bridge is down or you are not connected
   to the data source.
2. **Click `REFRESH STATUS` and watch `seq` in the status panel.** It must jump
   immediately. If it does not move, the bridge is not receiving your commands.
   This is the definitive test, and it is why that button exists.
3. **`seq` stops advancing** while the banner still shows a state: the bridge
   died after you connected and you are looking at its last message. `seq`
   should tick up ~4 times a second on its own.
4. **The topic is missing entirely.** In the Topics sidebar,
   `/paradex/teleop/status` is absent, and the `RawMessages` panel shows its
   topic path in **red** with *"Waiting for next message…"*.
5. **The buttons are greyed out and say "Connect to a data source that supports
   publishing".** That is a different problem — you are not connected to
   `foxglove_bridge` at all. Use the auto-connect URL.

From a shell on the NUC:

```bash
export ROS_DOMAIN_ID=200 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic hz /paradex/teleop/status        # should report ~4 Hz
ros2 topic echo /paradex/teleop/summary --once
ros2 topic pub --once /paradex/teleop/cmd std_msgs/msg/String '{data: "status"}'
```

---

## 8. Running the bridge

```bash
# no ROS needed - exercises the whole protocol over a fake backend
python -m paradex.io.teleop.lichtblick_bridge --self-test

# real ROS 2 node
export ROS_DOMAIN_ID=200
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python -m paradex.io.teleop.lichtblick_bridge [--rate 4.0] [--node-name ...] \
    [--start-index 0] [--name-prefix episode]
```

Run standalone, the bridge uses `SimpleEpisodeHandler`, an in-memory reference
state machine — the GUI works fully but **nothing is written to disk**. That is
useful for checking the GUI wiring before a session.

`rclpy` is imported lazily, only when the real backend first touches ROS, so
the module imports fine on machines without a ROS install (the operator
desktop, CI). If `rclpy` is missing you get a clear `RuntimeError` telling you
to source your ROS 2 setup, not an `ImportError` at import time.

### Wiring it to the real recorder

`LichtblickBridge(handler, ...)` accepts any object with this protocol:

```python
class EpisodeHandler:
    def start(self) -> str | None: ...           # open a new episode
    def pause(self) -> str | None: ...           # stop the clock
    def resume(self) -> str | None: ...          # restart the clock
    def mark(self, result: str) -> str | None:   # result in {"success","fail","discard"}
        ...                                      # close the episode
    def set_name(self, name: str) -> str | None: ...   # name already validated
    def status(self) -> dict: ...                # see below, all keys optional
```

- The return value is shown to the operator as `status.message`; return `None`
  and the bridge synthesises one.
- Refuse an invalid transition by raising `EpisodeError` (or anything else) —
  the bridge catches it and turns it into a `REJECTED: ...` message.
- `status()` returns
  `{"state", "episode_index", "episode_name", "elapsed", "tally", "last_result"}`;
  every key is optional and defaulted by the bridge, and `state` should be one
  of `idle` / `recording` / `paused`.

```python
from paradex.io.teleop.lichtblick_bridge import LichtblickBridge

bridge = LichtblickBridge(my_episode_manager, status_rate_hz=4.0)
bridge.spin()          # blocks; call bridge.stop() to unwind
```

Threading contract, so you know what your handler must tolerate:

- ROS command callbacks only parse and enqueue — no handler call, no file I/O.
- **Your handler methods are called from one single worker thread**, one at a
  time, never concurrently with each other.
- **`status()` is called from a different thread** (the 4 Hz status thread) and
  may overlap a mutating call, so `status()` must be cheap and thread-safe.

---

## 9. Verified behaviour and known limits

Established by reading the source maps shipped inside
`ghcr.io/lichtblick-suite/lichtblick:1.22.1`, and by deploying the layout into a
real container:

- **The `Publish` panel does NOT interpolate `$globalVariable` into its
  payload.** `packages/suite-base/src/panels/Publish/index.tsx` memoises
  `JSON.parse(config.value)` and publishes the parsed object verbatim; the
  module never touches global variables. Do not design around interpolation —
  this is exactly why commands are fixed words and the bridge holds the state.
- **`Publish` supports `buttonColor`** (a `#rrggbb` string), which the layout
  uses to colour-code the buttons.
- Some built-in panel **type strings do not match their display names**:
  the Log panel is `RosOut`, the Map panel is `map` (lowercase), the variable
  slider is `GlobalVariableSliderPanel`, and the user-script editor is
  `NodePlayground`. `Tab` is `Tab`. The full verified list is in
  `tests/test_lichtblick_bridge.py::KNOWN_PANEL_TYPES`.
- **`Indicator` rules compare strings exactly**, first matching rule wins, and
  the `fallbackLabel`/`fallbackColor` are used when no message has arrived —
  which is what produces the "bridge offline" banner for free.
- The **first-run "Open data source" modal** covers the middle of the window
  until dismissed. The auto-connect URL avoids it.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Blank Lichtblick, no panels | mounted `default-layout.json` was empty/unreadable at container start | re-run `deploy_layout.sh`; confirm `wc -c` on the remote file is non-zero |
| Old layout after deploying | browser localStorage, or someone used `docker restart` | `Ctrl+Shift+R` / incognito; and recreate the container, never restart it |
| Buttons greyed out, "Connect to a data source that supports publishing" | not connected to `foxglove_bridge` | open the auto-connect URL, or *Open connection -> Foxglove WebSocket* |
| Buttons clickable but nothing happens; banner grey | bridge not running | start the bridge; verify with `REFRESH STATUS` and a jumping `seq` |
| `REJECTED: episode name ... is still the placeholder` | you clicked **SET EPISODE NAME** without editing the text | edit the text between the quotes first |
| `REJECTED: cannot start while recording` | previous episode never closed | click SUCCESS / FAIL / DISCARD first |
| Banner red, `ERROR - read status` | the episode manager's `status()` raised | read `message` in the status panel; check the recorder |
| Topics visible but service calls fail | RMW mismatch | `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_DOMAIN_ID=200` |
| `RuntimeError: rclpy / std_msgs are not importable` | ROS 2 not sourced | source your ROS 2 setup, or use `--self-test` |

---

## 11. Changing the layout

The layout is plain JSON — edit it by hand, or export it from Lichtblick
(*Layouts -> ... -> Export*) after arranging panels in the UI. Either way:

```bash
export PYTHONPATH=$PWD
python -m pytest tests/test_lichtblick_bridge.py -q
tools/lichtblick/deploy_layout.sh --host 10.10.0.1
```

The test suite is the guard rail. It checks that the JSON parses, that every
panel referenced in the layout tree **and inside every Tab's `tabs[].layout`**
has a `configById` entry, that there are no orphan configs or duplicate IDs,
that every panel-ID prefix is a real registered panel type, that every
`Publish` panel's `value` is valid JSON consistent with its `datatype` — and,
most importantly, **that every command string a button can emit is one the
bridge actually handles**, so the layout and the bridge cannot drift apart.
