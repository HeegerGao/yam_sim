# Real-time teleop (Cartesian + IK) over the LAN

Teleoperate the YAM put-bottles sim from another machine. The GPU box (**B**)
runs the sim + rendering; the machine with your monitor and input device (**A**)
runs a thin client that captures input and shows the streamed video.

Two clients, one server:

| Client | Input | Arms |
|--------|-------|------|
| `teleop_client.py` | keyboard | one at a time (`TAB` switches) |
| `spacemouse_client.py` | 1 SpaceMouse | one at a time (`TAB` / puck button switches) |
| `spacemouse_client.py` | **2 SpaceMice** | **both at once** — true bimanual |

```
   Machine A (monitor + SpaceMouse, no GPU)            Machine B (RTX 4090, headless) — the sim
  ┌──────────────────────────────────────┐           ┌─────────────────────────────────────────┐
  │ spacemouse_client.py (pygame)        │──axes────▶│ teleop_server.py                        │
  │   or teleop_client.py (keyboard)     │  ws json  │  · axes/keys -> world-frame Cart. twist │
  │  · capture 6-DOF puck / held keys    │           │  · damped-LS IK -> 14-dim joint targets │
  │  · display JPEG frames               │◀─frames───│  · CPU physics + GPU render -> JPEG     │
  └──────────────────────────────────────┘  ws bytes └─────────────────────────────────────────┘
```

No checkpoint needed — this drives the env directly (like `random_action_demo.py`).

## Quick start (dual-arm, assuming setup is already done)

```bash
# On B (the GPU box):
cd /ssd/chongkai/yam_sim
CUDA_VISIBLE_DEVICES=0 conda run -n yam_sim python teleop/teleop_server.py \
    --host 0.0.0.0 --port 8765 --cameras top,left,right

# On A (with two SpaceMice plugged in):
python teleop/spacemouse_client.py --host 172.24.69.188 --port 8765
```

First-time setup is in [§2](#2-client-on-a) (SpaceMouse needs a hidapi library +
a udev rule). Dual-arm specifics are in [§3](#3-dual-arm-two-spacemice).

---

## 1. Server on B (the GPU box)

```bash
cd /ssd/chongkai/yam_sim
CUDA_VISIBLE_DEVICES=0 conda run -n yam_sim python teleop/teleop_server.py \
    --host 0.0.0.0 --port 8765 --cameras top,left,right
```

First launch compiles CUDA kernels (~1–2 min), then prints `listening on ws://...`.
B's LAN IPs are **172.24.69.188** / **10.237.44.156** (pick whichever A can reach;
check `hostname -I`). Make sure port 8765 is open between A and B
(`sudo ufw allow 8765/tcp` if a firewall is on).

Useful flags:
- `--cameras top` → single third-person view, ~23 fps (fastest).
  `top,left,right` → third-person + both wrist cams, ~18 fps.
  Available: `top, overhead, left_side, right_side, left, right`.
- `--cam-height` / `--cam-width` (default 360×480 per camera).
- `--jpeg-quality` (default 75), `--stream-fps` (default 30), `--seed`, `--gpu-id`.
- `--selftest` — run a scripted key sequence to `outputs/teleop_selftest.mp4`,
  no client needed. Handy for checking the sim/IK without leaving the box.

Perf: physics is CPU (`mujoco.mj_step`, ~2.6 ms/step — far faster than
MuJoCo-Warp's single-world GPU physics at ~113 ms). The cap is GPU rendering
(~11 ms/camera + ~32 ms fixed). ~18–23 fps is the single-world ceiling.

**Keep the server in sync.** The client and server share a wire protocol; an old
server silently ignores `arms` messages, which looks like "the pucks do nothing".
After pulling changes: `scp teleop/teleop_server.py <user>@172.24.69.188:/ssd/chongkai/yam_sim/teleop/`

## 2. Client on A

A needs Python 3 and a monitor. No GPU.

### Option 1 — keyboard (zero setup)

```bash
pip install pygame websockets numpy
python teleop/teleop_client.py --host 172.24.69.188 --port 8765
```

### Option 2 — SpaceMouse (smooth 6-DOF)

Keyboard is coarse: every key is full speed or nothing. The SpaceMouse client
maps the puck's 6 axes to a proportional world-frame twist, so you get fine
approach velocities. Same server, same window, same video.

**One-time setup.** `pyspacemouse` needs the **hidapi C library** and read access
to `/dev/hidraw*`, which is root-only by default. Both need sudo, once:

```bash
# 1. Python deps
pip install pyspacemouse pygame websockets numpy

# 2. hidapi C library.
#    NOTE: conda-forge's `hidapi` package is only the *Python binding* and does
#    NOT satisfy this — you need the system C library.
sudo apt install -y libhidapi-dev libhidapi-hidraw0

# 3. udev rule so you can open the device without root
echo 'KERNEL=="hidraw*", ATTRS{idVendor}=="256f", MODE="0666"' \
  | sudo tee /etc/udev/rules.d/99-spacemouse.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Vendor `256f` is 3Dconnexion; confirm yours with `lsusb | grep -i 3dconnexion`.
`udevadm trigger` re-applies the rule to already-plugged devices, so no replug is
needed — check it took with `ls -l /dev/hidraw*` (want `crw-rw-rw-`). The rule
matches on vendor, so a second puck plugged in later is covered automatically.

**Check the axes before you fly the arm:**

```bash
python teleop/spacemouse_client.py --calibrate     # no server needed
```

Push the puck one direction at a time. It prints the raw `pyspacemouse` fields
and the mapped sim axes. If an axis is inverted or swapped on your unit, fix it
with `--axis-map` rather than editing code — 6 entries, one per sim axis
(`+x fwd, +y left, +z up, roll, pitch, yaw`), each naming a SpaceMouse field with
an optional `-`:

```bash
--axis-map "y,-x,z,pitch,-roll,yaw"     # default
--axis-map "y,-x,-z,pitch,-roll,yaw"    # e.g. if up/down is inverted
```

**Run:**

```bash
python teleop/spacemouse_client.py --host 172.24.69.188 --port 8765
```

## 3. Dual-arm: two SpaceMice

Plug in a second puck and the client drives **both arms simultaneously** — no
flag needed, it auto-detects. The server steps both arms every tick, so this is
true bimanual teleop, not fast arm-switching.

### Step 1 — confirm both pucks are seen

```bash
python teleop/spacemouse_client.py --list-devices
#   2 SpaceMouse(s) connected:
#     /dev/hidraw3   SpaceMouseWirelessNew
#     /dev/hidraw4   SpaceMouseWirelessNew
```

Expect **one line per physical puck**. (A single SpaceMouse exposes several HID
collections behind one hidraw path; this command de-duplicates them, so 2 pucks
means 2 lines, not 6.)

### Step 2 — work out which puck is which

3Dconnexion pucks report an **empty serial number**, so two identical units can
only be told apart by hidraw path. The default binding is just sorted-path order,
which may not match your desk layout:

```bash
python teleop/spacemouse_client.py --identify   # push one puck, see which path moves
```

### Step 3 — run

Auto-detect (binds sorted paths: first→left, second→right):

```bash
python teleop/spacemouse_client.py --host 172.24.69.188 --port 8765
#   [client] left  arm <- /dev/hidraw3  (SpaceMouseWirelessNew)
#   [client] right arm <- /dev/hidraw4  (SpaceMouseWirelessNew)
#   [client] DUAL-ARM mode: both arms live at once, one puck each.
```

If they feel swapped, pin them explicitly (paths are stable per USB port):

```bash
python teleop/spacemouse_client.py --host 172.24.69.188 --port 8765 \
    --left-path /dev/hidraw4 --right-path /dev/hidraw3
```

### Dual-arm notes

- Each puck is pinned to an arm, so its **right button (switch arm) is inert**;
  `TAB` only moves the *keyboard's* focus. Reset stays on `R` so a mis-thumbed
  puck button can't wipe the scene mid-grasp.
- Grippers are tracked **per arm**, so closing the left one never disturbs the
  right one's grasp.
- Passing only one of `--left-path` / `--right-path` pins that puck to that arm
  and leaves the other arm keyboard-only.
- Both pucks share one `--axis-map`, which assumes they sit in the **same
  orientation**. Turn one 180° on the desk and its axes invert — keep them aligned.

## Controls

The title bar shows the active arm, gripper state, `bottles_in_bin`, and sim fps.
**Click the window to give it focus** first. `--scale 1.5` enlarges it.

| Input | Action |
|-------|--------|
| puck (6-DOF) | move **its** arm's grasp site, proportional to deflection |
| puck left button | toggle gripper (open ↔ close) on that puck's arm |
| puck right button | switch active arm — *single-puck mode only* |
| `W`/`S` | move +x / −x (forward / back) |
| `A`/`D` | move +y / −y (left / right) |
| `Q`/`E` | move +z / −z (up / down) |
| `U`/`O`, `I`/`K`, `J`/`L` | roll ±, pitch ±, yaw ± |
| `F` / `G` | close / open gripper on the active arm |
| `TAB` | switch active arm (which arm the keyboard drives) |
| `R` | reset / re-randomize the scene (~1 s) |
| `ESC` | quit |

World frame: **+x forward, +y left, +z up**. The default active arm is **right**.
IK targets each arm's `*_grasp_site` (the point between the fingers). Keyboard
motion is continuous while a key is held, and works with no puck attached.

Tuning: `--deadzone` (default 0.08) kills puck creep at rest; `--lin-gain` /
`--rot-gain` (default 1.0 / 0.6) scale against the server's `LIN_SPEED` 0.12 m/s
and `ANG_SPEED` 1.2 rad/s. Rotation is geared down by default because the puck's
twist axis is easy to trigger by accident while translating.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `SpaceMouseWirelessNew found` then `Failed to open device` | udev rule missing. Enumeration only reads sysfs; *opening* the hidraw node needs permission. Do step 3 of the setup. |
| `HID API is probably not installed` | The hidapi **C library** is missing. `sudo apt install libhidapi-dev libhidapi-hidraw0` — conda-forge's `hidapi` (Python binding) does not count. |
| `--list-devices` shows 3 entries for 1 puck | You're on an old build; the current client de-duplicates HID collections by path. |
| Pucks connect but nothing moves | The server is an old build that ignores `arms` messages. `scp teleop/teleop_server.py` to B and restart it. |
| An axis is backwards | `--calibrate`, then fix `--axis-map`. Don't edit code. |
| Arms feel swapped | `--identify`, then swap `--left-path` / `--right-path`. |
| Client can't reach B | Check `hostname -I` on B, port 8765 through the firewall, or use the SSH fallback below. |

If the SpaceMouse can't be opened, the client prints why and falls back to the
keyboard rather than dying, so the video path still works while you debug setup.

## How it works (so you can extend it)

- **IK**: `ArmIK` does resolved-rate damped least-squares (`mj_jacSite`) per arm,
  planning in *commanded joint space* on a scratch `MjData`, then feeds 14-dim
  joint targets to `env.step_one_vanilla`. Speeds/limits: `LIN_SPEED`,
  `ANG_SPEED`, `GRIP_SPEED`, `damping`, `max_dq` at the top of the server.
- **Rendering**: a custom MuJoCo-Warp render context renders only the requested
  cameras (`Renderer`), stacks them horizontally, JPEG-encodes, and streams.
- **Threading**: the sim runs in its own thread at a fixed dt; the websocket
  handler only ships the latest frame, so a slow client never stalls physics.

### Protocol

One websocket. B→A is a binary JPEG followed by a JSON status line
(`arm`, `mode`, `bottles_in_bin`, `fps`). A→B is one of:

```json
{"arms": {"left":  {"axes": [x,y,z,rx,ry,rz], "grip": 0.0},
          "right": {"axes": [x,y,z,rx,ry,rz], "grip": 1.0}},
 "reset": 3}
```
```json
{"keys": ["w", "tab"]}
```

`axes` are normalized to [-1,1] and scaled *server-side* by `LIN_SPEED` /
`ANG_SPEED`, so the motion rate depends on the server's dt, not on the client's
send rate. Every arm listed is driven that tick; an arm omitted holds still. The
client owns arm assignment (addressed explicitly — idempotent, so no toggle can
be lost to a dropped packet) and the grippers, tracked per arm. `reset` is a
counter the server edge-detects.

**Watchdog:** if the server sees no axes message for 0.5 s it zeroes both twists,
so a dropped client freezes the arms instead of letting them drift on the last
command.

The older single-arm form (`{"axes": [...], "grip": …, "arm": …}`) is still
accepted and drives that one arm.

## Only-SSH fallback (if A can't reach B directly)

`ssh -L 8765:localhost:8765 <user>@172.24.69.188` on A, then run the client with
`--host 127.0.0.1`. Works, with a little more latency than the LAN-direct path.
