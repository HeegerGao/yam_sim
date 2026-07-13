# Real-time keyboard teleop (Cartesian + IK) over the LAN

Teleoperate the YAM put-bottles sim from another machine. The GPU box (**B**)
runs the sim + rendering; the machine with your monitor/keyboard (**A**) runs a
thin client that captures the keyboard and shows the streamed video.

```
   Machine A (monitor + keyboard, no GPU)              Machine B (RTX 4090, headless) — the sim
  ┌──────────────────────────────────────┐          ┌─────────────────────────────────────────┐
  │ teleop_client.py (pygame)            │──keys───▶│ teleop_server.py                        │
  │  · capture held keys                 │  ws json  │  · keys -> world-frame Cartesian twist  │
  │  · display JPEG frames               │◀─frames──│  · damped-LS IK -> 14-dim joint targets │
  └──────────────────────────────────────┘  ws bytes │  · CPU physics + GPU render -> JPEG      │
                                                     └─────────────────────────────────────────┘
```

No checkpoint needed — this drives the env directly (like `random_action_demo.py`).

## 1. Start the server on B (this machine)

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
- `--cam-height / --cam-width` (default 360×480 per camera).
- `--jpeg-quality` (default 75), `--seed`, `--gpu-id`.

Perf: physics is CPU (`mujoco.mj_step`, ~2.6 ms/step — far faster than
MuJoCo-Warp's single-world GPU physics at ~113 ms). The cap is GPU rendering
(~11 ms/camera + ~32 ms fixed). ~18–23 fps is the single-world ceiling.

## 2. Set up + run the client on A

On A (needs Python 3, no GPU):

```bash
pip install pygame websockets numpy
# copy teleop/teleop_client.py from B to A, then:
python teleop_client.py --host 172.24.69.188 --port 8765
```

A pygame window opens showing the live view. **Click the window to give it focus**,
then use the keys below. `--scale 1.5` enlarges the window.

## Controls (world frame; active arm shown in the title bar)

| Key | Action | | Key | Action |
|-----|--------|-|-----|--------|
| `W`/`S` | move +x / −x (forward/back) | | `U`/`O` | roll ± |
| `A`/`D` | move +y / −y (left/right)   | | `I`/`K` | pitch ± |
| `Q`/`E` | move +z / −z (up/down)      | | `J`/`L` | yaw ± |
| `F` | close gripper (hold) | | `TAB` | switch arm (left↔right) |
| `G` | open gripper (hold)  | | `R` | reset / re-randomize scene (~1 s) |
| | | | `ESC` | quit |

The default active arm is **right**. Motion is continuous while a key is held.
IK targets each arm's `*_grasp_site` (the point between the fingers).

## How it works (so you can extend it)

- **IK**: `ArmIK` does resolved-rate damped least-squares (`mj_jacSite`) per arm,
  planning in *commanded joint space* on a scratch `MjData`, then feeds 14-dim
  joint targets to `env.step_one_vanilla`. Speeds/limits: `LIN_SPEED`,
  `ANG_SPEED`, `GRIP_SPEED`, `damping`, `max_dq` at the top of the server.
- **Rendering**: a custom MuJoCo-Warp render context renders only the requested
  cameras (`Renderer`), stacks them horizontally, JPEG-encodes, and streams.
- **Protocol**: one websocket. A→B = JSON `{"keys": [...]}`; B→A = binary JPEG
  then a JSON status line (`arm`, `bottles_in_bin`, `fps`).

## Next: SpaceMouse (6-DOF)

Keyboard is coarse. For smooth manipulation, replace the client's key capture
with a SpaceMouse read (`pip install pyspacemouse` on A): map its 6 axes to the
same world-frame twist and send `{"twist6":[...], "grip":..., "arm":...}`. The
server's IK already consumes a 6-DOF twist — only the input source changes.
```
```

## Only-SSH fallback (if A can't reach B directly)

`ssh -L 8765:localhost:8765 <user>@172.24.69.188` on A, then run the client with
`--host 127.0.0.1`. Works, with a little more latency than the LAN-direct path.
