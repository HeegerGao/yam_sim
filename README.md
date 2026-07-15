# YAM Put-Bottles Simulation & Eval

A standalone, simulation-only slice of the **ABC** project: the MuJoCo-Warp
**put-bottles** task for the bimanual **YAM** robot, plus everything needed to
run the pretrained **ABC-DiT** policy checkpoint. Training, dataset download, and
MCAP conversion code have been removed — this project only **simulates** the task
and **evaluates** a checkpoint.

The robot must pick up 6 plastic bottles lying on a table and drop them into a
bin (`"sim put the plastic bottles in the bin"`).

## What's here

```
yam_sim/
├── random_action_demo.py     # run the sim with RANDOM actions (no checkpoint)
├── eval_policy.py            # batch checkpoint eval → summary.json + videos
├── viz_policy.py             # live viser viewer of a policy rollout (optional)
├── abc_minimal/             # implementation package (eval/sim only)
│   ├── config.py            # scene / model / eval dataclass configs (tyro CLI)
│   ├── eval_policy.py       # PutBottlesEnv (MJWarp sim) + SimPolicy + rollout
│   ├── dit.py               # ABC-DiT policy + DINO/CLIP encoders
│   ├── fast_inference.py    # bf16 + torch.compile + CUDA-graph inference
│   ├── preprocess.py        # normalization / image preprocessing
│   └── third_party/         # DINOv3 & CLIP license texts
├── teleop/                   # real-time teleoperation over the LAN (no checkpoint)
│   ├── teleop_server.py     # sim + IK + GPU render + JPEG stream (runs on the GPU box)
│   ├── teleop_client.py     # keyboard client
│   ├── spacemouse_client.py # SpaceMouse client — 1 puck = 1 arm, 2 pucks = both arms
│   └── README.md            # setup, controls, dual-arm walkthrough, protocol
├── assets/put_bottles/       # MuJoCo scene XML + YAM meshes/textures
└── cache/
    ├── bottles_75k.pt       # pretrained 75k-step policy (~7.7 GB)
    └── norm_stats.json      # state/action z-score stats
```

The eval action/observation space is **14-dim** (left+right arm: 6 joints + 1
gripper each). Observations are three 168×224 RGB cameras (`top`, `left`,
`right`) + the 14-dim robot state.

## Requirements

- Linux + an NVIDIA GPU (tested on A100 80GB). MuJoCo-Warp does physics and
  rendering on the GPU.
- `ffmpeg` (for writing mp4 rollouts): `sudo apt-get install -y ffmpeg`.

## Install

### Option A — use the existing `abc` conda env (already set up here)

Everything required (`torch`, `mujoco`, `mujoco-warp`, `warp-lang`, `imageio`,
`ftfy`, `regex`, `tyro`) is already installed in the `abc` conda env. Just
prefix commands with `conda run -n abc` (or `conda activate abc`).

### Option B — fresh environment

With [uv](https://docs.astral.sh/uv/):

```bash
cd yam_sim
uv python pin 3.12
uv sync                     # core sim + eval deps
uv sync --extra viz         # also install viser/mjviser for viz_policy.py
```

Or with pip into a Python ≥3.10 venv:

```bash
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
pip install numpy mujoco mujoco-warp warp-lang "imageio[ffmpeg]" ftfy regex tyro
# optional live viewer:
pip install viser mjviser
```

> The first sim launch compiles MuJoCo-Warp's CUDA kernels (~1 min). Subsequent
> runs reuse the kernel cache under `~/.cache/warp/`.

## 1. Run the simulation with random actions

No checkpoint needed — this just drives the env with uniformly random joint
targets + random gripper commands, renders the cameras, and saves a video. Good
for confirming the sim works.

```bash
conda run -n abc python random_action_demo.py --num-steps 200 --seed 0
```

Output: `outputs/random_action.mp4` (three cameras stacked side by side).
Random actions won't complete the task (`bottles_in_bin=0/6`) — that's expected.

Flags: `--num-steps N`, `--seed S`, `--hold K` (resample a new random action
every K steps), `--gpu-id G`, `--out PATH`.

## 2. Evaluate the pretrained checkpoint

The 75k-step policy is at `cache/bottles_75k.pt` (norm stats are bundled inside
the checkpoint; `cache/norm_stats.json` is also included).

### Batch eval → metrics + videos

```bash
conda run -n abc python eval_policy.py \
    --checkpoint cache/bottles_75k.pt \
    --num-worlds 20 \
    --save-video --log-every-chunk
```

Writes to `outputs/sim_eval_put_bottles/`:
- `summary.json` — `success_rate`, `num_success`, `mean_max_bottles_in_bin`, per-world details
- `world_*.mp4` — per-world rollout videos (with `--save-video`)

A full rollout is `--num-chunks 120 × --execute-chunk-dim 15 = 1800` sim steps
per world, so a bottle only lands after many chunks. Quick smoke test:

```bash
conda run -n abc python eval_policy.py \
    --checkpoint cache/bottles_75k.pt \
    --num-worlds 1 --num-chunks 3 --no-fast-inference --log-every-chunk
```

Useful flags:
- `--num-worlds N` — independent random scenes (default 5).
- `--num-chunks N` / `--execute-chunk-dim N` — rollout length.
- `--diffusion-steps N` — flow-matching Euler steps (default 10).
- `--fast-inference` / `--no-fast-inference` (default on) — bf16 + torch.compile
  + CUDA-graph capture. ~5× faster steady-state inference, but pays a one-time
  ~25 s compile at startup; disable it for quick smoke tests.
- `--vanilla-physics` — use CPU `mujoco.mj_step` for physics (faster for a
  single env; rendering still uses MJWarp).
- `--norm-stats-path cache/norm_stats.json` — override the bundled stats.

### Live viewer (optional, needs the `viz` extra)

```bash
conda run -n abc python viz_policy.py --sim.checkpoint cache/bottles_75k.pt --port 8080
```

Opens a viser window at `localhost:8080`.

## 3. Real-time teleoperation (keyboard or SpaceMouse, over the LAN)

Drive the arms yourself from a second machine — no checkpoint needed. The GPU
box runs the sim + rendering (**server**, machine B); a laptop/desktop with a
monitor and your input device runs a thin **client** (machine A) that captures
input and displays the streamed video. Input maps to a world-frame Cartesian
twist, damped least-squares IK (`mj_jacSite`, targeting each arm's
`*_grasp_site`) turns that into 14-dim joint targets, and CPU physics + GPU
rendering stream JPEG frames back over one websocket.

**With two SpaceMice you get true bimanual teleop** — the server steps both arms
every tick, so left and right move at the same time (not fast arm-switching).

**→ Full setup, controls, and the dual-arm walkthrough: [`teleop/README.md`](teleop/README.md).**

On the GPU box (server, B):

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n abc python teleop/teleop_server.py \
    --host 0.0.0.0 --port 8765 --cameras top,left,right
```

On the machine with your monitor (client, A) — pick one:

```bash
pip install pygame websockets numpy                 # one-time (keyboard)
python teleop/teleop_client.py --host <SERVER_IP> --port 8765

pip install pyspacemouse                            # one-time (SpaceMouse; also
sudo apt install -y libhidapi-dev libhidapi-hidraw0  # needs the hidapi C lib + a
                                                    # udev rule — see teleop/README.md)
python teleop/spacemouse_client.py --host <SERVER_IP> --port 8765
```

The SpaceMouse client auto-detects how many pucks are plugged in: one drives the
active arm (`TAB` switches), two drive **both arms at once**, one puck each.
Keyboard controls: **W/A/S/D** translate xy, **Q/E** up/down, **I/J/K/L/U/O**
rotate, **F/G** close/open gripper, **TAB** switch arm, **R** reset, **ESC** quit.

Physics runs on CPU (`step_one_vanilla`, ~2.6 ms/step — MuJoCo-Warp GPU physics
is built for batched sim and is ~113 ms on one world); GPU rendering is the cap,
giving ~23 fps (1 camera) to ~18 fps (3 cameras).

## Choosing a GPU

For **eval** the physics sim (MuJoCo-Warp) and the policy (PyTorch) must run on
the **same** GPU. Select it with `CUDA_VISIBLE_DEVICES`, not `--gpu-id`:

```bash
CUDA_VISIBLE_DEVICES=1 conda run -n abc python eval_policy.py --checkpoint cache/bottles_75k.pt ...
```

(`--gpu-id` only moves the Warp sim and, combined with the default torch device,
causes a cuda:0 vs cuda:N mismatch.) `random_action_demo.py` has no torch model,
so its `--gpu-id` flag is fine to use on its own.

## Re-downloading the checkpoint

If `cache/bottles_75k.pt` is missing, download it from the public ABC bucket:

```bash
curl -L -o cache/bottles_75k.pt \
    https://abc-data.timehorizons.org/checkpoints/bottles_release_prep_75k.pt
curl -L -o cache/norm_stats.json \
    https://abc-data.timehorizons.org/misc/norm_stats.json
```

## Attribution & licenses

Extracted from the ABC project (*Scalable Behavior Cloning with Open Data,
Training, and Evaluation*). Bundled third-party code and assets keep their
original licenses:

| Component | License | Location |
| --- | --- | --- |
| DINOv3 (ViT-B/16 backbone in `dit.py`) | DINOv3 License (Meta) | `abc_minimal/third_party/dinov3/LICENSE.md` |
| OpenAI CLIP (text encoder in `dit.py`) | MIT | `abc_minimal/third_party/clip/LICENSE` |
| i2rt YAM robot model / meshes | MIT | `assets/put_bottles/assets/i2rt_yam/LICENSE` |

The DINOv3 license restricts use of the weights (military, export-controlled,
nuclear, weapons, espionage). See its license file for the full terms.
