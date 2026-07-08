"""Run the put-bottles sim env with RANDOM actions (no policy/checkpoint).

Reuses PutBottlesEnv from abc_minimal.eval_policy. Steps the MJWarp sim with
uniformly random joint targets + random gripper commands, renders the cameras,
prints task metrics, and saves a rollout video.

Usage:
    conda run -n abc python random_action_demo.py --num-steps 200 --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from abc_minimal.config import DiTConfig, PutBottlesSimConfig
from abc_minimal.eval_policy import PutBottlesEnv, video_frame


def build_action_sampler(env: PutBottlesEnv):
    """Return a fn sampling a length-14 action in the env's action space.

    Arm joints -> uniform within actuator ctrlrange; grippers -> uniform [0, 1]
    (env scales these by gripper_ctrl_max internally).
    """
    ctrlrange = env.model.actuator_ctrlrange[env.ctrl_indices]  # (14, 2)
    gripper = env.gripper_state_indices

    def sample(rng: np.random.Generator) -> np.ndarray:
        action = np.empty(len(env.ctrl_indices), dtype=np.float32)
        for i in range(len(action)):
            if i in gripper:
                action[i] = rng.uniform(0.0, 1.0)
            else:
                lo, hi = ctrlrange[i]
                action[i] = rng.uniform(lo, hi)
        return action

    return sample


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--hold", type=int, default=15,
                   help="resample a new random action every N steps (smoother motion)")
    p.add_argument("--out", type=str,
                   default=str(Path(__file__).resolve().parent / "outputs" / "random_action.mp4"))
    args = p.parse_args()

    model_cfg = DiTConfig()
    scene = PutBottlesSimConfig()

    env = PutBottlesEnv(
        height=168,
        width=224,
        camera_keys=model_cfg.camera_keys,
        prompt="random actions",
        scene=scene,
        gpu_id=args.gpu_id,
    )

    print(f"resetting env (seed={args.seed}) ...", flush=True)
    obs = env.reset(seed=args.seed)
    print(f"nu={env.model.nu} nq={env.model.nq} action_dim={len(env.ctrl_indices)} "
          f"cameras={model_cfg.camera_keys}", flush=True)
    print(f"initial state[:14]={np.round(obs['state'], 3)}", flush=True)

    sample = build_action_sampler(env)
    rng = np.random.default_rng(args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    video = imageio.get_writer(str(out_path), fps=30, macro_block_size=1)
    video.append_data(video_frame(obs["images"], model_cfg.camera_keys))

    action = sample(rng)
    for step in range(args.num_steps):
        if step % args.hold == 0:
            action = sample(rng)
        env.step_one(action)
        frame = env.render_cameras()
        video.append_data(video_frame(frame, model_cfg.camera_keys))
        if step % 25 == 0 or step == args.num_steps - 1:
            ev = env.evaluate()
            print(f"step {step:4d}  bottles_in_bin={ev['num_bottles_in_bin']}/"
                  f"{ev['num_active_bottles']}  max_so_far={ev['max_bottles_in_bin_so_far']}",
                  flush=True)

    video.close()
    env.close()
    print(f"\nDone. Saved rollout video -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
