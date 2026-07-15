"""Real-time teleop SERVER for the YAM put-bottles sim.

Runs on machine B (the GPU box, this machine). Holds the MuJoCo sim, converts
keyboard commands into Cartesian end-effector motion via damped least-squares
IK, steps physics at ~30 Hz, renders the cameras on the GPU, and streams JPEG
frames back to the client over one bidirectional websocket.

Design notes
------------
* Physics runs on the CPU (``mujoco.mj_step`` via ``step_one_vanilla``). For a
  single world this is ~2.6 ms/step, vs ~113 ms for MuJoCo-Warp GPU physics,
  which is built for *batched* sim and is launch-bound on one world.
* Rendering uses MuJoCo-Warp on the GPU. We build a render context that only
  renders the requested cameras (each extra camera ~= +11 ms). One camera at
  480x360 gives ~23 fps; three (top+wrists) ~18 fps. This is the single-world
  ceiling — the render fixed cost (load_state + forward + refit_bvh) dominates.
* IK plans in *commanded joint space* on a scratch MjData, so it never fights
  the physics state. Joints are position actuators; commanding joint targets and
  letting the PD track them is exactly how the policy drives the arms.

Protocol (one websocket):
    client -> server : JSON text, one of
        {"keys": ["w","a",...]}                        (held keys; keyboard client)
        {"arms": {"left":  {"axes": [x,y,z,rx,ry,rz], "grip": 0..1},
                  "right": {...}},                     (analog; SpaceMouse client)
         "reset": <int seq>}
        {"axes": [...], "grip": 0..1, "arm": "left"|"right", "reset": <int seq>}
                                                       (legacy single-arm analog)
    server -> client : binary JPEG frame (stacked cameras)
    server -> client : JSON text {"type":"status", ...}

The input modes differ in who owns state. In "keys" mode the server owns the
active arm and edge-detects TAB/R. In "axes" mode the *client* owns them: it
addresses each arm explicitly (idempotent, no lost toggles) and sends a
monotonically increasing ``reset`` counter the server edge-detects. ``axes`` are
normalized to [-1,1] and scaled here by LIN_SPEED/ANG_SPEED, so the motion rate
is set by the server's dt and does not depend on the client's send rate.

Both arms are driven every step in "axes" mode, so two SpaceMice can command
left and right simultaneously. An arm omitted from ``arms`` holds still.

Run:
    conda run -n yam_sim python teleop/teleop_server.py --host 0.0.0.0 --port 8765
Self-test (no client; scripted keys -> mp4):
    conda run -n yam_sim python teleop/teleop_server.py --selftest
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from abc_minimal.config import DiTConfig, PutBottlesSimConfig  # noqa: E402
from abc_minimal.eval_policy import PutBottlesEnv  # noqa: E402

ARMS = ("left", "right")

# ------------------------- keyboard -> Cartesian twist ----------------------- #
LIN_SPEED = 0.12   # m/s
ANG_SPEED = 1.2    # rad/s
GRIP_SPEED = 3.0   # [0,1]/s
LIN_KEYS = {  # held-key -> (world axis, sign)
    "w": (0, +1.0), "s": (0, -1.0),   # +x / -x  forward / back
    "a": (1, +1.0), "d": (1, -1.0),   # +y / -y  left / right
    "q": (2, +1.0), "e": (2, -1.0),   # +z / -z  up / down
}
ANG_KEYS = {
    "i": (1, +1.0), "k": (1, -1.0),   # pitch
    "j": (2, +1.0), "l": (2, -1.0),   # yaw
    "u": (0, +1.0), "o": (0, -1.0),   # roll
}
INPUT_TIMEOUT = 0.5  # s without an axes msg -> zero the twist (client dropped)
GRIP_CLOSE_KEY = "f"
GRIP_OPEN_KEY = "g"
ARM_TOGGLE_KEY = "tab"
RESET_KEY = "r"


@dataclass
class Shared:
    lock: threading.Lock = field(default_factory=threading.Lock)
    mode: str = "keys"                 # "keys" (keyboard client) | "axes" (SpaceMouse)
    keys: frozenset = field(default_factory=frozenset)
    # --- axes mode: per-arm, so both arms can be driven at once ---
    axes: dict = field(default_factory=lambda: {a: np.zeros(6) for a in ARMS})
    grip_target: dict = field(default_factory=lambda: {a: 0.0 for a in ARMS})
    reset_seq: int = 0
    last_rx: float = 0.0               # perf_counter of last axes msg; drives the watchdog
    # --- outputs ---
    frame_jpeg: bytes = b""
    frame_id: int = 0
    active_arm: str = "right"
    bottles_in_bin: int = 0
    fps: float = 0.0
    running: bool = True


class ArmIK:
    """Damped least-squares resolved-rate IK for the two YAM arms."""

    def __init__(self, env: PutBottlesEnv, damping: float = 0.12, max_dq: float = 0.10):
        self.env = env
        self.model = env.model
        self.scratch = mujoco.MjData(self.model)
        self.scratch.qpos[:] = env.data.qpos
        self.damping = damping
        self.max_dq = max_dq
        self.q_cmd = env.get_state().astype(np.float64).copy()  # gripper in [0,1]
        self.ctrl_range = self.model.actuator_ctrlrange[env.ctrl_indices].copy()

        self.arm_action_idx, self.arm_dof_ids = {}, {}
        self.arm_site_id, self.arm_grip_idx = {}, {}
        for a, arm in enumerate(ARMS):
            base = a * 7
            self.arm_action_idx[arm] = list(range(base, base + 6))
            self.arm_grip_idx[arm] = base + 6
            dof = []
            for j in range(1, 7):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_joint{j}")
                dof.append(int(self.model.jnt_dofadr[jid]))
            self.arm_dof_ids[arm] = dof
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_grasp_site")
            if sid < 0:
                raise RuntimeError(f"grasp site not found for {arm}")
            self.arm_site_id[arm] = sid
        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))

    def sync_scratch(self):
        for i, qpos_idx in enumerate(self.env.qpos_indices):
            v = float(self.q_cmd[i])
            if i in self.env.gripper_state_indices:
                v *= self.env.scene.gripper_ctrl_max
            self.scratch.qpos[qpos_idx] = v
        mujoco.mj_forward(self.model, self.scratch)

    def step(self, arm: str, twist6: np.ndarray):
        if not np.any(twist6):
            return
        self.sync_scratch()
        dof = self.arm_dof_ids[arm]
        mujoco.mj_jacSite(self.model, self.scratch, self._jacp, self._jacr, self.arm_site_id[arm])
        J = np.vstack([self._jacp[:, dof], self._jacr[:, dof]])
        dq = J.T @ np.linalg.solve(J @ J.T + (self.damping ** 2) * np.eye(6), twist6)
        dq = np.clip(dq, -self.max_dq, self.max_dq)
        for k, ai in enumerate(self.arm_action_idx[arm]):
            lo, hi = self.ctrl_range[ai]
            self.q_cmd[ai] = float(np.clip(self.q_cmd[ai] + dq[k], lo, hi))

    def set_gripper(self, arm: str, delta: float):
        gi = self.arm_grip_idx[arm]
        self.q_cmd[gi] = float(np.clip(self.q_cmd[gi] + delta, 0.0, 1.0))

    def ramp_gripper(self, arm: str, target: float, dt: float):
        """Move the active arm's gripper toward an absolute target, rate-limited."""
        gi = self.arm_grip_idx[arm]
        step = GRIP_SPEED * dt
        cur = self.q_cmd[gi]
        self.q_cmd[gi] = float(np.clip(np.clip(target, cur - step, cur + step), 0.0, 1.0))

    def action(self) -> np.ndarray:
        return self.q_cmd.astype(np.float32)


class Renderer:
    """GPU render context that renders ONLY the requested cameras (for speed)."""

    def __init__(self, env: PutBottlesEnv, cameras, width: int, height: int):
        self.env = env
        self.cameras = list(cameras)
        self.width, self.height = width, height
        self.build()

    def build(self):
        env, sim = self.env, self.env.sim
        model_cams = [env.model.camera(i).name for i in range(env.model.ncam)]
        for c in self.cameras:
            if c not in model_cams:
                raise ValueError(f"camera '{c}' not in model (have {model_cams})")
        self.mask = [name in self.cameras for name in model_cams]
        self.n = sum(self.mask)
        rendered = [name for name, m in zip(model_cams, self.mask) if m]
        self.order_idx = [rendered.index(c) for c in self.cameras]  # requested order
        self.ctx = sim.mjw.create_render_context(
            mjm=env.model, nworld=1, cam_res=(self.width, self.height),
            render_rgb=self.mask, render_depth=[False] * env.model.ncam,
            use_textures=True, use_shadows=True,
        )

    def render(self) -> np.ndarray:
        sim, mjw = self.env.sim, self.env.sim.mjw
        sim.load_state()      # push CPU physics state -> warp
        sim.forward()
        mjw.refit_bvh(sim.m_warp, sim.d_warp, self.ctx)
        mjw.render(sim.m_warp, sim.d_warp, self.ctx)
        rgba = self.ctx.rgb_data.numpy().view(np.uint8).reshape(1, self.n, self.height, self.width, 4)
        rgb = rgba[0][..., :3][..., ::-1]  # (n,H,W,3) BGR->RGB
        tiles = [np.ascontiguousarray(rgb[self.order_idx[k]]) for k in range(len(self.cameras))]
        return np.concatenate(tiles, axis=1)


def keys_to_twist(keys: frozenset, dt: float):
    v, w = np.zeros(3), np.zeros(3)
    for k in keys:
        if k in LIN_KEYS:
            ax, sg = LIN_KEYS[k]; v[ax] += sg * LIN_SPEED
        if k in ANG_KEYS:
            ax, sg = ANG_KEYS[k]; w[ax] += sg * ANG_SPEED
    grip = 0.0
    if GRIP_CLOSE_KEY in keys: grip += GRIP_SPEED * dt
    if GRIP_OPEN_KEY in keys:  grip -= GRIP_SPEED * dt
    return np.concatenate([v * dt, w * dt]), grip


def _parse_arm_entry(entry) -> tuple:
    """{"axes":[6], "grip":0..1} -> (axes, grip_or_None). Raises ValueError if bad."""
    if not isinstance(entry, dict):
        raise ValueError("arm entry must be an object")
    a = np.asarray(entry["axes"], dtype=np.float64).ravel()
    if a.size != 6 or not np.all(np.isfinite(a)):
        raise ValueError("axes must be 6 finite numbers")
    grip = entry.get("grip")
    grip = None if grip is None else float(np.clip(float(grip), 0.0, 1.0))
    return np.clip(a, -1.0, 1.0), grip


def apply_client_msg(shared: "Shared", data) -> bool:
    """Fold one decoded client message into ``shared``. True if it was understood."""
    if not isinstance(data, dict):
        return False
    try:
        if "arms" in data or "axes" in data:
            # Decode everything up front so a malformed field can't half-apply.
            if "arms" in data:
                arms = data["arms"]
                if not isinstance(arms, dict) or not arms:
                    return False
                if any(a not in ARMS for a in arms):
                    return False
                parsed = {arm: _parse_arm_entry(e) for arm, e in arms.items()}
            else:
                # Legacy single-arm form: {"axes":[...], "grip":..., "arm":...}
                arm = data.get("arm")
                if arm not in ARMS:
                    return False
                parsed = {arm: _parse_arm_entry(data)}
            reset = data.get("reset")
            reset = None if reset is None else int(reset)
            now = time.perf_counter()
            with shared.lock:
                shared.mode = "axes"
                shared.last_rx = now
                for arm in ARMS:
                    if arm in parsed:
                        axes, grip = parsed[arm]
                        shared.axes[arm] = axes
                        if grip is not None:
                            shared.grip_target[arm] = grip
                    else:
                        shared.axes[arm] = np.zeros(6)  # unaddressed arm holds still
                if reset is not None:
                    shared.reset_seq = reset
            return True
        if "keys" in data:
            keys = frozenset(str(k).lower() for k in data["keys"])
            with shared.lock:
                shared.mode = "keys"
                shared.keys = keys
            return True
    except (TypeError, ValueError, KeyError):
        return False
    return False


def axes_to_twist(axes: np.ndarray, dt: float) -> np.ndarray:
    """Normalized [-1,1] 6-axis input -> world-frame twist increment for one step."""
    a = np.clip(np.asarray(axes, dtype=np.float64), -1.0, 1.0)
    return np.concatenate([a[:3] * LIN_SPEED * dt, a[3:6] * ANG_SPEED * dt])


def encode_jpeg(rgb: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def reset_env(env, ik_ref, renderer, seed_box):
    seed_box[0] += 1
    env.reset(seed=seed_box[0])
    ik_ref[0] = ArmIK(env)      # new scene -> fresh q_cmd + scratch
    renderer.build()            # new warp sim -> rebuild render context


def apply_edges(keys, prev, arm, env, ik_ref, renderer, seed_box):
    """Handle edge-triggered TAB (switch arm) and R (reset). Returns new arm."""
    if ARM_TOGGLE_KEY in keys and ARM_TOGGLE_KEY not in prev:
        arm = "left" if arm == "right" else "right"
    if RESET_KEY in keys and RESET_KEY not in prev:
        reset_env(env, ik_ref, renderer, seed_box)
    return arm


def sim_loop(env, ik_ref, renderer, shared, jpeg_quality, seed_box):
    dt = env.control_decimation * env.scene.timestep  # ~0.034 s
    prev_keys = frozenset()
    last_reset_seq = 0
    next_t = time.perf_counter()
    fps_t, fps_n = next_t, 0
    while shared.running:
        with shared.lock:
            mode, arm = shared.mode, shared.active_arm
            keys = shared.keys
            axes = {a: shared.axes[a].copy() for a in ARMS}
            grip_target = dict(shared.grip_target)
            reset_seq, last_rx = shared.reset_seq, shared.last_rx

        if mode == "axes":
            # Client owns the arms + reset; a bumped counter means a fresh R press.
            if reset_seq != last_reset_seq:
                last_reset_seq = reset_seq
                reset_env(env, ik_ref, renderer, seed_box)
        else:
            arm = apply_edges(keys, prev_keys, arm, env, ik_ref, renderer, seed_box)
            prev_keys = keys

        ik = ik_ref[0]  # after a reset this is a new ArmIK
        if mode == "axes":
            if time.perf_counter() - last_rx > INPUT_TIMEOUT:
                axes = {a: np.zeros(6) for a in ARMS}  # client dropped: freeze
            for a in ARMS:  # both arms every step -> two SpaceMice work at once
                ik.step(a, axes_to_twist(axes[a], dt))
                ik.ramp_gripper(a, grip_target[a], dt)
        else:
            twist6, grip = keys_to_twist(keys, dt)
            ik.step(arm, twist6)
            if grip:
                ik.set_gripper(arm, grip)

        env.step_one_vanilla(ik.action())
        rgb = renderer.render()
        jpeg = encode_jpeg(rgb, jpeg_quality)
        ev = env.evaluate_vanilla()

        fps_n += 1
        now = time.perf_counter()
        fps = fps_n / (now - fps_t) if now > fps_t else 0.0
        if now - fps_t > 1.0:
            fps_t, fps_n = now, 0
        with shared.lock:
            shared.frame_jpeg = jpeg
            shared.frame_id += 1
            shared.active_arm = arm
            shared.bottles_in_bin = int(ev["num_bottles_in_bin"])
            shared.fps = fps

        next_t += dt
        sleep = next_t - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_t = time.perf_counter()


async def serve(shared, args, cameras):
    import websockets

    async def handler(ws):
        print(f"[server] client connected: {ws.remote_address}", flush=True)

        async def recv_task():
            async for msg in ws:
                if isinstance(msg, (bytes, bytearray)):
                    continue
                try:
                    data = json.loads(msg)
                except Exception:
                    continue
                apply_client_msg(shared, data)

        async def send_task():
            last = -1
            period = 1.0 / args.stream_fps
            while True:
                with shared.lock:
                    fid, jpeg = shared.frame_id, shared.frame_jpeg
                    arm, binbin, fps = shared.active_arm, shared.bottles_in_bin, shared.fps
                    mode = shared.mode
                if jpeg and fid != last:
                    last = fid
                    await ws.send(jpeg)
                    await ws.send(json.dumps({"type": "status", "arm": arm, "mode": mode,
                                              "bottles_in_bin": binbin, "fps": round(fps, 1)}))
                await asyncio.sleep(period)

        try:
            await asyncio.gather(recv_task(), send_task())
        except Exception as e:
            print(f"[server] client gone: {e}", flush=True)

    async with websockets.serve(handler, args.host, args.port, max_size=None):
        print(f"[server] listening on ws://{args.host}:{args.port}  cameras={cameras}", flush=True)
        print("[server] waiting for client ... (Ctrl-C to stop)", flush=True)
        await asyncio.Future()


def build_env(args):
    scene = PutBottlesSimConfig()
    cams = tuple(args.cameras.split(",")) if args.cameras else DiTConfig().camera_keys
    env = PutBottlesEnv(height=args.cam_height, width=args.cam_width,
                        camera_keys=cams, prompt="teleop", scene=scene, gpu_id=args.gpu_id)
    print(f"[server] resetting env (seed={args.seed}); first run compiles CUDA kernels (~1-2 min) ...",
          flush=True)
    env.reset(seed=args.seed)
    print(f"[server] env ready. cameras={cams}", flush=True)
    return env, cams


def run_selftest(env, ik_ref, renderer, args, cameras):
    import imageio.v2 as imageio
    out = Path(__file__).resolve().parent.parent / "outputs" / "teleop_selftest.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=25, macro_block_size=1)
    dt = env.control_decimation * env.scene.timestep
    script = [
        (frozenset(), 5), (frozenset({"q"}), 20), (frozenset({"w"}), 20),
        (frozenset({"a"}), 20), (frozenset({"f"}), 15), (frozenset({"e"}), 20),
        (frozenset({"g"}), 15), (frozenset({"tab"}), 1), (frozenset(), 2),
        (frozenset({"q"}), 20), (frozenset({"d"}), 20), (frozenset({"f"}), 15),
    ]
    arm, n = "right", 0
    for keys, nt in script:
        for t in range(nt):
            if "tab" in keys and t == 0:
                arm = "left" if arm == "right" else "right"
            twist6, grip = keys_to_twist(keys, dt)
            ik_ref[0].step(arm, twist6)
            if grip:
                ik_ref[0].set_gripper(arm, grip)
            env.step_one_vanilla(ik_ref[0].action())
            writer.append_data(renderer.render())
            n += 1
    writer.close()
    ik_ref[0].sync_scratch()
    for a in ARMS:
        p = ik_ref[0].scratch.site_xpos[ik_ref[0].arm_site_id[a]]
        print(f"[selftest] {a}_grasp_site final = {np.round(p, 3)}", flush=True)
    print(f"[selftest] wrote {n} frames -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cameras", default="top,left,right",
                   help="model cameras to stream (top,overhead,left_side,right_side,left,right)")
    p.add_argument("--cam-height", type=int, default=360)
    p.add_argument("--cam-width", type=int, default=480)
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--stream-fps", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    env, cameras = build_env(args)
    ik_ref = [ArmIK(env)]
    renderer = Renderer(env, cameras, args.cam_width, args.cam_height)
    shared = Shared(active_arm="right")
    seed_box = [args.seed]

    if args.selftest:
        run_selftest(env, ik_ref, renderer, args, cameras)
        env.close()
        return

    threading.Thread(target=sim_loop,
                     args=(env, ik_ref, renderer, shared, args.jpeg_quality, seed_box),
                     daemon=True).start()
    try:
        asyncio.run(serve(shared, args, cameras))
    except KeyboardInterrupt:
        pass
    finally:
        shared.running = False
        time.sleep(0.1)
        env.close()


if __name__ == "__main__":
    main()
