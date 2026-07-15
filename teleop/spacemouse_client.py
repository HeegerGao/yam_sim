"""Real-time SpaceMouse teleop CLIENT for the YAM put-bottles sim.

Runs on machine A (monitor + SpaceMouse, no GPU). Reads the SpaceMouse's 6 axes,
maps them to a world-frame Cartesian twist, streams them to the sim server on
machine B, and displays the JPEG frames B sends back in a pygame window.

This is the analog counterpart to ``teleop_client.py`` (keyboard). The server's
IK already consumes a 6-DOF twist, so only the input source differs: this client
speaks the ``{"axes": [...]}`` protocol instead of ``{"keys": [...]}``.

Deps on A:   pip install pyspacemouse pygame websockets numpy
             plus the hidapi C library + a udev rule -- see teleop/README.md.

Plug in TWO SpaceMice and both arms are driven at once (dual-arm mode); with one
puck it drives whichever arm is active and TAB switches, as before.

Run:         python spacemouse_client.py --host 172.24.69.188 --port 8765
Check axes:  python spacemouse_client.py --calibrate      (no server needed)
List pucks:  python spacemouse_client.py --list-devices
Which puck?: python spacemouse_client.py --identify        (push one, see its path)

Controls:
    SpaceMouse puck   : 6-DOF motion of its arm's grasp site
    SpaceMouse btn L  : toggle gripper (open <-> close) on that puck's arm
    SpaceMouse btn R  : switch active arm -- single-puck mode only
    F / G             : close / open gripper on the active arm
    TAB               : switch active arm (which arm the keyboard drives)
    R                 : reset / re-randomize the scene
    WASDQE / IJKL / UO: keyboard, drives the active arm (works with no puck)
    ESC               : quit

Axis frames
-----------
Sim world frame: +x forward, +y left, +z up. The default ``--axis-map`` assumes
a SpaceMouse sitting in front of you in the usual orientation. If any axis is
inverted or swapped on your unit, run ``--calibrate``, see which field moves,
and pass a corrected map -- no code edit needed. For example, to flip Z:
    --axis-map "y,-x,-z,pitch,-roll,yaw"
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time

import numpy as np

# The 6 fields pyspacemouse reports, and the sim world axis each map entry feeds.
SM_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
WORLD_AXES = ("+x fwd", "+y left", "+z up", "roll", "pitch", "yaw")
# world = (sm.y, -sm.x, sm.z, sm.pitch, -sm.roll, sm.yaw)
DEFAULT_AXIS_MAP = "y,-x,z,pitch,-roll,yaw"


def parse_axis_map(spec: str):
    """'y,-x,z,pitch,-roll,yaw' -> [(field, sign), ...] for the 6 world axes."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 6:
        raise ValueError(f"--axis-map needs 6 comma-separated entries, got {len(parts)}")
    out = []
    for p in parts:
        sign = 1.0
        if p.startswith("-"):
            sign, p = -1.0, p[1:]
        elif p.startswith("+"):
            p = p[1:]
        if p not in SM_FIELDS:
            raise ValueError(f"unknown SpaceMouse axis '{p}' (pick from {', '.join(SM_FIELDS)})")
        out.append((p, sign))
    return out


def deadzone(v: float, dz: float) -> float:
    """Rescale so output is 0 inside the deadzone and still reaches +-1 at full tilt."""
    if abs(v) <= dz:
        return 0.0
    return float(np.sign(v)) * (abs(v) - dz) / (1.0 - dz)


def spacemouse_paths() -> list[str]:
    """Deduped hidraw paths of physically-connected SpaceMice, sorted.

    Two subtleties, both of which make the naive version wrong:
    * One physical SpaceMouse exposes several HID collections that all share a
      single hidraw path -- enumerating without dedup reports 3 "devices" for 1.
    * pyspacemouse also supports vendor 0x46d (Logitech), so matching on vendor
      alone picks up ordinary Logitech mice. Match on (vendor, product) pairs.
    """
    import easyhid
    import pyspacemouse

    specs = pyspacemouse.get_device_specs()
    vals = specs.values() if isinstance(specs, dict) else specs
    pairs = {(s.vendor_id, s.product_id) for s in vals}
    paths = set()
    for vid, pid in pairs:
        for d in easyhid.Enumeration().find(vid=vid, pid=pid):
            paths.add(d.path.decode() if isinstance(d.path, bytes) else d.path)
    return sorted(paths)


def open_spacemouse(path: str | None = None):
    """Open one SpaceMouse (by hidraw path, or the first found). None on failure."""
    try:
        import pyspacemouse
    except ImportError:
        print("[client] pyspacemouse not installed -> keyboard fallback only.")
        print("         pip install pyspacemouse")
        return None
    try:
        dev = pyspacemouse.open_by_path(path) if path else pyspacemouse.open()
    except Exception as e:
        print(f"[client] SpaceMouse open failed ({e}) -> keyboard fallback only.")
        print("         Usually the hidapi C library or /dev/hidraw* permissions;")
        print("         see the SpaceMouse setup section in teleop/README.md.")
        return None
    if not dev:
        print("[client] no SpaceMouse found -> keyboard fallback only.")
        return None
    return dev


def bind_devices(args):
    """Decide which physical puck drives which arm.

    Returns {"left": dev|None, "right": dev|None, "single": dev|None}, where
    "left"/"right" are pucks *pinned* to an arm and "single" is an unpinned puck
    that follows the active arm.
    """
    bound: dict = {"left": None, "right": None, "single": None}

    if args.left_path or args.right_path:
        for arm, path in (("left", args.left_path), ("right", args.right_path)):
            if path:
                bound[arm] = open_spacemouse(path)
                print(f"[client] {arm:5s} arm <- {path}  "
                      f"({getattr(bound[arm], 'name', 'FAILED TO OPEN')})")
    else:
        paths = spacemouse_paths()
        if len(paths) > 2:
            print(f"[client] {len(paths)} SpaceMice found; using the first two. "
                  f"Pin them explicitly with --left-path/--right-path.")
        if len(paths) >= 2:
            for arm, path in (("left", paths[0]), ("right", paths[1])):
                bound[arm] = open_spacemouse(path)
                print(f"[client] {arm:5s} arm <- {path}  "
                      f"({getattr(bound[arm], 'name', 'FAILED TO OPEN')})")
        elif len(paths) == 1:
            bound["single"] = open_spacemouse(paths[0])
            if bound["single"] is not None:
                print(f"[client] SpaceMouse at {paths[0]} ({bound['single'].name})")

    n_pinned = sum(bound[a] is not None for a in ("left", "right"))
    if n_pinned == 2:
        print("[client] DUAL-ARM mode: both arms live at once, one puck each.")
        print("[client] Pucks feel swapped? Run --identify, or swap "
              "--left-path/--right-path.")
    elif n_pinned == 1:
        arm = "left" if bound["left"] is not None else "right"
        print(f"[client] SINGLE-arm mode: puck pinned to the {arm} arm; "
              f"the other arm is keyboard-only (TAB).")
    elif bound["single"] is not None:
        print("[client] SINGLE-arm mode: TAB / puck right-button switches arms.")
    else:
        print("[client] no SpaceMouse bound -> keyboard fallback only.")
    return bound


def run_list_devices():
    paths = spacemouse_paths()
    if not paths:
        print("No SpaceMouse found. Check `lsusb | grep -i 3dconnexion` and "
              "the udev rule (see teleop/README.md).")
        return
    print(f"{len(paths)} SpaceMouse(s) connected:")
    for p in paths:
        dev = open_spacemouse(p)
        name = getattr(dev, "name", "could not open")
        print(f"  {p}   {name}")
        if dev is not None:
            dev.close()
    if len(paths) >= 2:
        print("\nDefault binding would be:")
        print(f"  left  arm <- {paths[0]}")
        print(f"  right arm <- {paths[1]}")
        print("Run --identify to see which physical puck is which.")


def run_identify(args):
    """Push a puck; this prints which hidraw path moved. Solves 'which one is which'."""
    paths = spacemouse_paths()
    if not paths:
        raise SystemExit("[identify] no SpaceMouse found.")
    devs = {p: open_spacemouse(p) for p in paths}
    devs = {p: d for p, d in devs.items() if d is not None}
    if not devs:
        raise SystemExit("[identify] found devices but could not open any.")
    print(f"\nOpened {len(devs)} device(s). Push ONE puck and watch which path lights up.")
    print("Then bind it with e.g.  --left-path <that path>. Ctrl-C to stop.\n")
    try:
        while True:
            for p, d in devs.items():
                s = d.read()
                if s is None:
                    continue
                mag = max(abs(getattr(s, f, 0.0)) for f in SM_FIELDS)
                if mag > 0.15 or any(s.buttons or []):
                    print(f"  >>> MOVING: {p}   (|max axis|={mag:.2f} btn={s.buttons})", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[identify] done.")
    finally:
        for d in devs.values():
            try:
                d.close()
            except Exception:
                pass


def read_axes(sm, axis_map, dz, lin_gain, rot_gain):
    """Latest SpaceMouse state -> (axes[6] in [-1,1], buttons list)."""
    state = sm.read()
    if state is None:
        return np.zeros(6), []
    raw = {f: float(getattr(state, f, 0.0)) for f in SM_FIELDS}
    axes = np.array([sign * raw[f] for f, sign in axis_map], dtype=np.float64)
    axes = np.array([deadzone(v, dz) for v in axes])
    axes[:3] *= lin_gain
    axes[3:] *= rot_gain
    return np.clip(axes, -1.0, 1.0), list(getattr(state, "buttons", []) or [])


def run_calibrate(args):
    """Print raw axes + buttons so you can verify/fix the mapping. No server."""
    sm = open_spacemouse()
    if sm is None:
        raise SystemExit("[calibrate] no SpaceMouse to read.")
    axis_map = parse_axis_map(args.axis_map)
    print("\nMove the puck one direction at a time. Ctrl-C to stop.")
    print("  raw    = what pyspacemouse reports")
    print("  mapped = what the sim receives, after --axis-map/deadzone/gain\n")
    try:
        while True:
            state = sm.read()
            if state is not None:
                raw = {f: float(getattr(state, f, 0.0)) for f in SM_FIELDS}
                mapped, btns = read_axes(sm, axis_map, args.deadzone, args.lin_gain, args.rot_gain)
                rs = "  ".join(f"{f}={raw[f]:+.2f}" for f in SM_FIELDS)
                ms = "  ".join(f"{n}={v:+.2f}" for n, v in zip(WORLD_AXES, mapped))
                print(f"raw[ {rs} ]  btn={btns}\n    -> [ {ms} ]", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[calibrate] done.")


class FrameStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: bytes = b""
        self.status: dict = {}
        self.alive = True


def recv_thread(ws, store: FrameStore):
    try:
        for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                with store.lock:
                    store.jpeg = bytes(msg)
            else:
                try:
                    status = json.loads(msg)
                except Exception:
                    continue
                with store.lock:
                    store.status = status
    except Exception as e:
        print(f"[client] recv stopped: {e}")
    finally:
        store.alive = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", help="IP/hostname of machine B (the sim server)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--scale", type=float, default=1.0, help="window scale factor")
    p.add_argument("--send-hz", type=float, default=60.0)
    p.add_argument("--axis-map", default=DEFAULT_AXIS_MAP,
                   help=f"6 entries mapping sim axes to SpaceMouse fields (default: {DEFAULT_AXIS_MAP})")
    p.add_argument("--deadzone", type=float, default=0.08, help="ignore |axis| below this")
    p.add_argument("--lin-gain", type=float, default=1.0, help="scale translation (server: 0.12 m/s at 1.0)")
    p.add_argument("--rot-gain", type=float, default=0.6, help="scale rotation (server: 1.2 rad/s at 1.0)")
    p.add_argument("--left-path", help="hidraw path of the puck driving the LEFT arm")
    p.add_argument("--right-path", help="hidraw path of the puck driving the RIGHT arm")
    p.add_argument("--calibrate", action="store_true", help="print axes and exit; no server needed")
    p.add_argument("--list-devices", action="store_true", help="list connected SpaceMice and exit")
    p.add_argument("--identify", action="store_true",
                   help="push a puck to see which hidraw path it is; no server needed")
    args = p.parse_args()

    axis_map = parse_axis_map(args.axis_map)  # fail fast on a bad map

    if args.list_devices:
        run_list_devices()
        return
    if args.identify:
        run_identify(args)
        return
    if args.calibrate:
        run_calibrate(args)
        return
    if not args.host:
        raise SystemExit("--host is required (or use --calibrate / --list-devices / --identify)")

    import pygame
    from websockets.sync.client import connect

    # Keyboard fallback: same world axes as the SpaceMouse, at full deflection.
    key_axes = {
        pygame.K_w: (0, +1.0), pygame.K_s: (0, -1.0),
        pygame.K_a: (1, +1.0), pygame.K_d: (1, -1.0),
        pygame.K_q: (2, +1.0), pygame.K_e: (2, -1.0),
        pygame.K_u: (3, +1.0), pygame.K_o: (3, -1.0),
        pygame.K_i: (4, +1.0), pygame.K_k: (4, -1.0),
        pygame.K_j: (5, +1.0), pygame.K_l: (5, -1.0),
    }

    bound = bind_devices(args)
    single = bound["single"]                 # unpinned puck: follows the active arm
    dual = bound["left"] is not None and bound["right"] is not None
    any_dev = single is not None or any(bound[a] is not None for a in ("left", "right"))

    uri = f"ws://{args.host}:{args.port}"
    print(f"[client] connecting to {uri} ...")
    ws = connect(uri, max_size=None, open_timeout=10)
    print("[client] connected. Click the window to focus it.")

    store = FrameStore()
    threading.Thread(target=recv_thread, args=(ws, store), daemon=True).start()

    pygame.init()
    pygame.display.set_caption("YAM teleop (SpaceMouse)")
    screen = None
    clock = pygame.time.Clock()

    # Client owns arm + gripper state. Gripper is per-arm so switching arms never
    # yanks the other gripper open on a bottle it is holding.
    active_arm = "right"     # which arm the keyboard (and a lone puck) drives
    grip_target = {"left": 0.0, "right": 0.0}
    reset_seq = 0
    prev_btns: dict[str, list[int]] = {"left": [], "right": []}
    running = True

    while running and store.alive:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_TAB:
                    active_arm = "left" if active_arm == "right" else "right"
                elif ev.key == pygame.K_f:
                    grip_target[active_arm] = 1.0
                elif ev.key == pygame.K_g:
                    grip_target[active_arm] = 0.0
                elif ev.key == pygame.K_r:
                    reset_seq += 1
                    grip_target = {"left": 0.0, "right": 0.0}

        axes = {"left": np.zeros(6), "right": np.zeros(6)}

        # Latch the active arm for this frame: a mid-loop switch must not make the
        # roaming puck get read twice in one frame (which would re-fire its buttons
        # against a stale prev_btns and double-toggle).
        frame_arm = active_arm

        # A puck pinned to an arm (dual mode, or an explicit --left/right-path)
        # always drives that arm; an unpinned puck roams to whichever arm is active.
        for arm in ("left", "right"):
            pinned = bound[arm]
            dev = pinned if pinned is not None else (single if arm == frame_arm else None)
            if dev is None:
                continue
            a, btns = read_axes(dev, axis_map, args.deadzone, args.lin_gain, args.rot_gain)
            axes[arm] = a
            # Buttons, edge-triggered. Button 0 toggles THIS arm's gripper. Button 1
            # switches arms, but only for a roaming puck -- a pinned puck's arm is
            # fixed, so the button would be meaningless. (Reset stays on the
            # keyboard's R, where it can't be fat-fingered mid-grasp.)
            for i, b in enumerate(btns):
                prev = prev_btns[arm]
                was = prev[i] if i < len(prev) else 0
                if b and not was:
                    if i == 0:
                        grip_target[arm] = 0.0 if grip_target[arm] > 0.5 else 1.0
                    elif i == 1 and pinned is None:
                        active_arm = "left" if active_arm == "right" else "right"
            prev_btns[arm] = btns

        # Keyboard adds to the active arm (and is the whole input with no puck).
        pressed = pygame.key.get_pressed()
        for key, (ax, sign) in key_axes.items():
            if pressed[key]:
                axes[frame_arm][ax] += sign

        try:
            ws.send(json.dumps({
                "arms": {arm: {"axes": [round(float(v), 4) for v in np.clip(axes[arm], -1.0, 1.0)],
                               "grip": grip_target[arm]}
                         for arm in ("left", "right")},
                "reset": reset_seq,
            }))
        except Exception as e:
            print(f"[client] send failed: {e}")
            break

        with store.lock:
            jpeg = store.jpeg
            status = dict(store.status)
        if jpeg:
            try:
                surf = pygame.image.load(io.BytesIO(jpeg))
            except Exception:
                surf = None
            if surf is not None:
                w, h = surf.get_size()
                tw, th = int(w * args.scale), int(h * args.scale)
                if screen is None or screen.get_size() != (tw, th):
                    screen = pygame.display.set_mode((tw, th))
                if args.scale != 1.0:
                    surf = pygame.transform.smoothscale(surf, (tw, th))
                screen.blit(surf, (0, 0))
                pygame.display.flip()

        def g(arm):
            return "closed" if grip_target[arm] > 0.5 else "open"

        if dual:
            head = f"YAM teleop [dual]  |  L grip: {g('left')}  |  R grip: {g('right')}"
        else:
            src = "SpaceMouse" if any_dev else "keyboard"
            head = f"YAM teleop [{src}]  |  arm: {active_arm}  |  gripper: {g(active_arm)}"
        pygame.display.set_caption(
            f"{head}  |  bottles_in_bin: {status.get('bottles_in_bin', '?')}"
            f"  |  sim fps: {status.get('fps', '?')}"
        )
        clock.tick(args.send_hz)

    print("[client] closing.")
    closers = [ws.close] + [d.close for d in (bound["left"], bound["right"], single)
                            if d is not None]
    for close in closers:
        try:
            close()
        except Exception:
            pass
    pygame.quit()


if __name__ == "__main__":
    main()
