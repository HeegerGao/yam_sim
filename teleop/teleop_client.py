"""Real-time teleop CLIENT for the YAM put-bottles sim.

Runs on machine A (the one with a monitor + keyboard/SpaceMouse, no GPU).
Opens a pygame window, captures the keyboard continuously, streams the held
keys to the sim server on machine B, and displays the JPEG frames B sends back.

Deps on A:   pip install pygame websockets numpy
Run:         python teleop_client.py --host <B_IP> --port 8765

Controls (world frame, active arm shown in the title bar):
    W / S : move +x / -x   (forward / back)
    A / D : move +y / -y   (left / right)
    Q / E : move +z / -z   (up / down)
    U / O : roll  +/-
    I / K : pitch +/-
    J / L : yaw   +/-
    F     : close gripper (hold)
    G     : open  gripper (hold)
    TAB   : switch active arm (left <-> right)
    R     : reset / re-randomize the scene
    ESC   : quit
"""

from __future__ import annotations

import argparse
import io
import json
import threading

import pygame

# pygame key -> the key-name string the server expects.
KEYMAP = {
    pygame.K_w: "w", pygame.K_s: "s", pygame.K_a: "a", pygame.K_d: "d",
    pygame.K_q: "q", pygame.K_e: "e",
    pygame.K_i: "i", pygame.K_k: "k", pygame.K_j: "j", pygame.K_l: "l",
    pygame.K_u: "u", pygame.K_o: "o",
    pygame.K_f: "f", pygame.K_g: "g",
    pygame.K_TAB: "tab", pygame.K_r: "r",
}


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
                    with store.lock:
                        store.status = json.loads(msg)
                except Exception:
                    pass
    except Exception as e:
        print(f"[client] recv stopped: {e}")
    finally:
        store.alive = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True, help="IP/hostname of machine B (the sim server)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--scale", type=float, default=1.0, help="window scale factor")
    p.add_argument("--send-hz", type=float, default=60.0)
    args = p.parse_args()

    from websockets.sync.client import connect

    uri = f"ws://{args.host}:{args.port}"
    print(f"[client] connecting to {uri} ...")
    ws = connect(uri, max_size=None, open_timeout=10)
    print("[client] connected. Focus the window and use WASDQE / IJKL / UO / F,G / TAB / R / ESC.")

    store = FrameStore()
    threading.Thread(target=recv_thread, args=(ws, store), daemon=True).start()

    pygame.init()
    pygame.display.set_caption("YAM teleop")
    screen = None
    clock = pygame.time.Clock()
    prev_keys_sent = None
    running = True

    while running and store.alive:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                running = False

        pressed = pygame.key.get_pressed()
        held = [name for key, name in KEYMAP.items() if pressed[key]]
        # send on change or as a heartbeat every frame (cheap JSON)
        try:
            ws.send(json.dumps({"keys": held}))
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
        arm = status.get("arm", "?")
        binbin = status.get("bottles_in_bin", "?")
        pygame.display.set_caption(f"YAM teleop  |  active arm: {arm}  |  bottles_in_bin: {binbin}")
        clock.tick(args.send_hz)

    print("[client] closing.")
    try:
        ws.close()
    except Exception:
        pass
    pygame.quit()


if __name__ == "__main__":
    main()
