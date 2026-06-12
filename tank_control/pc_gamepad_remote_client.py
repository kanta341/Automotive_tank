import argparse
import socket
import threading
import time

import cv2
import numpy as np

from pc_remote_client import open_video_receiver


SEND_HZ = 50
KEY_HOLD_SECONDS = 0.25
WINDOW_NAME = "Tank Gamepad Remote Video"


def map_joystick_to_motor(value, min_val=0, max_val=255):
    center = (max_val + min_val) / 2.0
    deadzone = 2
    if abs(value - center) < deadzone:
        return 0.0
    speed = (value - center) / (max_val / 2.0)
    return round(max(min(speed, 1.0), -1.0), 2)


def pygame_axis_to_driving_code_raw(axis_value):
    axis_value = max(min(axis_value, 1.0), -1.0)
    return (axis_value + 1.0) * 127.5


class GamepadCommandState:
    def __init__(self, pygame, joystick, left_axis, right_axis, aim_power):
        self.pygame = pygame
        self.joystick = joystick
        self.left_axis = left_axis
        self.right_axis = right_axis
        self.aim_power = aim_power
        self.lock = threading.Lock()
        self.left = 0.0
        self.right = 0.0
        self.axis_values = []
        self.expires_at = {
            "yaw_left": 0.0,
            "yaw_right": 0.0,
            "pitch_up": 0.0,
            "pitch_down": 0.0,
        }
        self.running = True

    def update_gamepad(self):
        self.pygame.event.pump()

        axis_count = self.joystick.get_numaxes()
        values = [self.joystick.get_axis(i) for i in range(axis_count)]

        left_axis_value = values[self.left_axis] if self.left_axis < axis_count else 0.0
        right_axis_value = values[self.right_axis] if self.right_axis < axis_count else 0.0

        left_raw = pygame_axis_to_driving_code_raw(left_axis_value)
        right_raw = pygame_axis_to_driving_code_raw(right_axis_value)

        with self.lock:
            self.axis_values = values
            self.left = map_joystick_to_motor(left_raw)
            self.right = map_joystick_to_motor(right_raw)

    def press(self, action):
        with self.lock:
            self.expires_at[action] = time.time() + KEY_HOLD_SECONDS

    def stop(self):
        with self.lock:
            self.left = 0.0
            self.right = 0.0
            for action in self.expires_at:
                self.expires_at[action] = 0.0

    def snapshot(self):
        now = time.time()
        with self.lock:
            left = self.left
            right = self.right
            axis_values = list(self.axis_values)

            yaw = 0.0
            if self.expires_at["yaw_left"] > now:
                yaw -= self.aim_power
            if self.expires_at["yaw_right"] > now:
                yaw += self.aim_power

            pitch = 0.0
            if self.expires_at["pitch_up"] > now:
                pitch += self.aim_power
            if self.expires_at["pitch_down"] > now:
                pitch -= self.aim_power

        active = 1 if any(abs(v) > 0.001 for v in (left, right, yaw, pitch)) else 0
        fire = 0
        return left, right, yaw, pitch, fire, active, axis_values


def send_loop(state, linux_ip, control_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / SEND_HZ

    while state.running:
        state.update_gamepad()
        left, right, yaw, pitch, fire, active, _ = state.snapshot()
        left = -left
        right = -right
        message = f"{left:.2f},{right:.2f},{yaw:.2f},{pitch:.2f},{fire},{active}"
        sock.sendto(message.encode("utf-8"), (linux_ip, control_port))
        time.sleep(interval)

    sock.sendto(b"0.00,0.00,0.00,0.00,0,0", (linux_ip, control_port))
    sock.close()


def draw_status(frame, state, linux_ip, control_port, video_url):
    left, right, yaw, pitch, fire, active, axis_values = state.snapshot()
    axes = " ".join(f"{i}:{value:+.2f}" for i, value in enumerate(axis_values))
    if len(axes) > 90:
        axes = axes[:87] + "..."

    lines = [
        f"Control UDP -> {linux_ip}:{control_port}",
        f"Video <- {video_url}",
        f"L:{left:.2f} R:{right:.2f} Yaw:{yaw:.2f} Pitch:{pitch:.2f} Active:{active}",
        f"Gamepad axes: {axes}",
        "Drive: controller axes. Turret: a/d. Gun: w/s. space=stop q/Esc=quit",
    ]

    y = 28
    for line in lines:
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 24


def handle_key(key, state):
    if key < 0:
        return

    key = key & 0xFF
    if key == ord("a"):
        state.press("yaw_left")
    elif key == ord("d"):
        state.press("yaw_right")
    elif key == ord("w"):
        state.press("pitch_up")
    elif key == ord("s"):
        state.press("pitch_down")
    elif key == ord(" "):
        state.stop()
    elif key == ord("q") or key == 27:
        state.running = False


def load_pygame():
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit(
            "pygame is required for Bluetooth/controller input. Install it with: "
            "python3 -m pip install pygame"
        ) from exc
    return pygame


def open_joystick(pygame, joystick_index):
    pygame.init()
    pygame.joystick.init()

    count = pygame.joystick.get_count()
    if count <= 0:
        raise SystemExit("No gamepad found. Pair/connect the controller to the PC first.")
    if joystick_index >= count:
        raise SystemExit(f"Joystick index {joystick_index} is out of range. Found {count}.")

    joystick = pygame.joystick.Joystick(joystick_index)
    joystick.init()
    print(f"Connected gamepad: {joystick.get_name()}")
    print(f"Axes: {joystick.get_numaxes()} Buttons: {joystick.get_numbuttons()}")
    return joystick


def list_joysticks(pygame):
    pygame.init()
    pygame.joystick.init()

    count = pygame.joystick.get_count()
    print(f"Found {count} gamepad(s).")
    for index in range(count):
        joystick = pygame.joystick.Joystick(index)
        joystick.init()
        print(
            f"[{index}] {joystick.get_name()} "
            f"axes={joystick.get_numaxes()} buttons={joystick.get_numbuttons()}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side gamepad controller and UDP video receiver for pc_remote_driving_code.py"
    )
    parser.add_argument("--linux-ip", help="Linux/Raspberry Pi IP address")
    parser.add_argument("--control-port", type=int, default=5005, help="Linux UDP control port")
    parser.add_argument("--video-port", type=int, default=8000, help="PC UDP video receive port")
    parser.add_argument(
        "--video-backend",
        choices=("ffmpeg", "opencv"),
        default="ffmpeg",
        help="Video receive backend. ffmpeg is more reliable for raw H.264 UDP.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Incoming video width")
    parser.add_argument("--height", type=int, default=720, help="Incoming video height")
    parser.add_argument("--joystick-index", type=int, default=0, help="pygame joystick index")
    parser.add_argument(
        "--list-gamepads",
        action="store_true",
        help="List gamepads detected by pygame and exit",
    )
    parser.add_argument(
        "--left-axis",
        type=int,
        default=1,
        help="Axis used like driving_code.py ABS_Y for left motor",
    )
    parser.add_argument(
        "--right-axis",
        type=int,
        default=3,
        help="Axis used like driving_code.py ABS_RZ for right motor",
    )
    parser.add_argument("--aim-power", type=float, default=0.8, help="Turret/gun command magnitude")
    return parser.parse_args()


def main():
    args = parse_args()
    pygame = load_pygame()

    if args.list_gamepads:
        list_joysticks(pygame)
        pygame.quit()
        return

    if not args.linux_ip:
        raise SystemExit("--linux-ip is required unless --list-gamepads is used")

    joystick = open_joystick(pygame, args.joystick_index)

    state = GamepadCommandState(
        pygame=pygame,
        joystick=joystick,
        left_axis=args.left_axis,
        right_axis=args.right_axis,
        aim_power=args.aim_power,
    )

    sender = threading.Thread(
        target=send_loop,
        args=(state, args.linux_ip, args.control_port),
        daemon=True,
    )
    sender.start()

    video = open_video_receiver(
        args.video_backend,
        args.video_port,
        args.width,
        args.height,
    )
    print(f"Video receiver: {args.video_backend} <- {video.video_url}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while state.running:
            frame = video.read()

            if frame is None:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    "Waiting for UDP video...",
                    (420, 360),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )

            draw_status(frame, state, args.linux_ip, args.control_port, video.video_url)
            cv2.imshow(WINDOW_NAME, frame)
            handle_key(cv2.waitKey(1), state)

    finally:
        state.running = False
        sender.join(timeout=1.0)
        video.release()
        pygame.quit()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
