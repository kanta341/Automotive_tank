import argparse
import socket
import subprocess
import threading
import time

import cv2
import numpy as np


SEND_HZ = 50
KEY_HOLD_SECONDS = 0.25
WINDOW_NAME = "Tank Remote Video"


class CommandState:
    def __init__(self, motor_power):
        self.motor_power = motor_power
        self.lock = threading.Lock()
        self.expires_at = {
            "left_forward": 0.0,
            "right_forward": 0.0,
            "left_backward": 0.0,
            "right_backward": 0.0,
            "both_forward": 0.0,
            "both_backward": 0.0,
        }
        self.running = True

    def press(self, action):
        with self.lock:
            self.expires_at[action] = time.time() + KEY_HOLD_SECONDS

    def stop(self):
        with self.lock:
            for action in self.expires_at:
                self.expires_at[action] = 0.0

    def snapshot(self):
        now = time.time()
        with self.lock:
            left = 0.0
            if self.expires_at["both_forward"] > now:
                left += self.motor_power
            if self.expires_at["both_backward"] > now:
                left -= self.motor_power
            if self.expires_at["left_forward"] > now:
                left += self.motor_power
            if self.expires_at["left_backward"] > now:
                left -= self.motor_power

            right = 0.0
            if self.expires_at["both_forward"] > now:
                right += self.motor_power
            if self.expires_at["both_backward"] > now:
                right -= self.motor_power
            if self.expires_at["right_forward"] > now:
                right += self.motor_power
            if self.expires_at["right_backward"] > now:
                right -= self.motor_power

            yaw = 0.0
            pitch = 0.0

        active = 1 if any(abs(v) > 0.001 for v in (left, right, yaw, pitch)) else 0
        fire = 0
        return left, right, yaw, pitch, fire, active

    def command_snapshot(self):
        left, right, yaw, pitch, fire, active = self.snapshot()
        return -left, -right, yaw, pitch, fire, active


def send_loop(state, linux_ip, control_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / SEND_HZ

    while state.running:
        left, right, yaw, pitch, fire, active = state.command_snapshot()
        message = f"{left:.2f},{right:.2f},{yaw:.2f},{pitch:.2f},{fire},{active}"
        sock.sendto(message.encode("utf-8"), (linux_ip, control_port))
        time.sleep(interval)

    sock.sendto(b"0.00,0.00,0.00,0.00,0,0", (linux_ip, control_port))
    sock.close()


class FfmpegVideoReceiver:
    def __init__(self, video_port, width, height):
        self.width = width
        self.height = height
        self.frame_size = width * height * 3
        self.video_url = f"udp://0.0.0.0:{video_port}?overrun_nonfatal=1&fifo_size=50000000"
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = True
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-i",
                self.video_url,
                "-an",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8,
        )
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def _read_loop(self):
        while self.running and self.process.stdout is not None:
            raw = self.process.stdout.read(self.frame_size)
            if len(raw) != self.frame_size:
                if self.process.poll() is not None:
                    break
                time.sleep(0.01)
                continue

            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                (self.height, self.width, 3)
            )
            with self.lock:
                self.latest_frame = frame.copy()

    def read(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def release(self):
        self.running = False
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()


class OpenCvVideoReceiver:
    def __init__(self, video_port):
        self.video_url = f"udp://0.0.0.0:{video_port}"
        self.cap = cv2.VideoCapture(self.video_url, cv2.CAP_FFMPEG)

    def read(self):
        if not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()


def open_video_receiver(video_backend, video_port, width, height):
    if video_backend == "opencv":
        return OpenCvVideoReceiver(video_port)
    return FfmpegVideoReceiver(video_port, width, height)


def draw_status(frame, state, linux_ip, control_port, video_url):
    left, right, yaw, pitch, fire, active = state.command_snapshot()
    lines = [
        f"Control UDP -> {linux_ip}:{control_port}",
        f"Video <- {video_url}",
        f"L:{left:.2f} R:{right:.2f} Yaw:{yaw:.2f} Pitch:{pitch:.2f} Active:{active}",
        "Keys: w/s=both F/B, d/c=left F/B, a/z=right F/B, space=stop, q=quit",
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
    if key == ord("w"):
        state.press("both_forward")
    elif key == ord("s"):
        state.press("both_backward")
    elif key == ord("d"):
        state.press("left_forward")
    elif key == ord("c"):
        state.press("left_backward")
    elif key == ord("a"):
        state.press("right_forward")
    elif key == ord("z"):
        state.press("right_backward")
    elif key == ord(" "):
        state.stop()
    elif key == ord("q") or key == 27:
        state.running = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side UDP video receiver and remote controller for pc_remote_driving_code.py"
    )
    parser.add_argument("--linux-ip", required=True, help="Linux/Raspberry Pi IP address")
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
    parser.add_argument("--motor-power", type=float, default=1.0, help="Motor command magnitude")
    return parser.parse_args()


def main():
    args = parse_args()
    state = CommandState(motor_power=args.motor_power)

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

            cv2.imshow(WINDOW_NAME, frame)
            handle_key(cv2.waitKey(1), state)

    finally:
        state.running = False
        sender.join(timeout=1.0)
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
