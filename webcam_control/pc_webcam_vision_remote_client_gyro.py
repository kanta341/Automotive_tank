import argparse
import json
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
TANK_CONTROL_DIR = PROJECT_DIR / "tank_control"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(TANK_CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(TANK_CONTROL_DIR))

from img_process.scr import AutomotiveImageProcessor, CameraConfig  # noqa: E402
from pc_remote_client import CommandState, handle_key, open_video_receiver, send_loop  # noqa: E402


WINDOW_OVERLAY = "Tank USB Webcam Segmentation + Person Detection"
WINDOW_BEV = "Tank USB Webcam BEV"
MOTION_SAMPLE_SIZE = (160, 90)


@dataclass(frozen=True)
class CameraPose:
    height_mm: float
    pitch_deg: float
    y_axis_angle_deg: float = 0.0


class CameraPoseState:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.focal_mm = args.camera_focal_mm
        self.horizontal_fov_deg = args.camera_horizontal_fov_deg
        self.vertical_fov_deg = args.camera_vertical_fov_deg
        self.base_pitch_deg = args.camera_pitch_deg
        self.stationary_accel_correction_alpha = args.stationary_accel_correction_alpha
        self.pose = CameraPose(args.camera_height_mm, args.camera_pitch_deg, 0.0)
        self.raw_y_axis_angle_deg = 0.0
        self.applied_y_axis_angle_deg = 0.0
        self.accel_y_axis_angle_deg = None
        self.y_axis_angle_offset_deg = 0.0
        self.image_hold_active = False
        self.image_motion_score = 0.0
        self.angle_source = "gyro"

    def update_pitch(self, height_mm, pitch_deg, y_axis_angle_deg=0.0):
        with self.lock:
            self.pose = CameraPose(float(height_mm), float(pitch_deg), float(y_axis_angle_deg))
            self.angle_source = "external"

    def _apply_current_pose_locked(self, height_mm):
        # Positive y-axis gyro angle means the camera points upward.
        # CameraGeometry expects positive pitch to point downward, so invert it for IPM.
        if self.image_hold_active:
            if self.accel_y_axis_angle_deg is None:
                self.angle_source = "hold"
            else:
                alpha = min(max(self.stationary_accel_correction_alpha, 0.0), 1.0)
                error = self.accel_y_axis_angle_deg - self.applied_y_axis_angle_deg
                self.applied_y_axis_angle_deg += alpha * error
                self.angle_source = "gravity"
            self.y_axis_angle_offset_deg = self.applied_y_axis_angle_deg - self.raw_y_axis_angle_deg
        else:
            self.applied_y_axis_angle_deg = self.raw_y_axis_angle_deg + self.y_axis_angle_offset_deg
            self.angle_source = "gyro"

        pitch_deg = self.base_pitch_deg - self.applied_y_axis_angle_deg
        self.pose = CameraPose(float(height_mm), pitch_deg, self.applied_y_axis_angle_deg)

    def update_y_axis_angle(self, height_mm, y_axis_angle_deg, accel_y_axis_angle_deg=None):
        with self.lock:
            self.raw_y_axis_angle_deg = float(y_axis_angle_deg)
            if accel_y_axis_angle_deg is not None:
                self.accel_y_axis_angle_deg = float(accel_y_axis_angle_deg)
            self._apply_current_pose_locked(height_mm)

    def set_image_motion(self, motion_score, hold_active):
        with self.lock:
            was_holding = self.image_hold_active
            self.image_motion_score = float(motion_score)
            self.image_hold_active = bool(hold_active)
            if was_holding and not self.image_hold_active:
                self.y_axis_angle_offset_deg = self.applied_y_axis_angle_deg - self.raw_y_axis_angle_deg
            self._apply_current_pose_locked(self.pose.height_mm)

    def camera_config(self):
        with self.lock:
            pose = self.pose
        return CameraConfig(
            focal_mm=self.focal_mm,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_fov_deg=self.vertical_fov_deg,
            height_mm=pose.height_mm,
            pitch_deg=pose.pitch_deg,
        )

    def snapshot(self):
        with self.lock:
            return {
                "heightMm": self.pose.height_mm,
                "ipmPitchDeg": self.pose.pitch_deg,
                "rawYAxisAngleDeg": self.raw_y_axis_angle_deg,
                "appliedYAxisAngleDeg": self.applied_y_axis_angle_deg,
                "accelYAxisAngleDeg": self.accel_y_axis_angle_deg,
                "angleSource": self.angle_source,
                "imageHoldActive": self.image_hold_active,
                "imageMotionScore": self.image_motion_score,
            }


class VisionWorker:
    def __init__(self, processor, camera_pose_state, input_width, input_height, process_every_seconds):
        self.processor = processor
        self.camera_pose_state = camera_pose_state
        self.input_width = input_width
        self.input_height = input_height
        self.process_every_seconds = process_every_seconds
        self.lock = threading.Lock()
        self.latest_frame = None
        self.overlay_frame = None
        self.bev_frame = None
        self.status = "vision: starting"
        self.running = True
        self.frame_id = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame_bgr):
        if self.input_width > 0 and self.input_height > 0:
            frame_bgr = cv2.resize(frame_bgr, (self.input_width, self.input_height))
        with self.lock:
            self.latest_frame = frame_bgr.copy()

    def snapshot(self):
        with self.lock:
            overlay = None if self.overlay_frame is None else self.overlay_frame.copy()
            bev = None if self.bev_frame is None else self.bev_frame.copy()
            status = self.status
        return overlay, bev, status

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)

    def _take_latest_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            frame = self.latest_frame
            self.latest_frame = None
            return frame

    def _run(self):
        while self.running:
            frame_bgr = self._take_latest_frame()
            if frame_bgr is None:
                time.sleep(0.01)
                continue

            start = time.perf_counter()
            try:
                self.processor.camera_config = self.camera_pose_state.camera_config()
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = self.processor.process_frame(
                    Image.fromarray(frame_rgb),
                    frame_id=self.frame_id,
                    include_arrays=False,
                )
                overlay = cv2.cvtColor(np.array(result["overlay"]), cv2.COLOR_RGB2BGR)
                bev = cv2.cvtColor(np.array(result["bev"]), cv2.COLOR_RGB2BGR)

                timings = result["timings"]
                person_count = len(result["detections"])
                status = (
                    f"vision frame:{self.frame_id} people:{person_count} "
                    f"total:{timings['totalSeconds']:.2f}s "
                    f"seg:{timings['segmentationSeconds']:.2f}s "
                    f"yolo:{timings['yoloByteTrackSeconds']:.2f}s "
                    f"bev:{timings['bevSeconds']:.2f}s"
                )
                self.frame_id += 1

                with self.lock:
                    self.overlay_frame = overlay
                    self.bev_frame = bev
                    self.status = status

            except Exception as exc:
                with self.lock:
                    self.status = f"vision error: {exc}"

            elapsed = time.perf_counter() - start
            remaining = self.process_every_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)


def parse_camera_pose_message(message):
    message = message.strip()
    if not message:
        return None
    if message.startswith("{"):
        payload = json.loads(message)
        height = payload.get("heightMm", payload.get("height_mm"))
        y_axis_angle = payload.get("yAxisAngleDeg", payload.get("y_axis_angle_deg"))
        accel_y_axis_angle = payload.get("accelYAxisAngleDeg", payload.get("accel_y_axis_angle_deg"))
        pitch = payload.get("pitchDeg", payload.get("pitch_deg"))
        if height is None:
            return None
        if y_axis_angle is not None:
            accel_value = None if accel_y_axis_angle is None else float(accel_y_axis_angle)
            return "y_axis_angle", float(height), float(y_axis_angle), accel_value
        if pitch is not None:
            return "pitch", float(height), float(pitch), None
        return None

    parts = [part.strip() for part in message.split(",")]
    if len(parts) < 2:
        return None
    accel_value = float(parts[2]) if len(parts) >= 3 else None
    return "y_axis_angle", float(parts[0]), float(parts[1]), accel_value


def camera_pose_udp_loop(state, port, stop_state):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.2)
    print(
        f"Listening for gyro camera pose updates on UDP port {port}. "
        "Format: height_mm,y_axis_angle_deg or JSON yAxisAngleDeg."
    )
    while stop_state.running:
        try:
            data, _ = sock.recvfrom(512)
        except socket.timeout:
            continue

        try:
            parsed = parse_camera_pose_message(data.decode("utf-8"))
            if parsed is not None:
                kind, height_mm, angle_deg, accel_angle_deg = parsed
                if kind == "y_axis_angle":
                    state.update_y_axis_angle(height_mm, angle_deg, accel_angle_deg)
                else:
                    state.update_pitch(height_mm, angle_deg)
        except Exception as exc:
            print(f"Ignoring malformed camera pose packet: {exc}")

    sock.close()


def make_motion_sample(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, MOTION_SAMPLE_SIZE, interpolation=cv2.INTER_AREA)


def frame_motion_score(previous_sample, current_sample):
    if previous_sample is None or current_sample is None:
        return 999.0
    diff = cv2.absdiff(previous_sample, current_sample)
    return float(np.mean(diff))


def draw_gyro_status(frame, camera_pose_state):
    status = camera_pose_state.snapshot()
    hold_text = "ON" if status["imageHoldActive"] else "OFF"
    hold_color = (0, 190, 255) if status["imageHoldActive"] else (70, 230, 130)
    accel_text = "n/a" if status["accelYAxisAngleDeg"] is None else f"{status['accelYAxisAngleDeg']:+.2f} deg"
    lines = [
        f"gyro raw y: {status['rawYAxisAngleDeg']:+.2f} deg",
        f"gravity y: {accel_text}",
        f"gyro applied y: {status['appliedYAxisAngleDeg']:+.2f} deg",
        f"IPM pitch: {status['ipmPitchDeg']:+.2f} deg",
        f"angle source: {status['angleSource']}",
        f"image hold: {hold_text}  motion: {status['imageMotionScore']:.2f}",
    ]
    x = 12
    y = 26
    for index, line in enumerate(lines):
        color = hold_color if index == 5 else (255, 255, 255)
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 25


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side tank remote controller for Linux USB-webcam video streaming with gyro IPM pitch"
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
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, mps, or cuda")
    parser.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO person confidence threshold")
    parser.add_argument("--camera-focal-mm", type=float, default=3.04)
    parser.add_argument("--camera-horizontal-fov-deg", type=float, default=47.9)
    parser.add_argument("--camera-vertical-fov-deg", type=float, default=28.1)
    parser.add_argument("--camera-height-mm", type=float, default=120.0)
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0)
    parser.add_argument(
        "--camera-pose-udp-port",
        type=int,
        default=5010,
        help="UDP port for live gyro camera pose updates: 'height_mm,y_axis_angle_deg' or JSON.",
    )
    parser.add_argument("--vision-width", type=int, default=640)
    parser.add_argument("--vision-height", type=int, default=360)
    parser.add_argument("--vision-period", type=float, default=0.1)
    parser.add_argument(
        "--gyro-image-hold-motion-threshold",
        type=float,
        default=2.0,
        help="Hold gyro-applied IPM pitch when mean frame difference is below this value.",
    )
    parser.add_argument(
        "--disable-gyro-image-hold",
        action="store_true",
        help="Disable image-stationary hold and always apply incoming gyro y-axis angle.",
    )
    parser.add_argument(
        "--stationary-accel-correction-alpha",
        type=float,
        default=0.08,
        help="0..1 correction factor toward accelerometer gravity angle while the image is stationary.",
    )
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

    video = open_video_receiver(args.video_backend, args.video_port, args.width, args.height)
    print(f"Video receiver: {args.video_backend} <- {video.video_url}")
    print("Loading segmentation, YOLO, ByteTrack, and BEV pipeline...")
    camera_pose_state = CameraPoseState(args)

    processor = AutomotiveImageProcessor(
        camera_config=camera_pose_state.camera_config(),
        device=args.device,
        yolo_conf=args.yolo_conf,
        yolo_classes=[0],
    )
    if args.camera_pose_udp_port > 0:
        threading.Thread(
            target=camera_pose_udp_loop,
            args=(camera_pose_state, args.camera_pose_udp_port, state),
            daemon=True,
        ).start()

    vision = VisionWorker(
        processor=processor,
        camera_pose_state=camera_pose_state,
        input_width=args.vision_width,
        input_height=args.vision_height,
        process_every_seconds=args.vision_period,
    )

    cv2.namedWindow(WINDOW_OVERLAY, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_BEV, cv2.WINDOW_NORMAL)
    previous_motion_sample = None

    try:
        while state.running:
            frame = video.read()

            if frame is None:
                frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    "Waiting for USB webcam UDP video...",
                    (max(20, args.width // 4), max(40, args.height // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                current_motion_sample = make_motion_sample(frame)
                motion_score = frame_motion_score(previous_motion_sample, current_motion_sample)
                hold_active = (
                    previous_motion_sample is not None
                    and not args.disable_gyro_image_hold
                    and motion_score < args.gyro_image_hold_motion_threshold
                )
                camera_pose_state.set_image_motion(motion_score, hold_active)
                previous_motion_sample = current_motion_sample
                vision.submit(frame)

            overlay, bev, _ = vision.snapshot()
            display = overlay if overlay is not None else frame
            draw_gyro_status(display, camera_pose_state)
            cv2.imshow(WINDOW_OVERLAY, display)

            if bev is None:
                bev = np.zeros((560, 420, 3), dtype=np.uint8)
                cv2.putText(
                    bev,
                    "Waiting for BEV...",
                    (80, 280),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow(WINDOW_BEV, bev)
            handle_key(cv2.waitKey(1), state)

    finally:
        state.running = False
        sender.join(timeout=1.0)
        vision.stop()
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
