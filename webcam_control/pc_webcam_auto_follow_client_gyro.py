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
from pc_remote_client import KEY_HOLD_SECONDS, SEND_HZ, open_video_receiver  # noqa: E402
from auto_follow_controller import ControllerConfig, PathTrackingController  # noqa: E402
from auto_follow_planner import BEVLatticePlanner, PlannerConfig, draw_planning_overlay  # noqa: E402


WINDOW_OVERLAY = "Tank USB Webcam Auto Follow"
WINDOW_BEV = "Tank USB Webcam Auto Follow BEV"
MOTION_SAMPLE_SIZE = (160, 90)


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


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
        self.bev_obstacle_near_keep_mm = args.bev_obstacle_near_keep_mm
        self.bev_obstacle_min_area_px = args.bev_obstacle_min_area_px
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
            bev_obstacle_near_keep_mm=self.bev_obstacle_near_keep_mm,
            bev_obstacle_min_area_px=self.bev_obstacle_min_area_px,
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


class AutoManualCommandState:
    def __init__(self, motor_power):
        self.motor_power = motor_power
        self.lock = threading.Lock()
        self.auto_mode = True
        self.auto_left = 0.0
        self.auto_right = 0.0
        self.expires_at = {
            "left_forward": 0.0,
            "right_forward": 0.0,
            "left_backward": 0.0,
            "right_backward": 0.0,
            "both_forward": 0.0,
            "both_backward": 0.0,
        }
        self.running = True

    def toggle_mode(self):
        with self.lock:
            self.auto_mode = not self.auto_mode
            for action in self.expires_at:
                self.expires_at[action] = 0.0
            self.auto_left = 0.0
            self.auto_right = 0.0
            mode = "auto" if self.auto_mode else "manual"
        print(f"Control mode: {mode}")

    def press(self, action):
        with self.lock:
            if not self.auto_mode:
                self.expires_at[action] = time.time() + KEY_HOLD_SECONDS

    def set_auto_command(self, left, right):
        with self.lock:
            self.auto_left = clamp(left)
            self.auto_right = clamp(right)

    def stop(self):
        with self.lock:
            for action in self.expires_at:
                self.expires_at[action] = 0.0
            self.auto_left = 0.0
            self.auto_right = 0.0

    def semantic_snapshot(self):
        now = time.time()
        with self.lock:
            if self.auto_mode:
                left = self.auto_left
                right = self.auto_right
            else:
                left = 0.0
                right = 0.0
                if self.expires_at["both_forward"] > now:
                    left += self.motor_power
                    right += self.motor_power
                if self.expires_at["both_backward"] > now:
                    left -= self.motor_power
                    right -= self.motor_power
                if self.expires_at["left_forward"] > now:
                    left += self.motor_power
                if self.expires_at["left_backward"] > now:
                    left -= self.motor_power
                if self.expires_at["right_forward"] > now:
                    right += self.motor_power
                if self.expires_at["right_backward"] > now:
                    right -= self.motor_power
            auto_mode = self.auto_mode

        yaw = 0.0
        pitch = 0.0
        fire = 0
        active = 1 if any(abs(v) > 0.001 for v in (left, right, yaw, pitch)) else 0
        return clamp(left), clamp(right), yaw, pitch, fire, active, auto_mode

    def command_snapshot(self):
        left, right, yaw, pitch, fire, active, auto_mode = self.semantic_snapshot()
        return -left, -right, yaw, pitch, fire, active, auto_mode


class VisionWorker:
    def __init__(self, processor, camera_pose_state, input_width, input_height, process_every_seconds):
        self.processor = processor
        self.camera_pose_state = camera_pose_state
        self.input_width = input_width
        self.input_height = input_height
        self.process_every_seconds = process_every_seconds
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_result = None
        self.latest_result_time = None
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
            result = self.latest_result
            result_time = self.latest_result_time
            overlay = None if self.overlay_frame is None else self.overlay_frame.copy()
            bev = None if self.bev_frame is None else self.bev_frame.copy()
            status = self.status
        return result, result_time, overlay, bev, status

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
                    include_arrays=True,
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
                    self.latest_result = result
                    self.latest_result_time = time.monotonic()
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


def send_loop(state, linux_ip, control_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / SEND_HZ

    while state.running:
        left, right, yaw, pitch, fire, active, _ = state.command_snapshot()
        message = f"{left:.2f},{right:.2f},{yaw:.2f},{pitch:.2f},{fire},{active}"
        sock.sendto(message.encode("utf-8"), (linux_ip, control_port))
        time.sleep(interval)

    sock.sendto(b"0.00,0.00,0.00,0.00,0,0", (linux_ip, control_port))
    sock.close()


def handle_key(key, state):
    if key < 0:
        return
    key = key & 0xFF
    if key == ord(" "):
        state.toggle_mode()
    elif key == ord("q") or key == 27:
        state.running = False
    elif key == ord("w"):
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


def draw_auto_status(frame, state, auto_label):
    left, right, _, _, _, _, auto_mode = state.semantic_snapshot()
    mode = "AUTO" if auto_mode else "MANUAL"
    text = f"{mode} {auto_label} L:{left:+.2f} R:{right:+.2f}"
    cv2.putText(frame, text, (12, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side USB-webcam autonomous person-following tank controller with gyro IPM pitch"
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
    parser.add_argument("--bev-obstacle-near-keep-mm", type=float, default=350.0)
    parser.add_argument("--bev-obstacle-min-area-px", type=int, default=20)
    parser.add_argument(
        "--camera-pose-udp-port",
        type=int,
        default=5010,
        help="UDP port for live gyro camera pose updates: 'height_mm,y_axis_angle_deg' or JSON.",
    )
    parser.add_argument("--vision-width", type=int, default=640)
    parser.add_argument("--vision-height", type=int, default=360)
    parser.add_argument("--vision-period", type=float, default=0.1)

    # Planning: BEV occupancy-grid local trajectory rollout.
    parser.add_argument("--planner-horizon-mm", type=float, default=1500.0)
    parser.add_argument("--planner-near-mm", type=float, default=80.0)
    parser.add_argument("--planner-sample-count", type=int, default=36)
    parser.add_argument("--planner-candidate-count", type=int, default=17)
    parser.add_argument("--planner-max-curvature", type=float, default=0.00075)
    parser.add_argument("--vehicle-half-width-mm", type=float, default=135.0)
    parser.add_argument("--safety-margin-mm", type=float, default=90.0)
    parser.add_argument("--planner-target-z-mm", type=float, default=1250.0)
    parser.add_argument("--person-lateral-gain-mm", type=float, default=650.0)
    parser.add_argument("--front-corridor-half-width-mm", type=float, default=260.0)
    parser.add_argument("--side-region-outer-width-mm", type=float, default=760.0)
    parser.add_argument("--front-obstacle-ratio", type=float, default=0.025)
    parser.add_argument("--planner-obstacle-weight", type=float, default=8.0)
    parser.add_argument("--planner-clearance-weight", type=float, default=5.0)
    parser.add_argument("--planner-target-weight", type=float, default=3.2)
    parser.add_argument("--planner-unknown-weight", type=float, default=1.0)
    parser.add_argument("--planner-traversable-weight", type=float, default=1.2)
    parser.add_argument("--planner-curvature-weight", type=float, default=0.7)
    parser.add_argument("--planner-progress-weight", type=float, default=0.9)
    parser.add_argument("--planner-smoothness-weight", type=float, default=0.25)
    parser.add_argument("--planner-min-clearance-mm", type=float, default=180.0)

    # Control: path tracking to differential motor commands.
    parser.add_argument("--follow-speed", type=float, default=0.45)
    parser.add_argument("--cruise-speed", type=float, default=0.30)
    parser.add_argument("--controller-min-speed", type=float, default=0.18)
    parser.add_argument("--controller-turn-gain", type=float, default=0.85)
    parser.add_argument("--controller-max-turn", type=float, default=0.42)
    parser.add_argument("--controller-lookahead-mm", type=float, default=650.0)
    parser.add_argument("--blocked-speed-scale", type=float, default=0.55)
    parser.add_argument(
        "--vision-stale-stop-seconds",
        type=float,
        default=2.0,
        help="Stop in auto mode after vision results are stale for this long. Set 0 to keep last command.",
    )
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
    state = AutoManualCommandState(motor_power=args.motor_power)

    sender = threading.Thread(
        target=send_loop,
        args=(state, args.linux_ip, args.control_port),
        daemon=True,
    )
    sender.start()

    video = open_video_receiver(args.video_backend, args.video_port, args.width, args.height)
    print(f"Video receiver: {args.video_backend} <- {video.video_url}")
    print("Loading segmentation, YOLO, ByteTrack, BEV, and auto-follow pipeline...")
    print("Control mode: auto")
    print("space toggles auto/manual. Manual keys: w/s, d/c, a/z. q or Esc quits.")
    camera_pose_state = CameraPoseState(args)

    processor = AutomotiveImageProcessor(
        camera_config=CameraConfig(
            focal_mm=args.camera_focal_mm,
            horizontal_fov_deg=args.camera_horizontal_fov_deg,
            vertical_fov_deg=args.camera_vertical_fov_deg,
            height_mm=args.camera_height_mm,
            pitch_deg=args.camera_pitch_deg,
            bev_obstacle_near_keep_mm=args.bev_obstacle_near_keep_mm,
            bev_obstacle_min_area_px=args.bev_obstacle_min_area_px,
        ),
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
    planner = BEVLatticePlanner(
        PlannerConfig(
            horizon_mm=args.planner_horizon_mm,
            near_mm=args.planner_near_mm,
            sample_count=args.planner_sample_count,
            candidate_count=args.planner_candidate_count,
            max_curvature=args.planner_max_curvature,
            vehicle_half_width_mm=args.vehicle_half_width_mm,
            safety_margin_mm=args.safety_margin_mm,
            target_z_mm=args.planner_target_z_mm,
            person_lateral_gain_mm=args.person_lateral_gain_mm,
            front_corridor_half_width_mm=args.front_corridor_half_width_mm,
            side_region_outer_width_mm=args.side_region_outer_width_mm,
            front_obstacle_ratio=args.front_obstacle_ratio,
            obstacle_weight=args.planner_obstacle_weight,
            clearance_weight=args.planner_clearance_weight,
            target_weight=args.planner_target_weight,
            unknown_weight=args.planner_unknown_weight,
            traversable_weight=args.planner_traversable_weight,
            curvature_weight=args.planner_curvature_weight,
            progress_weight=args.planner_progress_weight,
            smoothness_weight=args.planner_smoothness_weight,
            min_clearance_mm=args.planner_min_clearance_mm,
        )
    )
    controller = PathTrackingController(
        ControllerConfig(
            follow_speed=args.follow_speed,
            cruise_speed=args.cruise_speed,
            min_speed=args.controller_min_speed,
            turn_gain=args.controller_turn_gain,
            max_turn=args.controller_max_turn,
            lookahead_mm=args.controller_lookahead_mm,
            blocked_speed_scale=args.blocked_speed_scale,
        )
    )

    cv2.namedWindow(WINDOW_OVERLAY, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_BEV, cv2.WINDOW_NORMAL)
    previous_motion_sample = None
    last_plan = None
    auto_label = "starting"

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

            result, result_time, overlay, bev, _ = vision.snapshot()
            _, _, _, _, _, _, auto_mode = state.semantic_snapshot()
            if auto_mode:
                if result is None:
                    auto_label = "waiting-vision"
                    if args.vision_stale_stop_seconds > 0:
                        state.set_auto_command(0.0, 0.0)
                else:
                    result_age = time.monotonic() - result_time if result_time is not None else 0.0
                    if args.vision_stale_stop_seconds > 0 and result_age > args.vision_stale_stop_seconds:
                        state.set_auto_command(0.0, 0.0)
                        auto_label = "vision-stale"
                    else:
                        last_plan = planner.plan(result)
                        command = controller.compute(last_plan)
                        state.set_auto_command(command.left, command.right)
                        auto_label = command.label
            elif result is not None:
                last_plan = planner.plan(result)
                auto_label = "manual"

            display = overlay if overlay is not None else frame
            draw_gyro_status(display, camera_pose_state)
            draw_auto_status(display, state, auto_label)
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
            cv2.imshow(WINDOW_BEV, draw_planning_overlay(bev, last_plan))
            handle_key(cv2.waitKey(1), state)

    finally:
        state.running = False
        sender.join(timeout=1.0)
        vision.stop()
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
