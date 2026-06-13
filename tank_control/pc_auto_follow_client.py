import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pc_remote_client import open_video_receiver
from local_mapping import DifferentialOdometry, LocalOccupancyMapper


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from img_process.scr import AutomotiveImageProcessor, CameraConfig  # noqa: E402


SEND_HZ = 50
KEY_HOLD_SECONDS = 0.25
WINDOW_OVERLAY = "Tank Auto Follow"
WINDOW_BEV = "Tank Auto Follow BEV"
WINDOW_MAP = "Tank Local Map"
OBSTACLE_IGNORE_LABELS = {"person"}


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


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
    def __init__(self, processor, input_width, input_height, process_every_seconds):
        self.processor = processor
        self.input_width = input_width
        self.input_height = input_height
        self.process_every_seconds = process_every_seconds
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_result = None
        self.latest_result_time = None
        self.overlay_frame = None
        self.bev_frame = None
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
        return result, result_time, overlay, bev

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

            try:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = self.processor.process_frame(
                    Image.fromarray(frame_rgb),
                    frame_id=self.frame_id,
                    include_arrays=True,
                )
                overlay = cv2.cvtColor(np.array(result["overlay"]), cv2.COLOR_RGB2BGR)
                bev = cv2.cvtColor(np.array(result["bev"]), cv2.COLOR_RGB2BGR)
                self.frame_id += 1

                with self.lock:
                    self.latest_result = result
                    self.latest_result_time = time.monotonic()
                    self.overlay_frame = overlay
                    self.bev_frame = bev

            except Exception as exc:
                print(f"vision error: {exc}")

            if self.process_every_seconds > 0:
                time.sleep(self.process_every_seconds)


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


def obstacle_scores(bev_objects, distance_mm, corridor_half_width_mm):
    front = []
    left_score = 0.0
    right_score = 0.0
    for obj in bev_objects:
        if obj.get("label") in OBSTACLE_IGNORE_LABELS:
            continue
        ground = obj.get("groundMm")
        if not ground or len(ground) < 2:
            continue
        x, z = float(ground[0]), float(ground[1])
        if z < 0 or z > distance_mm:
            continue
        weight = 1.0 / max(150.0, z)
        if abs(x) <= corridor_half_width_mm:
            front.append(obj)
        if x < 0:
            left_score += weight
        else:
            right_score += weight
    return front, left_score, right_score


def choose_avoidance_turn(bev_objects, args):
    front, left_score, right_score = obstacle_scores(
        bev_objects,
        args.obstacle_distance_mm,
        args.obstacle_corridor_half_width_mm,
    )
    if not front:
        return None
    if left_score <= right_score:
        return -args.avoid_turn_power, args.avoid_turn_power
    return args.avoid_turn_power, -args.avoid_turn_power


def largest_person_detection(detections):
    if not detections:
        return None
    return max(
        detections,
        key=lambda det: max(0.0, det["bbox"][2] - det["bbox"][0]) * max(0.0, det["bbox"][3] - det["bbox"][1]),
    )


def compute_auto_command(result, args):
    avoidance = choose_avoidance_turn(result.get("bevObjects", []), args)
    if avoidance is not None:
        return avoidance

    detection = largest_person_detection(result.get("detections", []))
    if detection is None:
        return args.cruise_speed, args.cruise_speed

    image_width = float(result["imageSize"][0])
    x1, _, x2, _ = detection["bbox"]
    center_x = (x1 + x2) / 2.0
    error = (center_x - image_width / 2.0) / max(1.0, image_width / 2.0)
    turn = clamp(error * args.person_turn_gain, -args.max_follow_turn, args.max_follow_turn)
    left = args.follow_speed + turn
    right = args.follow_speed - turn
    return clamp(left), clamp(right)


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side autonomous person-following tank controller with BEV obstacle avoidance"
    )
    parser.add_argument("--linux-ip", required=True, help="Linux/Raspberry Pi IP address")
    parser.add_argument("--control-port", type=int, default=5005)
    parser.add_argument("--video-port", type=int, default=8000)
    parser.add_argument("--video-backend", choices=("ffmpeg", "opencv"), default="ffmpeg")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--motor-power", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--camera-focal-mm", type=float, default=3.04)
    parser.add_argument("--camera-horizontal-fov-deg", type=float, default=62.2)
    parser.add_argument("--camera-vertical-fov-deg", type=float, default=48.8)
    parser.add_argument("--camera-height-mm", type=float, default=120.0)
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0)
    parser.add_argument("--bev-obstacle-near-keep-mm", type=float, default=350.0)
    parser.add_argument("--bev-obstacle-min-area-px", type=int, default=20)
    parser.add_argument("--vision-width", type=int, default=640)
    parser.add_argument("--vision-height", type=int, default=360)
    parser.add_argument("--vision-period", type=float, default=0.1)
    parser.add_argument("--follow-speed", type=float, default=0.55)
    parser.add_argument("--cruise-speed", type=float, default=0.35)
    parser.add_argument("--person-turn-gain", type=float, default=0.65)
    parser.add_argument("--max-follow-turn", type=float, default=0.45)
    parser.add_argument("--avoid-turn-power", type=float, default=0.45)
    parser.add_argument("--obstacle-distance-mm", type=float, default=900.0)
    parser.add_argument("--obstacle-corridor-half-width-mm", type=float, default=260.0)
    parser.add_argument(
        "--vision-stale-stop-seconds",
        type=float,
        default=2.0,
        help="Stop in auto mode only after vision results have been unavailable for this long. Set 0 to disable.",
    )
    parser.add_argument("--map-size-mm", type=float, default=8000.0)
    parser.add_argument("--map-resolution-mm", type=float, default=40.0)
    parser.add_argument("--wheel-base-mm", type=float, default=170.0)
    parser.add_argument("--max-wheel-speed-mm-s", type=float, default=450.0)
    parser.add_argument("--left-motor-scale", type=float, default=1.0)
    parser.add_argument("--right-motor-scale", type=float, default=1.0)
    parser.add_argument(
        "--motor-ramp-per-s",
        type=float,
        default=2.5,
        help="Estimated motor command ramp rate. Default matches Linux 0.05 per 0.02s.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    state = AutoManualCommandState(motor_power=args.motor_power)
    sender = threading.Thread(target=send_loop, args=(state, args.linux_ip, args.control_port), daemon=True)
    sender.start()

    video = open_video_receiver(args.video_backend, args.video_port, args.width, args.height)
    print(f"Video receiver: {args.video_backend} <- {video.video_url}")
    print("Control mode: auto")
    print("space toggles auto/manual. Manual keys: w/s, d/c, a/z. q or Esc quits.")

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
    vision = VisionWorker(processor, args.vision_width, args.vision_height, args.vision_period)
    odometry = DifferentialOdometry(
        wheel_base_mm=args.wheel_base_mm,
        max_wheel_speed_mm_s=args.max_wheel_speed_mm_s,
        left_scale=args.left_motor_scale,
        right_scale=args.right_motor_scale,
        motor_ramp_per_s=args.motor_ramp_per_s,
    )
    mapper = LocalOccupancyMapper(args.map_size_mm, args.map_resolution_mm)
    last_pose_update = time.monotonic()
    last_mapped_frame_id = None

    cv2.namedWindow(WINDOW_OVERLAY, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_BEV, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_MAP, cv2.WINDOW_NORMAL)

    try:
        while state.running:
            frame = video.read()
            if frame is None:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            else:
                vision.submit(frame)

            result, result_time, overlay, bev = vision.snapshot()
            semantic_left, semantic_right, _, _, _, _, auto_mode = state.semantic_snapshot()
            if auto_mode:
                if result is not None:
                    result_age = time.monotonic() - result_time if result_time is not None else 0.0
                    if args.vision_stale_stop_seconds > 0 and result_age > args.vision_stale_stop_seconds:
                        state.set_auto_command(0.0, 0.0)
                    else:
                        left, right = compute_auto_command(result, args)
                        state.set_auto_command(left, right)
                        semantic_left, semantic_right, _, _, _, _, _ = state.semantic_snapshot()

            now = time.monotonic()
            pose = odometry.update(semantic_left, semantic_right, now - last_pose_update)
            last_pose_update = now

            if result is not None and result.get("frameId") != last_mapped_frame_id:
                mapper.update_from_bev(pose, result)
                last_mapped_frame_id = result.get("frameId")

            cv2.imshow(WINDOW_OVERLAY, overlay if overlay is not None else frame)
            if bev is None:
                bev = np.zeros((560, 420, 3), dtype=np.uint8)
            cv2.imshow(WINDOW_BEV, bev)
            cv2.imshow(WINDOW_MAP, mapper.draw(pose))
            handle_key(cv2.waitKey(1), state)

    finally:
        state.running = False
        sender.join(timeout=1.0)
        vision.stop()
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
