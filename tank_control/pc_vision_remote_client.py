import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pc_remote_client import CommandState, draw_status, handle_key, open_video_receiver, send_loop


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from img_process.scr import AutomotiveImageProcessor, CameraConfig  # noqa: E402


WINDOW_OVERLAY = "Tank Segmentation + Person Detection"
WINDOW_BEV = "Tank BEV"


class VisionWorker:
    def __init__(self, processor, input_width, input_height, process_every_seconds):
        self.processor = processor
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


def draw_vision_status(frame, status):
    cv2.putText(
        frame,
        status,
        (12, frame.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="PC-side tank remote controller with segmentation, person detection, and BEV display"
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
    parser.add_argument("--camera-horizontal-fov-deg", type=float, default=62.2)
    parser.add_argument("--camera-vertical-fov-deg", type=float, default=48.8)
    parser.add_argument("--camera-height-mm", type=float, default=120.0)
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0)
    parser.add_argument(
        "--vision-width",
        type=int,
        default=640,
        help="Width sent to the vision pipeline. Lower is faster.",
    )
    parser.add_argument(
        "--vision-height",
        type=int,
        default=360,
        help="Height sent to the vision pipeline. Lower is faster.",
    )
    parser.add_argument(
        "--vision-period",
        type=float,
        default=0.1,
        help="Minimum seconds between vision pipeline runs.",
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

    video = open_video_receiver(
        args.video_backend,
        args.video_port,
        args.width,
        args.height,
    )
    print(f"Video receiver: {args.video_backend} <- {video.video_url}")
    print("Loading segmentation, YOLO, ByteTrack, and BEV pipeline...")

    processor = AutomotiveImageProcessor(
        camera_config=CameraConfig(
            focal_mm=args.camera_focal_mm,
            horizontal_fov_deg=args.camera_horizontal_fov_deg,
            vertical_fov_deg=args.camera_vertical_fov_deg,
            height_mm=args.camera_height_mm,
            pitch_deg=args.camera_pitch_deg,
        ),
        device=args.device,
        yolo_conf=args.yolo_conf,
        yolo_classes=[0],
    )
    vision = VisionWorker(
        processor=processor,
        input_width=args.vision_width,
        input_height=args.vision_height,
        process_every_seconds=args.vision_period,
    )

    cv2.namedWindow(WINDOW_OVERLAY, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_BEV, cv2.WINDOW_NORMAL)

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
            else:
                vision.submit(frame)

            overlay, bev, vision_status = vision.snapshot()
            display = overlay if overlay is not None else frame
            draw_status(display, state, args.linux_ip, args.control_port, video.video_url)
            draw_vision_status(display, vision_status)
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
