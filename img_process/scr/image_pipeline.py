import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
from ultralytics import YOLO


MODULE_DIR = Path(__file__).resolve().parent
IMG_PROCESS_DIR = MODULE_DIR.parent
MODEL_DIR = IMG_PROCESS_DIR / "model"
NATIVE_DIR = IMG_PROCESS_DIR.parent / "native"
if NATIVE_DIR.exists() and str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))
DEFAULT_SEGFORMER_DIR = MODEL_DIR / "segformer-b0-finetuned-ade-512-512"
DEFAULT_YOLO_MODEL = MODEL_DIR / "yolo11n.pt"
DEFAULT_BYTETRACK_CONFIG = MODEL_DIR / "bytetrack.yaml"

BEV_WIDTH = 420
BEV_HEIGHT = 560
FLOOR_LABEL_NAMES = (
    "floor",
    "sidewalk",
    "road",
    "grass",
    "earth",
    "field",
    "sand",
    "path",
    "stairs",
    "stairway",
    "runway",
    "dirt track",
    "land",
    "step",
    "water",
    "bed",
)
REGION_LABEL_MIN_AREA_RATIO = 0.004
REGION_LABEL_MIN_AREA_PX = 250
REGION_LABEL_LIMIT = 36

try:
    from automotive_tank_native import build_bev_masks as native_build_bev_masks
except ImportError:
    native_build_bev_masks = None


@dataclass(frozen=True)
class CameraConfig:
    focal_mm: float = 3.04
    horizontal_fov_deg: float = 62.2
    vertical_fov_deg: float = 48.8
    height_mm: float = 120.0
    pitch_deg: float = 0.0
    bev_world_width_mm: float = 1600.0
    bev_world_depth_mm: float = 2400.0
    bev_near_mm: float = 0.0
    bev_obstacle_near_keep_mm: float = 350.0
    bev_obstacle_min_area_px: int = 20


class CameraGeometry:
    def __init__(self, config: CameraConfig, image_width: int, image_height: int) -> None:
        self.config = config
        self.image_width = image_width
        self.image_height = image_height
        self.cx = (image_width - 1) / 2.0
        self.cy = (image_height - 1) / 2.0

        hfov = np.deg2rad(config.horizontal_fov_deg)
        vfov = np.deg2rad(config.vertical_fov_deg)
        sensor_width_mm = 2.0 * config.focal_mm * np.tan(hfov / 2.0)
        sensor_height_mm = 2.0 * config.focal_mm * np.tan(vfov / 2.0)
        self.fx = config.focal_mm * image_width / sensor_width_mm
        self.fy = config.focal_mm * image_height / sensor_height_mm

        pitch = np.deg2rad(config.pitch_deg)
        self.pitch_cos = float(np.cos(pitch))
        self.pitch_sin = float(np.sin(pitch))

    def pixels_to_ground(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ray_x = (xs - self.cx) / self.fx
        ray_y = (ys - self.cy) / self.fy
        ray_z = np.ones_like(ray_x, dtype=np.float32)

        world_x = ray_x
        world_y = self.pitch_cos * ray_y + self.pitch_sin * ray_z
        world_z = -self.pitch_sin * ray_y + self.pitch_cos * ray_z

        valid = world_y > 1e-6
        scale = np.divide(
            self.config.height_mm,
            world_y,
            out=np.full_like(world_y, np.nan, dtype=np.float32),
            where=valid,
        )
        ground_x = scale * world_x
        ground_z = scale * world_z
        valid &= ground_z >= self.config.bev_near_mm
        valid &= ground_z <= self.config.bev_near_mm + self.config.bev_world_depth_mm
        valid &= np.abs(ground_x) <= self.config.bev_world_width_mm / 2.0
        return ground_x, ground_z, valid

    def ground_to_pixels(self, ground_x: np.ndarray, ground_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        world_y = np.full_like(ground_x, self.config.height_mm, dtype=np.float32)

        cam_x = ground_x
        cam_y = self.pitch_cos * world_y - self.pitch_sin * ground_z
        cam_z = self.pitch_sin * world_y + self.pitch_cos * ground_z

        valid = cam_z > 1e-6
        image_x = np.divide(
            self.fx * cam_x,
            cam_z,
            out=np.zeros_like(cam_z, dtype=np.float32),
            where=valid,
        ) + self.cx
        image_y = np.divide(
            self.fy * cam_y,
            cam_z,
            out=np.zeros_like(cam_z, dtype=np.float32),
            where=valid,
        ) + self.cy
        valid &= image_x >= 0
        valid &= image_x < self.image_width
        valid &= image_y >= 0
        valid &= image_y < self.image_height
        return image_x, image_y, valid

    def ground_to_bev(self, ground_x: float, ground_z: float) -> tuple[float, float, bool]:
        x_min = -self.config.bev_world_width_mm / 2.0
        x_max = self.config.bev_world_width_mm / 2.0
        z_min = self.config.bev_near_mm
        z_max = self.config.bev_near_mm + self.config.bev_world_depth_mm
        valid = x_min <= ground_x <= x_max and z_min <= ground_z <= z_max
        bev_x = (ground_x - x_min) / (x_max - x_min) * (BEV_WIDTH - 1)
        bev_y = (1.0 - (ground_z - z_min) / (z_max - z_min)) * (BEV_HEIGHT - 1)
        return float(bev_x), float(bev_y), valid


def get_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is False.")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(requested_device)


def synchronize_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_rgb_image(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        if image.shape[2] == 3:
            return Image.fromarray(image.astype(np.uint8)).convert("RGB")
        raise ValueError("Expected a grayscale or RGB ndarray.")
    return Image.open(image).convert("RGB")


def color_for_label(label_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(label_id + 1000)
    color = rng.integers(40, 236, size=3, dtype=np.uint8)
    return int(color[0]), int(color[1]), int(color[2])


def make_color_mask(label_map: np.ndarray) -> Image.Image:
    color_mask = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    for label_id in np.unique(label_map):
        color_mask[label_map == label_id] = color_for_label(int(label_id))
    return Image.fromarray(color_mask, mode="RGB")


def draw_segmentation_region_labels(
    image: Image.Image,
    label_map: np.ndarray,
    id2label: dict[int, str],
) -> Image.Image:
    draw = ImageDraw.Draw(image)
    image_area = label_map.shape[0] * label_map.shape[1]
    min_area = max(REGION_LABEL_MIN_AREA_PX, int(image_area * REGION_LABEL_MIN_AREA_RATIO))
    regions = []

    for label_id in np.unique(label_map):
        mask = label_map == label_id
        component_count, components, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for component_id in range(1, component_count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = centroids[component_id]
            regions.append((area, int(label_id), float(cx), float(cy)))

    for _, label_id, cx, cy in sorted(regions, reverse=True)[:REGION_LABEL_LIMIT]:
        label = id2label.get(label_id, str(label_id))
        text_bbox = draw.textbbox((cx, cy), label)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        x = max(0, min(float(image.width - text_width - 8), cx - text_width / 2))
        y = max(0, min(float(image.height - text_height - 8), cy - text_height / 2))
        fill = color_for_label(label_id)
        draw.rectangle((x - 4, y - 3, x + text_width + 4, y + text_height + 3), fill=(0, 0, 0))
        draw.rectangle((x - 4, y - 3, x + text_width + 4, y + text_height + 3), outline=fill, width=2)
        draw.text((x, y), label, fill=(255, 255, 255))

    return image


def find_label_id(id2label: dict[int, str], label_name: str) -> int | None:
    for label_id, name in id2label.items():
        if name == label_name:
            return label_id
    return None


def find_label_ids(id2label: dict[int, str], label_names: Iterable[str]) -> list[int]:
    label_name_set = set(label_names)
    return [label_id for label_id, name in id2label.items() if name in label_name_set]


def summarize_labels(label_map: np.ndarray, id2label: dict[int, str], limit: int = 8) -> list[dict[str, Any]]:
    total = label_map.size
    label_ids, counts = np.unique(label_map, return_counts=True)
    rows = []
    for label_id, count in sorted(zip(label_ids, counts), key=lambda item: item[1], reverse=True)[:limit]:
        label_id = int(label_id)
        count = int(count)
        rows.append(
            {
                "id": label_id,
                "label": id2label.get(label_id, str(label_id)),
                "pixels": count,
                "ratio": count / total,
            }
        )
    return rows


def contact_objects_from_floor(
    label_map: np.ndarray,
    floor_mask: np.ndarray,
    floor_ids: set[int],
    id2label: dict[int, str],
    camera: CameraGeometry,
) -> list[dict[str, Any]]:
    non_floor = ~np.isin(label_map, list(floor_ids))
    component_count, components, stats, _ = cv2.connectedComponentsWithStats(non_floor.astype(np.uint8), 8)
    objects = []

    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < 80:
            continue

        component_mask = components == component_id
        contact_mask = component_mask[:-1, :] & floor_mask[1:, :]
        ys, xs = np.where(contact_mask)
        if len(xs) < 4:
            continue

        max_y = int(np.max(ys))
        bottom_edge = ys >= max_y - 2
        contact_x = float(np.median(xs[bottom_edge]))
        contact_y = float(max_y + 1)

        ground_x, ground_z, ground_valid = camera.pixels_to_ground(
            np.array([contact_x], dtype=np.float32),
            np.array([contact_y], dtype=np.float32),
        )
        if not bool(ground_valid[0]):
            continue

        bev_x, bev_y, bev_valid = camera.ground_to_bev(float(ground_x[0]), float(ground_z[0]))
        if not bev_valid:
            continue

        labels, counts = np.unique(label_map[component_mask], return_counts=True)
        dominant_label = int(labels[np.argmax(counts)])
        objects.append(
            {
                "labelId": dominant_label,
                "label": id2label.get(dominant_label, str(dominant_label)),
                "imageContact": [contact_x, contact_y],
                "bevPoint": [float(bev_x), float(bev_y)],
                "groundMm": [float(ground_x[0]), float(ground_z[0])],
                "area": area,
            }
        )

    return sorted(objects, key=lambda item: item["bevPoint"][1], reverse=True)[:32]


def build_bev_masks(
    floor_mask: np.ndarray,
    camera: CameraGeometry,
    obstacle_near_keep_mm: float,
    obstacle_min_area_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if native_build_bev_masks is not None:
        try:
            return native_build_bev_masks(
                floor_mask.astype(np.uint8, copy=False),
                BEV_HEIGHT,
                BEV_WIDTH,
                float(camera.fx),
                float(camera.fy),
                float(camera.cx),
                float(camera.cy),
                float(camera.pitch_sin),
                float(camera.pitch_cos),
                float(camera.config.height_mm),
                float(camera.config.bev_world_width_mm),
                float(camera.config.bev_world_depth_mm),
                float(camera.config.bev_near_mm),
                float(obstacle_near_keep_mm),
                int(obstacle_min_area_px),
            )
        except Exception as exc:
            print(f"native build_bev_masks failed, falling back to Python: {exc}")

    bev_y, bev_x = np.indices((BEV_HEIGHT, BEV_WIDTH), dtype=np.float32)
    x_min = -camera.config.bev_world_width_mm / 2.0
    z_min = camera.config.bev_near_mm
    ground_x = x_min + (bev_x / (BEV_WIDTH - 1)) * camera.config.bev_world_width_mm
    ground_z = z_min + (1.0 - bev_y / (BEV_HEIGHT - 1)) * camera.config.bev_world_depth_mm

    image_x, image_y, observed = camera.ground_to_pixels(ground_x, ground_z)
    sample_x = np.rint(np.where(observed, image_x, 0)).astype(np.int32)
    sample_y = np.rint(np.where(observed, image_y, 0)).astype(np.int32)
    sample_x = np.clip(sample_x, 0, camera.image_width - 1)
    sample_y = np.clip(sample_y, 0, camera.image_height - 1)

    traversable = observed & floor_mask[sample_y, sample_x]
    obstacle_candidate = observed & ~floor_mask[sample_y, sample_x]
    obstacle = np.zeros_like(obstacle_candidate, dtype=bool)

    component_count, components, stats, _ = cv2.connectedComponentsWithStats(obstacle_candidate.astype(np.uint8), 8)
    for component_id in range(1, component_count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area < obstacle_min_area_px:
            continue

        component_mask = components == component_id
        nearest_z = float(np.min(ground_z[component_mask]))
        near_mask = component_mask & (ground_z <= nearest_z + obstacle_near_keep_mm)
        far_mask = component_mask & ~near_mask
        obstacle |= near_mask
        traversable |= far_mask

    return traversable, obstacle, observed


def draw_bev(
    traversable_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    camera: CameraGeometry,
    contact_objects: list[dict[str, Any]],
) -> Image.Image:
    canvas = np.zeros((BEV_HEIGHT, BEV_WIDTH, 3), dtype=np.uint8)
    canvas[:, :] = (17, 19, 21)

    for y in range(0, BEV_HEIGHT, 56):
        cv2.line(canvas, (0, y), (BEV_WIDTH, y), (42, 49, 54), 1)
    for x in range(0, BEV_WIDTH, 42):
        cv2.line(canvas, (x, 0), (x, BEV_HEIGHT), (42, 49, 54), 1)

    canvas[traversable_mask] = (45, 132, 94)
    canvas[obstacle_mask] = (132, 58, 54)

    image = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.polygon(
        [
            (BEV_WIDTH / 2, BEV_HEIGHT - 8),
            (BEV_WIDTH / 2 - 16, BEV_HEIGHT - 34),
            (BEV_WIDTH / 2 + 16, BEV_HEIGHT - 34),
        ],
        fill=(66, 198, 165),
    )

    for obj in contact_objects:
        x, y = obj["bevPoint"]
        color = color_for_label(obj["labelId"])
        radius = 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0), width=2)
    return image


def draw_detection_boxes(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 120), width=3)
    return image


class AutomotiveImageProcessor:
    def __init__(
        self,
        segformer_dir: Path = DEFAULT_SEGFORMER_DIR,
        yolo_model: Path = DEFAULT_YOLO_MODEL,
        bytetrack_config: Path = DEFAULT_BYTETRACK_CONFIG,
        camera_config: CameraConfig | None = None,
        device: str = "auto",
        yolo_conf: float = 0.25,
        yolo_classes: list[int] | None = None,
        warmup: bool = True,
    ) -> None:
        self.segformer_dir = Path(segformer_dir)
        self.yolo_model = Path(yolo_model)
        self.bytetrack_config = Path(bytetrack_config)
        self.camera_config = camera_config or CameraConfig()
        self.device = get_device(device)
        self.yolo_conf = yolo_conf
        self.yolo_classes = yolo_classes

        self.processor = SegformerImageProcessor.from_pretrained(self.segformer_dir, local_files_only=True)
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(self.segformer_dir, local_files_only=True)
        self.segformer.to(self.device)
        self.segformer.eval()
        self.id2label = {int(k): v for k, v in self.segformer.config.id2label.items()}
        self.yolo = YOLO(str(self.yolo_model))

        if warmup:
            self.process_frame(Image.new("RGB", (640, 360), color=(0, 0, 0)), include_arrays=False)
            self.process_frame(Image.new("RGB", (640, 360), color=(0, 0, 0)), include_arrays=False)

    def segment_image(self, image: Image.Image) -> tuple[np.ndarray, list[dict[str, Any]], float]:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        synchronize_device(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.segformer(**inputs).logits
            label_map_tensor = logits.argmax(dim=1)[0]
        synchronize_device(self.device)
        inference_seconds = time.perf_counter() - start

        label_map = label_map_tensor.cpu().numpy().astype(np.uint8)
        label_map = np.array(
            Image.fromarray(label_map, mode="L").resize(image.size, resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        return label_map, summarize_labels(label_map, self.id2label), inference_seconds

    def track_objects(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
        start = time.perf_counter()
        results = self.yolo.track(
            source=np.array(image),
            persist=True,
            tracker=str(self.bytetrack_config),
            conf=self.yolo_conf,
            classes=self.yolo_classes,
            imgsz=640,
            device=self.device.type,
            verbose=False,
        )
        seconds = time.perf_counter() - start
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], seconds

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(xyxy))
        classes = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros(len(xyxy), dtype=int)
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        detections = []
        for bbox, confidence, class_id, track_id in zip(xyxy, conf, classes, track_ids):
            x1, y1, x2, y2 = [float(value) for value in bbox]
            detections.append(
                {
                    "targetId": None if track_id is None else int(track_id),
                    "classId": int(class_id),
                    "className": self.yolo.names.get(int(class_id), str(class_id)),
                    "confidence": float(confidence),
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections, seconds

    def build_bev(
        self,
        label_map: np.ndarray,
    ) -> tuple[Image.Image, list[dict[str, Any]], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
        start = time.perf_counter()
        camera = CameraGeometry(self.camera_config, label_map.shape[1], label_map.shape[0])
        floor_ids = set(find_label_ids(self.id2label, FLOOR_LABEL_NAMES))
        if not floor_ids:
            floor_mask = np.zeros_like(label_map, dtype=bool)
            traversable_mask, obstacle_mask, observed_mask = build_bev_masks(
                floor_mask,
                camera,
                self.camera_config.bev_obstacle_near_keep_mm,
                self.camera_config.bev_obstacle_min_area_px,
            )
            return (
                draw_bev(traversable_mask, obstacle_mask, camera, []),
                [],
                {"floorAvailable": False},
                traversable_mask,
                obstacle_mask,
                observed_mask,
                time.perf_counter() - start,
            )

        floor_mask = np.isin(label_map, list(floor_ids))
        traversable_mask, obstacle_mask, observed_mask = build_bev_masks(
            floor_mask,
            camera,
            self.camera_config.bev_obstacle_near_keep_mm,
            self.camera_config.bev_obstacle_min_area_px,
        )
        bev_objects = contact_objects_from_floor(label_map, floor_mask, floor_ids, self.id2label, camera)
        meta = {
            "floorAvailable": True,
            "floorLabels": [self.id2label.get(label_id, str(label_id)) for label_id in sorted(floor_ids)],
            "camera": {
                "focalMm": self.camera_config.focal_mm,
                "horizontalFovDeg": self.camera_config.horizontal_fov_deg,
                "verticalFovDeg": self.camera_config.vertical_fov_deg,
                "heightMm": self.camera_config.height_mm,
                "pitchDeg": self.camera_config.pitch_deg,
                "fxPx": camera.fx,
                "fyPx": camera.fy,
                "cxPx": camera.cx,
                "cyPx": camera.cy,
            },
            "bev": {
                "widthMm": self.camera_config.bev_world_width_mm,
                "depthMm": self.camera_config.bev_world_depth_mm,
                "nearMm": self.camera_config.bev_near_mm,
                "obstacleNearKeepMm": self.camera_config.bev_obstacle_near_keep_mm,
                "obstacleMinAreaPx": self.camera_config.bev_obstacle_min_area_px,
            },
        }
        return (
            draw_bev(traversable_mask, obstacle_mask, camera, bev_objects),
            bev_objects,
            meta,
            traversable_mask,
            obstacle_mask,
            observed_mask,
            time.perf_counter() - start,
        )

    def process_frame(
        self,
        image: Image.Image | np.ndarray | str | Path,
        frame_id: int | None = None,
        include_arrays: bool = True,
    ) -> dict[str, Any]:
        total_start = time.perf_counter()
        rgb_image = load_rgb_image(image)

        label_map, label_summary, seg_seconds = self.segment_image(rgb_image)
        mask = make_color_mask(label_map)
        overlay = Image.blend(rgb_image, mask, alpha=0.55)
        overlay = draw_segmentation_region_labels(overlay, label_map, self.id2label)

        (
            bev_image,
            bev_objects,
            bev_meta,
            bev_traversable_mask,
            bev_obstacle_mask,
            bev_observed_mask,
            bev_seconds,
        ) = self.build_bev(label_map)
        detections, yolo_seconds = self.track_objects(rgb_image)
        overlay = draw_detection_boxes(overlay, detections)

        result = {
            "frameId": frame_id,
            "imageSize": rgb_image.size,
            "overlay": overlay,
            "bev": bev_image,
            "labels": label_summary,
            "detections": detections,
            "bevObjects": bev_objects,
            "bevMeta": bev_meta,
            "timings": {
                "segmentationSeconds": seg_seconds,
                "bevSeconds": bev_seconds,
                "yoloByteTrackSeconds": yolo_seconds,
                "totalSeconds": time.perf_counter() - total_start,
            },
        }
        if include_arrays:
            result["labelMap"] = label_map
            result["bevTraversableMask"] = bev_traversable_mask
            result["bevObstacleMask"] = bev_obstacle_mask
            result["bevObservedMask"] = bev_observed_mask
        return result

    def process_sequence(
        self,
        image_paths: Iterable[str | Path],
        output_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        output_path = Path(output_dir) if output_dir is not None else None
        if output_path is not None:
            output_path.mkdir(parents=True, exist_ok=True)

        results = []
        for frame_id, image_path in enumerate(image_paths):
            result = self.process_frame(image_path, frame_id=frame_id, include_arrays=False)
            if output_path is not None:
                stem = Path(image_path).stem
                result["overlay"].save(output_path / f"{frame_id:06d}_{stem}_overlay.jpg", quality=86)
                result["bev"].save(output_path / f"{frame_id:06d}_{stem}_bev.jpg", quality=86)
                metadata = serializable_result(result)
                (output_path / f"{frame_id:06d}_{stem}.json").write_text(
                    json.dumps(metadata, indent=2),
                    encoding="utf-8",
                )
            results.append(result)
        return results


def serializable_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if key not in {"overlay", "bev", "labelMap", "bevTraversableMask", "bevObstacleMask", "bevObservedMask"}
    }
