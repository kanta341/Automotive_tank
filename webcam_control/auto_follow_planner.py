from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


NATIVE_DIR = Path(__file__).resolve().parents[1] / "native"
if NATIVE_DIR.exists() and str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

try:
    from automotive_tank_native import rollout_candidates as native_rollout_candidates
except ImportError:
    native_rollout_candidates = None


FRONT_REGION_COLOR = (0, 215, 255)
LEFT_REGION_COLOR = (255, 140, 70)
RIGHT_REGION_COLOR = (80, 170, 255)
SELECTED_PATH_COLOR = (90, 255, 90)
CANDIDATE_PATH_COLOR = (110, 110, 110)
TARGET_COLOR = (0, 255, 255)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class PlannerConfig:
    horizon_mm: float = 1500.0
    near_mm: float = 80.0
    sample_count: int = 36
    candidate_count: int = 17
    max_curvature: float = 0.00075
    vehicle_half_width_mm: float = 135.0
    safety_margin_mm: float = 90.0
    target_z_mm: float = 1250.0
    person_lateral_gain_mm: float = 650.0
    cruise_target_x_mm: float = 0.0
    front_corridor_half_width_mm: float = 260.0
    side_region_outer_width_mm: float = 760.0
    front_obstacle_ratio: float = 0.025
    obstacle_weight: float = 8.0
    clearance_weight: float = 5.0
    target_weight: float = 3.2
    unknown_weight: float = 1.0
    traversable_weight: float = 1.2
    curvature_weight: float = 0.7
    progress_weight: float = 0.9
    smoothness_weight: float = 0.25
    min_clearance_mm: float = 180.0


@dataclass
class CandidatePath:
    index: int
    curvature: float
    points_mm: np.ndarray
    points_px: list[tuple[int, int]]
    cost: float
    blocked: bool
    obstacle_ratio: float
    unknown_ratio: float
    traversable_ratio: float
    min_clearance_mm: float


@dataclass
class PlanningResult:
    mode: str
    target_x_mm: float
    target_z_mm: float
    target_px: tuple[int, int] | None
    selected: CandidatePath | None
    candidates: list[CandidatePath]
    regions: dict[str, np.ndarray | None]
    scores: dict[str, float]
    person_detection: dict[str, Any] | None

    @property
    def path_points_mm(self) -> np.ndarray:
        if self.selected is None:
            return np.empty((0, 2), dtype=np.float32)
        return self.selected.points_mm


class BEVLatticePlanner:
    """Local planner using BEV occupancy and constant-curvature trajectory rollout."""

    def __init__(self, config: PlannerConfig):
        self.config = config

    def plan(self, result: dict[str, Any] | None) -> PlanningResult:
        if result is None:
            return self._empty_plan("no-vision")

        obstacle_mask = result.get("bevObstacleMask")
        observed_mask = result.get("bevObservedMask")
        traversable_mask = result.get("bevTraversableMask")
        meta = result.get("bevMeta", {}).get("bev", {})
        if obstacle_mask is None or not meta:
            return self._empty_plan("no-bev")

        obstacle_mask = obstacle_mask.astype(bool)
        observed_mask = self._bool_or_default(observed_mask, obstacle_mask.shape, True)
        traversable_mask = self._bool_or_default(traversable_mask, obstacle_mask.shape, False)

        person = largest_person_detection(result.get("detections", []))
        target_x, target_z, mode = self._target_from_detection(result, person)
        regions = self._decision_regions(obstacle_mask.shape, meta)
        scores = self._region_scores(obstacle_mask, observed_mask, regions)
        candidates = self._rollout_candidates(
            obstacle_mask=obstacle_mask,
            observed_mask=observed_mask,
            traversable_mask=traversable_mask,
            meta=meta,
            target_x_mm=target_x,
            target_z_mm=target_z,
        )
        selected = min(candidates, key=lambda item: item.cost, default=None)
        if selected is None:
            mode = "no-candidate"
        elif selected.blocked:
            mode = f"{mode}:blocked"

        target_px, _ = self._points_to_px(
            np.array([[target_x, target_z]], dtype=np.float32),
            obstacle_mask.shape,
            meta,
        )
        return PlanningResult(
            mode=mode,
            target_x_mm=target_x,
            target_z_mm=target_z,
            target_px=target_px[0] if target_px else None,
            selected=selected,
            candidates=candidates,
            regions=regions,
            scores=scores,
            person_detection=person,
        )

    def _empty_plan(self, mode: str) -> PlanningResult:
        return PlanningResult(
            mode=mode,
            target_x_mm=0.0,
            target_z_mm=self.config.target_z_mm,
            target_px=None,
            selected=None,
            candidates=[],
            regions={"front": None, "left": None, "right": None},
            scores={"front": 0.0, "left": 0.0, "right": 0.0},
            person_detection=None,
        )

    @staticmethod
    def _bool_or_default(mask: Any, shape: tuple[int, int], default: bool) -> np.ndarray:
        if mask is None:
            return np.full(shape, default, dtype=bool)
        return mask.astype(bool)

    def _target_from_detection(
        self, result: dict[str, Any], person: dict[str, Any] | None
    ) -> tuple[float, float, str]:
        if person is None:
            return self.config.cruise_target_x_mm, self.config.target_z_mm, "cruise"

        image_width = max(1.0, float(result.get("imageSize", [1, 1])[0]))
        x1, _, x2, _ = person["bbox"]
        center_x = (float(x1) + float(x2)) * 0.5
        normalized_error = (center_x - image_width * 0.5) / (image_width * 0.5)
        target_x = clamp(
            normalized_error * self.config.person_lateral_gain_mm,
            -self.config.side_region_outer_width_mm,
            self.config.side_region_outer_width_mm,
        )
        return target_x, self.config.target_z_mm, "follow"

    def _rollout_candidates(
        self,
        obstacle_mask: np.ndarray,
        observed_mask: np.ndarray,
        traversable_mask: np.ndarray,
        meta: dict[str, Any],
        target_x_mm: float,
        target_z_mm: float,
    ) -> list[CandidatePath]:
        if native_rollout_candidates is not None:
            try:
                native_rows = native_rollout_candidates(
                    obstacle_mask.astype(np.uint8, copy=False),
                    observed_mask.astype(np.uint8, copy=False),
                    traversable_mask.astype(np.uint8, copy=False),
                    float(meta.get("widthMm", 1600.0)),
                    float(meta.get("depthMm", 2400.0)),
                    float(meta.get("nearMm", 0.0)),
                    float(target_x_mm),
                    float(target_z_mm),
                    float(self.config.horizon_mm),
                    float(self.config.near_mm),
                    int(self.config.sample_count),
                    int(self.config.candidate_count),
                    float(self.config.max_curvature),
                    float(self.config.vehicle_half_width_mm),
                    float(self.config.safety_margin_mm),
                    float(self.config.side_region_outer_width_mm),
                    float(self.config.obstacle_weight),
                    float(self.config.clearance_weight),
                    float(self.config.target_weight),
                    float(self.config.unknown_weight),
                    float(self.config.traversable_weight),
                    float(self.config.curvature_weight),
                    float(self.config.progress_weight),
                    float(self.config.smoothness_weight),
                    float(self.config.min_clearance_mm),
                )
                return [
                    CandidatePath(
                        index=int(row["index"]),
                        curvature=float(row["curvature"]),
                        points_mm=np.asarray(row["points_mm"], dtype=np.float32),
                        points_px=[
                            (int(point[0]), int(point[1]))
                            for point in np.asarray(row["points_px"], dtype=np.int32)
                        ],
                        cost=float(row["cost"]),
                        blocked=bool(row["blocked"]),
                        obstacle_ratio=float(row["obstacle_ratio"]),
                        unknown_ratio=float(row["unknown_ratio"]),
                        traversable_ratio=float(row["traversable_ratio"]),
                        min_clearance_mm=float(row["min_clearance_mm"]),
                    )
                    for row in native_rows
                ]
            except Exception as exc:
                print(f"native rollout_candidates failed, falling back to Python: {exc}")

        curvatures = np.linspace(
            -self.config.max_curvature,
            self.config.max_curvature,
            max(3, self.config.candidate_count),
            dtype=np.float32,
        )
        obstacle_for_vehicle = self._inflate_obstacles(obstacle_mask, meta)
        free_for_distance = (~obstacle_for_vehicle).astype(np.uint8)
        distance_px = cv2.distanceTransform(free_for_distance, cv2.DIST_L2, 3)
        mm_per_px = self._average_mm_per_px(obstacle_mask.shape, meta)
        candidates: list[CandidatePath] = []

        z_values = np.linspace(
            self.config.near_mm,
            self.config.horizon_mm,
            max(4, self.config.sample_count),
            dtype=np.float32,
        )
        for index, curvature in enumerate(curvatures):
            x_values = 0.5 * float(curvature) * np.square(z_values)
            points_mm = np.column_stack([x_values, z_values]).astype(np.float32)
            points_px, valid = self._points_to_px(points_mm, obstacle_mask.shape, meta)
            if not points_px:
                continue

            px_y = np.array([point[1] for point in points_px], dtype=np.int32)
            px_x = np.array([point[0] for point in points_px], dtype=np.int32)
            blocked_samples = obstacle_for_vehicle[px_y, px_x]
            observed_samples = observed_mask[px_y, px_x]
            traversable_samples = traversable_mask[px_y, px_x]
            obstacle_ratio = float(np.count_nonzero(blocked_samples)) / float(len(points_px))
            unknown_ratio = 1.0 - float(np.count_nonzero(observed_samples)) / float(len(points_px))
            traversable_ratio = float(np.count_nonzero(traversable_samples)) / float(len(points_px))
            min_clearance_mm = float(np.min(distance_px[px_y, px_x]) * mm_per_px)
            end_x, end_z = float(points_mm[-1, 0]), float(points_mm[-1, 1])
            target_error = abs(end_x - target_x_mm) / max(1.0, self.config.side_region_outer_width_mm)
            clearance_cost = max(0.0, self.config.min_clearance_mm - min_clearance_mm) / max(
                1.0, self.config.min_clearance_mm
            )
            progress_cost = max(0.0, target_z_mm - end_z) / max(1.0, target_z_mm)
            curvature_cost = abs(float(curvature)) / max(1e-6, self.config.max_curvature)
            smoothness_cost = float(curvature * curvature) / max(1e-12, self.config.max_curvature**2)
            cost = (
                self.config.obstacle_weight * obstacle_ratio
                + self.config.clearance_weight * clearance_cost
                + self.config.target_weight * target_error
                + self.config.unknown_weight * unknown_ratio
                + self.config.traversable_weight * (1.0 - traversable_ratio)
                + self.config.curvature_weight * curvature_cost
                + self.config.progress_weight * progress_cost
                + self.config.smoothness_weight * smoothness_cost
            )
            if not valid:
                cost += 100.0
            candidates.append(
                CandidatePath(
                    index=index,
                    curvature=float(curvature),
                    points_mm=points_mm,
                    points_px=points_px,
                    cost=float(cost),
                    blocked=obstacle_ratio > 0.0,
                    obstacle_ratio=obstacle_ratio,
                    unknown_ratio=unknown_ratio,
                    traversable_ratio=traversable_ratio,
                    min_clearance_mm=min_clearance_mm,
                )
            )
        return candidates

    def _inflate_obstacles(self, obstacle_mask: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
        radius_px = max(1, int(round((self.config.vehicle_half_width_mm + self.config.safety_margin_mm) / self._average_mm_per_px(obstacle_mask.shape, meta))))
        kernel_size = radius_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.dilate(obstacle_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    def _decision_regions(self, shape: tuple[int, int], meta: dict[str, Any]) -> dict[str, np.ndarray | None]:
        return {
            "front": self._region_mask(
                shape,
                meta,
                -self.config.front_corridor_half_width_mm,
                self.config.front_corridor_half_width_mm,
                self.config.near_mm,
                self.config.horizon_mm,
            ),
            "left": self._region_mask(
                shape,
                meta,
                -self.config.side_region_outer_width_mm,
                -self.config.front_corridor_half_width_mm,
                self.config.near_mm,
                self.config.horizon_mm,
            ),
            "right": self._region_mask(
                shape,
                meta,
                self.config.front_corridor_half_width_mm,
                self.config.side_region_outer_width_mm,
                self.config.near_mm,
                self.config.horizon_mm,
            ),
        }

    def _region_mask(
        self,
        shape: tuple[int, int],
        meta: dict[str, Any],
        x_min_mm: float,
        x_max_mm: float,
        z_min_mm: float,
        z_max_mm: float,
    ) -> np.ndarray:
        height, width = shape
        bev_y, bev_x = np.indices((height, width), dtype=np.float32)
        ground_x, ground_z = self._px_to_ground(bev_x, bev_y, shape, meta)
        return (ground_x >= x_min_mm) & (ground_x <= x_max_mm) & (ground_z >= z_min_mm) & (ground_z <= z_max_mm)

    @staticmethod
    def _region_scores(
        obstacle_mask: np.ndarray, observed_mask: np.ndarray, regions: dict[str, np.ndarray | None]
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for name, region in regions.items():
            if region is None:
                scores[name] = 0.0
                continue
            valid = region & observed_mask
            valid_count = int(np.count_nonzero(valid))
            if valid_count <= 0:
                scores[name] = 0.0
            else:
                scores[name] = float(np.count_nonzero(obstacle_mask & valid)) / float(valid_count)
        return scores

    def _points_to_px(
        self, points_mm: np.ndarray, shape: tuple[int, int], meta: dict[str, Any]
    ) -> tuple[list[tuple[int, int]], bool]:
        height, width = shape
        world_width = float(meta.get("widthMm", 1600.0))
        world_depth = float(meta.get("depthMm", 2400.0))
        near = float(meta.get("nearMm", 0.0))
        x = points_mm[:, 0]
        z = points_mm[:, 1]
        px = np.rint((x + world_width * 0.5) / max(1.0, world_width) * (width - 1)).astype(np.int32)
        py = np.rint((1.0 - (z - near) / max(1.0, world_depth)) * (height - 1)).astype(np.int32)
        valid = bool(np.all((px >= 0) & (px < width) & (py >= 0) & (py < height)))
        px = np.clip(px, 0, width - 1)
        py = np.clip(py, 0, height - 1)
        return list(zip(px.tolist(), py.tolist())), valid

    @staticmethod
    def _px_to_ground(
        px: np.ndarray, py: np.ndarray, shape: tuple[int, int], meta: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = shape
        world_width = float(meta.get("widthMm", 1600.0))
        world_depth = float(meta.get("depthMm", 2400.0))
        near = float(meta.get("nearMm", 0.0))
        ground_x = -world_width * 0.5 + (px / max(1.0, width - 1.0)) * world_width
        ground_z = near + (1.0 - py / max(1.0, height - 1.0)) * world_depth
        return ground_x, ground_z

    @staticmethod
    def _average_mm_per_px(shape: tuple[int, int], meta: dict[str, Any]) -> float:
        height, width = shape
        world_width = float(meta.get("widthMm", 1600.0))
        world_depth = float(meta.get("depthMm", 2400.0))
        return 0.5 * (world_width / max(1.0, width) + world_depth / max(1.0, height))


def largest_person_detection(detections: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not detections:
        return None
    return max(
        detections,
        key=lambda det: max(0.0, det["bbox"][2] - det["bbox"][0])
        * max(0.0, det["bbox"][3] - det["bbox"][1]),
    )


def overlay_region_mask(frame: np.ndarray, region_mask: np.ndarray | None, color: tuple[int, int, int], alpha: float) -> None:
    if region_mask is None:
        return
    mask = region_mask
    if mask.shape[:2] != frame.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    color_layer = np.zeros_like(frame)
    color_layer[mask] = color
    cv2.addWeighted(color_layer, alpha, frame, 1.0, 0.0, dst=frame)


def draw_planning_overlay(bev: np.ndarray, plan: PlanningResult | None) -> np.ndarray:
    if plan is None:
        return bev
    display = bev.copy()
    overlay_region_mask(display, plan.regions.get("left"), LEFT_REGION_COLOR, 0.18)
    overlay_region_mask(display, plan.regions.get("right"), RIGHT_REGION_COLOR, 0.18)
    overlay_region_mask(display, plan.regions.get("front"), FRONT_REGION_COLOR, 0.24)

    for candidate in plan.candidates:
        if plan.selected is not None and candidate.index == plan.selected.index:
            continue
        draw_path(display, candidate.points_px, CANDIDATE_PATH_COLOR, 1)

    if plan.selected is not None:
        draw_path(display, plan.selected.points_px, SELECTED_PATH_COLOR, 3)
        if plan.selected.points_px:
            cv2.circle(display, plan.selected.points_px[-1], 5, SELECTED_PATH_COLOR, -1)

    if plan.target_px is not None:
        cv2.drawMarker(display, plan.target_px, TARGET_COLOR, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)

    text = (
        f"{plan.mode} front:{plan.scores.get('front', 0.0):.3f} "
        f"L:{plan.scores.get('left', 0.0):.3f} R:{plan.scores.get('right', 0.0):.3f}"
    )
    cv2.putText(display, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(display, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return display


def draw_path(frame: np.ndarray, points: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
    if len(points) < 2:
        return
    cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)
