from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from auto_follow_planner import PlanningResult


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class ControllerConfig:
    follow_speed: float = 0.45
    cruise_speed: float = 0.30
    min_speed: float = 0.18
    turn_gain: float = 0.85
    max_turn: float = 0.42
    lookahead_mm: float = 650.0
    blocked_speed_scale: float = 0.55


@dataclass(frozen=True)
class ControlCommand:
    left: float
    right: float
    label: str
    target_x_mm: float
    lookahead_x_mm: float
    lookahead_z_mm: float
    curvature: float


class PathTrackingController:
    """Converts a local BEV path into differential tank motor commands."""

    def __init__(self, config: ControllerConfig):
        self.config = config

    def compute(self, plan: PlanningResult | None) -> ControlCommand:
        if plan is None or plan.selected is None or len(plan.selected.points_mm) == 0:
            return ControlCommand(0.0, 0.0, "waiting-vision", 0.0, 0.0, 0.0, 0.0)

        lookahead = self._lookahead_point(plan.selected.points_mm)
        x = float(lookahead[0])
        z = max(1.0, float(lookahead[1]))
        curvature = 2.0 * x / max(1.0, x * x + z * z)
        turn = clamp(curvature * self.config.lookahead_mm * self.config.turn_gain, -self.config.max_turn, self.config.max_turn)

        if plan.person_detection is None:
            base_speed = self.config.cruise_speed
            mode = "cruise"
        else:
            base_speed = self.config.follow_speed
            mode = "follow"

        if plan.selected.blocked or ":blocked" in plan.mode:
            base_speed *= self.config.blocked_speed_scale
            mode = f"{mode}-avoid"

        base_speed = max(self.config.min_speed, base_speed)
        left = clamp(base_speed + turn)
        right = clamp(base_speed - turn)
        label = f"{mode}:k={plan.selected.curvature:+.5f}"
        return ControlCommand(
            left=left,
            right=right,
            label=label,
            target_x_mm=plan.target_x_mm,
            lookahead_x_mm=x,
            lookahead_z_mm=z,
            curvature=curvature,
        )

    def _lookahead_point(self, points_mm: np.ndarray) -> np.ndarray:
        z_values = points_mm[:, 1]
        index = int(np.argmin(np.abs(z_values - self.config.lookahead_mm)))
        return points_mm[index]
