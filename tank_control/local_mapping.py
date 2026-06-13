import math
from dataclasses import dataclass

import cv2
import numpy as np


UNKNOWN = 0
TRAVERSABLE = 1
BLOCKED = 2


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


@dataclass
class Pose2D:
    x_mm: float = 0.0
    z_mm: float = 0.0
    yaw_rad: float = 0.0


class DifferentialOdometry:
    def __init__(
        self,
        wheel_base_mm: float,
        max_wheel_speed_mm_s: float,
        left_scale: float = 1.0,
        right_scale: float = 1.0,
        motor_ramp_per_s: float = 2.5,
    ):
        self.wheel_base_mm = wheel_base_mm
        self.max_wheel_speed_mm_s = max_wheel_speed_mm_s
        self.left_scale = left_scale
        self.right_scale = right_scale
        self.motor_ramp_per_s = motor_ramp_per_s
        self.pose = Pose2D()
        self.current_left = 0.0
        self.current_right = 0.0

    def update(self, target_left: float, target_right: float, dt: float) -> Pose2D:
        target_left = clamp(target_left) * self.left_scale
        target_right = clamp(target_right) * self.right_scale
        self.current_left = self._ramp(self.current_left, target_left, dt)
        self.current_right = self._ramp(self.current_right, target_right, dt)

        left_speed = self.current_left * self.max_wheel_speed_mm_s
        right_speed = self.current_right * self.max_wheel_speed_mm_s
        forward_speed = (left_speed + right_speed) / 2.0
        yaw_rate = (left_speed - right_speed) / max(1.0, self.wheel_base_mm)

        self.pose.yaw_rad = self._wrap_angle(self.pose.yaw_rad + yaw_rate * dt)
        self.pose.x_mm += forward_speed * math.sin(self.pose.yaw_rad) * dt
        self.pose.z_mm += forward_speed * math.cos(self.pose.yaw_rad) * dt
        return self.pose

    def _ramp(self, current: float, target: float, dt: float) -> float:
        if self.motor_ramp_per_s <= 0:
            return clamp(target)
        max_step = self.motor_ramp_per_s * dt
        delta = clamp(target - current, -max_step, max_step)
        return clamp(current + delta)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi


class LocalOccupancyMapper:
    def __init__(self, map_size_mm: float, resolution_mm: float):
        self.map_size_mm = map_size_mm
        self.resolution_mm = resolution_mm
        self.cells = int(round(map_size_mm / resolution_mm))
        if self.cells % 2 == 0:
            self.cells += 1
        self.origin = self.cells // 2
        self.grid = np.zeros((self.cells, self.cells), dtype=np.uint8)
        self._bev_cache_key = None
        self._bev_local_x = None
        self._bev_local_z = None

    def update_from_bev(self, pose: Pose2D, result: dict) -> None:
        traversable = result.get("bevTraversableMask")
        blocked = result.get("bevObstacleMask")
        if traversable is None or blocked is None:
            return

        local_x, local_z = self._bev_local_points(result, traversable.shape)
        yaw_sin = math.sin(pose.yaw_rad)
        yaw_cos = math.cos(pose.yaw_rad)

        self._paint_mask(local_x, local_z, traversable, pose, yaw_sin, yaw_cos, TRAVERSABLE)
        self._paint_mask(local_x, local_z, blocked, pose, yaw_sin, yaw_cos, BLOCKED)

    def draw(self, pose: Pose2D, size_px: int = 640) -> np.ndarray:
        image = np.zeros((*self.grid.shape, 3), dtype=np.uint8)
        image[:, :] = (18, 20, 22)
        image[self.grid == TRAVERSABLE] = (54, 132, 91)
        image[self.grid == BLOCKED] = (148, 58, 54)

        tank_col = int(round(pose.x_mm / self.resolution_mm)) + self.origin
        tank_row = self.origin - int(round(pose.z_mm / self.resolution_mm))
        if 0 <= tank_row < self.cells and 0 <= tank_col < self.cells:
            tank = (tank_col, tank_row)
            cv2.circle(image, tank, 4, (70, 210, 180), -1)
            heading = (
                int(round(tank[0] + 16 * math.sin(pose.yaw_rad))),
                int(round(tank[1] - 16 * math.cos(pose.yaw_rad))),
            )
            cv2.line(image, tank, heading, (70, 210, 180), 2)

        return cv2.resize(image, (size_px, size_px), interpolation=cv2.INTER_NEAREST)

    def _paint_mask(
        self,
        local_x: np.ndarray,
        local_z: np.ndarray,
        mask: np.ndarray,
        pose: Pose2D,
        yaw_sin: float,
        yaw_cos: float,
        value: int,
    ) -> None:
        if not np.any(mask):
            return

        x = local_x[mask]
        z = local_z[mask]
        world_x = pose.x_mm + x * yaw_cos + z * yaw_sin
        world_z = pose.z_mm - x * yaw_sin + z * yaw_cos
        col = np.rint(world_x / self.resolution_mm).astype(np.int32) + self.origin
        row = self.origin - np.rint(world_z / self.resolution_mm).astype(np.int32)
        valid = (row >= 0) & (row < self.cells) & (col >= 0) & (col < self.cells)
        self.grid[row[valid], col[valid]] = value

    def _bev_local_points(self, result: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        meta = result.get("bevMeta", {}).get("bev", {})
        width_mm = float(meta.get("widthMm", 1600.0))
        depth_mm = float(meta.get("depthMm", 2400.0))
        near_mm = float(meta.get("nearMm", 0.0))
        key = (shape[0], shape[1], width_mm, depth_mm, near_mm)
        if self._bev_cache_key == key:
            return self._bev_local_x, self._bev_local_z

        height, width = shape
        yy, xx = np.indices((height, width), dtype=np.float32)
        local_x = -width_mm / 2.0 + (xx / max(1, width - 1)) * width_mm
        local_z = near_mm + (1.0 - yy / max(1, height - 1)) * depth_mm
        self._bev_cache_key = key
        self._bev_local_x = local_x
        self._bev_local_z = local_z
        return local_x, local_z
