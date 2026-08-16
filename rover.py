"""
Differential-drive rover physics, kinematics, and sensor simulation.

Models a skid-steer rover with left/right wheel velocities, terrain-aware
friction, slope effects, and simulated LiDAR plus forward distance sensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

from config import (
    FORWARD_SENSOR_RANGE,
    LIDAR_FOV,
    LIDAR_MAX_RANGE,
    LIDAR_RAYS,
    ROVER_ACCEL,
    ROVER_ANGULAR_ACCEL,
    ROVER_FRICTION,
    ROVER_LENGTH,
    ROVER_MAX_ANGULAR,
    ROVER_MAX_SPEED,
    ROVER_WIDTH,
)

if TYPE_CHECKING:
    from environment import WildernessEnvironment


@dataclass
class SensorReading:
    """Single distance sensor measurement."""

    angle: float          # relative to rover heading (radians)
    distance: float       # cells
    hit_point: Tuple[float, float]


@dataclass
class RoverState:
    """Full rover telemetry snapshot."""

    x: float
    y: float
    heading: float        # radians, 0 = east, pi/2 = south (screen coords)
    linear_velocity: float
    angular_velocity: float
    left_wheel_vel: float
    right_wheel_vel: float
    elevation: float
    on_trail: bool
    trail_progress: float
    lidar: List[SensorReading] = field(default_factory=list)
    forward_distance: float = 0.0


class Rover:
    """
    Skid-steer / differential-drive rover.

    Wheel commands are normalized targets in [-1, 1].  The physics integrator
    converts them to left/right wheel speeds and applies terrain friction,
    slope resistance, and collision response.
    """

    def __init__(
        self,
        x: float,
        y: float,
        heading: float = 0.0,
        env: Optional["WildernessEnvironment"] = None,
    ) -> None:
        self.x = x
        self.y = y
        self.heading = heading
        self.env = env

        # Wheel speeds (cells/s); positive = forward
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0

        # Commanded wheel targets [-1, 1]
        self.left_cmd = 0.0
        self.right_cmd = 0.0

        # Derived kinematic state
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        # Cached sensor data (updated each step)
        self.lidar_readings: List[SensorReading] = []
        self.forward_distance: float = FORWARD_SENSOR_RANGE

    # ------------------------------------------------------------------
    # Control interface
    # ------------------------------------------------------------------

    def set_wheel_commands(self, left: float, right: float) -> None:
        """Set normalized left/right drive commands in [-1, 1]."""
        self.left_cmd = max(-1.0, min(1.0, left))
        self.right_cmd = max(-1.0, min(1.0, right))

    def set_velocity_commands(self, linear: float, angular: float) -> None:
        """
        Convenience wrapper: convert desired linear/angular velocities
        to differential wheel commands.
        """
        half_track = ROVER_WIDTH / 2.0
        left = linear - angular * half_track
        right = linear + angular * half_track
        max_wheel = ROVER_MAX_SPEED
        scale = max(abs(left), abs(right), max_wheel) / max_wheel
        if scale > 1.0:
            left /= scale
            right /= scale
        self.set_wheel_commands(left, right)

    # ------------------------------------------------------------------
    # Physics integration
    # ------------------------------------------------------------------

    def update(self, dt: float) -> None:
        """Advance physics by dt seconds."""
        if self.env is None:
            return

        self._apply_wheel_dynamics(dt)
        self._integrate_motion(dt)
        self._handle_collisions()
        self._update_sensors()

    def _apply_wheel_dynamics(self, dt: float) -> None:
        """Accelerate wheels toward commanded targets."""
        target_left = self.left_cmd * ROVER_MAX_SPEED
        target_right = self.right_cmd * ROVER_MAX_SPEED

        self.left_wheel_vel = self._approach(
            self.left_wheel_vel, target_left, ROVER_ACCEL * dt
        )
        self.right_wheel_vel = self._approach(
            self.right_wheel_vel, target_right, ROVER_ACCEL * dt
        )

        # Skid-steer kinematics
        self.linear_velocity = (self.left_wheel_vel + self.right_wheel_vel) / 2.0
        self.angular_velocity = (
            (self.right_wheel_vel - self.left_wheel_vel) / ROVER_WIDTH
        )
        self.angular_velocity = max(
            -ROVER_MAX_ANGULAR,
            min(ROVER_MAX_ANGULAR, self.angular_velocity),
        )

    def _integrate_motion(self, dt: float) -> None:
        """Integrate pose with terrain friction and slope resistance."""
        friction = self.env.terrain_friction(self.x, self.y)
        decay = math.exp(-ROVER_FRICTION * friction * dt)
        self.linear_velocity *= decay
        self.left_wheel_vel *= decay
        self.right_wheel_vel *= decay

        # Slope resistance — uphill slows, downhill assists slightly
        gx, gy = self.env.gradient_at(self.x, self.y)
        slope = gx * math.cos(self.heading) + gy * math.sin(self.heading)
        slope_drag = slope * 3.0
        self.linear_velocity = max(0.0, self.linear_velocity - slope_drag * dt)

        # Recompute angular from damped wheel speeds
        self.angular_velocity = (
            (self.right_wheel_vel - self.left_wheel_vel) / ROVER_WIDTH
        )

        # Position integration (standard diff-drive)
        if abs(self.angular_velocity) < 1e-6:
            self.x += math.cos(self.heading) * self.linear_velocity * dt
            self.y += math.sin(self.heading) * self.linear_velocity * dt
        else:
            # Arc motion
            radius = self.linear_velocity / self.angular_velocity
            d_theta = self.angular_velocity * dt
            self.x += radius * (
                math.sin(self.heading + d_theta) - math.sin(self.heading)
            )
            self.y += radius * (
                -math.cos(self.heading + d_theta) + math.cos(self.heading)
            )
            self.heading += d_theta

        self.heading = self._normalize_angle(self.heading)

    def _handle_collisions(self) -> None:
        """Push rover out of non-traversable cells and kill velocity."""
        if self.env.is_traversable(self.x, self.y):
            return

        # Find nearest traversable neighbor
        best: Optional[Tuple[float, float]] = None
        best_dist = float("inf")
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = self.x + dx * 0.5, self.y + dy * 0.5
                if self.env.is_traversable(nx, ny):
                    d = math.hypot(nx - self.x, ny - self.y)
                    if d < best_dist:
                        best_dist = d
                        best = (nx, ny)

        if best:
            self.x, self.y = best
        self.linear_velocity = 0.0
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        self.angular_velocity = 0.0

    # ------------------------------------------------------------------
    # Sensor simulation
    # ------------------------------------------------------------------

    def _update_sensors(self) -> None:
        """Refresh LiDAR and forward distance readings."""
        self.lidar_readings = self._simulate_lidar()
        self.forward_distance = self._simulate_forward_sensor()

    def _simulate_lidar(self) -> List[SensorReading]:
        """Cast LIDAR_RAYS beams across LIDAR_FOV arc."""
        readings: List[SensorReading] = []
        if self.env is None:
            return readings

        origin = (self.x, self.y)
        half_fov = LIDAR_FOV / 2.0

        for i in range(LIDAR_RAYS):
            if LIDAR_RAYS == 1:
                rel_angle = 0.0
            else:
                rel_angle = -half_fov + (LIDAR_FOV / (LIDAR_RAYS - 1)) * i
            world_angle = self.heading + rel_angle
            dist, hit = self.env.raycast(origin, world_angle, LIDAR_MAX_RANGE)
            readings.append(
                SensorReading(angle=rel_angle, distance=dist, hit_point=hit)
            )
        return readings

    def _simulate_forward_sensor(self) -> float:
        """Single forward-facing distance sensor along rover heading."""
        if self.env is None:
            return FORWARD_SENSOR_RANGE
        dist, _ = self.env.raycast(
            (self.x, self.y), self.heading, FORWARD_SENSOR_RANGE
        )
        return dist

    def get_min_lidar_distance(
        self, half_fov: Optional[float] = None
    ) -> float:
        """Return closest LiDAR reading, optionally within a forward cone."""
        if not self.lidar_readings:
            return LIDAR_MAX_RANGE
        if half_fov is None:
            return min(r.distance for r in self.lidar_readings)
        return min(
            (
                r.distance
                for r in self.lidar_readings
                if abs(r.angle) <= half_fov
            ),
            default=LIDAR_MAX_RANGE,
        )

    # ------------------------------------------------------------------
    # State & geometry
    # ------------------------------------------------------------------

    def get_state(self) -> RoverState:
        """Build a telemetry snapshot for HUD / agent use."""
        from environment import CellType

        cell = self.env.get_cell(self.x, self.y) if self.env else None
        on_trail = cell is not None and cell.cell_type == CellType.TRAIL
        elevation = self.env.elevation_at(self.x, self.y) if self.env else 0.0
        progress = self.env.trail_progress(self.x, self.y) if self.env else 0.0

        return RoverState(
            x=self.x,
            y=self.y,
            heading=self.heading,
            linear_velocity=self.linear_velocity,
            angular_velocity=self.angular_velocity,
            left_wheel_vel=self.left_wheel_vel,
            right_wheel_vel=self.right_wheel_vel,
            elevation=elevation,
            on_trail=on_trail,
            trail_progress=progress,
            lidar=list(self.lidar_readings),
            forward_distance=self.forward_distance,
        )

    def body_corners(self) -> List[Tuple[float, float]]:
        """Return four body-frame corners in world coordinates for rendering."""
        half_l = ROVER_LENGTH / 2.0
        half_w = ROVER_WIDTH / 2.0
        local = [
            (half_l, -half_w),
            (half_l, half_w),
            (-half_l, half_w),
            (-half_l, -half_w),
        ]
        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)
        return [
            (
                self.x + lx * cos_h - ly * sin_h,
                self.y + lx * sin_h + ly * cos_h,
            )
            for lx, ly in local
        ]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _approach(current: float, target: float, max_delta: float) -> float:
        diff = target - current
        if abs(diff) <= max_delta:
            return target
        return current + math.copysign(max_delta, diff)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle
