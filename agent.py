"""
Autonomous navigation agent for wilderness trail following.

Combines trail look-ahead steering, LiDAR-based obstacle avoidance,
and dynamic obstacle repulsion into a single control loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

from config import LIDAR_MAX_RANGE, ROVER_MAX_ANGULAR, ROVER_MAX_SPEED

if TYPE_CHECKING:
    from environment import WildernessEnvironment
    from rover import Rover


@dataclass
class DynamicObstacle:
    """Moving obstacle the agent must react to in real time."""

    x: float
    y: float
    radius: float = 0.6
    vx: float = 0.0
    vy: float = 0.0

    def update(self, dt: float, env: "WildernessEnvironment") -> None:
        """Drift with velocity; bounce off map edges and static rocks."""
        self.x += self.vx * dt
        self.y += self.vy * dt

        margin = self.radius + 0.5
        if self.x < margin or self.x > env.width - margin:
            self.vx *= -1
            self.x = max(margin, min(env.width - margin, self.x))
        if self.y < margin or self.y > env.height - margin:
            self.vy *= -1
            self.y = max(margin, min(env.height - margin, self.y))

        if not env.is_traversable(self.x, self.y):
            self.vx *= -1
            self.vy *= -1
            self.x -= self.vx * dt * 2
            self.y -= self.vy * dt * 2


@dataclass
class AgentConfig:
    """Tunable navigation parameters."""

    look_ahead: int = 10              # trail waypoints ahead
    trail_gain: float = 2.0           # steering strength toward trail
    avoid_gain: float = 3.5           # LiDAR repulsion strength
    dynamic_gain: float = 4.0         # moving obstacle repulsion
    cruise_speed: float = 0.75        # fraction of max speed
    slow_distance: float = 2.5        # begin slowing near obstacles
    stop_distance: float = 1.0        # halt threshold
    goal_radius: float = 2.0          # arrival radius


class NavigationAgent:
    """
    Intelligent control loop: follow the dirt trail, avoid static rocks
    via LiDAR, and steer around dynamic obstacles.
    """

    def __init__(self, config: Optional[AgentConfig] = None) -> None:
        self.config = config or AgentConfig()
        self.goal_reached = False

    def update(
        self,
        rover: "Rover",
        env: "WildernessEnvironment",
        dynamic_obstacles: Optional[List[DynamicObstacle]] = None,
    ) -> None:
        """Compute and apply wheel commands for one control tick."""
        state = rover.get_state()
        cfg = self.config

        # Check goal arrival
        dist_to_goal = math.hypot(
            state.x - env.goal[0], state.y - env.goal[1]
        )
        if dist_to_goal < cfg.goal_radius:
            self.goal_reached = True
            rover.set_wheel_commands(0.0, 0.0)
            return

        # --- Steering components ---
        trail_angle = self._trail_steering(state, env)
        avoid_angle, avoid_mag = self._lidar_avoidance(state)
        dyn_angle, dyn_mag = self._dynamic_avoidance(
            state, dynamic_obstacles or []
        )

        # Weighted blend of desired heading corrections
        total_mag = cfg.trail_gain + avoid_mag + dyn_mag
        if total_mag < 1e-6:
            desired_heading_rate = 0.0
        else:
            sin_sum = (
                cfg.trail_gain * math.sin(trail_angle)
                + avoid_mag * math.sin(avoid_angle)
                + dyn_mag * math.sin(dyn_angle)
            )
            cos_sum = (
                cfg.trail_gain * math.cos(trail_angle)
                + avoid_mag * math.cos(avoid_angle)
                + dyn_mag * math.cos(dyn_angle)
            )
            desired_heading_rate = math.atan2(sin_sum, cos_sum)

        # Speed scaling based on proximity to obstacles
        min_dist = state.forward_distance
        for obs in dynamic_obstacles or []:
            d = math.hypot(obs.x - state.x, obs.y - state.y) - obs.radius
            min_dist = min(min_dist, d)

        if min_dist < cfg.stop_distance:
            target_speed = 0.0
        elif min_dist < cfg.slow_distance:
            t = (min_dist - cfg.stop_distance) / (
                cfg.slow_distance - cfg.stop_distance
            )
            target_speed = cfg.cruise_speed * ROVER_MAX_SPEED * t
        else:
            target_speed = cfg.cruise_speed * ROVER_MAX_SPEED

        # Reduce speed on sharp turns
        turn_factor = 1.0 - min(0.6, abs(desired_heading_rate) / math.pi)
        target_speed *= turn_factor

        # Reduce speed when off-trail
        if not state.on_trail:
            target_speed *= 0.7

        # Convert heading error → angular velocity (P controller)
        heading_error = desired_heading_rate
        angular_cmd = max(
            -ROVER_MAX_ANGULAR,
            min(ROVER_MAX_ANGULAR, heading_error * 2.5),
        )

        rover.set_velocity_commands(target_speed, angular_cmd)

    # ------------------------------------------------------------------
    # Steering helpers
    # ------------------------------------------------------------------

    def _trail_steering(
        self, state, env: "WildernessEnvironment"
    ) -> float:
        """Return desired heading adjustment to follow trail look-ahead point."""
        target = self._look_ahead_point(state.x, state.y, env)
        dx = target[0] - state.x
        dy = target[1] - state.y
        desired = math.atan2(dy, dx)
        return self._angle_diff(desired, state.heading)

    def _look_ahead_point(
        self, x: float, y: float, env: "WildernessEnvironment"
    ) -> Tuple[float, float]:
        """Pick a trail waypoint ahead of the rover's current progress."""
        path = env.trail_path
        if not path:
            return env.goal

        best_idx = 0
        best_dist = float("inf")
        for i, (px, py) in enumerate(path):
            d = math.hypot(px - x, py - y)
            if d < best_dist:
                best_dist = d
                best_idx = i

        ahead_idx = min(best_idx + self.config.look_ahead, len(path) - 1)
        return path[ahead_idx]

    def _lidar_avoidance(self, state) -> Tuple[float, float]:
        """
        Potential-field repulsion from LiDAR hits.
        Returns (repulsion_angle, magnitude).
        """
        cfg = self.config
        repulse_x = 0.0
        repulse_y = 0.0

        for reading in state.lidar:
            if reading.distance >= LIDAR_MAX_RANGE * 0.95:
                continue
            safe_dist = max(reading.distance, 0.3)
            weight = cfg.avoid_gain / (safe_dist * safe_dist)
            world_angle = state.heading + reading.angle
            # Push away from hit (opposite ray direction)
            repulse_x -= math.cos(world_angle) * weight
            repulse_y -= math.sin(world_angle) * weight

        mag = math.hypot(repulse_x, repulse_y)
        if mag < 1e-6:
            return 0.0, 0.0
        repulse_angle = math.atan2(repulse_y, repulse_x)
        return self._angle_diff(repulse_angle, state.heading), mag

    def _dynamic_avoidance(
        self,
        state,
        obstacles: List[DynamicObstacle],
    ) -> Tuple[float, float]:
        """Repulsion from moving obstacles."""
        cfg = self.config
        repulse_x = 0.0
        repulse_y = 0.0

        for obs in obstacles:
            dx = state.x - obs.x
            dy = state.y - obs.y
            dist = math.hypot(dx, dy) - obs.radius
            if dist > 5.0:
                continue
            safe_dist = max(dist, 0.2)
            weight = cfg.dynamic_gain / (safe_dist * safe_dist)
            repulse_x += (dx / (dist + obs.radius)) * weight
            repulse_y += (dy / (dist + obs.radius)) * weight

        mag = math.hypot(repulse_x, repulse_y)
        if mag < 1e-6:
            return 0.0, 0.0
        repulse_angle = math.atan2(repulse_y, repulse_x)
        return self._angle_diff(repulse_angle, state.heading), mag

    @staticmethod
    def _angle_diff(target: float, current: float) -> float:
        """Shortest signed angle from current to target."""
        diff = target - current
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff
