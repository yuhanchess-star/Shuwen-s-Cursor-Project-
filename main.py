"""
Main simulation loop — Pygame window with terrain rendering,
rover visualization, LiDAR overlay, and real-time telemetry HUD.
"""

from __future__ import annotations

import math
import random
import sys
from typing import List, Optional, Tuple

import pygame

from agent import AgentConfig, DynamicObstacle, NavigationAgent
from config import (
    CELL_SIZE,
    COLOR_HUD_BG,
    COLOR_HUD_TEXT,
    FPS,
    GRID_HEIGHT,
    GRID_WIDTH,
    LIDAR_MAX_RANGE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from environment import CellType, WildernessEnvironment, create_environment
from rover import Rover, RoverState

# ---------------------------------------------------------------------------
# Colors (sim-specific)
# ---------------------------------------------------------------------------
COLOR_ROVER_BODY = (200, 60, 40)
COLOR_ROVER_OUTLINE = (255, 200, 60)
COLOR_LIDAR = (0, 255, 120)
COLOR_LIDAR_HIT = (255, 80, 60)
COLOR_START = (80, 220, 80)
COLOR_GOAL = (220, 80, 80)
COLOR_DYNAMIC = (180, 50, 200)
COLOR_TRAIL_OVERLAY = (200, 160, 80)


class Simulation:
    """Top-level simulation orchestrator."""

    def __init__(self, seed: Optional[int] = None) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Wilderness Trail Rover Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)
        self.font_large = pygame.font.SysFont("consolas", 18, bold=True)

        self.seed = seed
        self.env: WildernessEnvironment = create_environment(seed=seed)
        self.rover: Rover = self._spawn_rover()
        self.agent = NavigationAgent(AgentConfig())
        self.dynamic_obstacles: List[DynamicObstacle] = self._spawn_dynamic_obstacles()

        self.running = True
        self.paused = False
        self.autonomous = True
        self.elapsed = 0.0

        # Pre-render terrain surface (static per seed)
        self.terrain_surface = self._render_terrain()

    def _spawn_rover(self) -> Rover:
        sx, sy = self.env.start
        return Rover(x=sx, y=sy, heading=0.0, env=self.env)

    def _spawn_dynamic_obstacles(self) -> List[DynamicObstacle]:
        """Place a few slow-moving obstacles near the trail mid-section."""
        rng = random.Random(self.seed)
        obstacles: List[DynamicObstacle] = []
        mid = len(self.env.trail_path) // 2
        for i in range(3):
            idx = mid + i * 8
            if idx >= len(self.env.trail_path):
                break
            px, py = self.env.trail_path[idx]
            ox = px + rng.uniform(-3, 3)
            oy = py + rng.uniform(-4, 4)
            obstacles.append(
                DynamicObstacle(
                    x=ox,
                    y=oy,
                    radius=0.7,
                    vx=rng.uniform(-0.4, 0.4),
                    vy=rng.uniform(-0.4, 0.4),
                )
            )
        return obstacles

    def reset(self, seed: Optional[int] = None) -> None:
        """Regenerate environment and restart."""
        if seed is not None:
            self.seed = seed
        self.env = create_environment(seed=self.seed)
        self.rover = self._spawn_rover()
        self.agent = NavigationAgent(AgentConfig())
        self.dynamic_obstacles = self._spawn_dynamic_obstacles()
        self.terrain_surface = self._render_terrain()
        self.elapsed = 0.0
        self.agent.goal_reached = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            self._handle_events()

            if not self.paused:
                self._update(dt)
                self.elapsed += dt

            self._draw()
            pygame.display.flip()

        pygame.quit()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_m:
                    self.autonomous = not self.autonomous
                elif event.key == pygame.K_r:
                    self.reset(seed=random.randint(0, 99999))
                elif event.key == pygame.K_n:
                    self.reset(seed=(self.seed or 0) + 1)

        if not self.autonomous and not self.paused:
            self._manual_control()

    def _manual_control(self) -> None:
        keys = pygame.key.get_pressed()
        left = right = 0.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            left = right = 0.8
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            left = right = -0.5
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            left -= 0.5
            right += 0.5
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            left += 0.5
            right -= 0.5
        self.rover.set_wheel_commands(left, right)

    def _update(self, dt: float) -> None:
        for obs in self.dynamic_obstacles:
            obs.update(dt, self.env)

        if self.autonomous and not self.agent.goal_reached:
            self.agent.update(self.rover, self.env, self.dynamic_obstacles)

        self.rover.update(dt)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_terrain(self) -> pygame.Surface:
        """Bake the static terrain grid into a surface."""
        surf = pygame.Surface((GRID_WIDTH * CELL_SIZE, GRID_HEIGHT * CELL_SIZE))
        for y in range(self.env.height):
            for x in range(self.env.width):
                cell = self.env.cells[y, x]
                color = self.env.elevation_color(cell)
                rect = pygame.Rect(
                    x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE
                )
                surf.fill(color, rect)
        return surf

    def _draw(self) -> None:
        self.screen.fill((0, 0, 0))
        self.screen.blit(self.terrain_surface, (0, 0))

        self._draw_trail_overlay()
        self._draw_markers()
        self._draw_dynamic_obstacles()
        self._draw_lidar()
        self._draw_rover()
        self._draw_hud()

    def _world_to_screen(self, wx: float, wy: float) -> Tuple[int, int]:
        return int(wx * CELL_SIZE), int(wy * CELL_SIZE)

    def _draw_trail_overlay(self) -> None:
        if len(self.env.trail_path) < 2:
            return
        points = [self._world_to_screen(px, py) for px, py in self.env.trail_path]
        pygame.draw.lines(
            self.screen, COLOR_TRAIL_OVERLAY, False, points, 1
        )

    def _draw_markers(self) -> None:
        sx, sy = self._world_to_screen(*self.env.start)
        gx, gy = self._world_to_screen(*self.env.goal)
        pygame.draw.circle(self.screen, COLOR_START, (sx, sy), 6, 2)
        pygame.draw.circle(self.screen, COLOR_GOAL, (gx, gy), 8, 2)

    def _draw_dynamic_obstacles(self) -> None:
        for obs in self.dynamic_obstacles:
            cx, cy = self._world_to_screen(obs.x, obs.y)
            r = int(obs.radius * CELL_SIZE)
            pygame.draw.circle(self.screen, COLOR_DYNAMIC, (cx, cy), r)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), r, 1)

    def _draw_lidar(self) -> None:
        state = self.rover.get_state()
        ox, oy = self._world_to_screen(state.x, state.y)
        for reading in state.lidar:
            hx, hy = self._world_to_screen(*reading.hit_point)
            alpha = 1.0 - reading.distance / LIDAR_MAX_RANGE
            color = (
                COLOR_LIDAR_HIT[0] * alpha + COLOR_LIDAR[0] * (1 - alpha),
                COLOR_LIDAR_HIT[1] * alpha + COLOR_LIDAR[1] * (1 - alpha),
                COLOR_LIDAR_HIT[2] * alpha + COLOR_LIDAR[2] * (1 - alpha),
            )
            color = tuple(max(0, min(255, int(c))) for c in color)
            pygame.draw.line(self.screen, color, (ox, oy), (hx, hy), 1)
            if reading.distance < LIDAR_MAX_RANGE * 0.95:
                pygame.draw.circle(self.screen, COLOR_LIDAR_HIT, (hx, hy), 2)

    def _draw_rover(self) -> None:
        corners = self.rover.body_corners()
        screen_pts = [self._world_to_screen(cx, cy) for cx, cy in corners]
        pygame.draw.polygon(self.screen, COLOR_ROVER_BODY, screen_pts)
        pygame.draw.polygon(self.screen, COLOR_ROVER_OUTLINE, screen_pts, 2)

        # Heading indicator
        state = self.rover.get_state()
        ox, oy = self._world_to_screen(state.x, state.y)
        tip_x = ox + int(math.cos(state.heading) * CELL_SIZE * 0.8)
        tip_y = oy + int(math.sin(state.heading) * CELL_SIZE * 0.8)
        pygame.draw.line(self.screen, COLOR_ROVER_OUTLINE, (ox, oy), (tip_x, tip_y), 2)

    def _draw_hud(self) -> None:
        hud_rect = pygame.Rect(0, GRID_HEIGHT * CELL_SIZE, WINDOW_WIDTH, 80)
        pygame.draw.rect(self.screen, COLOR_HUD_BG, hud_rect)

        state = self.rover.get_state()
        speed = state.linear_velocity
        heading_deg = math.degrees(state.heading) % 360
        progress_pct = state.trail_progress * 100
        min_lidar = self.rover.get_min_lidar_distance(half_fov=0.8)
        mode = "AUTO" if self.autonomous else "MANUAL"
        status = "GOAL REACHED" if self.agent.goal_reached else mode

        lines = [
            f"Speed: {speed:.2f} cells/s   Heading: {heading_deg:.0f}°   "
            f"Progress: {progress_pct:.1f}%",
            f"Forward: {state.forward_distance:.1f}m   "
            f"LiDAR min: {min_lidar:.1f}m   "
            f"Elev: {state.elevation:.2f}   "
            f"On trail: {'yes' if state.on_trail else 'no'}",
            f"Mode: {status}   Time: {self.elapsed:.1f}s   "
            f"Seed: {self.seed}   "
            f"[SPACE] pause  [M] toggle auto  [R] random  [N] next seed",
        ]

        for i, text in enumerate(lines):
            surf = self.font.render(text, True, COLOR_HUD_TEXT)
            self.screen.blit(surf, (10, GRID_HEIGHT * CELL_SIZE + 8 + i * 22))

        # Progress bar
        bar_x = WINDOW_WIDTH - 210
        bar_y = GRID_HEIGHT * CELL_SIZE + 20
        bar_w, bar_h = 190, 14
        pygame.draw.rect(self.screen, (50, 50, 55), (bar_x, bar_y, bar_w, bar_h))
        fill_w = int(bar_w * state.trail_progress)
        fill_color = (80, 200, 80) if self.agent.goal_reached else (60, 160, 220)
        if fill_w > 0:
            pygame.draw.rect(
                self.screen, fill_color, (bar_x, bar_y, fill_w, bar_h)
            )
        pygame.draw.rect(self.screen, (120, 120, 130), (bar_x, bar_y, bar_w, bar_h), 1)
        label = self.font.render("Trail", True, COLOR_HUD_TEXT)
        self.screen.blit(label, (bar_x, bar_y - 16))


def main() -> None:
    seed = None
    if len(sys.argv) > 1:
        try:
            seed = int(sys.argv[1])
        except ValueError:
            pass

    sim = Simulation(seed=seed)
    sim.run()


if __name__ == "__main__":
    main()
