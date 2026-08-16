"""Shared simulation constants."""

# Grid dimensions (cells)
GRID_WIDTH = 80
GRID_HEIGHT = 60
CELL_SIZE = 10  # pixels per cell

# Terrain elevation range (arbitrary units)
ELEVATION_MIN = 0.0
ELEVATION_MAX = 1.0

# Trail generation
TRAIL_WIDTH = 3
TRAIL_WINDINESS = 0.35  # 0 = straight, 1 = very winding

# Obstacle density (fraction of non-trail cells)
ROCK_DENSITY = 0.04

# Rover physical parameters
ROVER_LENGTH = 0.8   # in cell units
ROVER_WIDTH = 0.6
ROVER_MAX_SPEED = 2.0       # cells / second
ROVER_MAX_ANGULAR = 2.5     # radians / second
ROVER_ACCEL = 4.0
ROVER_ANGULAR_ACCEL = 6.0
ROVER_FRICTION = 1.5

# Sensor configuration
LIDAR_RAYS = 16
LIDAR_MAX_RANGE = 8.0       # cells
LIDAR_FOV = 2.094           # ~120 degrees
FORWARD_SENSOR_RANGE = 6.0

# Display
WINDOW_WIDTH = GRID_WIDTH * CELL_SIZE
WINDOW_HEIGHT = GRID_HEIGHT * CELL_SIZE + 80  # HUD strip
FPS = 60

# Colors (RGB)
COLOR_GRASS = (34, 85, 34)
COLOR_TRAIL = (139, 90, 43)
COLOR_ROCK = (90, 90, 95)
COLOR_WATER = (30, 80, 140)
COLOR_HUD_BG = (20, 20, 25)
COLOR_HUD_TEXT = (220, 220, 220)
