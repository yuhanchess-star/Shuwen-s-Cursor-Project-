# Autonomous Wilderness Trail Rover Simulation

Track 04 (Embodied Future) — A Python/Pygame simulation of a differential-drive rover navigating procedurally generated wilderness terrain.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Modules

| Module | Description |
|--------|-------------|
| `environment.py` | Procedural wilderness terrain, trail, rocks, elevation |
| `rover.py` | Differential-drive physics, LiDAR & distance sensors |
| `agent.py` | Autonomous trail-following navigation |
| `main.py` | Simulation loop with telemetry HUD |
