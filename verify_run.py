"""One-frame smoke test for the simulation."""
import pygame
from main import Simulation

sim = Simulation(seed=42)
sim._update(1 / 60)
sim._draw()
pygame.display.flip()
print("OK: simulation initialized and rendered one frame")
pygame.quit()
