import pygame, math
from pygame.locals import *
from stable_baselines3 import PPO
from drone_env import DroneEnv
import numpy as np

pygame.init()
screen = pygame.display.set_mode((900, 500))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 36)

# DRONE 3D SIZE
BOX_W = 120
BOX_H = 20
BOX_L = 160

DEFAULT_VIEW_PITCH = 0.35
CAM_DIST = 450

# Drone vertices
box_vertices = [
    (-BOX_W/2, -BOX_H/2, -BOX_L/2),
    ( BOX_W/2, -BOX_H/2, -BOX_L/2),
    ( BOX_W/2,  BOX_H/2, -BOX_L/2),
    (-BOX_W/2,  BOX_H/2, -BOX_L/2),
    (-BOX_W/2, -BOX_H/2,  BOX_L/2),
    ( BOX_W/2, -BOX_H/2,  BOX_L/2),
    ( BOX_W/2,  BOX_H/2,  BOX_L/2),
    (-BOX_W/2,  BOX_H/2,  BOX_L/2),
]

box_edges = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7)
]

def rotate_vertex(v, pitch, roll):
    x, y, z = v
    cos_r = math.cos(roll)
    sin_r = math.sin(roll)
    xr = x * cos_r - y * sin_r
    yr = x * sin_r + y * cos_r
    zr = z
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)
    yp = yr * cos_p - zr * sin_p
    zp = yr * sin_p + zr * cos_p
    return (xr, yp, zp)

def project_to_2d(v):
    x, y, z = v
    factor = CAM_DIST / (CAM_DIST + z + 150)
    return (x * factor, y * factor)

def draw_grid(surface, cx, cy, alt, pitch0):
    GRID_SIZE = 60
    HALF_RANGE = 8
    y = alt
    color = (70,70,70)
    for gx in range(-HALF_RANGE, HALF_RANGE+1):
        line = []
        for gz in range(-HALF_RANGE, HALF_RANGE+1):
            x, z = gx*GRID_SIZE, gz*GRID_SIZE
            v = (x, y, z)
            rv = rotate_vertex(v, pitch0, 0.0)
            px, py = project_to_2d(rv)
            line.append((int(cx+px), int(cy+py)))
        for i in range(len(line)-1):
            pygame.draw.line(surface, color, line[i], line[i+1], 1)

    for gz in range(-HALF_RANGE, HALF_RANGE+1):
        line = []
        for gx in range(-HALF_RANGE, HALF_RANGE+1):
            x, z = gx*GRID_SIZE, gz*GRID_SIZE
            v = (x, y, z)
            rv = rotate_vertex(v, pitch0, 0.0)
            px, py = project_to_2d(rv)
            line.append((int(cx+px), int(cy+py)))
        for i in range(len(line)-1):
            pygame.draw.line(surface, color, line[i], line[i+1], 1)

def draw_crosshair(surface, cx, cy, pitch, roll):
    EXT = 2.0
    LW = (BOX_W/2) * EXT
    LL = (BOX_L/2) * EXT
    pts = [(-LW,0,0),(LW,0,0),(0,0,-LL),(0,0,LL)]
    transformed = []
    for p in pts:
        rv = rotate_vertex(p, pitch, roll)
        px, py = project_to_2d(rv)
        transformed.append((int(cx+px), int(cy+py)))
    pygame.draw.line(surface, (255,150,150), transformed[0], transformed[1], 3)
    pygame.draw.line(surface, (150,150,255), transformed[2], transformed[3], 3)

# Load trained model
env = DroneEnv()
model = PPO.load("ppo_drone_final.zip", env=env)
obs, _ = env.reset()

running = True
while running:
    dt = clock.tick(60)/1000.0
    for event in pygame.event.get():
        if event.type == QUIT or (event.type==KEYDOWN and event.key==K_ESCAPE):
            running = False

    # --- Predict binary action ---
    action, _ = model.predict(obs, deterministic=True)
    action = action.astype(int)     # <<< REQUIRED for MultiBinary
    print("Model action (binary):", action)

    obs, reward, terminated, truncated, _ = env.step(action)

    # --- State ---
    motor_output = env.motor_output
    altitude = env.altitude
    pitch = env.pitch + DEFAULT_VIEW_PITCH
    roll = env.roll

    # --- Draw ---
    screen.fill((0,0,0))

    labels = ["TL","TR","BR","BL"]
    for i, label in enumerate(labels):
        m = font.render(f"{label} Motor: {motor_output[i]:.2f}", True, (255,255,0))
        screen.blit(m, (40, 40 + i*55))

    alt_text = font.render(f"Altitude: {altitude:.2f}", True, (150,200,255))
    screen.blit(alt_text, (40, 350))

    draw_grid(screen, 650, 250, altitude, DEFAULT_VIEW_PITCH)

    transformed = []
    for v in box_vertices:
        rv = rotate_vertex(v, pitch, roll)
        px, py = project_to_2d(rv)
        transformed.append((int(650+px), int(250+py)))
    for e in box_edges:
        pygame.draw.line(screen, (220,220,220), transformed[e[0]], transformed[e[1]], 2)

    draw_crosshair(screen, 650, 250, pitch, roll)

    pygame.display.flip()

pygame.quit()
