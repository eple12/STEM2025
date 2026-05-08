import pygame, sys, math, os
from pygame.locals import *
import numpy as np
try:
    from stable_baselines3 import PPO
except ImportError:
    print("stable_baselines3 not found. Please install it: pip install stable-baselines3")
    sys.exit(1)

pygame.init()
screen = pygame.display.set_mode((900, 500))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 36)

# Motor index: 0=TL, 1=TR, 2=BR, 3=BL
motor_output = [10.0, 10.0, 10.0, 10.0]

BASE_OUTPUT = 10.0
MAX_OUTPUT = 50.0
INCREASE_RATE = 15.0
RECOVER_RATE = 60.0

TILT_GAIN = 0.15
LIFT_COEFF = 0.06

MIN_ALT = 20.0
MAX_ALT = 200.0

# DRONE 3D SIZE
BOX_W = 120
BOX_H = 20
BOX_L = 160

# VIEW CONFIG
DEFAULT_VIEW_PITCH = 0.35   # downward view
CAM_DIST = 450

# --- AI Configuration ---
USE_AI = False
AUTO_PILOT = False
# MODEL_PATH = r"a2c_drone_models\a2c_drone_responsive.zip"
MODEL_PATH = r"a2c_drone_g1.zip"

model = None
if os.path.exists(MODEL_PATH):
    try:
        model = PPO.load(MODEL_PATH)
        print("AI Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
else:
    print(f"AI model file not found at '{MODEL_PATH}'. AI control will be disabled.")

# Drone state variables
pitch = 0.0
roll = 0.0

# ALTITUDE SYSTEM
altitude = np.random.uniform(low=40.0, high=60.0) # drone_env.py와 일치
HOVER_LIFT = 24.5  # Lift required to maintain altitude
DESCENT_MULTIPLIER = 150.0

# vertical_velocity = 0.0     # m/s 개념 - No longer used
ALTITUDE_CONTROL_SCALE = 0.5 # New constant for direct altitude control
# ALT_ACCEL_SCALE = 3       # lift → acceleration 변환 계수(적당한 값) - No longer used
# DRAG = 0.99                 # 공기 저항(velocity damping) - drone_env.py와 일치 - No longer used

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
    (0,1), (1,2), (2,3), (3,0),
    (4,5), (5,6), (6,7), (7,4),
    (0,4), (1,5), (2,6), (3,7)
]

def rotate_vertex(v, pitch, roll):
    x, y, z = v

    # roll (Z-axis)
    cos_r = math.cos(roll)
    sin_r = math.sin(roll)
    xr = x * cos_r - y * sin_r
    yr = x * sin_r + y * cos_r
    zr = z

    # pitch (X-axis)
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
    y = alt  # grid "height"

    color = (70, 70, 70)

    # vertical lines (vary z)
    for gx in range(-HALF_RANGE, HALF_RANGE + 1):
        line = []
        for gz in range(-HALF_RANGE, HALF_RANGE + 1):
            x = gx * GRID_SIZE
            z = gz * GRID_SIZE

            v = (x, y, z)

            # 기본 시점 pitch만 적용
            rv = rotate_vertex(v, pitch0, 0.0)

            px, py = project_to_2d(rv)

            sx = int(cx + px)
            sy = int(cy + py)
            line.append((sx, sy))

        for i in range(len(line) - 1):
            pygame.draw.line(surface, color, line[i], line[i + 1], 1)

    # horizontal lines (vary x)
    for gz in range(-HALF_RANGE, HALF_RANGE + 1):
        line = []
        for gx in range(-HALF_RANGE, HALF_RANGE + 1):
            x = gx * GRID_SIZE
            z = gz * GRID_SIZE

            v = (x, y, z)

            rv = rotate_vertex(v, pitch0, 0.0)

            px, py = project_to_2d(rv)

            sx = int(cx + px)
            sy = int(cy + py)
            line.append((sx, sy))

        for i in range(len(line) - 1):
            pygame.draw.line(surface, color, line[i], line[i + 1], 1)

def draw_crosshair(surface, cx, cy, pitch, roll):
    EXT = 2.0   # crosshair length multiplier

    LW = (BOX_W/2) * EXT
    LL = (BOX_L/2) * EXT

    cross_pts = [
        (-LW, 0, 0),  # left
        ( LW, 0, 0),  # right
        (0, 0, -LL),  # front
        (0, 0,  LL),  # back
    ]

    transformed = []
    for p in cross_pts:
        rv = rotate_vertex(p, pitch, roll)
        pv = project_to_2d(rv)
        transformed.append((int(cx + pv[0]), int(cy + pv[1])))

    pygame.draw.line(surface, (255,150,150), transformed[0], transformed[1], 3)
    pygame.draw.line(surface, (150,150,255), transformed[2], transformed[3], 3)

USE_AI = False

running = True
while running:
    dt = clock.tick(60) / 1000.0
    if dt == 0: continue

    # --- Event Handling ---
    for event in pygame.event.get():
        if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            running = False
        if event.type == KEYDOWN:
            if event.key == K_m:
                USE_AI = not USE_AI if model else False
                print(f"AI Mode: {'ON' if USE_AI else 'OFF'}")
            if event.key == K_a:
                AUTO_PILOT = not AUTO_PILOT
                print(f"Auto-Pilot Mode: {'ON' if AUTO_PILOT else 'OFF'}")

    # --- Input Selection (AI or Manual) ---
    motor_on_flags = [False, False, False, False]
    if AUTO_PILOT:
        # --- Auto-Pilot Logic ---
        # P-controller for stability and altitude
        
        # 1. Stability Correction (Pitch & Roll)
        pitch_correction_flags = [False, False, False, False]
        if pitch > 1.5: # Nose is up, fire front motors to push it down
            pitch_correction_flags[0] = True # TL
            pitch_correction_flags[1] = True # TR
        elif pitch < -1.5: # Nose is down, fire back motors to push it up
            pitch_correction_flags[2] = True # BR
            pitch_correction_flags[3] = True # BL

        roll_correction_flags = [False, False, False, False]
        if roll > 1.5: # Right side is up, fire left motors to push it down
            roll_correction_flags[0] = True # TL
            roll_correction_flags[3] = True # BL
        elif roll < -1.5: # Left side is up, fire right motors to push it down
            roll_correction_flags[1] = True # TR
            roll_correction_flags[2] = True # BR
        
        stability_flags = [p or r for p, r in zip(pitch_correction_flags, roll_correction_flags)]

        # 2. Altitude Control
        alt_error = 100.0 - altitude
        
        if alt_error > 2.0: # Too low, need to ascend
            # Use stability corrections on top of a base upward thrust
            base_thrust_flags = [True, True, True, True]
            motor_on_flags = [b or s for b, s in zip(base_thrust_flags, stability_flags)]
        elif alt_error < -2.0: # Too high, need to descend
            # Cut all motors for rapid descent
            motor_on_flags = [False, False, False, False]
        else: # Altitude is in the target zone, focus purely on stability
            motor_on_flags = stability_flags

    elif USE_AI and model:
        # Create observation from current state (vertical_velocity removed)
        obs = np.array([pitch, roll, altitude, *motor_output], dtype=np.float32)
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        print(action)
        motor_on_flags = [bool(a) for a in action]
    else:
        # Get action from keyboard
        keys = pygame.key.get_pressed()
        key_map = [K_1, K_2, K_3, K_4]
        motor_on_flags = [keys[key_map[i]] for i in range(4)]

    # --- Physics Update ---
    # 1. Update motor outputs based on flags (Consistent with drone_env.py)
    for i in range(4):
        if motor_on_flags[i]:
            motor_output[i] += INCREASE_RATE * dt
        else: # recover
            if motor_output[i] > BASE_OUTPUT:
                motor_output[i] -= RECOVER_RATE * dt
            elif motor_output[i] < BASE_OUTPUT:
                motor_output[i] = BASE_OUTPUT
    
    motor_output = [np.clip(m, BASE_OUTPUT, MAX_OUTPUT) for m in motor_output]

    # 2. Update pitch and roll from motor outputs
    TL, TR, BR, BL = motor_output
    pitch = (BR + BL) - (TL + TR)
    roll  = (TR + BR) - (TL + BL)

    # 3. Update altitude (simplified model)
    force = LIFT_COEFF * (np.array(motor_output) ** 2)
    total_lift = np.sum(force)
    lift_diff = total_lift - HOVER_LIFT
    if lift_diff < 0:
        lift_diff *= DESCENT_MULTIPLIER
    altitude += lift_diff * ALTITUDE_CONTROL_SCALE * dt

    # 4. Enforce boundaries
    altitude = np.clip(altitude, MIN_ALT, MAX_ALT)

    # --- Rendering ---
    screen.fill((0, 0, 0))

    # UI Text (add AI status)
    labels = ["TL", "TR", "BR", "BL"]
    start_y = 40
    line_gap = 55
    force_list = [LIFT_COEFF * (m**2) for m in motor_output]

    for i in range(4):
        y = start_y + i*line_gap
        m = font.render(f"{labels[i]} Motor: {motor_output[i]:.2f}", True, (255, 255, 0))
        f = font.render(f"Lift: {force_list[i]:.2f}", True, (0, 200, 255))
        screen.blit(m, (40, y))
        screen.blit(f, (40, y+28))

    total_text = font.render(f"Total Lift: {total_lift:.2f}", True, (100,255,100))
    alt_text   = font.render(f"Altitude: {altitude:.2f}", True, (150,200,255))
    ai_mode_text = font.render(f"AI Mode: {'ON' if USE_AI else 'OFF'} (Press M)", True, (255, 100, 100))
    auto_pilot_text = font.render(f"Auto-Pilot: {'ON' if AUTO_PILOT else 'OFF'} (Press A)", True, (255, 100, 100))
    screen.blit(total_text, (40, 350))
    screen.blit(alt_text, (40, 390))
    screen.blit(ai_mode_text, (40, 430))
    screen.blit(auto_pilot_text, (40, 450))

    # 3D Rendering
    center_x = 650
    center_y = 250

    draw_grid(screen, center_x, center_y, altitude, DEFAULT_VIEW_PITCH)

    render_pitch = pitch * 0.01 + DEFAULT_VIEW_PITCH
    render_roll = roll * 0.01

    transformed = []
    for v in box_vertices:
        rv = rotate_vertex(v, render_pitch, render_roll)
        pv = project_to_2d(rv)
        transformed.append((int(center_x+pv[0]), int(center_y+pv[1])))

    for e in box_edges:
        pygame.draw.line(screen, (220,220,220), transformed[e[0]], transformed[e[1]], 2)

    draw_crosshair(screen, center_x, center_y, render_pitch, render_roll)

    pygame.display.flip()

pygame.quit()
