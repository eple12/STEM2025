import pygame, sys
from pygame.locals import *

pygame.init()
screen = pygame.display.set_mode((600, 450))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 40)

# Motor index: 0=TL, 1=TR, 2=BR, 3=BL
motor_output = [10.0, 10.0, 10.0, 10.0]

BASE_OUTPUT = 10.0
MAX_OUTPUT = 50.0
INCREASE_RATE = 5.0
RECOVER_RATE = 7.5

TILT_GAIN = 0.15
LIFT_COEFF = 0.02     # lifting force scale factor

running = True
while running:
    dt = clock.tick(60) / 1000.0

    for event in pygame.event.get():
        if event.type == QUIT:
            running = False
        elif event.type == KEYDOWN and event.key == K_ESCAPE:
            running = False

    keys = pygame.key.get_pressed()

    # Motor control via 1~4 keys
    key_map = [K_1, K_2, K_3, K_4]

    for i in range(4):
        if keys[key_map[i]]:
            motor_output[i] += INCREASE_RATE * dt
            motor_output[i] = min(motor_output[i], MAX_OUTPUT)
        else:
            if motor_output[i] > BASE_OUTPUT:
                motor_output[i] -= RECOVER_RATE * dt
            if motor_output[i] < BASE_OUTPUT:
                motor_output[i] = BASE_OUTPUT

    # Compute tilt
    TL, TR, BR, BL = motor_output

    pitch = (BR + BL) - (TL + TR)
    roll  = (TR + BR) - (TL + BL)

    tilt = [
        -(pitch + roll) * TILT_GAIN,   # TL
        -(pitch - roll) * TILT_GAIN,   # TR
        +(pitch + roll) * TILT_GAIN,   # BR
        +(pitch - roll) * TILT_GAIN    # BL
    ]

    # Compute lifting force
    force = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        force[i] = LIFT_COEFF * (motor_output[i] ** 2)

    total_lift = sum(force)

    # Draw
    screen.fill((0, 0, 0))

    labels = ["TL", "TR", "BR", "BL"]
    pos = [(50, 50), (350, 50), (350, 250), (50, 250)]

    for i in range(4):
        m = font.render(f"{labels[i]} Motor: {motor_output[i]:.2f}", True, (255, 255, 0))
        t = font.render(f"Tilt: {tilt[i]:+.2f}", True, (255, 255, 255))
        f = font.render(f"Lift: {force[i]:.2f}", True, (0, 200, 255))

        screen.blit(m, (pos[i][0], pos[i][1]))
        screen.blit(t, (pos[i][0], pos[i][1] + 35))
        screen.blit(f, (pos[i][0], pos[i][1] + 70))

    total_text = font.render(f"Total Lift: {total_lift:.2f}", True, (100, 255, 100))
    screen.blit(total_text, (180, 380))

    pygame.display.flip()

pygame.quit()
