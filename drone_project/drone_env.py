import gym
from gym import spaces
import numpy as np
import math

BASE_OUTPUT = 10.0
MAX_OUTPUT = 50.0
INCREASE_RATE = 15.0
RECOVER_RATE = 60.0
LIFT_COEFF = 0.06
HOVER_LIFT = 24.5
DESCENT_MULTIPLIER = 150.0

ALTITUDE_CONTROL_SCALE = 0.5

MAX_ALT = 200.0
MIN_ALT = 20.0

MAX_ANGLE = 45.0 # Max pitch/roll in degrees before episode terminates

class DroneEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self):
        super().__init__()

        # Action: 4 motors, each in {0,1}
        # 1 -> increase motor output
        # 0 -> only recover toward BASE_OUTPUT
        self.action_space = spaces.MultiBinary(4)

        # Observation: pitch, roll, altitude, motor_outputs (4)
        high = np.array([
            90.0,
            90.0,
            MAX_ALT,
            MAX_OUTPUT, MAX_OUTPUT, MAX_OUTPUT, MAX_OUTPUT
        ], dtype=np.float32)

        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.motor_output = np.array([BASE_OUTPUT]*4, dtype=np.float32)
        for i in range(4):
            self.motor_output[i] = self.np_random.uniform(low=BASE_OUTPUT, high=MAX_OUTPUT)

        self.altitude = self.np_random.uniform(low=40.0, high=180.0)

        TL, TR, BR, BL = self.motor_output

        pitch_v = (BR + BL) - (TL + TR)
        roll_v  = (TR + BR) - (TL + BL)
        self.pitch = pitch_v
        self.roll  = roll_v

        return self._get_obs(), {}

    def step(self, action):
        dt = 1/20.0

        for i in range(4):
            if action[i] == 1:
                self.motor_output[i] += INCREASE_RATE * dt
            else:
                if self.motor_output[i] > BASE_OUTPUT:
                    self.motor_output[i] -= RECOVER_RATE * dt
                if self.motor_output[i] < BASE_OUTPUT:
                    self.motor_output[i] = BASE_OUTPUT

        self.motor_output = np.clip(self.motor_output, BASE_OUTPUT, MAX_OUTPUT)

        TL, TR, BR, BL = self.motor_output

        pitch_v = (BR + BL) - (TL + TR)
        roll_v  = (TR + BR) - (TL + BL)
        self.pitch = pitch_v
        self.roll  = roll_v

        force = LIFT_COEFF * (self.motor_output ** 2)
        total_lift = np.sum(force)
        lift_diff = total_lift - HOVER_LIFT
        if lift_diff < 0:
            lift_diff *= DESCENT_MULTIPLIER

        self.altitude += lift_diff * ALTITUDE_CONTROL_SCALE * dt

        alt_target = 100.0
        alt_error = abs(self.altitude - alt_target)
        alt_error_normalized = alt_error / (MAX_ALT - alt_target)
        alt_reward = max(0.0, 1.0 - alt_error_normalized**0.5)

        max_total_angle_error = 160.0
        angle_error_normalized = (abs(self.pitch) + abs(self.roll)) / max_total_angle_error
        stability_reward = max(0.0, 1.0 - angle_error_normalized)

        reward = alt_reward * 2.0 + stability_reward * 1.5

        terminated = False
        truncated = False

        if not (MIN_ALT < self.altitude < MAX_ALT):
            reward -= 30.0
            terminated = True

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        return np.array([
            self.pitch,
            self.roll,
            self.altitude,
            *self.motor_output
        ], dtype=np.float32)