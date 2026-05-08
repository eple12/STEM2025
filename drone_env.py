import gym
from gym import spaces
import numpy as np
import math

# DRONE PARAMETERS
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

        # Action: 4 motors, each in {0,1} - User requested to keep this
        # 1 -> increase motor output
        # 0 -> only recover toward BASE_OUTPUT
        self.action_space = spaces.MultiBinary(4)

        # Observation: pitch, roll, altitude, motor_outputs (4)
        high = np.array([
            90.0,              # pitch
            90.0,              # roll
            MAX_ALT,           # altitude
            MAX_OUTPUT, MAX_OUTPUT, MAX_OUTPUT, MAX_OUTPUT # motor outputs
        ], dtype=np.float32)

        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.motor_output = np.array([BASE_OUTPUT]*4, dtype=np.float32)
        for i in range(4):
            self.motor_output[i] = self.np_random.uniform(low=BASE_OUTPUT, high=MAX_OUTPUT)

        self.altitude = self.np_random.uniform(low=40.0, high=180.0) # Start at a random altitude
        # self.pitch = self.np_random.uniform(low=-80.0, high=80.0)
        # self.roll = self.np_random.uniform(low=-80.0, high=80.0)

        TL, TR, BR, BL = self.motor_output

        # Pitch and roll dynamics (same as original)
        pitch_v = (BR + BL) - (TL + TR)
        roll_v  = (TR + BR) - (TL + BL)
        self.pitch = pitch_v
        self.roll  = roll_v

        return self._get_obs(), {}

    def step(self, action):
        dt = 1/20.0

        # action is 0 or 1 for each motor - Reverted to original logic
        for i in range(4):
            if action[i] == 1:
                # increase motor output
                self.motor_output[i] += INCREASE_RATE * dt
            else:
                # recover downward toward BASE_OUTPUT
                if self.motor_output[i] > BASE_OUTPUT:
                    self.motor_output[i] -= RECOVER_RATE * dt
                if self.motor_output[i] < BASE_OUTPUT:
                    self.motor_output[i] = BASE_OUTPUT

        self.motor_output = np.clip(self.motor_output, BASE_OUTPUT, MAX_OUTPUT)

        TL, TR, BR, BL = self.motor_output

        # Pitch and roll dynamics (same as original)
        pitch_v = (BR + BL) - (TL + TR)
        roll_v  = (TR + BR) - (TL + BL)
        self.pitch = pitch_v
        self.roll  = roll_v

        # Altitude physics (simplified)
        force = LIFT_COEFF * (self.motor_output ** 2)
        total_lift = np.sum(force)
        lift_diff = total_lift - HOVER_LIFT
        if lift_diff < 0:
            lift_diff *= DESCENT_MULTIPLIER

        # Directly affect altitude, bypassing velocity
        self.altitude += lift_diff * ALTITUDE_CONTROL_SCALE * dt

        # --- Reward Calculation ---

        # 1. Altitude Reward: Encourage staying at 100m.
        alt_target = 100.0
        alt_error = abs(self.altitude - alt_target)
        # Normalize error over a reasonable range (e.g., from target to MAX_ALT or MIN_ALT)
        alt_error_normalized = alt_error / (MAX_ALT - alt_target) # max alt_error can be 80 (20-100) or 100 (100-200)
        alt_reward = max(0.0, 1.0 - alt_error_normalized**0.5) # Use power to make it steeper near target

        # 2. Stability Reward: Encourage 0 pitch and roll.
        # Max possible pitch/roll is around 80. So max sum is 160.
        max_total_angle_error = 160.0
        angle_error_normalized = (abs(self.pitch) + abs(self.roll)) / max_total_angle_error
        stability_reward = max(0.0, 1.0 - angle_error_normalized)

        reward = alt_reward * 2.0 + stability_reward * 1.5 # Give more weight to altitude, total max 3.0

        # --- Termination and Truncation ---

        terminated = False
        truncated = False

        # Terminate if it hits boundaries or flips over
        if not (MIN_ALT < self.altitude < MAX_ALT):
            reward -= 30.0 # Large penalty for hitting boundaries
            terminated = True

        # if abs(self.pitch) > MAX_ANGLE or abs(self.roll) > MAX_ANGLE:
        #     reward -= 15.0 # Large penalty for instability
        #     terminated = True

        # The original environment did not have truncation, keeping it false.

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        return np.array([
            self.pitch,
            self.roll,
            self.altitude,
            *self.motor_output
        ], dtype=np.float32)