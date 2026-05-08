import os
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from drone_env import DroneEnv

def make_env():
    return DroneEnv()

if __name__ == "__main__":
    # Define model directory
    model_dir = "a2c_drone_models"
    os.makedirs(model_dir, exist_ok=True)

    # Define tensorboard log directory
    log_dir = "a2c_drone_tb_logs"
    os.makedirs(log_dir, exist_ok=True)

    env = DummyVecEnv([make_env])

    # A2C for discrete action spaces
    model = A2C(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=7e-4, # A common learning rate for A2C
        n_steps=5,          # Number of steps to run for each environment per update
        gamma=0.99,
        ent_coef=0.01,      # Entropy coefficient for exploration
        tensorboard_log=log_dir
    )

    # Checkpoint callback to save model periodically
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=model_dir,
                                             name_prefix="a2c_drone")

    total_timesteps = 200_000
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    model.save(os.path.join(model_dir, "a2c_drone_responsive"))
    print("Training finished. Model saved to", model_dir)

    print("\n--- Testing trained model in a few random environments ---")
    # Use the same environment creation function
    test_env = make_env()
    num_test_episodes = 10
    max_steps_per_episode = 100

    for i in range(num_test_episodes):
        obs, _ = test_env.reset()
        print(f"\n--- Episode {i+1} ---")
        for step in range(max_steps_per_episode):
            action, _ = model.predict(obs, deterministic=True)
            print(f"Step {step+1}: Action: {action}")
            obs, reward, terminated, truncated, info = test_env.step(action)
            if terminated or truncated:
                print("Episode finished.")
                break


