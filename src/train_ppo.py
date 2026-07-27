"""
Step 3: train PPO on the obstacle-avoidance environment with standard
SB3 hyperparameters, and log the three diagnostic curves the task asks for:
ep_rew_mean, ep_len_mean, approx_kl.
"""
import argparse
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from src.obstacle_env import ObstacleAvoidanceEnv


class MetricsLogger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        buf = self.model.ep_info_buffer
        ep_rew_mean = float(np.mean([e["r"] for e in buf])) if buf else None
        ep_len_mean = float(np.mean([e["l"] for e in buf])) if buf else None
        approx_kl = self.model.logger.name_to_value.get("train/approx_kl")
        self.rows.append({
            "timesteps": self.num_timesteps,
            "ep_rew_mean": ep_rew_mean,
            "ep_len_mean": ep_len_mean,
            "approx_kl": approx_kl,
        })


def make_env(n_obstacles: int = 6):
    return Monitor(ObstacleAvoidanceEnv(n_obstacles=n_obstacles, seed=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-obstacles", type=int, default=6)
    parser.add_argument("--n-steps", type=int, default=2048)
    args = parser.parse_args()

    env = make_env(n_obstacles=args.n_obstacles)
    callback = MetricsLogger()

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=args.n_steps,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
    )
    model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save("ppo_robot_planner")

    df = pd.DataFrame(callback.rows)
    df.to_csv("training_metrics.csv", index=False)
    print(df.tail(15))