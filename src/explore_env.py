# python -c "..." или в отдельном файле explore_env.py
from src.obstacle_env import ObstacleAvoidanceEnv
import numpy as np

env = ObstacleAvoidanceEnv(seed=42)
obs, _ = env.reset()

print(f"Арена: {env.arena_size}×{env.arena_size}")
print(f"Старт: {env.start.round(2)}")
print(f"Цель:  {env.goal.round(2)}")
print(f"Препятствия:\n{env.obstacles.round(2)}")
print(f"Observation shape: {obs.shape}")
print(f"Первый obs: {obs.round(3)}")

# несколько случайных шагов
total_reward = 0
for i in range(10):
    action = env.action_space.sample()  # случайное действие
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    print(f"step {i+1}: pos={env.pos.round(2)}, reward={reward:.3f}, clearance={info['min_clearance']:.2f}")
    if terminated or truncated:
        break

print(f"\nTotal reward за 10 шагов: {total_reward:.3f}")