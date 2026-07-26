from stable_baselines3 import PPO
from src.obstacle_env import ObstacleAvoidanceEnv
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

model = PPO.load("ppo_robot_planner")
env = ObstacleAvoidanceEnv(seed=7)  # меняй seed — меняется карта
obs, _ = env.reset()

total_reward = 0
for step in range(300):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    print(f"step {step:3d} | pos={env.pos.round(2)} | r={reward:+.2f} | clearance={info['min_clearance']:.2f}")
    if terminated or truncated:
        result = "✅ ДОЕХАЛ" if info["reached_goal"] else "💥 ВРЕЗАЛСЯ" if info["collided"] else "⏱ ВРЕМЯ"
        print(f"\n{result} | шагов: {step+1} | путь: {info['path_length']:.2f}м | total_r: {total_reward:.2f}")
        break



env = ObstacleAvoidanceEnv(seed=42)
obs, _ = env.reset()
trajectory = [env.pos.copy()]

for _ in range(300):
    action, _ = model.predict(obs, deterministic=True)
    obs, _, terminated, truncated, info = env.step(action)
    trajectory.append(env.pos.copy())
    if terminated or truncated:
        break

traj = np.array(trajectory)
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(0, env.arena_size); ax.set_ylim(0, env.arena_size)

for obs_c in env.obstacles:
    ax.add_patch(patches.Circle(obs_c, env.obstacle_radius, color='red', alpha=0.5))

ax.plot(traj[:,0], traj[:,1], 'b-', linewidth=1.5, label='траектория')
ax.plot(*env.start, 'go', markersize=10, label='старт')
ax.plot(*env.goal,  'r*', markersize=14, label='цель')
ax.legend(); ax.set_title('PPO agent trajectory'); ax.set_aspect('equal')
plt.savefig('trajectory.png', dpi=150)
plt.show()