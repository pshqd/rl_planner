"""
Step 4: compare trained PPO agent against a greedy (straight-line-to-goal)
baseline and a simple A* grid planner. Metrics: success rate, mean path
length, mean collision count, over N fixed evaluation seeds (same seeds
used for all methods for fair comparison).
"""
import numpy as np
import pandas as pd
import heapq
from stable_baselines3 import PPO
from src.obstacle_env import ObstacleAvoidanceEnv

N_EVAL_EPISODES = 50
GRID_RES = 0.25


def run_episode_ppo(model, seed):
    env = ObstacleAvoidanceEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    collisions = 0
    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if info["collided"]:
            collisions += 1
        if terminated or truncated:
            break
    return info["reached_goal"], info["path_length"], collisions


def run_episode_greedy(seed):
    env = ObstacleAvoidanceEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    collisions = 0
    for _ in range(env.max_steps):
        direction = env.goal - env.pos
        norm = np.linalg.norm(direction)
        action = direction / norm if norm > 1e-6 else np.zeros(2)
        obs, reward, terminated, truncated, info = env.step(action)
        if info["collided"]:
            collisions += 1
        if terminated or truncated:
            break
    return info["reached_goal"], info["path_length"], collisions


def astar_path(env, grid_res=GRID_RES):
    n = int(env.arena_size / grid_res) + 1

    def to_grid(p):
        return tuple(np.clip((p / grid_res).astype(int), 0, n - 1))

    def is_free(cell):
        p = np.array(cell) * grid_res
        for c in env.obstacles:
            if np.linalg.norm(p - c) < env.obstacle_radius + env.agent_radius:
                return False
        return True

    start, goal = to_grid(env.start), to_grid(env.goal)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    open_set = [(0, start)]
    g_score = {start: 0}
    came_from = {}
    visited = set()

    def heuristic(a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return [np.array(c) * grid_res for c in path]
        for dx, dy in neighbors:
            nb = (current[0] + dx, current[1] + dy)
            if not (0 <= nb[0] < n and 0 <= nb[1] < n):
                continue
            if not is_free(nb):
                continue
            step_cost = np.hypot(dx, dy)
            tentative = g_score[current] + step_cost
            if tentative < g_score.get(nb, np.inf):
                g_score[nb] = tentative
                came_from[nb] = current
                heapq.heappush(open_set, (tentative + heuristic(nb, goal), nb))
    return None


def run_episode_astar(seed):
    env = ObstacleAvoidanceEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    path = astar_path(env)
    if path is None:
        return False, env.path_length, 0
    collisions = 0
    for waypoint in path[1:]:
        for _ in range(20):
            direction = waypoint - env.pos
            norm = np.linalg.norm(direction)
            if norm < 0.05:
                break
            action = direction / norm
            obs, reward, terminated, truncated, info = env.step(action)
            if info["collided"]:
                collisions += 1
            if terminated or truncated:
                return info["reached_goal"], info["path_length"], collisions
    dist_final = np.linalg.norm(env.goal - env.pos)
    return dist_final < env.goal_tolerance, env.path_length, collisions


if __name__ == "__main__":
    model = PPO.load("ppo_robot_planner")
    seeds = list(range(1000, 1000 + N_EVAL_EPISODES))

    results = {"PPO": [], "Greedy": [], "A*": []}
    for seed in seeds:
        results["PPO"].append(run_episode_ppo(model, seed))
        results["Greedy"].append(run_episode_greedy(seed))
        results["A*"].append(run_episode_astar(seed))

    summary = []
    for name, eps in results.items():
        success = np.mean([e[0] for e in eps])
        path_len = np.mean([e[1] for e in eps])
        n_collisions = np.mean([e[2] for e in eps])
        summary.append({
            "method": name,
            "success_rate": success,
            "mean_path_length": path_len,
            "mean_collisions": n_collisions,
        })

    df = pd.DataFrame(summary)
    df.to_csv("baseline_comparison.csv", index=False)
    print(df)
