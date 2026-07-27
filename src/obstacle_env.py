"""
2D collision-avoidance / path-planning environment (Gymnasium API).

Agent: point mass with position (x, y) and velocity (vx, vy) in a bounded
2D arena. Action: continuous acceleration/velocity delta. Static circular
obstacles are randomized per episode. Goal: reach the target point without
colliding with obstacles, minimizing path length and jerk.

This is a minimal, readable reference implementation intended to demonstrate
RL-library + gym-environment integration for a collision-avoidance/path
planning task, not a production planner.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ObstacleAvoidanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        arena_size: float = 8.0,
        n_obstacles: int = 2,
        obstacle_radius: float = 0.6,
        agent_radius: float = 0.2,
        max_speed: float = 1.0,
        max_accel: float = 0.3,
        dt: float = 0.1,
        max_steps: int = 300,
        goal_tolerance: float = 0.3,
        seed: int | None = None,
    ):
        super().__init__()
        self.arena_size = arena_size
        self.n_obstacles = n_obstacles
        self.obstacle_radius = obstacle_radius
        self.agent_radius = agent_radius
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.dt = dt
        self.max_steps = max_steps
        self.goal_tolerance = goal_tolerance

        # Action: acceleration in x,y, normalized to [-1, 1] -> scaled by max_accel
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation: [pos(2), vel(2), goal_rel(2), nearest_k_obstacles_rel(2*k)]
        self.k_nearest = 4
        obs_dim = 2 + 2 + 2 + 2 * self.k_nearest
        high = np.full(obs_dim, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def _sample_free_point(self, rng, exclude_points, min_clearance):
        for _ in range(200):
            p = rng.uniform(0.5, self.arena_size - 0.5, size=2)
            if all(np.linalg.norm(p - q) > min_clearance for q in exclude_points):
                return p
        return rng.uniform(0.5, self.arena_size - 0.5, size=2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self._rng if seed is None else np.random.default_rng(seed)
        self._rng = rng

        self.start = self._sample_free_point(rng, [], 0)
        self.goal = self._sample_free_point(rng, [self.start], 3.0)

        self.obstacles = []
        placed = [self.start, self.goal]
        for _ in range(self.n_obstacles):
            c = self._sample_free_point(rng, placed, self.obstacle_radius + self.agent_radius + 0.5)
            self.obstacles.append(c)
            placed.append(c)
        self.obstacles = np.array(self.obstacles)

        self.pos = self.start.copy()
        self.vel = np.zeros(2, dtype=np.float32)
        self.prev_vel = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.path_length = 0.0
        self.prev_dist_to_goal = np.linalg.norm(self.goal - self.pos)

        return self._get_obs(), {}

    def _get_obs(self):
        goal_rel = self.goal - self.pos
        obs_rel = self.obstacles - self.pos
        dists = np.linalg.norm(obs_rel, axis=1)
        order = np.argsort(dists)[: self.k_nearest]
        nearest = obs_rel[order].flatten()
        if len(nearest) < 2 * self.k_nearest:
            nearest = np.pad(nearest, (0, 2 * self.k_nearest - len(nearest)), constant_values=self.arena_size)
        return np.concatenate([self.pos, self.vel, goal_rel, nearest]).astype(np.float32)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        accel = action * self.max_accel

        self.prev_vel = self.vel.copy()
        self.vel = self.vel + accel * self.dt
        speed = np.linalg.norm(self.vel)
        if speed > self.max_speed:
            self.vel = self.vel / speed * self.max_speed

        new_pos = self.pos + self.vel * self.dt
        new_pos = np.clip(new_pos, 0.0, self.arena_size)

        step_dist = np.linalg.norm(new_pos - self.pos)
        self.path_length += step_dist
        self.pos = new_pos
        self.steps += 1

        dist_to_goal = np.linalg.norm(self.goal - self.pos)
        dist_to_obstacles = np.linalg.norm(self.obstacles - self.pos, axis=1) - self.obstacle_radius - self.agent_radius
        min_clearance = dist_to_obstacles.min() if len(dist_to_obstacles) else np.inf

        collided = min_clearance < 0.0
        reached_goal = dist_to_goal < self.goal_tolerance
        truncated = self.steps >= self.max_steps

        # ---- Reward design ----
        progress_reward = (self.prev_dist_to_goal - dist_to_goal) * 10.0
        self.prev_dist_to_goal = dist_to_goal

        collision_penalty = -20.0 if collided else 0.0
        proximity_penalty = -1.0 * max(0.0, 0.5 - min_clearance) if min_clearance < 0.5 else 0.0
        jerk_penalty = -0.05 * np.linalg.norm(self.vel - self.prev_vel)
        time_penalty = -0.01
        goal_bonus = 20.0 if reached_goal else 0.0

        reward = (
            progress_reward
            + collision_penalty
            + proximity_penalty
            + jerk_penalty
            + time_penalty
            + goal_bonus
        )

        terminated = bool(collided or reached_goal)
        info = {
            "collided": collided,
            "reached_goal": reached_goal,
            "path_length": self.path_length,
            "min_clearance": float(min_clearance),
        }
        return self._get_obs(), float(reward), terminated, truncated, info
