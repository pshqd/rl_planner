# RL Collision Avoidance / Path Planning Demo

Демонстрация связки Gymnasium + Stable-Baselines3 PPO с задачей collision avoidance/path planning.

## Файлы
- `obstacle_env.py` — 2D-окружение (occupancy-grid-подобное): агент с позицией/скоростью, статичные круглые препятствия, цель.
- `train_ppo.py` — обучение PPO со стандартными гиперпараметрами SB3, логирование ep_rew_mean/ep_len_mean/approx_kl.
- `evaluate_baselines.py` — сравнение PPO vs greedy vs A* по success rate / path length / collisions.
- `training_metrics.csv`, `baseline_comparison.csv` — результаты.
- `training_curves.png`, `baseline_comparison.png` — графики.

## Запуск
```
pip install gymnasium stable-baselines3
python train_ppo.py
python evaluate_baselines.py
```
