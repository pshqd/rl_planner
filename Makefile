.PHONY: install explore train eval touch all clean help

# ─── Setup ──────────────────────────────────────────────────────────────────

install:  ## Установить зависимости через uv
	uv sync

# ─── Experiments ────────────────────────────────────────────────────────────

explore:  ## Исследовать среду: параметры арены + 10 случайных шагов
	uv run python -m src.explore_env

train:  ## Обучить PPO-агента (100k шагов, ~3-5 мин)
	uv run python -m src.train_ppo

eval:  ## Сравнить PPO vs Greedy vs A* (50 эпизодов каждый)
	uv run python -m src.evaluate_baselines

touch:  ## Запустить инференс обученной модели + нарисовать траекторию
	uv run python -m src.touch_model

all: install train eval  ## Полный цикл: установка → обучение → оценка

# ─── Параметры для экспериментов ────────────────────────────────────────────

train-long:  ## Обучить дольше (500k шагов)
	uv run python -m src.train_ppo --timesteps 1000000

train-curriculum:  ## Обучить с 2 препятствиями (curriculum start)
	uv run python -m src.train_ppo --n-obstacles 2

# ─── Утилиты ────────────────────────────────────────────────────────────────

clean:  ## Удалить артефакты обучения (модель, графики, csv)
	rm -rf artifacts/
	rm -f ppo_robot_planner.zip baseline_comparison.csv baseline_comparison.png

help:  ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'