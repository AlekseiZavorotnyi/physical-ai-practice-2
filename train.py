"""Обучение PPO для PandaPickCube в MuJoCo на CPU."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from rsl_rl.runners import OnPolicyRunner
from config import EXPERIMENTS, build_runner_cfg, reward_scales
from device_utils import Panda, default_num_envs, model, setup_cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_name", choices=EXPERIMENTS, default="baseline")
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--max_iters", type=int, default=61)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.seed < 0 or args.save_interval < 1:
        parser.error("Проверьте seed и интервал сохранения.")
    n = args.num_envs
    if n is None:
        n = default_num_envs(args.exp_name)
    if n < 1 or args.max_iters < 4:
        parser.error("Нужна хотя бы одна среда и минимум 4 итерации для полного эпизода.")

    out = args.root / args.exp_name
    if out.exists() and any(out.iterdir()):
        parser.error(f"Папка {out} уже содержит результаты. Перенесите их перед повторным запуском.")
    device = setup_cpu(args.seed)
    scales = reward_scales(args.exp_name)
    cfg = build_runner_cfg(args.max_iters, args.seed, args.save_interval)
    env = Panda(model(), n, scales, np.random.SeedSequence(args.seed).spawn(n))
    out.mkdir(parents=True, exist_ok=True)
    params = dict(name=args.exp_name, n=n, scales=scales, runner=cfg)
    (out/"config.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    runner = OnPolicyRunner(env, cfg, str(out), device=device)
    runner.logger.git_status_repos = []
    start = time.perf_counter()
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=False)
    elapsed = time.perf_counter() - start
    (out/"metrics.json").write_text(json.dumps({"seconds": elapsed}), encoding="utf-8")
    print(f"Train/mean_reward = {np.mean(runner.logger.rewbuffer):.2f}")
    print(f"Время обучения = {elapsed:.2f} с")
    print(f"Модель сохранена в {out / f'model_{args.max_iters-1}.pt'}")


if __name__ == "__main__":
    main()
