"""Запуск серии PPO с изолированными журналами и общим seed."""
import argparse
from pathlib import Path
import subprocess
import sys

from config import EXPERIMENTS


def arguments(name, envs, iterations=61, seed=1, interval=50):
    return ["train.py", "--exp_name", name, "--max_iters", str(iterations),
            "--num_envs", str(envs), "--seed", str(seed), "--save_interval", str(interval)]


def main():
    from device_utils import default_num_envs, prepare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=EXPERIMENTS)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if len(set(args.names)) != len(args.names):
        parser.error("Укажите каждое имя один раз.")
    for name in args.names:
        dest = args.root / name
        if dest.exists() and any(dest.iterdir()):
            parser.error(f"Папка {dest} занята. Выберите другой --root.")
    prepare()
    for name in args.names:
        cmd = arguments(name, default_num_envs(name))
        print("python", *cmd, flush=True)
        subprocess.run([sys.executable, *cmd, "--root", str(args.root)], check=True)


if __name__ == "__main__":
    main()
