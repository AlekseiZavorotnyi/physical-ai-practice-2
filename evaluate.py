"""Проверка пяти финальных политик в одинаковых условиях."""
import argparse
import json
from pathlib import Path

import torch

from collect_results import write_csv
from config import EXPERIMENTS
from inference import evaluate, load_actor


def export(src, dest):
    cfg = json.loads((src/"config.json").read_text(encoding="utf-8"))
    last = cfg["runner"]["max_iterations"] - 1
    actor = load_actor(src/f"model_{last}.pt")
    episodes = evaluate(actor, episodes=10, seed=42)
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest/"episodes.csv", episodes)
    print(src.name, f"SR = {sum(ep['success'] for ep in episodes)}/10", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("reproduced"))
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in EXPERIMENTS:
        export(args.logs/name, args.out/name)
