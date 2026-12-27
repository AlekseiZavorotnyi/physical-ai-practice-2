"""Сводка пяти запусков из сохранённых CSV и JSON, без загрузки весов."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from config import EXPERIMENTS


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(source):
    rows = []
    scenes = None
    for name in EXPERIMENTS:
        folder = source/name
        cfg = json.loads((folder/"run.json").read_text(encoding="utf-8"))
        episodes = read(folder/"episodes.csv")
        history = read(folder/"training.csv")
        positions = [[float(ep[k]) for k in ("seed", "cube_x", "cube_y", "target_x",
                                               "target_y", "target_z")] for ep in episodes]
        if scenes is None:
            scenes = positions
        if scenes != positions or [p[0] for p in positions] != list(range(42, 52)):
            raise ValueError(f"Разные начальные сцены в {name}")
        if len(history) != cfg["iterations"] or cfg["name"] != name:
            raise ValueError(f"Неверный журнал в {name}")
        score = float(history[-1]["train_mean_reward"])
        wins = sum(float(ep["final_error_m"]) < .05 for ep in episodes)
        if not rows:
            base, first = score, wins

        def average(field, factor=1):
            return round(factor * fmean(float(e[field]) for e in episodes), 6)

        rows.append(dict(experiment=name, envs=cfg["envs"], iterations=len(history),
                         seconds=round(cfg["seconds"], 2), mean_reward=round(score, 2),
                         delta_reward=round(score-base, 2), successes=wins, episodes=len(episodes),
                         delta_sr_pp=10*(wins-first), evaluation_reward=average("base_return"),
                         near=sum(float(e["min_grip_distance_m"]) < .012 for e in episodes),
                         grasps=sum(float(e["peak_z_m"]) > .20 for e in episodes),
                         grip_gap_cm=average("min_grip_distance_m", 100),
                         final_error_cm=average("final_error_m", 100),
                         floor_free_pct=average("floor_free_ratio", 100),
                         deviation_rad=average("mean_arm_deviation_rad")))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("reproduced"))
    p.add_argument("--out", type=Path, default=Path("reproduced"))
    args = p.parse_args()
    rows = summarize(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.out/"summary.csv")
