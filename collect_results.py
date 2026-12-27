"""Читаем исходные журналы TensorBoard без повторного обучения."""
import argparse
import csv
import json
from pathlib import Path

from config import EXPERIMENTS
from experiments import arguments


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(src, dest):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = json.loads((src/"config.json").read_text(encoding="utf-8"))
    metrics = json.loads((src/"metrics.json").read_text(encoding="utf-8"))
    runner = cfg["runner"]
    last = runner["max_iterations"] - 1
    dest.mkdir(exist_ok=True, parents=True)
    events = EventAccumulator(str(src)).Reload()
    reward = {s.step: s.value for s in events.Scalars("Train/mean_reward")}
    learning = {s.step: s.value for s in events.Scalars("Perf/learning_time")}
    history = [dict(step=s.step, steps=(s.step+1)*cfg["n"]*runner["num_steps_per_env"],
                    train_mean_reward=reward.get(s.step, ""),
                    rollout_s=s.value, ppo_s=learning[s.step])
               for s in events.Scalars("Perf/collection_time")]
    if len(history) != last+1 or last not in reward or max(reward) != last:
        raise ValueError(f"Неполный журнал {src}")
    args = arguments(cfg["name"], cfg["n"], last+1, runner["seed"], runner["save_interval"])
    run = dict(name=cfg["name"], envs=cfg["n"], iterations=last+1, seed=runner["seed"],
               seconds=metrics["seconds"], scales=cfg["scales"], evaluation_seeds=list(range(42,52)),
               command="python " + " ".join(args))
    for name, obj in (("run",run), ("config",runner)):
        (dest/(name+".json")).write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8")
    write_csv(dest/"training.csv", history)
    print(src.name, len(history), round(reward[last], 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("reproduced"))
    a = p.parse_args()
    for name in EXPERIMENTS:
        collect(a.logs/name, a.out/name)
