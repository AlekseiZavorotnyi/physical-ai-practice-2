"""Детерминированная проверка PPO на одинаковых сценах PandaPickCube."""
import argparse
from pathlib import Path

import numpy as np
import torch

from config import BASE
from device_utils import Panda, model


def load_actor(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor = torch.nn.Sequential(
        torch.nn.Linear(66, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 8),
    )
    weights = {key.removeprefix("mlp."): value
               for key, value in checkpoint["actor_state_dict"].items()
               if key.startswith("mlp.")}
    actor.load_state_dict(weights)
    return actor.eval()


@torch.inference_mode()
def evaluate(actor, episodes=10, seed=42):
    env = Panda(model(), episodes, BASE, range(seed, seed + episodes))
    obs = env.get_observations()
    goals = np.array([d.mocap_pos[0] for d in env.data])
    start = np.array([d.qpos[9:12] for d in env.data])
    final = start.copy()
    peak = start[:, 2].copy()
    closest = np.full(episodes, np.inf)
    active = np.ones(episodes, dtype=bool)
    steps = np.zeros(episodes, dtype=int)
    clear, pose, returns = np.zeros((3, episodes))
    for t in range(1, env.max_episode_length + 1):
        obs, reward, done, _ = env.step(actor(obs["state"]), auto_reset=False)
        steps += active
        final[active] = env.fields[0][active, 9:12]
        peak = np.maximum(peak, final[:, 2])
        closest[active] = np.minimum(closest[active], env.dist[active])
        clear += active * env.clear
        pose += active * env.pose_err
        returns += active * reward.numpy()
        active &= ~done.numpy()
        if not active.any():
            break
    rows = []
    for i, (box, target) in enumerate(zip(start, goals)):
        error = np.linalg.norm(final[i] - target)
        rows.append(dict(seed=seed+i, steps=steps[i], success=int(error < .05),
                         grasp=int(peak[i] > .20), final_error_m=error, peak_z_m=peak[i],
                         min_grip_distance_m=closest[i], floor_free_ratio=clear[i]/steps[i],
                         mean_arm_deviation_rad=pose[i]/steps[i], base_return=returns[i],
                         cube_x=box[0], cube_y=box[1], target_x=target[0],
                         target_y=target[1], target_z=target[2]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0:
        parser.error("Укажите положительное число эпизодов и неотрицательный seed.")
    torch.set_num_threads(1)
    rows = evaluate(load_actor(args.checkpoint), args.episodes, args.seed)
    for row in rows:
        print(f"seed {row['seed']}   ошибка {row['final_error_m'] * 100:.2f} см")
    print(f"Захваты = {sum(r['grasp'] for r in rows)}/{len(rows)}")
    print(f"success rate = {sum(r['success'] for r in rows)}/{len(rows)}")
