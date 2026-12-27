"""Проверки без весов модели и внешних наборов данных."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from collect_results import write_csv
from config import BASE, EXPERIMENTS, build_runner_cfg, reward_scales
from experiments import arguments
from summarize import summarize

ROOT = Path(__file__).resolve().parent


class ProjectTests(unittest.TestCase):
    def test_variants(self):
        expected = {"box_target_strong": {"box_target": 40.0},
                    "qpos_strong": {"robot_target_qpos": 30.0},
                    "no_floor_collision_x10": {"no_floor_collision": 2.5}}
        self.assertEqual(len(EXPERIMENTS), 5)
        for name in EXPERIMENTS:
            self.assertEqual(reward_scales(name), {**BASE, **expected.get(name, {})})
        self.assertEqual(BASE, dict(gripper_box=4., box_target=8., robot_target_qpos=.3,
                                    no_floor_collision=.25))

    def test_training_commands(self):
        text = (ROOT/"README.md").read_text(encoding="utf-8")
        cfg = build_runner_cfg(61)
        self.assertEqual(cfg["algorithm"]["learning_rate"], .001)
        for name in EXPERIMENTS:
            count = 32 if name == "half_envs" else 64
            self.assertIn("python " + " ".join(arguments(name, count)), text)
            steps = cfg["max_iterations"] * count * cfg["num_steps_per_env"]
            self.assertEqual(steps, 78080 if name == "half_envs" else 156160)

    def test_documents(self):
        page = (ROOT/"index.html").read_text(encoding="utf-8")
        for name in ["README.md", "HYPOTHESIS.md", "index.html"]:
            text = (ROOT/name).read_text(encoding="utf-8")
            for md, html in re.findall(r'\]\(([^)]+)\)|href="([^"]+)"', text):
                link = md or html
                if link.startswith("#"):
                    self.assertIn('id="' + link[1:] + '"', page)
                elif not link.startswith("https://"):
                    self.assertTrue((ROOT/link).is_file(), link)
        self.assertEqual(page.count("<table>"), 4)
        self.assertNotIn("| `baseline` |", page)

    def test_summary_thresholds(self):
        # Граничные значения для проверки строгих неравенств.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k, name in enumerate(EXPERIMENTS):
                path = root/name
                path.mkdir()
                cfg = dict(envs=64, name=name, iterations=1, seconds=1.)
                (path/"run.json").write_text(json.dumps(cfg), encoding="utf-8")
                write_csv(path/"training.csv", [dict(step=0, train_mean_reward=10+k)])
                rows = [dict(seed=seed, cube_x=0, cube_y=0, target_x=0, target_y=0,
                             target_z=.25, final_error_m=.04 if seed == 42 else .05,
                             min_grip_distance_m=.012, peak_z_m=.2, base_return=1.,
                             floor_free_ratio=1., mean_arm_deviation_rad=0.)
                        for seed in range(42,52)]
                write_csv(path/"episodes.csv", rows)
            summary = summarize(root)
            self.assertEqual(summary[-1]["delta_reward"], 4)
            for s in summary:
                self.assertEqual((s["successes"], s["near"], s["grasps"]), (1, 0, 0))
            rows[0]["target_x"] = 1
            write_csv(path/"episodes.csv", rows)
            with self.assertRaises(ValueError):
                summarize(root)


if __name__ == "__main__":
    unittest.main()
