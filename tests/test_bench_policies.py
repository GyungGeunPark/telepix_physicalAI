"""CPU-only checks. All arrays below are synthetic, with no robot or simulator."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import bench_policies as bp


def synthetic(root):
    rng = np.random.default_rng(41)
    rows = []
    # The boundaries intentionally differ from the simulator. The reference
    # moves on each episode, and all held-out observations are disjoint.
    for j, task in enumerate(bp.TASKS):
        for seed in range(4):
            features = np.array([.5, -.1, .56, .1]) + rng.uniform(-.02, .02, 4)
            state = rng.normal(size=(34, 18))
            actions = np.zeros((34, 5))
            actions[:14, :2] = features[:2]
            actions[14:, :2] = features[2:]
            actions[:, 2] = .31
            actions[10:23, 2] = .255
            actions[8:19, 3] = 1.
            actions[19:, 4] = (j - 2) * .75
            path = f"{task}_{seed}.npz"
            np.savez(root / path, features=features, states=state, actions=actions)
            rows.append(dict(task=task, seed=seed, split="train" if seed < 3 else "val", path=path))
    (root / "manifest.json").write_text(json.dumps({"episodes": rows}))
    return rows


class PolicyContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_landmark_target_round_trip_and_observation_sensitivity(self):
        feature = torch.tensor([[.45, -.1, .6, .09]])
        action = torch.tensor([[[.46, -.11, .30, 0., -.5], [.597, .093, .27, 1., 1.2]]])
        encoded = bp._relative(action, feature)
        torch.testing.assert_close(action, bp._absolute(encoded, feature))
        feature[:, 0] -= .009
        feature[:, 3] += .025
        actual = bp._absolute(encoded, feature)
        action[0, 0, 0] -= .009
        action[0, 1, 1] += .025
        torch.testing.assert_close(action, actual)

    def test_validation_cannot_set_levels_or_overlap_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = synthetic(root)
            val = root / rows[3]["path"]
            with np.load(val) as source:
                data = dict(source)
            data["actions"][:, 2] = 999.
            np.savez(val, **data)
            arrays, _ = bp._read_dataset(root)
            stats = bp._normalization(arrays["train"])
            self.assertLess(stats["z_levels"].max(), 1.)
            self.assertLess(stats["y_mean"][3], 1.)
            rows[3]["seed"] = rows[0]["seed"]
            (root / "manifest.json").write_text(json.dumps({"episodes": rows}))
            with self.assertRaisesRegex(ValueError, "repeated episode"):
                bp._read_dataset(root)

    def test_lora_freezes_backbone_and_preserves_pretraining_before_updates(self):
        for cls in bp.MODELS.values():
            net = cls(34, 18)
            old = tuple(net.parameters())
            inputs = torch.randn(5, 4)
            v = net.visual(inputs).detach()
            net.adapt()
            self.assertTrue(all(not p.requires_grad for p in old))
            torch.testing.assert_close(net.visual(inputs), v)
            names = [name for name, p in net.named_parameters() if p.requires_grad]
            self.assertTrue(names)
            self.assertTrue(all(".up." in name or ".down." in name for name in names))

    def test_train_save_restore_without_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                synthetic(root)
                for kind in bp.MODELS:
                    result = bp.train(kind, root, base / kind, 6, "cpu", log=lambda _: None)
                    json.dumps(result, allow_nan=False)
                    self.assertEqual((result["train_episodes"], result["val_episodes"]), (12, 4))
                    self.assertEqual(result["optimizer_steps"], 6)
                    self.assertGreater(result["lora"]["delta_norms"]["readout"], 0.)
                    self.assertLess(result["lora"]["trainable"], result["base"]["trainable"])
                    self.assertEqual(result["base"]["backbone_sha256"], result["lora"]["backbone_sha256"])
            for kind in bp.MODELS:
                policy = bp.load(kind, base / kind, "cpu")
                f = np.asarray([.5, -.09, .56, .1])
                obs = np.zeros(18)
                y = policy.predict("fit", f, obs, 77)
                self.assertEqual(y.shape, (34, 5))
                self.assertTrue(np.isfinite(y).all())
                self.assertTrue(set(y[:, 3]) <= {0., 1.})
                np.testing.assert_array_equal(y, bp.load(kind, base / kind, "cpu").predict("fit", f, obs, 77))
                self.assertFalse(np.allclose(y, policy.predict("fit", f + .01, obs, 77)))
                self.assertEqual(np.array_equal(y, policy.predict("fit", f, obs, 78)), kind == "act")
                with self.assertRaises(ValueError):
                    policy.predict("fit", f * np.nan, obs, 1)
                with self.assertRaises(ValueError):
                    bp.load("act" if kind != "act" else "diffusion", base / kind, "cpu")
                checkpoint = base / kind / "model.pt"
                data = torch.load(checkpoint, weights_only=True)
                data["weights"]["readout.base.bias"][0] += .1
                torch.save(data, checkpoint)
                with self.assertRaisesRegex(ValueError, "digest"):
                    bp.load(kind, base / kind, "cpu")


if __name__ == "__main__":
    unittest.main()
