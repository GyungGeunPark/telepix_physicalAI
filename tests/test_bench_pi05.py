"""CPU contracts for the π0.5 TelePIX action head. No optimizer or model download."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import bench_pi05 as pi


class TestPI05(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(483)
        self.features = torch.tensor([[.51, -.08, .56, .06], [.53, -.05, .58, .07]])
        self.states = np.zeros((2, pi.D), dtype=np.float32)
        self.commands = torch.zeros(2, pi.H, pi.A)
        self.commands[:, :, :2] = self.features[:, None, :2] + .001
        self.commands[:, 1::2, :2] = self.features[:, None, 2:] - .001
        self.commands[:, :, 2] = .254
        self.commands[:, 5::7, 2] = .258
        self.commands[:, 1::3, 3] = 1.
        self.commands[:, 2::5, 4] = 1.57
        self.train = np.array([True, False])
        self.stats = pi.fit_scaling(self.states, self.features.numpy(), self.commands.numpy(), self.train)

    def test_train_only_scaling_and_levels(self):
        self.features[1] += 3
        self.commands[1] += 99
        self.states[1] += 25
        stats = pi.fit_scaling(self.states, self.features.numpy(), self.commands.numpy(), self.train)
        for name, tensor in self.stats.items():
            torch.testing.assert_close(stats[name], tensor)
        self.commands[0, :, 4] = torch.linspace(0, 1, pi.H)
        stats = pi.fit_scaling(self.states, self.features.numpy(), self.commands.numpy(), self.train)
        self.assertEqual(stats["yaw_levels"].numel(), 0)

    def test_landmark_selection_residual_and_actuator_levels(self):
        target = pi.relative(self.commands, self.features)
        self.assertTrue((target[:, ::2, 0] == 0).all())
        self.assertTrue((target[:, 1::2, 0] == 1).all())
        normalized = target.clone()
        normalized[..., 0] = 2 * target[..., 0] - 1
        normalized[..., 1:] = (target[..., 1:] - self.stats["rm"]) / self.stats["rs"]
        normalized[..., 3] += .001 / self.stats["rs"][2]
        action, raw = pi.decode(normalized, self.features, self.stats)
        torch.testing.assert_close(action, self.commands)
        torch.testing.assert_close(raw[..., 3], self.commands[..., 2] + .001)
        torch.testing.assert_close(raw[..., 1:3], target[..., 1:3])

    def test_each_token_and_lora_influence_direct_action_regression(self):
        layer = pi.LoRA(torch.nn.Linear(10, 12).requires_grad_(False))
        head = pi.ActionHead(12)
        hidden = layer(torch.randn(2, pi.CHUNK, 10))
        features = self.features.clone().requires_grad_()
        prediction = head(hidden, features, self.stats)
        self.assertEqual(prediction.shape, (2, pi.H, 6))
        loss = prediction[..., 1:].square().mean()
        grad, xy_grad, b_grad = torch.autograd.grad(loss, (hidden, features, layer.lora_B))
        self.assertTrue((grad.norm(dim=-1) > 0).all())
        self.assertTrue((xy_grad.abs() > 0).all())
        self.assertGreater(b_grad.norm().item(), 0.)
        local = hidden.detach().clone()
        local[:, 10] = torch.randn_like(local[:, 10])
        changed = (prediction - head(local, features, self.stats)).abs().amax(dim=(0, 2))
        self.assertEqual((changed > 1e-6).nonzero().flatten().tolist(), [30, 31, 32])

    def test_infer_is_target_free_and_preserves_batch_order(self):
        policy = SimpleNamespace(config=SimpleNamespace(max_action_dim=32))
        head = pi.ActionHead(12)
        packed = torch.randn(2, pi.CHUNK, 12)
        idx = torch.tensor([1, 0])

        def expert(model, data, ix, noisy, time):
            self.assertIs(model, policy)
            self.assertEqual(noisy.shape, (1, pi.CHUNK, 32))
            self.assertTrue((noisy == 0).all() and (time == 1).all())
            return data[ix], torch.zeros_like(noisy)
        with patch.object(pi, "expert", side_effect=expert):
            actual = pi.infer(policy, head, packed, idx, self.features, self.stats, bs=1)
        expected = pi.decode(head(packed[idx], self.features[idx], self.stats), self.features[idx], self.stats)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want)

    @unittest.skipUnless(find_spec("safetensors"), "Use ust LeRobot runtime")
    def test_checkpoint_roundtrip_and_rejection(self):
        from safetensors.torch import save_file
        layer = pi.LoRA(torch.nn.Linear(10, 12).requires_grad_(False))
        head = pi.ActionHead(12)
        with torch.no_grad():
            layer.lora_B.fill_(.02)
        params = pi.parameters(layer, head)
        saved = {k: p.detach().clone() for k, p in params.items()}
        saved.update({"stat." + k: v for k, v in self.stats.items()})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file(saved, path)
            with torch.no_grad():
                for param in params.values():
                    param.zero_()
            restored = pi.restore(path, params, torch.device("cpu"))
            for key, p in params.items():
                torch.testing.assert_close(saved[key], p)
            for key, val in restored.items():
                torch.testing.assert_close(self.stats[key], val)
            saved["stat.rs"][0] = 0
            save_file(saved, path)
            with self.assertRaisesRegex(ValueError, "normalization"):
                pi.restore(path, params, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
