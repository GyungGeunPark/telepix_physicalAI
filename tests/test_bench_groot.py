"""CPU-only contract checks for the GR00T N1.7 TelePIX adapter."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from bench_gr.data import TASKS, _initial_frame, read_panel
from bench_gr.native import ALPHA, RANK, LoRA


class TestGR00T(unittest.TestCase):
    def test_initial_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.npz"
            x = np.zeros((144, 192, 192, 3), dtype=np.uint8)
            x[0] = 32
            x[-1] = 160
            np.savez_compressed(path, rgb=x)
            np.testing.assert_array_equal(_initial_frame(path), x[0])

    def test_panel_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "panel.npz"
            inputs = dict(tasks=np.repeat(TASKS, 20), seeds=np.arange(80),
                          states=np.zeros((80, 18)), features=np.zeros((80, 4)),
                          rgb=np.zeros((80, 192, 192, 3), dtype=np.uint8))
            np.savez(path, **inputs)
            data = read_panel(path)
            np.testing.assert_array_equal(data["tasks"], inputs["tasks"])
            np.testing.assert_array_equal(data["seeds"], inputs["seeds"])
            self.assertEqual(data["seeds"].dtype, np.int64)
            inputs["seeds"][1] = 0
            np.savez(path, **inputs)
            with self.assertRaisesRegex(ValueError, "repeated evaluation seeds"):
                read_panel(path)
            inputs["seeds"][1] = 1
            inputs["features"][0, 0] = np.nan
            np.savez(path, **inputs)
            with self.assertRaisesRegex(ValueError, "Invalid vision features"):
                read_panel(path)

    def test_lora_is_identity_before_adaptation_and_ablatable(self):
        layer = torch.nn.Linear(7, 6).requires_grad_(False)
        x = torch.ones(1, 7)
        lora = LoRA(layer)
        y = layer(x)
        torch.testing.assert_close(lora(x), y)
        with torch.no_grad():
            lora.A.fill_(0.5)
            lora.B.fill_(0.25)
        torch.testing.assert_close(lora(x), y + 7 * .125 * RANK * (ALPHA / RANK))
        lora.enabled = False
        torch.testing.assert_close(lora(x), y)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Use ust GR00T runtime")
    def test_anchor_and_residual_round_trip_without_timing_assumptions(self):
        from bench_gr.engine import control_stats, plan, relative_actions
        xy = torch.tensor([[.51, -.07, .57, .04], [.53, -.08, .58, .11]])
        use_goal = torch.rand(2, 144, 1) > .5
        controls = torch.rand(2, 144, 5)
        controls[..., :2] = torch.where(use_goal, xy[:, None, 2:], xy[:, None, :2]) + .001
        controls[..., 3] = (controls[..., 3] > .5).float()
        stats = control_stats(controls, xy)
        self.assertEqual(stats["z_levels"].numel(), 0)
        self.assertEqual(stats["grip_levels"].tolist(), [0., 1.])
        relative = relative_actions(controls, xy)
        relative[..., 0] = 2 * relative[..., 0] - 1
        relative[..., 1:] = (relative[..., 1:] - stats["control_mean"]) / stats["control_scale"]
        relative[..., 4] *= .8
        pred = plan(relative, xy, stats)
        torch.testing.assert_close(pred, controls)
        shifted = xy + torch.tensor([.01, 0., 0., 0.])
        diff = plan(relative, shifted, stats) - pred
        torch.testing.assert_close(diff[..., :1], .01 * (~use_goal))
        torch.testing.assert_close(diff[..., 1:], torch.zeros_like(diff[..., 1:]))

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Use ust GR00T runtime")
    def test_all_action_channels_receive_adapted_features(self):
        from bench_gr.engine import ActionReadout, control_stats
        xy = torch.randn(2, 4)
        stats = control_stats(torch.randn(2, 144, 5), xy)
        stats.update(embedding_mean=torch.zeros(1024), embedding_scale=torch.ones(1024))
        hidden = torch.randn(2, 36, 1024, requires_grad=True)
        output = ActionReadout()(hidden, xy, stats)
        self.assertEqual(output.shape, (2, 144, 6))
        # Every four-tick group must respond to the expert for all six channels.
        for channel in range(6):
            grad, = torch.autograd.grad(output[..., channel].sum(), hidden, retain_graph=True)
            self.assertTrue((grad.norm(dim=-1) > 0).all())


if __name__ == "__main__":
    unittest.main()
