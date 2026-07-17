import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim2real.r1.policy_export import (
    DEFAULT_HIDDEN_DIMS,
    build_actor_from_checkpoint,
    export_r1_checkpoint_to_onnx,
)
from tests.sim2real.common import R1_CONFIG_PATH, load_config


class R1PolicyExportTest(unittest.TestCase):
    def setUp(self):
        import torch
        import torch.nn as nn

        self.torch = torch
        torch.manual_seed(17)
        config = load_config()
        dimensions = (config.observation_dim, *DEFAULT_HIDDEN_DIMS, config.action_dim)
        layers = []
        for index in range(len(dimensions) - 1):
            layers.append(nn.Linear(dimensions[index], dimensions[index + 1]))
            if index < len(dimensions) - 2:
                layers.append(nn.ELU())
        self.actor = nn.Sequential(*layers).eval()
        self.actor_state = {"std": torch.full((config.action_dim,), 0.8)}
        for key, value in self.actor.state_dict().items():
            self.actor_state[f"actor_module.module.{key}"] = value.clone()

    def _write_checkpoint(self, path, state=None):
        self.torch.save(
            {
                "actor_model_state_dict": state or self.actor_state,
                "iter": 7,
            },
            path,
        )

    def test_exports_dynamic_batch_onnx_and_verifies_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "model_7.pt"
            output = directory / "model_7.onnx"
            summary_path = directory / "model_7.summary.json"
            self._write_checkpoint(checkpoint)

            summary = export_r1_checkpoint_to_onnx(
                checkpoint_path=checkpoint,
                output_path=output,
                config_path=R1_CONFIG_PATH,
                summary_path=summary_path,
                verification_samples=4,
                seed=3,
            )

            self.assertTrue(output.is_file())
            self.assertEqual(summary["verdict"], "pass")
            self.assertEqual(summary["checkpoint"]["iteration"], 7)
            self.assertEqual(summary["actor"]["observation_dim"], 425)
            self.assertEqual(summary["actor"]["action_dim"], 26)
            self.assertLess(summary["verification"]["max_absolute_error"], 1e-5)
            with summary_path.open(encoding="utf-8") as file:
                saved_summary = json.load(file)
            self.assertEqual(saved_summary["onnx"]["sha256"], summary["onnx"]["sha256"])

    def test_reconstructed_actor_matches_checkpoint_network(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            self._write_checkpoint(checkpoint)
            reconstructed, _ = build_actor_from_checkpoint(checkpoint, load_config())
            observations = self.torch.randn(3, 425)
            with self.torch.no_grad():
                expected = self.actor(observations).numpy()
                actual = reconstructed(observations).numpy()
            np.testing.assert_array_equal(actual, expected)

    def test_rejects_wrong_actor_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "bad.pt"
            state = dict(self.actor_state)
            state["actor_module.module.0.weight"] = self.torch.zeros((511, 425))
            self._write_checkpoint(checkpoint, state)
            with self.assertRaisesRegex(ValueError, "has shape"):
                build_actor_from_checkpoint(checkpoint, load_config())

    def test_rejects_non_finite_actor_parameter(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "bad.pt"
            state = dict(self.actor_state)
            value = state["actor_module.module.6.bias"].clone()
            value[0] = float("nan")
            state["actor_module.module.6.bias"] = value
            self._write_checkpoint(checkpoint, state)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                build_actor_from_checkpoint(checkpoint, load_config())

    def test_refuses_to_overwrite_checkpoint_or_onnx_with_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "model.pt"
            output = directory / "model.onnx"
            self._write_checkpoint(checkpoint)
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                export_r1_checkpoint_to_onnx(
                    checkpoint_path=checkpoint,
                    output_path=checkpoint,
                    config_path=R1_CONFIG_PATH,
                    verification_samples=2,
                )
            with self.assertRaisesRegex(ValueError, "summary_path must differ"):
                export_r1_checkpoint_to_onnx(
                    checkpoint_path=checkpoint,
                    output_path=output,
                    summary_path=output,
                    config_path=R1_CONFIG_PATH,
                    verification_samples=2,
                )


if __name__ == "__main__":
    unittest.main()
