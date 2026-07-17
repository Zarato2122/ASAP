"""Export and verify an ASAP R1 PPO actor without starting a simulator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import R1DeploymentConfig


DEFAULT_HIDDEN_DIMS = (512, 256, 128)
ACTIVATION_NAME = "ELU"
ONNX_OPSET = 13


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_torch_checkpoint(path: Path) -> Mapping[str, Any]:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("R1 checkpoint must contain a mapping")
    return checkpoint


def _expected_actor_shapes(
    observation_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int],
) -> Dict[str, Tuple[int, ...]]:
    dimensions = (observation_dim, *hidden_dims, action_dim)
    expected: Dict[str, Tuple[int, ...]] = {"std": (action_dim,)}
    for layer_number in range(len(dimensions) - 1):
        module_index = layer_number * 2
        prefix = f"actor_module.module.{module_index}"
        expected[f"{prefix}.weight"] = (
            dimensions[layer_number + 1],
            dimensions[layer_number],
        )
        expected[f"{prefix}.bias"] = (dimensions[layer_number + 1],)
    return expected


def validate_actor_state_dict(
    state_dict: Mapping[str, Any],
    config: R1DeploymentConfig,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
) -> None:
    import torch

    expected = _expected_actor_shapes(
        config.observation_dim, config.action_dim, hidden_dims
    )
    actual_keys = set(state_dict)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            "Actor state keys do not match the R1 PPO contract: "
            f"missing={missing}, unexpected={unexpected}"
        )
    for key, shape in expected.items():
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Actor parameter {key} is not a tensor")
        if tuple(value.shape) != shape:
            raise ValueError(
                f"Actor parameter {key} has shape {tuple(value.shape)}, "
                f"expected {shape}"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"Actor parameter {key} contains non-finite values")


def build_actor_from_checkpoint(
    checkpoint_path: Path | str,
    config: R1DeploymentConfig,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
):
    """Return a CPU eval-mode MLP reconstructed from an ASAP PPO checkpoint."""
    import torch.nn as nn

    checkpoint_path = Path(checkpoint_path)
    checkpoint = _load_torch_checkpoint(checkpoint_path)
    if "actor_model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing actor_model_state_dict")
    state_dict = checkpoint["actor_model_state_dict"]
    if not isinstance(state_dict, Mapping):
        raise ValueError("actor_model_state_dict must be a mapping")
    validate_actor_state_dict(state_dict, config, hidden_dims)

    dimensions = (config.observation_dim, *hidden_dims, config.action_dim)
    layers = []
    for layer_number in range(len(dimensions) - 1):
        layers.append(nn.Linear(dimensions[layer_number], dimensions[layer_number + 1]))
        if layer_number < len(dimensions) - 2:
            layers.append(nn.ELU())
    actor = nn.Sequential(*layers)

    translated_state = {}
    prefix = "actor_module.module."
    for key, value in state_dict.items():
        if key == "std":
            continue
        translated_state[key[len(prefix) :]] = value.detach().cpu()
    actor.load_state_dict(translated_state, strict=True)
    actor.eval()
    return actor, checkpoint


def export_r1_checkpoint_to_onnx(
    *,
    checkpoint_path: Path | str,
    output_path: Path | str,
    config_path: Path | str,
    summary_path: Optional[Path | str] = None,
    verification_samples: int = 32,
    seed: int = 0,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Export an R1 actor and prove ONNX Runtime agrees with PyTorch."""
    import onnxruntime
    import torch

    if verification_samples < 2:
        raise ValueError("verification_samples must be at least 2")
    for name, tolerance in (("atol", atol), ("rtol", rtol)):
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    checkpoint_path = Path(checkpoint_path).resolve()
    output_path = Path(output_path).resolve()
    config_path = Path(config_path).resolve()
    resolved_summary_path = (
        None if summary_path is None else Path(summary_path).resolve()
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if output_path == checkpoint_path:
        raise ValueError("output_path must not overwrite the checkpoint")
    if resolved_summary_path in {checkpoint_path, output_path}:
        raise ValueError(
            "summary_path must differ from checkpoint_path and output_path"
        )
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("output_path must end in .onnx")
    config = R1DeploymentConfig.load(config_path)
    actor, checkpoint = build_actor_from_checkpoint(checkpoint_path, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = tempfile.NamedTemporaryFile(
        prefix=f".{output_path.stem}.",
        suffix=".tmp.onnx",
        dir=str(output_path.parent),
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    temporary_file.close()
    try:
        example = torch.zeros((1, config.observation_dim), dtype=torch.float32)
        torch.onnx.export(
            actor,
            example,
            str(temporary_path),
            input_names=["actor_obs"],
            output_names=["action"],
            dynamic_axes={"actor_obs": {0: "batch"}, "action": {0: "batch"}},
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
        )

        rng = np.random.default_rng(seed)
        observations = rng.standard_normal(
            (verification_samples, config.observation_dim)
        ).astype(np.float32)
        observations[0] = 0.0
        with torch.no_grad():
            torch_actions = actor(torch.from_numpy(observations)).numpy()

        session = onnxruntime.InferenceSession(
            str(temporary_path), providers=["CPUExecutionProvider"]
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "actor_obs":
            raise RuntimeError(
                "Exported ONNX does not have the expected actor_obs input"
            )
        if len(outputs) != 1 or outputs[0].name != "action":
            raise RuntimeError("Exported ONNX does not have the expected action output")
        onnx_actions = session.run(["action"], {"actor_obs": observations})[0]
        absolute_error = np.abs(torch_actions - onnx_actions)
        denominator = np.maximum(np.abs(torch_actions), np.finfo(np.float32).eps)
        relative_error = absolute_error / denominator
        max_absolute_error = float(np.max(absolute_error))
        max_relative_error = float(np.max(relative_error))
        if not np.allclose(torch_actions, onnx_actions, atol=atol, rtol=rtol):
            raise RuntimeError(
                "ONNX Runtime output differs from PyTorch: "
                f"max_abs={max_absolute_error:.9g}, "
                f"max_rel={max_relative_error:.9g}"
            )
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    iteration = checkpoint.get("iter")
    if hasattr(iteration, "item"):
        iteration = iteration.item()
    if iteration is not None:
        iteration = int(iteration)
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "verdict": "pass",
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": _sha256(checkpoint_path),
            "iteration": iteration,
        },
        "config": {
            "path": str(config_path),
            "sha256": _sha256(config_path),
        },
        "onnx": {
            "path": str(output_path),
            "sha256": _sha256(output_path),
            "bytes": output_path.stat().st_size,
            "opset": ONNX_OPSET,
            "input_name": "actor_obs",
            "output_name": "action",
            "dynamic_batch": True,
        },
        "actor": {
            "observation_dim": config.observation_dim,
            "action_dim": config.action_dim,
            "hidden_dims": list(DEFAULT_HIDDEN_DIMS),
            "activation": ACTIVATION_NAME,
        },
        "verification": {
            "samples": verification_samples,
            "seed": seed,
            "atol": atol,
            "rtol": rtol,
            "max_absolute_error": max_absolute_error,
            "max_relative_error": max_relative_error,
        },
    }
    if resolved_summary_path is not None:
        resolved_summary_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{resolved_summary_path.name}.",
            suffix=".tmp",
            dir=str(resolved_summary_path.parent),
            delete=False,
        ) as file:
            temporary_summary_path = Path(file.name)
            json.dump(summary, file, indent=2, sort_keys=True)
            file.write("\n")
        try:
            os.replace(temporary_summary_path, resolved_summary_path)
        finally:
            temporary_summary_path.unlink(missing_ok=True)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export an ASAP R1 PPO checkpoint to a verified ONNX actor"
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("sim2real/config/r1_26dof.yaml"),
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--verification-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = export_r1_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        config_path=args.config,
        summary_path=args.summary,
        verification_samples=args.verification_samples,
        seed=args.seed,
        atol=args.atol,
        rtol=args.rtol,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
