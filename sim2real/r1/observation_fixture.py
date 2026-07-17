"""Create and verify R1 actor-observation fixtures from simulator rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .config import R1DeploymentConfig, ensure_vector
from .observation import (
    ACTOR_FIELD_ORDER,
    HISTORY_FIELD_ORDER,
    R1ObservationBuilder,
    quat_rotate_inverse_wxyz,
)


FIXTURE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ObservationComparison:
    passed: bool
    compared_frames: int
    max_absolute_error: float
    max_relative_error: float
    per_field_max_absolute_error: Mapping[str, float]
    first_failure_frame: Optional[int]
    first_failure_index: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def observation_contract(config: R1DeploymentConfig) -> Dict[str, Any]:
    field_dims = {
        "actions": config.action_dim,
        "base_ang_vel": 3,
        "dof_pos": config.num_joints,
        "dof_vel": config.num_joints,
        "history_actor": config.history_length
        * (config.action_dim + 3 + config.num_joints + config.num_joints + 3 + 1),
        "projected_gravity": 3,
        "ref_motion_phase": 1,
    }
    contract: Dict[str, Any] = {
        "robot_type": config.robot_type,
        "observation_dim": config.observation_dim,
        "action_dim": config.action_dim,
        "history_length": config.history_length,
        "policy_dt": config.policy_dt,
        "joint_names": list(config.joint_names),
        "actor_field_order": list(ACTOR_FIELD_ORDER),
        "history_field_order": list(HISTORY_FIELD_ORDER),
        "field_dims": field_dims,
        "obs_scales": dict(sorted(config.obs_scales.items())),
        "default_q": config.default_q.tolist(),
    }
    contract["sha256"] = _canonical_sha256(contract)
    return contract


def _validate_contract(stored: Mapping[str, Any], config: R1DeploymentConfig) -> None:
    stored_without_hash = dict(stored)
    stored_hash = stored_without_hash.pop("sha256", None)
    if not isinstance(stored_hash, str):
        raise ValueError("Observation fixture contract is missing sha256")
    if _canonical_sha256(stored_without_hash) != stored_hash:
        raise ValueError("Observation fixture contract metadata is corrupted")
    expected_hash = observation_contract(config)["sha256"]
    if stored_hash != expected_hash:
        raise ValueError(
            "Observation fixture was generated for a different deployment contract: "
            f"stored={stored_hash}, expected={expected_hash}"
        )


def _field_slices(config: R1DeploymentConfig) -> Dict[str, slice]:
    dimensions = observation_contract(config)["field_dims"]
    offset = 0
    slices: Dict[str, slice] = {}
    for key in ACTOR_FIELD_ORDER:
        next_offset = offset + dimensions[key]
        slices[key] = slice(offset, next_offset)
        offset = next_offset
    if offset != config.observation_dim:
        raise RuntimeError("R1 observation field slices do not cover the actor input")
    return slices


def _validate_fixture_mapping(
    fixture: Mapping[str, Any], config: R1DeploymentConfig
) -> Sequence[Mapping[str, Any]]:
    if fixture.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported observation fixture schema: {fixture.get('schema_version')}"
        )
    contract = fixture.get("contract")
    if not isinstance(contract, Mapping):
        raise ValueError("Observation fixture is missing contract metadata")
    _validate_contract(contract, config)
    if fixture.get("observation_noise_disabled") is not True:
        raise ValueError(
            "Golden observations require simulator observation noise disabled"
        )
    warmup_frames = fixture.get("warmup_frames")
    if warmup_frames != config.history_length:
        raise ValueError(
            f"Fixture warmup_frames is {warmup_frames}, "
            f"expected {config.history_length}"
        )
    frames = fixture.get("frames")
    if not isinstance(frames, list) or len(frames) <= warmup_frames:
        raise ValueError("Observation fixture does not contain comparable frames")
    return frames


def compare_observation_fixture(
    fixture: Mapping[str, Any],
    config: R1DeploymentConfig,
    *,
    atol: float = 2e-5,
    rtol: float = 2e-5,
) -> ObservationComparison:
    """Replay source states and compare deployment observations to simulator output."""
    for name, tolerance in (("atol", atol), ("rtol", rtol)):
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    frames = _validate_fixture_mapping(fixture, config)
    warmup_frames = config.history_length
    builder = R1ObservationBuilder(config)
    slices = _field_slices(config)
    max_absolute_error = 0.0
    max_relative_error = 0.0
    per_field = {key: 0.0 for key in ACTOR_FIELD_ORDER}
    first_failure_frame: Optional[int] = None
    first_failure_index: Optional[int] = None
    compared_frames = 0

    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ValueError(f"Fixture frame {frame_index} is not a mapping")
        actual = builder.build(
            quaternion_wxyz=frame.get("quaternion_wxyz"),
            base_ang_vel=frame.get("base_ang_vel"),
            dof_pos=frame.get("dof_pos"),
            dof_vel=frame.get("dof_vel"),
            previous_action=frame.get("previous_action"),
            phase=float(frame.get("phase")),
        )[0]
        if frame_index < warmup_frames:
            continue

        expected = ensure_vector(
            f"frames[{frame_index}].expected_observation",
            frame.get("expected_observation"),
            config.observation_dim,
        ).astype(np.float32)
        compared_frames += 1
        absolute_error = np.abs(actual - expected)
        denominator = np.maximum(np.abs(expected), np.finfo(np.float32).eps)
        relative_error = absolute_error / denominator
        max_absolute_error = max(max_absolute_error, float(np.max(absolute_error)))
        max_relative_error = max(max_relative_error, float(np.max(relative_error)))
        for key, field_slice in slices.items():
            per_field[key] = max(
                per_field[key], float(np.max(absolute_error[field_slice]))
            )
        if first_failure_frame is None and not np.allclose(
            actual, expected, atol=atol, rtol=rtol
        ):
            failing = np.flatnonzero(
                absolute_error > (atol + rtol * np.abs(expected))
            )
            first_failure_frame = frame_index
            first_failure_index = int(failing[0]) if failing.size else None

    return ObservationComparison(
        passed=first_failure_frame is None,
        compared_frames=compared_frames,
        max_absolute_error=max_absolute_error,
        max_relative_error=max_relative_error,
        per_field_max_absolute_error=per_field,
        first_failure_frame=first_failure_frame,
        first_failure_index=first_failure_index,
    )


def load_observation_fixture(path: Path | str) -> Mapping[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        fixture = json.load(file)
    if not isinstance(fixture, Mapping):
        raise ValueError("Observation fixture root must be a mapping")
    return fixture


def _load_trusted_joblib(path: Path, trusted_input: bool) -> Any:
    if not trusted_input:
        raise ValueError(
            "joblib/pickle input can execute code; pass trusted_input=True only for "
            "a locally generated rollout"
        )
    import joblib

    return joblib.load(path)


def motion_length_from_reference(
    reference_motion_path: Path | str, *, trusted_input: bool = False
) -> float:
    path = Path(reference_motion_path)
    data = _load_trusted_joblib(path, trusted_input)
    if not isinstance(data, Mapping) or not data:
        raise ValueError("Reference motion must contain at least one motion")
    if len(data) != 1:
        raise ValueError("Reference motion must contain exactly one motion")
    motion = next(iter(data.values()))
    if not isinstance(motion, Mapping) or "dof" not in motion or "fps" not in motion:
        raise ValueError("Reference motion is missing dof or fps")
    dof = np.asarray(motion["dof"])
    fps = float(motion["fps"])
    if dof.ndim < 1 or dof.shape[0] < 2:
        raise ValueError("Reference motion must contain at least two frames")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("Reference motion fps must be finite and positive")
    return (dof.shape[0] - 1) / fps


def create_fixture_from_humanoidverse_rollout(
    *,
    rollout_path: Path | str,
    output_path: Path | str,
    config: R1DeploymentConfig,
    motion_length_s: float,
    trusted_input: bool = False,
    observation_noise_disabled: bool = False,
    motion_key: Optional[str] = None,
    compared_frames: int = 8,
    reference_motion_path: Optional[Path | str] = None,
    checkpoint_path: Optional[Path | str] = None,
    atol: float = 2e-5,
    rtol: float = 2e-5,
) -> ObservationComparison:
    """Convert HumanoidVerse save_motion output to a self-checking JSON fixture."""
    if not observation_noise_disabled:
        raise ValueError("Refusing to create a golden fixture with observation noise")
    if not np.isfinite(motion_length_s) or motion_length_s <= 0.0:
        raise ValueError("motion_length_s must be finite and positive")
    if compared_frames <= 0:
        raise ValueError("compared_frames must be positive")

    rollout_path = Path(rollout_path)
    rollout = _load_trusted_joblib(rollout_path, trusted_input)
    if not isinstance(rollout, Mapping) or not rollout:
        raise ValueError("HumanoidVerse rollout must contain at least one motion")
    if motion_key is None:
        if len(rollout) != 1:
            raise ValueError("Specify motion_key when the rollout has multiple motions")
        motion_key = next(iter(rollout))
    if motion_key not in rollout:
        raise ValueError(f"Rollout does not contain motion key {motion_key}")
    motion = rollout[motion_key]
    if not isinstance(motion, Mapping):
        raise ValueError(f"Rollout motion {motion_key} is not a mapping")

    required = {
        "root_rot",
        "root_ang_vel",
        "dof",
        "dof_vel",
        "action",
        "actor_obs",
        "motion_times",
        "terminate",
    }
    missing = sorted(required - set(motion))
    if missing:
        raise ValueError(f"Rollout motion is missing fields: {missing}")
    arrays = {key: np.asarray(motion[key]) for key in required}
    frame_count = arrays["actor_obs"].shape[0]
    total_frames = config.history_length + compared_frames
    if frame_count < total_frames:
        raise ValueError(
            f"Rollout has {frame_count} frames, need at least {total_frames}"
        )
    for key, array in arrays.items():
        if array.ndim < 1 or array.shape[0] != frame_count:
            raise ValueError(f"Rollout field {key} has inconsistent frame count")
    if arrays["root_rot"].shape[1:] != (4,):
        raise ValueError("Rollout root_rot must use shape (frames, 4)")
    for key, dimension in (
        ("root_ang_vel", 3),
        ("dof", config.num_joints),
        ("dof_vel", config.num_joints),
        ("action", config.action_dim),
        ("actor_obs", config.observation_dim),
    ):
        if arrays[key].shape[1:] != (dimension,):
            raise ValueError(
                f"Rollout {key} has shape {arrays[key].shape}, expected "
                f"({frame_count}, {dimension})"
            )

    selected = slice(0, total_frames)
    motion_times = np.asarray(
        arrays["motion_times"][selected], dtype=np.float64
    ).reshape(-1)
    terminate = np.asarray(arrays["terminate"][selected]).reshape(-1)
    if not np.all(np.isfinite(motion_times)) or np.any(np.diff(motion_times) <= 0.0):
        raise ValueError("Selected rollout frames are not one continuous episode")
    if np.any(terminate):
        raise ValueError("Selected rollout frames contain an episode termination")

    frames = []
    for frame_index in range(total_frames):
        quaternion_xyzw = ensure_vector(
            "root_rot", arrays["root_rot"][frame_index], 4
        )
        quaternion_wxyz = quaternion_xyzw[[3, 0, 1, 2]]
        world_ang_vel = ensure_vector(
            "root_ang_vel", arrays["root_ang_vel"][frame_index], 3
        )
        body_ang_vel = quat_rotate_inverse_wxyz(quaternion_wxyz, world_ang_vel)
        frame = {
            "source_frame": frame_index,
            "quaternion_wxyz": quaternion_wxyz.tolist(),
            "base_ang_vel": body_ang_vel.tolist(),
            "dof_pos": ensure_vector(
                "dof", arrays["dof"][frame_index], config.num_joints
            ).tolist(),
            "dof_vel": ensure_vector(
                "dof_vel", arrays["dof_vel"][frame_index], config.num_joints
            ).tolist(),
            "previous_action": ensure_vector(
                "action", arrays["action"][frame_index], config.action_dim
            ).tolist(),
            # HumanoidVerse computes actor phase from episode_step + 1, while
            # save_motion records episode_step for the same post-step frame.
            "phase": float(
                (motion_times[frame_index] + config.policy_dt) / motion_length_s
            ),
        }
        if frame_index >= config.history_length:
            frame["expected_observation"] = ensure_vector(
                "actor_obs",
                arrays["actor_obs"][frame_index],
                config.observation_dim,
            ).astype(np.float32).tolist()
        frames.append(frame)

    reference_motion_path = (
        None if reference_motion_path is None else Path(reference_motion_path)
    )
    checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
    source: Dict[str, Any] = {
        "type": "humanoidverse_save_motion",
        "rollout_file": rollout_path.name,
        "rollout_sha256": _file_sha256(rollout_path),
        "motion_key": motion_key,
        "root_quaternion_order": "xyzw",
        "root_angular_velocity_frame": "world",
        "motion_length_s": motion_length_s,
        "actor_phase_offset_s": config.policy_dt,
    }
    if reference_motion_path is not None:
        source["reference_motion_file"] = reference_motion_path.name
        source["reference_motion_sha256"] = _file_sha256(reference_motion_path)
    if checkpoint_path is not None:
        source["checkpoint_file"] = checkpoint_path.name
        source["checkpoint_sha256"] = _file_sha256(checkpoint_path)
    fixture: Dict[str, Any] = {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "source": source,
        "observation_noise_disabled": True,
        "warmup_frames": config.history_length,
        "contract": observation_contract(config),
        "frames": frames,
    }
    result = compare_observation_fixture(fixture, config, atol=atol, rtol=rtol)
    if not result.passed:
        raise ValueError(
            "Generated fixture does not match the deployment observation builder: "
            f"frame={result.first_failure_frame}, index={result.first_failure_index}, "
            f"max_abs={result.max_absolute_error:.9g}"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(fixture, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create or compare an R1 actor-observation golden fixture"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("sim2real/config/r1_26dof.yaml"),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="convert a saved simulator rollout")
    create.add_argument("--rollout", required=True, type=Path)
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--reference-motion", required=True, type=Path)
    create.add_argument("--checkpoint", type=Path)
    create.add_argument("--motion-key")
    create.add_argument("--compared-frames", type=int, default=8)
    create.add_argument("--trusted-input", action="store_true", required=True)
    create.add_argument(
        "--observation-noise-disabled", action="store_true", required=True
    )

    compare = subparsers.add_parser("compare", help="replay an existing fixture")
    compare.add_argument("--fixture", required=True, type=Path)
    for command in (create, compare):
        command.add_argument("--atol", type=float, default=2e-5)
        command.add_argument("--rtol", type=float, default=2e-5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    config = R1DeploymentConfig.load(args.config)
    if args.command == "create":
        motion_length_s = motion_length_from_reference(
            args.reference_motion, trusted_input=args.trusted_input
        )
        result = create_fixture_from_humanoidverse_rollout(
            rollout_path=args.rollout,
            output_path=args.output,
            config=config,
            motion_length_s=motion_length_s,
            trusted_input=args.trusted_input,
            observation_noise_disabled=args.observation_noise_disabled,
            motion_key=args.motion_key,
            compared_frames=args.compared_frames,
            reference_motion_path=args.reference_motion,
            checkpoint_path=args.checkpoint,
            atol=args.atol,
            rtol=args.rtol,
        )
    else:
        fixture = load_observation_fixture(args.fixture)
        result = compare_observation_fixture(
            fixture, config, atol=args.atol, rtol=args.rtol
        )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
