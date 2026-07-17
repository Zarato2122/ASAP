"""Validated deployment configuration for the 26-DoF Unitree R1 EDU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml


def _float_array(data: Mapping[str, Any], key: str, length: int) -> np.ndarray:
    value = np.asarray(data[key], dtype=np.float64)
    if value.shape != (length,):
        raise ValueError(f"{key} must have shape ({length},), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{key} contains non-finite values")
    return value


@dataclass(frozen=True)
class R1DeploymentConfig:
    robot_type: str
    joint_names: Tuple[str, ...]
    policy_to_dds: Tuple[int, ...]
    dds_domain_id: int
    dds_interface: Optional[str]
    dds_motor_capacity: int
    dds_write_dt: float
    mode_pr: int
    motor_mode: int
    default_q: np.ndarray
    joint_kp: np.ndarray
    joint_kd: np.ndarray
    passive_kd: np.ndarray
    position_lower: np.ndarray
    position_upper: np.ndarray
    velocity_limits: np.ndarray
    effort_limits: np.ndarray
    observation_dim: int
    action_dim: int
    action_scale: float
    action_clip: float
    policy_dt: float
    history_length: int
    motion_length_s: Optional[float]
    obs_scales: Mapping[str, float]
    state_timeout_s: float
    target_timeout_s: float
    fix_stand_duration_s: float
    max_target_step_rad: float
    max_projected_gravity_xy: float
    position_limit_margin_rad: float
    velocity_limit_scale: float
    max_release_mode_attempts: int

    @classmethod
    def load(cls, path: Path | str) -> "R1DeploymentConfig":
        with Path(path).open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "R1DeploymentConfig":
        joint_names = tuple(data["JOINT_NAMES"])
        policy_to_dds = tuple(int(index) for index in data["POLICY_TO_DDS"])
        num_joints = len(joint_names)
        dds = data["DDS"]
        policy = data["POLICY"]
        safety = data["SAFETY"]

        config = cls(
            robot_type=str(data["ROBOT_TYPE"]),
            joint_names=joint_names,
            policy_to_dds=policy_to_dds,
            dds_domain_id=int(dds["DOMAIN_ID"]),
            dds_interface=dds.get("INTERFACE"),
            dds_motor_capacity=int(dds["MOTOR_CAPACITY"]),
            dds_write_dt=float(dds["WRITE_DT"]),
            mode_pr=int(dds["MODE_PR"]),
            motor_mode=int(dds["MOTOR_MODE"]),
            default_q=_float_array(data, "DEFAULT_DOF_ANGLES", num_joints),
            joint_kp=_float_array(data, "JOINT_KP", num_joints),
            joint_kd=_float_array(data, "JOINT_KD", num_joints),
            passive_kd=_float_array(data, "PASSIVE_KD", num_joints),
            position_lower=_float_array(data, "POSITION_LOWER_LIMITS", num_joints),
            position_upper=_float_array(data, "POSITION_UPPER_LIMITS", num_joints),
            velocity_limits=_float_array(data, "VELOCITY_LIMITS", num_joints),
            effort_limits=_float_array(data, "EFFORT_LIMITS", num_joints),
            observation_dim=int(policy["OBSERVATION_DIM"]),
            action_dim=int(policy["ACTION_DIM"]),
            action_scale=float(policy["ACTION_SCALE"]),
            action_clip=float(policy["ACTION_CLIP"]),
            policy_dt=float(policy["DT"]),
            history_length=int(policy["HISTORY_LENGTH"]),
            motion_length_s=(
                None
                if policy.get("MOTION_LENGTH_S") is None
                else float(policy["MOTION_LENGTH_S"])
            ),
            obs_scales={key: float(value) for key, value in data["OBS_SCALES"].items()},
            state_timeout_s=float(safety["STATE_TIMEOUT_S"]),
            target_timeout_s=float(safety["TARGET_TIMEOUT_S"]),
            fix_stand_duration_s=float(safety["FIX_STAND_DURATION_S"]),
            max_target_step_rad=float(safety["MAX_TARGET_STEP_RAD"]),
            max_projected_gravity_xy=float(safety["MAX_PROJECTED_GRAVITY_XY"]),
            position_limit_margin_rad=float(safety["POSITION_LIMIT_MARGIN_RAD"]),
            velocity_limit_scale=float(safety["VELOCITY_LIMIT_SCALE"]),
            max_release_mode_attempts=int(safety["MAX_RELEASE_MODE_ATTEMPTS"]),
        )
        config.validate()
        return config

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def controlled_dds_indices(self) -> Tuple[int, ...]:
        return tuple(self.policy_to_dds)

    @property
    def unused_dds_indices(self) -> Tuple[int, ...]:
        controlled = set(self.policy_to_dds)
        return tuple(index for index in range(self.dds_motor_capacity) if index not in controlled)

    def with_runtime_overrides(
        self,
        *,
        interface: Optional[str] = None,
        motion_length_s: Optional[float] = None,
    ) -> "R1DeploymentConfig":
        data = dict(self.__dict__)
        if interface is not None:
            data["dds_interface"] = interface
        if motion_length_s is not None:
            data["motion_length_s"] = float(motion_length_s)
        config = R1DeploymentConfig(**data)
        config.validate()
        return config

    def validate(self) -> None:
        expected_joints = 26
        if self.robot_type != "r1_26dof":
            raise ValueError(f"Unsupported ROBOT_TYPE: {self.robot_type}")
        if self.num_joints != expected_joints:
            raise ValueError(f"R1 deployment requires {expected_joints} joints")
        if self.action_dim != expected_joints:
            raise ValueError("ACTION_DIM must equal 26")
        if len(self.policy_to_dds) != expected_joints:
            raise ValueError("POLICY_TO_DDS must contain 26 entries")
        if len(set(self.joint_names)) != expected_joints:
            raise ValueError("JOINT_NAMES contains duplicates")
        if len(set(self.policy_to_dds)) != expected_joints:
            raise ValueError("POLICY_TO_DDS contains duplicates")
        if min(self.policy_to_dds) < 0 or max(self.policy_to_dds) >= self.dds_motor_capacity:
            raise ValueError("POLICY_TO_DDS contains an out-of-range DDS slot")
        if self.policy_to_dds[14:16] != (29, 30):
            raise ValueError("R1 head pitch/yaw must map to DDS slots 29/30")
        if self.joint_names[14:16] != ("head_pitch_joint", "head_yaw_joint"):
            raise ValueError("R1 policy indices 14/15 must be head pitch/yaw")
        if not np.all(self.position_lower < self.position_upper):
            raise ValueError("Every position lower limit must be below its upper limit")
        if np.any(self.default_q < self.position_lower) or np.any(self.default_q > self.position_upper):
            raise ValueError("DEFAULT_DOF_ANGLES lies outside position limits")
        if np.any(self.joint_kp < 0.0) or np.any(self.joint_kd < 0.0):
            raise ValueError("PD gains must be non-negative")
        if np.any(self.passive_kd < 0.0):
            raise ValueError("PASSIVE_KD must be non-negative")
        if np.any(self.velocity_limits <= 0.0) or np.any(self.effort_limits <= 0.0):
            raise ValueError("Velocity and effort limits must be positive")
        if self.observation_dim != 425:
            raise ValueError("R1 actor observation must contain 425 values")
        if self.history_length != 4:
            raise ValueError("R1 actor history must contain four past frames")
        required_scales = {
            "actions",
            "base_ang_vel",
            "dof_pos",
            "dof_vel",
            "projected_gravity",
            "ref_motion_phase",
        }
        if set(self.obs_scales) != required_scales:
            raise ValueError(
                f"OBS_SCALES keys must be {sorted(required_scales)}, got "
                f"{sorted(self.obs_scales)}"
            )
        if any(
            not np.isfinite(value) or value <= 0.0
            for value in self.obs_scales.values()
        ):
            raise ValueError("Every observation scale must be finite and positive")
        expected_observation_dim = (
            self.action_dim
            + 3
            + self.num_joints
            + self.num_joints
            + self.history_length
            * (self.action_dim + 3 + self.num_joints + self.num_joints + 3 + 1)
            + 3
            + 1
        )
        if self.observation_dim != expected_observation_dim:
            raise ValueError(
                f"Observation contract resolves to {expected_observation_dim}, "
                f"not {self.observation_dim}"
            )
        if self.mode_pr != 0:
            raise ValueError("ASAP R1 policy requires ankle PR mode (MODE_PR=0)")
        if self.motor_mode != 1:
            raise ValueError("Official R1 low-level motor enable mode is 1")
        for name, value in (
            ("dds_write_dt", self.dds_write_dt),
            ("policy_dt", self.policy_dt),
            ("action_scale", self.action_scale),
            ("action_clip", self.action_clip),
            ("state_timeout_s", self.state_timeout_s),
            ("target_timeout_s", self.target_timeout_s),
            ("fix_stand_duration_s", self.fix_stand_duration_s),
            ("max_target_step_rad", self.max_target_step_rad),
            ("max_projected_gravity_xy", self.max_projected_gravity_xy),
            ("velocity_limit_scale", self.velocity_limit_scale),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not np.isfinite(self.position_limit_margin_rad)
            or self.position_limit_margin_rad < 0.0
        ):
            raise ValueError("position_limit_margin_rad must be finite and non-negative")
        if self.motion_length_s is not None and self.motion_length_s <= 0.0:
            raise ValueError("MOTION_LENGTH_S must be positive when configured")


def ensure_vector(name: str, value: Sequence[float], length: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array
