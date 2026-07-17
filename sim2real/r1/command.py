"""Thread-safe targets and deterministic R1 LowCmd encoding."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .config import R1DeploymentConfig, ensure_vector


class StaleTargetError(RuntimeError):
    """Raised when a command writer would reuse an expired policy target."""


@dataclass(frozen=True)
class R1TargetSnapshot:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    generated_at: float
    gain_scale: float

    def copy(self) -> "R1TargetSnapshot":
        return R1TargetSnapshot(
            q=self.q.copy(),
            dq=self.dq.copy(),
            tau=self.tau.copy(),
            generated_at=self.generated_at,
            gain_scale=self.gain_scale,
        )


class R1TargetBuffer:
    def __init__(
        self,
        config: R1DeploymentConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.clock = clock
        self._lock = threading.Lock()
        self._target: Optional[R1TargetSnapshot] = None

    def clear(self) -> None:
        with self._lock:
            self._target = None

    def update(
        self,
        q: Sequence[float],
        *,
        dq: Optional[Sequence[float]] = None,
        tau: Optional[Sequence[float]] = None,
        generated_at: Optional[float] = None,
        gain_scale: float = 1.0,
    ) -> R1TargetSnapshot:
        q_array = ensure_vector("target_q", q, self.config.num_joints)
        dq_array = (
            np.zeros(self.config.num_joints, dtype=np.float64)
            if dq is None
            else ensure_vector("target_dq", dq, self.config.num_joints)
        )
        tau_array = (
            np.zeros(self.config.num_joints, dtype=np.float64)
            if tau is None
            else ensure_vector("target_tau", tau, self.config.num_joints)
        )
        if not np.isfinite(gain_scale) or gain_scale < 0.0:
            raise ValueError("gain_scale must be finite and non-negative")
        snapshot = R1TargetSnapshot(
            q=q_array.copy(),
            dq=dq_array.copy(),
            tau=tau_array.copy(),
            generated_at=self.clock() if generated_at is None else float(generated_at),
            gain_scale=float(gain_scale),
        )
        with self._lock:
            self._target = snapshot
        return snapshot.copy()

    def snapshot(
        self,
        *,
        now: Optional[float] = None,
        max_age_s: Optional[float] = None,
    ) -> Optional[R1TargetSnapshot]:
        with self._lock:
            target = None if self._target is None else self._target.copy()
        if target is None:
            return None
        if max_age_s is not None:
            current_time = self.clock() if now is None else float(now)
            if current_time - target.generated_at > max_age_s:
                raise StaleTargetError(
                    f"Target age {current_time - target.generated_at:.6f}s exceeds "
                    f"{max_age_s:.6f}s"
                )
        return target


class R1CommandEncoder:
    def __init__(self, config: R1DeploymentConfig):
        self.config = config

    def _reset_message(self, low_cmd: Any) -> None:
        if len(low_cmd.motor_cmd) < self.config.dds_motor_capacity:
            raise ValueError("LowCmd motor_cmd is smaller than DDS motor capacity")
        low_cmd.mode_pr = self.config.mode_pr
        for dds_index in range(self.config.dds_motor_capacity):
            motor = low_cmd.motor_cmd[dds_index]
            motor.mode = 0
            motor.q = 0.0
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = 0.0
            motor.kd = 0.0

    @staticmethod
    def _validate_mode_machine(mode_machine: int) -> int:
        value = int(mode_machine)
        if not 0 <= value <= 255:
            raise ValueError("mode_machine must fit in uint8")
        return value

    def encode_policy(
        self,
        low_cmd: Any,
        target: R1TargetSnapshot,
        *,
        mode_machine: int,
    ) -> np.ndarray:
        self._reset_message(low_cmd)
        low_cmd.mode_machine = self._validate_mode_machine(mode_machine)
        clipped_q = np.clip(
            ensure_vector("target_q", target.q, self.config.num_joints),
            self.config.position_lower,
            self.config.position_upper,
        )
        dq = np.clip(
            ensure_vector("target_dq", target.dq, self.config.num_joints),
            -self.config.velocity_limits,
            self.config.velocity_limits,
        )
        tau = np.clip(
            ensure_vector("target_tau", target.tau, self.config.num_joints),
            -self.config.effort_limits,
            self.config.effort_limits,
        )
        if not np.isfinite(target.gain_scale) or target.gain_scale < 0.0:
            raise ValueError("target gain_scale must be finite and non-negative")

        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor = low_cmd.motor_cmd[dds_index]
            motor.mode = self.config.motor_mode
            motor.q = float(clipped_q[policy_index])
            motor.dq = float(dq[policy_index])
            motor.tau = float(tau[policy_index])
            motor.kp = float(self.config.joint_kp[policy_index] * target.gain_scale)
            motor.kd = float(self.config.joint_kd[policy_index] * target.gain_scale)
        return clipped_q

    def encode_passive(
        self,
        low_cmd: Any,
        measured_q: Sequence[float],
        *,
        mode_machine: int,
    ) -> None:
        self._reset_message(low_cmd)
        low_cmd.mode_machine = self._validate_mode_machine(mode_machine)
        measured = ensure_vector("measured_q", measured_q, self.config.num_joints)
        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor = low_cmd.motor_cmd[dds_index]
            motor.mode = self.config.motor_mode
            motor.q = float(measured[policy_index])
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = 0.0
            motor.kd = float(self.config.passive_kd[policy_index])

    @staticmethod
    def finalize_crc(low_cmd: Any, crc_calculator: Callable[[Any], int]) -> int:
        low_cmd.crc = int(crc_calculator(low_cmd))
        return low_cmd.crc
