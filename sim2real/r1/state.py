"""Validated R1 LowState decoding with policy-order motor data."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

from .config import R1DeploymentConfig


class R1StateValidationError(ValueError):
    """Raised when a LowState message is unsafe to consume."""


@dataclass(frozen=True)
class R1StateSnapshot:
    received_at: float
    quaternion_wxyz: np.ndarray
    base_ang_vel: np.ndarray
    dof_pos: np.ndarray
    dof_vel: np.ndarray
    mode_machine: int
    motor_errors: Dict[int, int]

    def copy(self) -> "R1StateSnapshot":
        return R1StateSnapshot(
            received_at=self.received_at,
            quaternion_wxyz=self.quaternion_wxyz.copy(),
            base_ang_vel=self.base_ang_vel.copy(),
            dof_pos=self.dof_pos.copy(),
            dof_vel=self.dof_vel.copy(),
            mode_machine=self.mode_machine,
            motor_errors=dict(self.motor_errors),
        )


class R1StateDecoder:
    def __init__(
        self,
        config: R1DeploymentConfig,
        *,
        crc_calculator: Optional[Callable[[Any], int]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.crc_calculator = crc_calculator
        self.clock = clock

    def decode(self, message: Any, received_at: Optional[float] = None) -> R1StateSnapshot:
        if self.crc_calculator is not None:
            expected_crc = int(self.crc_calculator(message))
            if int(message.crc) != expected_crc:
                raise R1StateValidationError(
                    f"LowState CRC mismatch: message={message.crc}, expected={expected_crc}"
                )

        if len(message.motor_state) < self.config.dds_motor_capacity:
            raise R1StateValidationError(
                "LowState motor_state is smaller than the configured DDS capacity"
            )

        quaternion = np.asarray(message.imu_state.quaternion, dtype=np.float64)
        base_ang_vel = np.asarray(message.imu_state.gyroscope, dtype=np.float64)
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise R1StateValidationError("Invalid IMU quaternion")
        if np.linalg.norm(quaternion) < 1e-8:
            raise R1StateValidationError("IMU quaternion has near-zero norm")
        if base_ang_vel.shape != (3,) or not np.all(np.isfinite(base_ang_vel)):
            raise R1StateValidationError("Invalid IMU gyroscope")

        dof_pos = np.empty(self.config.num_joints, dtype=np.float64)
        dof_vel = np.empty(self.config.num_joints, dtype=np.float64)
        motor_errors: Dict[int, int] = {}
        for policy_index, dds_index in enumerate(self.config.policy_to_dds):
            motor_state = message.motor_state[dds_index]
            dof_pos[policy_index] = float(motor_state.q)
            dof_vel[policy_index] = float(motor_state.dq)
            error_code = int(getattr(motor_state, "motorstate", 0))
            if error_code:
                motor_errors[dds_index] = error_code

        if not np.all(np.isfinite(dof_pos)) or not np.all(np.isfinite(dof_vel)):
            raise R1StateValidationError("LowState contains non-finite joint data")

        return R1StateSnapshot(
            received_at=self.clock() if received_at is None else float(received_at),
            quaternion_wxyz=quaternion,
            base_ang_vel=base_ang_vel,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            mode_machine=int(message.mode_machine),
            motor_errors=motor_errors,
        )


class R1StateBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot: Optional[R1StateSnapshot] = None

    def update(self, snapshot: R1StateSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot.copy()

    def snapshot(self) -> Optional[R1StateSnapshot]:
        with self._lock:
            return None if self._snapshot is None else self._snapshot.copy()
