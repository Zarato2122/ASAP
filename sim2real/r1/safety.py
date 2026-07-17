"""Fail-closed state machine for R1 low-level deployment."""

from __future__ import annotations

import enum
import time
from typing import Callable, Optional

import numpy as np

from .config import R1DeploymentConfig
from .observation import quat_rotate_inverse_wxyz
from .state import R1StateSnapshot


class R1ControlState(enum.Enum):
    DISCONNECTED = "disconnected"
    PASSIVE = "passive"
    FIX_STAND = "fix_stand"
    POLICY = "policy"
    FAULT = "fault"


class R1SafetyController:
    def __init__(
        self,
        config: R1DeploymentConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.clock = clock
        self.state = R1ControlState.DISCONNECTED
        self.fault_reason: Optional[str] = None
        self.last_state_timestamp: Optional[float] = None
        self.last_target_timestamp: Optional[float] = None
        self.fix_stand_complete = False
        self.mode_machine: Optional[int] = None

    def on_valid_state(self, timestamp: float) -> None:
        self.last_state_timestamp = float(timestamp)
        if self.state == R1ControlState.DISCONNECTED:
            self.state = R1ControlState.PASSIVE

    def on_target(self, timestamp: float) -> None:
        self.last_target_timestamp = float(timestamp)

    def request_fix_stand(self, now: Optional[float] = None) -> None:
        self._require_state(R1ControlState.PASSIVE)
        current_time = self.clock() if now is None else float(now)
        self._require_fresh_state(current_time)
        self._require_fresh_target(current_time)
        self.fix_stand_complete = False
        self.state = R1ControlState.FIX_STAND

    def mark_fix_stand_complete(self) -> None:
        self._require_state(R1ControlState.FIX_STAND)
        self.fix_stand_complete = True

    def request_policy(self, now: Optional[float] = None) -> None:
        self._require_state(R1ControlState.FIX_STAND)
        if not self.fix_stand_complete:
            raise RuntimeError("FixStand must complete before policy activation")
        current_time = self.clock() if now is None else float(now)
        self._require_fresh_state(current_time)
        self._require_fresh_target(current_time)
        self.state = R1ControlState.POLICY

    def request_passive(self) -> None:
        if self.state == R1ControlState.FAULT:
            return
        if self.state != R1ControlState.DISCONNECTED:
            self.state = R1ControlState.PASSIVE
        self.fix_stand_complete = False
        self.last_target_timestamp = None

    def fault(self, reason: str) -> None:
        if self.state == R1ControlState.FAULT and self.fault_reason is not None:
            return
        self.state = R1ControlState.FAULT
        self.fault_reason = str(reason)

    def clear_fault(self, now: Optional[float] = None) -> None:
        self._require_state(R1ControlState.FAULT)
        current_time = self.clock() if now is None else float(now)
        self._require_fresh_state(current_time)
        self.fault_reason = None
        self.fix_stand_complete = False
        self.last_target_timestamp = None
        self.state = R1ControlState.PASSIVE

    def evaluate(
        self,
        snapshot: Optional[R1StateSnapshot],
        *,
        now: Optional[float] = None,
    ) -> R1ControlState:
        current_time = self.clock() if now is None else float(now)
        if snapshot is None:
            if self.state != R1ControlState.DISCONNECTED:
                self.fault("missing LowState snapshot")
            return self.state

        if current_time - snapshot.received_at > self.config.state_timeout_s:
            self.fault("LowState timeout")
            return self.state
        if not all(
            np.all(np.isfinite(value))
            for value in (
                snapshot.quaternion_wxyz,
                snapshot.base_ang_vel,
                snapshot.dof_pos,
                snapshot.dof_vel,
            )
        ):
            self.fault("non-finite LowState data")
            return self.state
        if snapshot.motor_errors:
            self.fault(f"motor errors: {snapshot.motor_errors}")
            return self.state

        if self.mode_machine is None or self.state == R1ControlState.PASSIVE:
            self.mode_machine = snapshot.mode_machine
        elif snapshot.mode_machine != self.mode_machine:
            self.fault(
                f"mode_machine changed from {self.mode_machine} to "
                f"{snapshot.mode_machine} during active control"
            )
            return self.state

        lower = self.config.position_lower - self.config.position_limit_margin_rad
        upper = self.config.position_upper + self.config.position_limit_margin_rad
        if np.any(snapshot.dof_pos < lower) or np.any(snapshot.dof_pos > upper):
            self.fault("joint position exceeds configured hard limits")
            return self.state
        if np.any(
            np.abs(snapshot.dof_vel)
            > self.config.velocity_limits * self.config.velocity_limit_scale
        ):
            self.fault("joint velocity exceeds configured limits")
            return self.state

        try:
            projected_gravity = quat_rotate_inverse_wxyz(
                snapshot.quaternion_wxyz, (0.0, 0.0, -1.0)
            )
        except ValueError as error:
            self.fault(f"invalid robot orientation: {error}")
            return self.state
        if (
            self.state in (R1ControlState.FIX_STAND, R1ControlState.POLICY)
            and np.linalg.norm(projected_gravity[:2])
            > self.config.max_projected_gravity_xy
        ):
            self.fault("robot orientation exceeds safety threshold")
            return self.state

        if self.state in (R1ControlState.FIX_STAND, R1ControlState.POLICY):
            if self.last_target_timestamp is None:
                self.fault("active control has no target")
            elif current_time - self.last_target_timestamp > self.config.target_timeout_s:
                self.fault("policy target timeout")
        return self.state

    def _require_state(self, expected: R1ControlState) -> None:
        if self.state != expected:
            raise RuntimeError(f"Expected state {expected.value}, got {self.state.value}")

    def _require_fresh_state(self, now: float) -> None:
        if self.last_state_timestamp is None:
            raise RuntimeError("No valid LowState has been received")
        if now - self.last_state_timestamp > self.config.state_timeout_s:
            raise RuntimeError("LowState is stale")

    def _require_fresh_target(self, now: float) -> None:
        if self.last_target_timestamp is None:
            raise RuntimeError("No active target has been generated")
        if now - self.last_target_timestamp > self.config.target_timeout_s:
            raise RuntimeError("Active target is stale")
