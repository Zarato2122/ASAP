"""50 Hz R1 motion-tracking runtime independent of the DDS transport."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np

from .command import R1TargetBuffer, R1TargetSnapshot
from .config import R1DeploymentConfig
from .observation import R1ObservationBuilder
from .safety import R1ControlState, R1SafetyController
from .state import R1StateBuffer, R1StateSnapshot


class PolicyCallable(Protocol):
    def __call__(self, observation: np.ndarray) -> np.ndarray:
        ...


@dataclass(frozen=True)
class RuntimeStepResult:
    state: R1ControlState
    observation: Optional[np.ndarray] = None
    raw_action: Optional[np.ndarray] = None
    target: Optional[R1TargetSnapshot] = None
    phase: Optional[float] = None


class OnnxR1Policy:
    def __init__(self, model_path: str, config: R1DeploymentConfig):
        import onnxruntime

        self.config = config
        self.session = onnxruntime.InferenceSession(model_path)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("R1 policy ONNX must have exactly one input and one output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        input_shape = inputs[0].shape
        output_shape = outputs[0].shape
        if isinstance(input_shape[-1], int) and input_shape[-1] != config.observation_dim:
            raise ValueError(
                f"ONNX input has {input_shape[-1]} values, expected {config.observation_dim}"
            )
        if isinstance(output_shape[-1], int) and output_shape[-1] != config.action_dim:
            raise ValueError(
                f"ONNX output has {output_shape[-1]} values, expected {config.action_dim}"
            )

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        return self.session.run(
            [self.output_name], {self.input_name: observation.astype(np.float32)}
        )[0]


class R1MotionTrackingRuntime:
    def __init__(
        self,
        config: R1DeploymentConfig,
        policy: PolicyCallable,
        *,
        state_buffer: Optional[R1StateBuffer] = None,
        target_buffer: Optional[R1TargetBuffer] = None,
        safety: Optional[R1SafetyController] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.policy = policy
        self.clock = clock
        self.state_buffer = state_buffer or R1StateBuffer()
        self.target_buffer = target_buffer or R1TargetBuffer(config, clock=clock)
        self.safety = safety or R1SafetyController(config, clock=clock)
        self.observation_builder = R1ObservationBuilder(config)
        self.previous_action = np.zeros(config.action_dim, dtype=np.float64)
        self.episode_step = 0
        self.fix_stand_started_at: Optional[float] = None
        self.fix_stand_start_q: Optional[np.ndarray] = None
        self.last_command_q: Optional[np.ndarray] = None

    def handle_state(self, snapshot: R1StateSnapshot) -> None:
        self.state_buffer.update(snapshot)
        self.safety.on_valid_state(snapshot.received_at)

    def begin_fix_stand(self, now: Optional[float] = None) -> None:
        current_time = self.clock() if now is None else float(now)
        snapshot = self._require_snapshot()
        self.fix_stand_started_at = current_time
        self.fix_stand_start_q = snapshot.dof_pos.copy()
        self.last_command_q = snapshot.dof_pos.copy()
        target = self.target_buffer.update(snapshot.dof_pos, generated_at=current_time)
        self.safety.on_target(target.generated_at)
        self.safety.request_fix_stand(current_time)

    def activate_policy(
        self,
        *,
        motion_length_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        length = self.config.motion_length_s if motion_length_s is None else motion_length_s
        if length is None or not np.isfinite(length) or length <= 0.0:
            raise ValueError("A positive motion length is required before policy activation")
        current_time = self.clock() if now is None else float(now)
        self.config = self.config.with_runtime_overrides(motion_length_s=float(length))
        self.observation_builder = R1ObservationBuilder(self.config)
        self.previous_action.fill(0.0)
        self.episode_step = 0
        self.safety.request_policy(current_time)

    def request_passive(self) -> None:
        self.safety.request_passive()
        self.target_buffer.clear()
        self.observation_builder.reset()
        self.previous_action.fill(0.0)
        self.episode_step = 0

    def step(self, now: Optional[float] = None) -> RuntimeStepResult:
        current_time = self.clock() if now is None else float(now)
        snapshot = self.state_buffer.snapshot()
        state = self.safety.evaluate(snapshot, now=current_time)
        if state in (R1ControlState.DISCONNECTED, R1ControlState.PASSIVE, R1ControlState.FAULT):
            return RuntimeStepResult(state=state)
        if snapshot is None:
            self.safety.fault("active runtime lost LowState")
            return RuntimeStepResult(state=self.safety.state)

        try:
            if state == R1ControlState.FIX_STAND:
                return self._step_fix_stand(snapshot, current_time)
            if state == R1ControlState.POLICY:
                return self._step_policy(snapshot, current_time)
        except Exception as error:
            self.safety.fault(f"runtime step exception: {error}")
            return RuntimeStepResult(state=self.safety.state)
        raise RuntimeError(f"Unhandled runtime state: {state.value}")

    def _step_fix_stand(
        self, snapshot: R1StateSnapshot, now: float
    ) -> RuntimeStepResult:
        if self.fix_stand_started_at is None or self.fix_stand_start_q is None:
            self.safety.fault("FixStand was not initialized")
            return RuntimeStepResult(state=self.safety.state)
        elapsed = max(0.0, now - self.fix_stand_started_at)
        alpha = min(elapsed / self.config.fix_stand_duration_s, 1.0)
        q_target = (
            (1.0 - alpha) * self.fix_stand_start_q + alpha * self.config.default_q
        )
        target = self.target_buffer.update(q_target, generated_at=now)
        self.safety.on_target(target.generated_at)
        self.last_command_q = q_target.copy()
        if alpha >= 1.0 and not self.safety.fix_stand_complete:
            self.safety.mark_fix_stand_complete()
        return RuntimeStepResult(state=self.safety.state, target=target)

    def _step_policy(
        self, snapshot: R1StateSnapshot, now: float
    ) -> RuntimeStepResult:
        if self.config.motion_length_s is None:
            self.safety.fault("motion length is not configured")
            return RuntimeStepResult(state=self.safety.state)
        phase = self.observation_builder.phase_for_step(
            self.episode_step, self.config.motion_length_s
        )
        if phase > 1.0:
            self.request_passive()
            return RuntimeStepResult(state=self.safety.state, phase=phase)

        observation = self.observation_builder.build(
            quaternion_wxyz=snapshot.quaternion_wxyz,
            base_ang_vel=snapshot.base_ang_vel,
            dof_pos=snapshot.dof_pos,
            dof_vel=snapshot.dof_vel,
            previous_action=self.previous_action,
            phase=phase,
        )
        raw_action = np.asarray(self.policy(observation), dtype=np.float64)
        if raw_action.shape == (1, self.config.action_dim):
            raw_action = raw_action[0]
        if raw_action.shape != (self.config.action_dim,):
            self.safety.fault(
                f"policy action has shape {raw_action.shape}, expected "
                f"({self.config.action_dim},)"
            )
            return RuntimeStepResult(
                state=self.safety.state, observation=observation, phase=phase
            )
        if not np.all(np.isfinite(raw_action)):
            self.safety.fault("policy action contains non-finite values")
            return RuntimeStepResult(
                state=self.safety.state, observation=observation, phase=phase
            )

        raw_action = np.clip(
            raw_action, -self.config.action_clip, self.config.action_clip
        )
        desired_q = self.config.default_q + raw_action * self.config.action_scale
        desired_q = np.clip(
            desired_q, self.config.position_lower, self.config.position_upper
        )
        reference_q = snapshot.dof_pos if self.last_command_q is None else self.last_command_q
        q_target = np.clip(
            desired_q,
            reference_q - self.config.max_target_step_rad,
            reference_q + self.config.max_target_step_rad,
        )
        q_target = np.clip(
            q_target, self.config.position_lower, self.config.position_upper
        )
        target = self.target_buffer.update(q_target, generated_at=now)
        self.safety.on_target(target.generated_at)
        self.last_command_q = q_target.copy()
        self.previous_action = raw_action.copy()
        self.episode_step += 1
        return RuntimeStepResult(
            state=self.safety.state,
            observation=observation,
            raw_action=raw_action.copy(),
            target=target,
            phase=phase,
        )

    def _require_snapshot(self) -> R1StateSnapshot:
        snapshot = self.state_buffer.snapshot()
        if snapshot is None:
            raise RuntimeError("No valid R1 LowState snapshot is available")
        return snapshot
