"""Safe entry point for the 26-DoF Unitree R1 motion-tracking policy."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim2real.r1.config import R1DeploymentConfig
from sim2real.r1.runtime import OnnxR1Policy, R1MotionTrackingRuntime
from sim2real.r1.safety import R1ControlState
from sim2real.r1.state import R1StateSnapshot
from sim2real.r1.unitree_transport import UnitreeR1Transport


LOGGER = logging.getLogger("r1_motion_tracking")
DEFAULT_CONFIG = REPO_ROOT / "sim2real" / "config" / "r1_26dof.yaml"


def _zero_policy(action_dim: int) -> Callable[[np.ndarray], np.ndarray]:
    def policy(observation: np.ndarray) -> np.ndarray:
        if observation.shape[0] != 1:
            raise ValueError("Offline policy expects a single observation")
        return np.zeros((1, action_dim), dtype=np.float32)

    return policy


def _missing_policy(observation: np.ndarray) -> np.ndarray:
    del observation
    raise RuntimeError("No R1 ONNX model was provided")


def run_offline_smoke(
    config: R1DeploymentConfig,
    policy: Callable[[np.ndarray], np.ndarray],
    steps: int,
) -> None:
    current_time = 0.0

    def clock() -> float:
        return current_time

    runtime = R1MotionTrackingRuntime(config, policy, clock=clock)

    def update_state(timestamp: float) -> None:
        runtime.handle_state(
            R1StateSnapshot(
                received_at=timestamp,
                quaternion_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
                base_ang_vel=np.zeros(3),
                dof_pos=config.default_q.copy(),
                dof_vel=np.zeros(config.num_joints),
                mode_machine=1,
                motor_errors={},
            )
        )

    update_state(current_time)
    runtime.begin_fix_stand(now=current_time)
    fix_steps = int(np.ceil(config.fix_stand_duration_s / config.policy_dt)) + 1
    for _ in range(fix_steps):
        current_time += config.policy_dt
        update_state(current_time)
        runtime.step(now=current_time)
    if not runtime.safety.fix_stand_complete:
        raise RuntimeError("Offline FixStand did not complete")

    motion_length = config.motion_length_s or max(1.0, (steps + 2) * config.policy_dt)
    runtime.activate_policy(motion_length_s=motion_length, now=current_time)
    for _ in range(steps):
        current_time += config.policy_dt
        update_state(current_time)
        result = runtime.step(now=current_time)
        if result.state != R1ControlState.POLICY:
            raise RuntimeError(
                f"Offline policy left active state: {result.state.value}, "
                f"reason={runtime.safety.fault_reason}"
            )
        if result.observation is None or result.observation.shape != (
            1,
            config.observation_dim,
        ):
            raise RuntimeError("Offline smoke produced an invalid observation")
    LOGGER.info(
        "Offline smoke passed: steps=%d observation=%d action=%d",
        steps,
        config.observation_dim,
        config.action_dim,
    )


def _policy_loop(
    runtime: R1MotionTrackingRuntime,
    stop_event: threading.Event,
) -> None:
    next_deadline = time.monotonic()
    while not stop_event.is_set():
        next_deadline += runtime.config.policy_dt
        try:
            runtime.step()
        except Exception as error:  # fail closed; never let a policy exception vanish
            runtime.safety.fault(f"policy loop exception: {error}")
            LOGGER.exception("R1 policy loop failed")
        delay = next_deadline - time.monotonic()
        if delay > 0.0:
            stop_event.wait(delay)
        else:
            LOGGER.warning("R1 policy loop missed deadline by %.6fs", -delay)
            next_deadline = time.monotonic()


def _interactive_control(
    runtime: R1MotionTrackingRuntime,
    motion_length_s: float | None,
) -> None:
    print("Commands: i=FixStand, p=Policy, o=Passive, c=clear fault, s=status, q=quit")
    while True:
        command = input("r1> ").strip().lower()
        try:
            if command == "i":
                runtime.begin_fix_stand()
            elif command == "p":
                runtime.activate_policy(motion_length_s=motion_length_s)
            elif command == "o":
                runtime.request_passive()
            elif command == "c":
                runtime.safety.clear_fault()
            elif command == "s":
                snapshot = runtime.state_buffer.snapshot()
                print(
                    f"state={runtime.safety.state.value} "
                    f"fault={runtime.safety.fault_reason} "
                    f"lowstate={'yes' if snapshot is not None else 'no'}"
                )
            elif command == "q":
                return
        except Exception as error:
            LOGGER.error("Command rejected: %s", error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--motion-length", type=float)
    parser.add_argument("--interface", type=str)
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--offline-smoke-steps", type=int, default=10)
    parser.add_argument("--enable-real", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = R1DeploymentConfig.load(args.config).with_runtime_overrides(
        interface=args.interface,
        motion_length_s=args.motion_length,
    )
    if args.model is not None:
        policy = OnnxR1Policy(str(args.model), config)
    elif args.offline_smoke:
        policy = _zero_policy(config.action_dim)
    else:
        policy = _missing_policy

    if args.offline_smoke:
        run_offline_smoke(config, policy, args.offline_smoke_steps)
        return

    if args.enable_real:
        if not config.dds_interface:
            parser.error("--enable-real requires --interface")
        confirmation = input(
            "DANGER: this will release the R1 motion service and publish rt/lowcmd. "
            "Type 'ENABLE R1 LOW LEVEL' to continue: "
        )
        if confirmation != "ENABLE R1 LOW LEVEL":
            raise SystemExit("Real command mode was not confirmed")

    runtime = R1MotionTrackingRuntime(config, policy)
    transport = UnitreeR1Transport(
        config,
        state_buffer=runtime.state_buffer,
        target_buffer=runtime.target_buffer,
        safety=runtime.safety,
        enable_commands=args.enable_real,
    )
    transport.connect()
    stop_event = threading.Event()
    policy_thread = threading.Thread(
        target=_policy_loop,
        args=(runtime, stop_event),
        daemon=True,
        name="r1_policy_loop",
    )
    policy_thread.start()
    try:
        _interactive_control(runtime, args.motion_length)
    finally:
        runtime.request_passive()
        stop_event.set()
        policy_thread.join(timeout=1.0)
        transport.close()


if __name__ == "__main__":
    main()
