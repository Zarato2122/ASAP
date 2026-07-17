# R1 Sim2Real offline deployment core

## Goal

Implement the offline-testable foundation for deploying ASAP's full 26-DoF
Unitree R1 EDU motion-tracking policy without publishing commands to hardware
during validation.

This stage covers configuration contracts, policy/DDS joint mapping, the
425-value actor observation, command encoding, state validation, safety state
transitions, a 50 Hz policy runtime, and an optional 500 Hz Unitree SDK writer.
It does not claim real-robot readiness.

## Files

- `sim2real/config/r1_26dof.yaml`
  - Defines the 26 policy joints, non-contiguous 35-slot HG DDS mapping,
    policy-matched gains, limits, observation dimensions, frequencies, and
    conservative initial safety thresholds.
- `sim2real/r1/config.py`
  - Loads and validates the complete R1 deployment contract.
- `sim2real/r1/observation.py`
  - Reproduces HumanoidVerse's sorted 425-value actor input and four-frame
    history using Unitree's `wxyz` IMU quaternion.
- `sim2real/r1/state.py`
  - Checks LowState CRC/data and decodes the 26 controlled motors into policy
    order.
- `sim2real/r1/command.py`
  - Maintains thread-safe targets and encodes policy/passive commands while
    leaving unused DDS slots disabled.
- `sim2real/r1/safety.py`
  - Implements `DISCONNECTED -> PASSIVE -> FIX_STAND -> POLICY` and fail-closed
    transitions for stale data, invalid values, limits, orientation, motor
    errors, and robot-mode changes.
- `sim2real/r1/runtime.py`
  - Runs FixStand interpolation, phase/history generation, ONNX inference,
    action clipping, joint limits, and per-step target rate limiting at 50 Hz.
- `sim2real/r1/unitree_transport.py`
  - Lazily imports Unitree SDK2, supports read-only LowState mode by default,
    releases the motion service only for explicit command mode, checks for an
    existing LowCmd publisher, and writes commands at 500 Hz.
- `sim2real/rl_policy/r1_motion_tracking.py`
  - Provides offline smoke, read-only, and explicitly confirmed real-command
    entry modes.
- `tests/sim2real/`
  - Contains standard-library `unittest` coverage using fake DDS messages and
    publishers.

## Safety defaults

Real DDS command publication requires all of the following:

```text
--enable-real
--interface <R1 network interface>
interactive text: ENABLE R1 LOW LEVEL
```

Without `--enable-real`, the transport only subscribes to `rt/lowstate` and
does not release the robot motion service or create a LowCmd publisher.

The current configuration intentionally starts with conservative values that
must be validated in Sim2Sim and then during hoisted testing:

```text
LowState timeout:             0.05 s
policy target timeout:        0.10 s
FixStand duration:            3.0 s
maximum target change/step:   0.10 rad
projected-gravity XY limit:   0.75
position limit margin:        0.05 rad
policy rate:                  50 Hz
DDS writer rate:              500 Hz
```

## Test commands

```bash
conda run -n asap python -m unittest discover \
  -s tests -t . -p 'test_*.py' -v
```

```bash
conda run -n asap python -m compileall -q sim2real tests
git diff --check
```

Zero-policy runtime smoke:

```bash
conda run -n asap python \
  sim2real/rl_policy/r1_motion_tracking.py \
  --offline-smoke \
  --offline-smoke-steps 50
```

ONNX Runtime integration smoke used a generated 425-to-26 zero-weight linear
policy stored outside the repository:

```text
/tmp/asap-r1-zero-policy.onnx
```

The generated ONNX is 44,381 bytes and is intentionally not committed.

## Results

- 35 offline unit tests: PASS.
- Python 3.8 bytecode compilation: PASS.
- `git diff --check`: PASS.
- 50-step zero-policy runtime smoke: PASS.
- 50-step ONNX Runtime smoke with 425-value input and 26-value output: PASS.
- R1 training/deployment joint names, limits, defaults, gains, and action scale
  comparison: PASS.
- Head action indices 14/15 to DDS slots 29/30: PASS.
- Unused DDS slots remain disabled in fake command encoding: PASS.
- Timeout, non-finite action, bad shape, bad orientation, joint limit, velocity
  limit, motor error, mode change, and writer exception fault paths: PASS.

## Local outputs

```text
/tmp/asap-r1-zero-policy.onnx
```

No checkpoint, motion data, raw dataset, video, image, or large log was added
to Git.

## Current limitations

- `unitree_sdk2py` is not installed in the available `asap` environments, so
  the real DDS import and connection path has not run on this host.
- No R1 robot is connected to a `192.168.123.x` interface.
- The repository does not currently contain an R1 ONNX/checkpoint or completed
  R1 walking motion.
- The observation test independently reproduces the checked HumanoidVerse
  ordering, but a golden fixture captured from a real R1 Isaac Gym rollout is
  still required before Sim2Sim acceptance.
- The temporary ONNX verifies runtime shape/inference integration only; it is
  not a learned policy.
- The 500 Hz timing path has fake-publisher coverage but no measured scheduling
  jitter on the final deployment computer.
- Current R1 training uses `NO_domain_rand`; successful code tests do not prove
  that the learned policy will tolerate real dynamics.

## Next step

Generate a golden observation fixture and a real R1 ONNX from the same
checkpoint/config, install the pinned Unitree Python SDK in a dedicated deploy
environment, and run the full chain against the official R1 MuJoCo scene. Only
after those checks pass should the read-only real-robot LowState stage begin.
