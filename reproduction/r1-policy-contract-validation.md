# R1 policy export and observation-contract validation

## Goal

Validate the complete interface between the ASAP R1 training checkpoint and the
offline deployment runtime before starting MuJoCo Sim2Sim or robot networking.
This stage covers:

1. simulator-independent checkpoint-to-ONNX export;
2. PyTorch versus ONNX Runtime numerical equivalence;
3. an Isaac Gym actor-observation golden fixture;
4. deployment-side replay of the 425-dimensional observation, including four
   history frames.

The source checkpoint completed only one PPO iteration. It is an integration
artifact, not a trained walking policy and not suitable for robot control.

## Added tools

`sim2real/r1/policy_export.py` reconstructs the fixed ASAP R1 actor
(`425 -> 512 -> 256 -> 128 -> 26`) directly from
`actor_model_state_dict`. It validates all keys, tensor shapes, and finite
values, exports a dynamic-batch ONNX model, compares it with PyTorch, and only
then atomically replaces the requested output. Checkpoint, ONNX, and config
hashes are written to an optional JSON summary.

`sim2real/r1/observation_fixture.py` converts trusted HumanoidVerse
`save_motion` output into a JSON fixture. It rejects observation noise,
terminations, discontinuous motion times, wrong dimensions, non-finite inputs,
and mismatched contract hashes. The contract includes joint order, dimensions,
field order, history order, scales, default pose, and policy period.

The committed fixture is:

```text
tests/fixtures/r1_isaac_actor_observation_smoke.json
```

It is 75,527 bytes and contains four history warmup frames plus four compared
frames. The original rollout, checkpoint, reference motion, and ONNX are not
committed.

## Checkpoint export

Command:

```bash
conda run -n asap python -m sim2real.r1.policy_export \
  --checkpoint logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/model_1.pt \
  --output /tmp/asap-r1-model-1-smoke-atomic.onnx \
  --summary /tmp/asap-r1-model-1-smoke-atomic.summary.json \
  --verification-samples 64 \
  --seed 20260717
```

Result:

- checkpoint iteration: `1`;
- checkpoint SHA-256:
  `3495c2c7092bab522059f8e6ab022965176b6da5f0b08621d05e568357c3b9a9`;
- ONNX size: `1,543,695` bytes;
- ONNX SHA-256:
  `0a3e420f0a136190205ac9b9962e7a1944a1f34c29eb9c5bf834c20fb9c0fc23`;
- maximum absolute PyTorch/ONNX error: `2.0861626e-7`;
- verdict: PASS.

The maximum relative error is larger near outputs close to zero, but every
value passes the configured combined `atol=1e-5, rtol=1e-5` criterion.

## Isaac Gym golden rollout

Isaac Gym needs the Conda Python shared library on `LD_LIBRARY_PATH`. This host
also contains RTX 5090 and RTX 4090 GPUs; `CUDA_DEVICE_ORDER=PCI_BUS_ID` is
required so CUDA ordinal 6 consistently selects an RTX 4090 supported by the
installed PyTorch build.

The rollout used one headless environment and explicitly disabled every actor
and history observation noise term:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=6 \
LOGURU_LEVEL=WARNING \
LD_LIBRARY_PATH=/home/HDD/czc/.conda/envs/asap/lib:${LD_LIBRARY_PATH:-} \
conda run -n asap python humanoidverse/eval_agent.py \
  +checkpoint=logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/model_1.pt \
  +headless=True \
  +num_envs=1 \
  +opt=record \
  env.config.save_motion=True \
  env.config.save_total_steps=16 \
  env.config.save_note=r1_contract \
  +obs.noise_scales.base_lin_vel=0.0 \
  +obs.noise_scales.base_ang_vel=0.0 \
  +obs.noise_scales.projected_gravity=0.0 \
  +obs.noise_scales.dof_pos=0.0 \
  +obs.noise_scales.dof_vel=0.0 \
  +obs.noise_scales.actions=0.0 \
  +obs.noise_scales.dif_local_rigid_body_pos=0.0 \
  +obs.noise_scales.local_ref_rigid_body_pos=0.0 \
  +obs.noise_scales.ref_motion_phase=0.0 \
  +obs.noise_scales.history_actor=0.0 \
  +obs.noise_scales.history_critic=0.0
```

The existing evaluation script starts a keyboard-listener thread even though
its keyboard import is disabled. That thread reports `NameError`, but the
simulator, checkpoint inference, ONNX export, and rollout save all completed.

## Phase timing finding

The first golden comparison correctly failed at actor index 417, the first
stored `ref_motion_phase` value in `history_actor`. The cause is a difference
inside HumanoidVerse:

- actor observation phase uses `(episode_length_buf + 1) * dt`;
- `save_motion` records `episode_length_buf * dt` for the same frame.

The fixture converter now applies an explicit one-policy-step (`0.02 s`)
offset. This matches the deployment runtime's existing `step_index + 1`
convention. After applying the documented offset, the real fixture passes.

Fixture creation and replay:

```bash
conda run -n asap python -m sim2real.r1.observation_fixture create \
  --rollout logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/motions/r1_contract_20260717_100954.pkl \
  --output tests/fixtures/r1_isaac_actor_observation_smoke.json \
  --reference-motion /tmp/asap-r1-26dof-training-assets/r1_26dof_standing_smoke.pkl \
  --checkpoint logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/model_1.pt \
  --trusted-input \
  --observation-noise-disabled \
  --compared-frames 4

conda run -n asap python -m sim2real.r1.observation_fixture compare \
  --fixture tests/fixtures/r1_isaac_actor_observation_smoke.json
```

Golden comparison result:

| Field | Maximum absolute error |
| --- | ---: |
| actions | `0.0` |
| base_ang_vel | `5.9604645e-8` |
| dof_pos | `1.4901161e-8` |
| dof_vel | `7.4505806e-9` |
| history_actor | `3.5762787e-7` |
| projected_gravity | `2.3841858e-7` |
| ref_motion_phase | `3.7252903e-9` |

Overall verdict: PASS, with maximum absolute error `3.5762787e-7`.

## Regression tests

```bash
conda run -n asap python -m unittest discover \
  -s tests -t . -p 'test_*.py'
conda run -n asap python -m compileall -q sim2real tests
git diff --check
```

Result: 45 tests passed. The tests cover valid export, dynamic ONNX batch
inference, model reconstruction, malformed and non-finite checkpoints, output
path collisions, fixture conversion, committed Isaac replay, field-level
mismatch reporting, contract mismatch, and explicit trust/noise gates.

## Local outputs not committed

```text
/tmp/asap-r1-model-1-smoke-atomic.onnx
/tmp/asap-r1-model-1-smoke-atomic.summary.json
logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/exported/model_1.onnx
logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/motions/r1_contract_20260717_100954.pkl
logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/model_1.pt
/tmp/asap-r1-26dof-training-assets/r1_26dof_standing_smoke.pkl
```

No checkpoint, ONNX, simulator rollout, log, cache, mesh, or motion PKL is part
of this Git change.

## Limits and next gate

- The checkpoint has one PPO iteration and the reference is a synthetic
  standing motion; the PASS result validates interfaces, not policy quality.
- The committed fixture covers eight consecutive frames, of which four are
  compared after history warmup. A trained walking rollout must replace or
  supplement it later.
- Training still uses `NO_domain_rand`.
- No Unitree SDK, robot network, LowState, or LowCmd path is exercised here.
- MuJoCo Sim2Sim has not started.

The next gate is a policy-quality prerequisite: retarget the low-speed R1 walk,
train a policy that completes the reference reliably, export that checkpoint
with this tool, and then run the verified ONNX in an R1 MuJoCo Sim2Sim harness.
