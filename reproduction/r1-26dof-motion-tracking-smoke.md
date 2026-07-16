# R1 26-DoF motion-tracking smoke validation

## Goal

Verify that the ASAP phase-based motion-tracking pipeline can create and train
a Unitree R1 EDU policy with all 26 non-dexterous-hand joints, including head
pitch/yaw, without changing ASAP core task, reward, observation, or PPO code.
This is an integration smoke test, not a baseline or policy-quality run.

## Environment and sources

- Conda environment: `asap` (Python 3.8.20, PyTorch 2.4.1+cu121).
- Simulator: Isaac Gym Preview 4 with GPU PhysX and GPU tensor pipeline.
- Validation GPU: NVIDIA GeForce RTX 4090.
- R1 URDF/meshes: `unitreerobotics/unitree_ros@d96d8f63`.
- R1 MJCF/meshes: `unitreerobotics/unitree_rl_mjlab@1425b15f`.
- R1 head motor mapping/gains: `unitreerobotics/unitree_sdk2@21d0a3b2`.

## Joint and body contract

The official R1 URDF imported by Isaac Gym exposes 26 DoFs and 27 collapsed
rigid bodies. Its traversal order is:

1. 12 leg joints;
2. waist roll/yaw;
3. head pitch/yaw;
4. five left-arm joints;
5. five right-arm joints.

The R1 YAML and retargeting MJCF use the same order and the official body names
(`pelvis_link` and `waist_yaw_link` included). Head pitch/yaw are policy action
indices 14/15. A future DDS deployment must still map by joint name because the
corresponding Unitree motor indices are 29/30.

## Training preset

`humanoidverse/config/exp/r1_26dof_motion_tracking.yaml` composes the existing
ASAP Isaac Gym, PPO, motion-tracking task, DeepMimic observation, tracking
reward, flat terrain, and no-domain-randomization configs with `robot=r1/r1`.
No R1-specific task or training implementation is introduced.

The existing reward already covers the articulated head through:

- extended-body position, rotation, velocity, and angular-velocity tracking;
- joint position and joint velocity tracking;
- the left-hand/right-hand/head three-point tracking term;
- global action-rate and joint position/velocity/torque limit penalties.

## Validation data

Two generated motions were used only for smoke validation:

- `r1_26dof_standing_smoke.pkl`: 120 frames of a standing reference;
- `r1_26dof_head_sweep_smoke.pkl`: 120 frames with sinusoidal head pitch/yaw.

They are stored under `/tmp/asap-r1-26dof-training-assets/` and are not part of
Git. They are not substitutes for SMPL-retargeted ASAP motion data.

Official URDF/mesh assets were staged under:

```text
/tmp/asap-r1-unitree-ros-source/robots/r1_description/
```

The motion-retargeting MJCF and official MJLab meshes were staged under:

```text
/tmp/asap-r1-adapter-validation/src/assets/robots/unitree_r1/xmls/
```

## Checks and results

- Hydra preset composition: PASS.
- YAML/MJCF/Isaac Gym order agreement: PASS.
  - 26 DoFs, 27 robot bodies, head action indices 14/15.
- MuJoCo compile: PASS.
  - `nq=33`, `nv=32`, `nu=26`, `nbody=28`, `njnt=27`.
- `Humanoid_Batch` and `MotionLibRobot`: PASS.
  - 26 DoFs, 27 robot bodies, 30 bodies after three tracking extensions.
- Head-reference propagation: PASS.
  - at the sampled head-sweep frame: pitch `0.250 rad`, yaw `0.600 rad`;
  - synthetic head tracking point displacement: `0.0291 m`.
- Isaac Gym/PPO initialization: PASS on an RTX 4090.
  - actor observation: 425;
  - critic observation: 620;
  - policy action: 26.
- One PPO iteration: PASS.
  - 16 environments, 8 rollout steps per environment, 128 timesteps;
  - rollout, all configured rewards, PPO update, and checkpoint save completed;
  - 113 steps/s, mean smoke reward `0.43`.

The one-iteration command was:

```bash
CUDA_VISIBLE_DEVICES=4 python humanoidverse/train_agent.py \
  +exp=r1_26dof_motion_tracking \
  num_envs=16 \
  project_name=ASAPR1Smoke \
  experiment_name=R1_26DoF_OneIteration \
  headless=True \
  use_wandb=False \
  algo.config.num_learning_iterations=1 \
  algo.config.num_steps_per_env=8 \
  robot.asset.asset_root=/tmp/asap-r1-unitree-ros-source/robots/r1_description \
  robot.asset.urdf_file=R1.urdf \
  robot.motion.asset.assetRoot=/tmp/asap-r1-adapter-validation/src/assets/robots/unitree_r1/xmls/ \
  robot.motion.motion_file=/tmp/asap-r1-26dof-training-assets/r1_26dof_standing_smoke.pkl
```

## Local outputs not committed

The smoke run wrote its resolved config, logs, and generated checkpoints to:

```text
logs/ASAPR1Smoke/20260716_152112-R1_26DoF_OneIteration-motion_tracking-r1/
```

`model_0.pt`, `model_1.pt`, the official meshes, and both generated motion PKLs
are intentionally excluded from Git.

## Current limits and next step

- The smoke motions validate dimensions and execution only; they do not measure
  tracking quality or locomotion stability.
- A real training run still requires an R1-retargeted motion PKL generated from
  the ASAP-provided SMPL motions and visual QA of pelvis, feet, hands, torso,
  and head.
- Head motion is represented in joint, full-body, and three-point rewards, but
  head quality must be measured separately during the first real clip run.
- Delta-action, simulator fine-tuning, and real-robot deployment remain out of
  scope for this stage.

The next validation gate is one low-dynamic ASAP clip: fit the R1 SMPL shape,
retarget the clip, visualize it, then replace the smoke PKL in the same training
preset and run a short learning job.
