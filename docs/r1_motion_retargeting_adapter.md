# Unitree R1 motion-retargeting adapter

## Scope

This stage adds the robot-side configuration needed for the existing ASAP
HumanoidVerse motion-retargeting pipeline to recognize a Unitree R1 EDU without
dexterous hands. It does not add training, delta-action, or real-robot code.

The adapter uses all 26 articulated joints of the R1 EDU without dexterous
hands: 12 leg joints, 2 waist joints, 5 joints per arm, and head pitch/yaw.
The joint and body order matches the official R1 EDU URDF as imported by Isaac
Gym so the same motion PKL can drive both retargeting and training without an
implicit permutation.

## Added files

- `humanoidverse/config/robot/r1/r1.yaml`
  - Defines the 26-DoF joint order, 27-body order, joint limits, default pose,
    PD parameters, action/observation dimensions, asset paths, three extended
    tracking points, and SMPL correspondences.
- `humanoidverse/data/robots/r1/r1_fitmotionONLY.xml`
  - Preserves the official Unitree MJLab R1 links, joints, meshes, inertias,
    collision geoms, limits, sites, and sensors for the 24-DoF base model.
  - Restores the articulated head-pitch/head-yaw chain from the official R1
    URDF and replaces the MJLab torso inertia that had the fixed head merged
    into it.
  - Adds the 26 explicit motor actuators required by `Humanoid_Batch` in ASAP.
  - Removes two upstream contact exclusions that referenced wrist-pitch bodies
    absent from the 24-DoF model.

Generated shape files, retargeted motion PKLs, checkpoints, meshes, SMPL model
files, videos, and logs are intentionally not included.

## Official source pins

- `unitreerobotics/unitree_ros@d96d8f63`
  - `robots/r1_description/R1.urdf`
  - `robots/r1_description/meshes/`
- `unitreerobotics/unitree_rl_mjlab@1425b15f`
  - `src/assets/robots/unitree_r1/xmls/r1.xml`
  - `src/assets/robots/unitree_r1/xmls/assets/`
  - `src/assets/robots/unitree_r1/r1_constants.py`
  - `deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml`
- `unitreerobotics/unitree_sdk2@21d0a3b2`
  - `example/r1/low_level/r1_ankle_swing_example.cpp`
  - Used for the head PD gains and DDS motor indices.

## Main configuration fields

### Robot dimensions

- `num_bodies: 27`: R1 bodies after restoring the two articulated head links.
- `dof_obs_size: 26`: number of policy-visible joint positions/velocities.
- `actions_dim: 26`: number of position targets emitted by a future policy.
- `lower_body_actions_dim: 14`: legs plus waist roll/yaw.
- `upper_body_actions_dim: 12`: five joints per arm plus head pitch/yaw.

### Joint and body order

The order follows Unitree's official R1 EDU URDF traversal in Isaac Gym:

1. left leg: 6 joints;
2. right leg: 6 joints;
3. waist roll and waist yaw;
4. head pitch and head yaw;
5. left arm: shoulder pitch/roll/yaw, elbow, wrist roll;
6. right arm: shoulder pitch/roll/yaw, elbow, wrist roll.

Head pitch/yaw are action-vector entries 14 and 15 in this simulator-aligned
order. Real-robot deployment must map all actions by joint name; in particular,
the two head entries map to Unitree DDS motor indices 29 and 30 rather than to
their policy-vector indices.

### Limits and control parameters

- Position, velocity, and effort limits come from Unitree's official R1 URDF.
- Default posture and initial root height (`0.76 m`) come from the R1 MJLab
  constants and deployment example.
- PD values use the R1 MJLab actuator groups:
  - legs: `100/2`;
  - ankles: `40/2`;
  - waist: `100/2`;
  - shoulder pitch/roll: `40/2`;
  - shoulder yaw, elbow, wrist roll: `20/1`.
  - head pitch: `50/2`, from the official SDK2 R1 low-level example;
  - head yaw: `10/0.1`, from the same example.
- `action_scale: 0.25` matches Unitree's published R1 deployment YAML. If
  policy training is added later, training and deployment must use the same
  action scaling convention.

### Asset paths

- `robot.asset.urdf_file: r1/R1.urdf`
  - Expected location for Unitree's official 26-DoF source URDF.
  - It is not accessed by `fit_smpl_shape.py` or `fit_smpl_motion.py`.
  - Future training and deployment adapters must retain all 26 joints and the
    same action order used by this configuration.
- `robot.motion.asset.assetFileName: r1_fitmotionONLY.xml`
  - Model used by the current shape-fitting and motion-fitting scripts.
- `robot.motion.asset.assetRoot: humanoidverse/data/robots/r1/`
  - The XML therefore expects official STL files under
    `humanoidverse/data/robots/r1/assets/`.

### Extended tracking points

Three extended points are retained so existing ASAP observation layouts and
the hard-coded three-point tracking path do not require core-code changes:

- `left_hand_link`: 0.1 m beyond `left_wrist_roll_link`;
- `right_hand_link`: 0.1 m beyond `right_wrist_roll_link`;
- `head_link`: official `head_yaw_link` center of mass, expressed relative to
  `head_yaw_link`. The nonzero offset makes head yaw observable to the
  position-based motion-fitting loss.

### SMPL correspondence

The fitting loss includes pelvis, both hips, both knees, both ankles, torso,
both shoulders, both elbows, both hands, and head. The pose modifiers retain
the G1 adapter's Unitree-to-SMPL frame conversion because the official R1 MJCF
uses the same base convention.

## Differences from the G1 adapter

| Item | ASAP G1 | R1 adapter |
|---|---:|---:|
| Policy actions | 23 | 26 |
| Rigid bodies | 24 | 27 |
| Waist joints | yaw/roll/pitch | roll/yaw |
| Arm joints per side | 4 | 5, adding wrist roll |
| Head | synthetic point | 2 articulated joints plus synthetic point |
| Hand extension parent | elbow | wrist-roll link |
| Hand extension offset | 0.25 m | 0.10 m |
| Initial root height | 0.80 m | 0.76 m |
| Torso correspondence | not included | `waist_yaw_link -> Torso` |
| PD values | G1-specific | official R1 MJLab groups |

## Validation completed

The following checks pass:

- XML syntax validation with `xmllint`.
- Hydra composition with `+robot=r1/r1`.
- Exact YAML/XML order agreement for 27 bodies and 26 joints.
- YAML/XML joint and body names match the official R1 URDF order returned by
  Isaac Gym, including `pelvis_link`, `waist_yaw_link`, and head at indices
  14/15.
- 26 motor names and target joints match the configured joint order.
- Position limits in YAML match the MJCF joint ranges.
- Unrelated MJLab defaults, collision geometry, sites, and sensors remain
  unchanged; the torso/head subtree is intentionally replaced by the
  articulated URDF head chain.
- MuJoCo compilation with official STL assets:
  - `nq=33`, `nv=32`, `nu=26`, `nbody=28` including world, `njnt=27`.
- `Humanoid_Batch` zero-pose FK with official STL assets:
  - 26 DoFs, 27 robot bodies, 30 bodies after three extensions.

Validation-only official meshes were staged under:

```text
/tmp/asap-r1-adapter-validation/src/assets/robots/unitree_r1/xmls/assets/
```

They are not part of the Git working tree or commit.

## Checks before running shape fitting

1. Download or copy the pinned official R1 MJLab STL files into:

   ```text
   humanoidverse/data/robots/r1/assets/
   ```

2. Install the retargeting-only dependencies missing from the current ASAP
   smoke-test environment, notably `smpl_sim` and the Python `mujoco` package.
3. Place the licensed SMPL 1.1 model files at:

   ```text
   humanoidverse/data/smpl/SMPL_NEUTRAL.pkl
   humanoidverse/data/smpl/SMPL_MALE.pkl
   humanoidverse/data/smpl/SMPL_FEMALE.pkl
   ```

4. Confirm all 26 motor names, XML body order, and three extended-point parents
   still pass the structural validation if an official upstream asset is
   updated.
5. Run shape fitting with visualization first and inspect pelvis, shoulders,
   hands, ankles, torso, and head correspondences:

   ```bash
   python scripts/data_process/fit_smpl_shape.py +robot=r1/r1 +vis=True
   ```

6. Retarget one low-dynamic clip before processing the full ASAP motion set:

   ```bash
   python scripts/data_process/fit_smpl_motion.py +robot=r1/r1
   ```

The current motion script processes every source clip by default. A later
stage should add a clip selector and quality metrics before a full retargeting
run; that change is outside this adapter-only stage.
