# ASAP R1 migration to an RTX A4500 host

## Transfer strategy

Transfer code and ignored runtime assets separately. Code is captured in a Git
bundle; licensed models, robot meshes, generated shape data, and the Isaac Gym
SDK are stored in an external migration archive. Do not copy conda caches,
logs, checkpoints, or temporary build output.

The prepared source directory is:

```text
/home/HDD/czc/ASAP_R1_A4500_20260717/
```

After packaging, the only file that needs to be copied to the A4500 host is:

```text
/home/HDD/czc/ASAP_R1_A4500_20260717.tar.zst
```

Keep the adjacent `.sha256` file with it for transfer verification.

## Included

- `code/ASAP-r1-code.bundle`
  - complete Git history and all local R1 branches, including commits that
    could not yet be pushed because the source host credential socket expired;
  - tracked ASAP raw SMPL motions and G1 reference motions are already in Git.
- `runtime/ASAP/humanoidverse/data/smpl/SMPL_NEUTRAL.pkl`
  - licensed SMPL 1.1 neutral model supplied by the user;
  - SHA-256:
    `4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688`.
- `runtime/ASAP/humanoidverse/data/robots/r1/`
  - official R1 URDF and 43 mesh files;
  - `assets -> meshes` satisfies both the URDF and retargeting MJCF paths.
- `runtime/ASAP/humanoidverse/data/shape/r1/shape_optimized_v1.pkl`
  - generated R1 SMPL shape fit.
- `runtime/validation/`
  - generated 26-DoF standing and head-sweep smoke motions.
- `deps/IsaacGym_Preview_4_Package.tar.gz`
  - external NVIDIA SDK archive; it remains outside Git.
- pinned source archives for `SMPLSim` and `smplx`.
- conda explicit package list, complete pip freeze, and a relocatable pip
  requirements file with local editable entries removed.

## Excluded

- `logs/`, TensorBoard events, smoke checkpoints, and renderings;
- the 7.2 GB conda environment directory and package/download caches;
- Git object caches outside the code bundle;
- a retargeted R1 `walk_level1` PKL, because the 1000-iteration source-host job
  did not produce an output before migration work began.

## A4500 compatibility

The RTX A4500 is Ampere compute capability 8.6. It is supported by the bundled
PyTorch 2.4.1 CUDA 12.1 stack and Isaac Gym Preview 4. The target host still
needs an x86-64 Linux installation and an NVIDIA driver new enough for CUDA
12.1. Verify `nvidia-smi` before creating the environment.

The A4500 has less memory than the source RTX 4090. Start with 16 environments
for smoke validation and 1024 environments for initial training; increase only
after checking GPU memory.

## Target-host restore

After extracting the migration archive, verify `MANIFEST.sha256`, then clone
the local code bundle:

```bash
git clone code/ASAP-r1-code.bundle ASAP
cd ASAP
git switch chore/asap-r1-a4500-migration
rsync -a ../runtime/ASAP/ ./
```

Extract the dependency archives under a writable dependency directory and
create the conda environment from `environment/conda-explicit.txt`. Install
`environment/pip-requirements.txt` with the PyTorch CUDA 12.1 wheel index, then
install the local ASAP, `isaac_utils`, Isaac Gym, `smplx`, and `SMPLSim`
directories in editable mode. `smplx` and `SMPLSim` must be installed with
`--no-deps`; the minimal parser dependencies are already pinned separately.

Do not install directly from `pip-freeze.txt`: it intentionally records the
source-host editable paths for audit purposes.

## First validation on A4500

1. Confirm `SMPL_Parser` produces `(1, 6890, 3)` vertices and `(1, 24, 3)`
   joints from `SMPL_NEUTRAL.pkl`.
2. Compose `+exp=r1_26dof_motion_tracking` and confirm 26 actions.
3. Run the standing smoke motion with 16 environments and zero PPO iterations.
4. Rerun only `video_walk_level1_filter_amass.npz` with the single-motion
   selector and verify the output PKL before starting a real training run.

After the environment checks pass, continue with the ordered retargeting,
visual QA, smoke-test, and single-motion training procedure in
[`r1-a4500-next-session.md`](r1-a4500-next-session.md). That handoff also
defines the current simulation objective and the acceptance gates before any
multi-motion or real-robot work begins.

## Current Git state

- R1 adapter PR: <https://github.com/Zarato2122/ASAP/pull/1>
- R1 26-DoF training PR: <https://github.com/Zarato2122/ASAP/pull/2>
- Single-motion and migration commits are preserved in the Git bundle even if
  they are not visible on GitHub yet.
