# R1 walk retargeting setup

## Goal

Prepare the licensed SMPL model and open-source retargeting dependencies, fit
the R1 SMPL shape, and make the upstream motion-fitting script capable of
selecting one input clip instead of processing the entire ASAP motion set.

## Environment

- Conda environment: `asap-r1-retarget`, cloned from `asap`.
- Python: 3.8.20.
- PyTorch: 2.4.1+cu121.
- `SMPLSim`: `b5c08720503ad5fff64050c4d289c42d947fcf8d`.
- ZhengyiLuo `smplx`: `a5b8e4ac14f79f3f33fd2cf2a16e6f507146b813`.
- MuJoCo: 3.2.3, the newest wheel exposed for Python 3.8.
- Compatibility packages: `torchgeometry==0.1.2`, `gymnasium==0.29.1`,
  `chumpy==0.70`.

The dependency sources are stored outside Git under:

```text
/home/HDD/czc/deps/asap/SMPLSim
/home/HDD/czc/deps/asap/smplx
```

## Licensed model

The user-provided SMPL 1.1 neutral model is stored locally at:

```text
/home/HDD/czc/ASAP/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

SHA-256:

```text
4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688
```

It is linked to the filename expected by `smplx`:

```text
humanoidverse/data/smpl/SMPL_NEUTRAL.pkl
```

Both paths are ignored by Git. The model must be transferred separately and
must not be committed or redistributed.

## Validation

- `SMPL_Parser` neutral-model forward pass: PASS.
  - vertices: `(1, 6890, 3)`;
  - joints: `(1, 24, 3)`.
- R1 shape fitting: PASS.
  - command: `python scripts/data_process/fit_smpl_shape.py +robot=r1/r1` with
    the validation MJCF asset root override;
  - final reported fitting loss: `28.622 mm`;
  - local output: `humanoidverse/data/shape/r1/shape_optimized_v1.pkl`.
- Single-motion selector: PASS.
  - selected key:
    `0-motions_raw_tairantestbed_smpl_video_walk_level1_filter_amass`;
  - no other raw clips are selected when `+input_motion_file=...` is supplied.

The selected source motion is:

```text
humanoidverse/data/motions/raw_tairantestbed_smpl/video_walk_level1_filter_amass.npz
```

It contains 152 frames at 30 Hz, lasts 5.03 seconds, and advances roughly
1.77 m at an average root speed of 0.38 m/s.

## Generated files not committed

- SMPL neutral model and symlink.
- `humanoidverse/data/shape/r1/shape_optimized_v1.pkl`.
- Conda environment and downloaded dependency repositories.
- R1 meshes and any generated motion PKLs.

The 1000-iteration walk fitting job was started, but no output PKL was present
when work was redirected to host migration. It must be rerun or resumed on the
target host; this report does not claim completed walk retargeting.
