# FGmark

🎉 **Congratulations! Our paper has been accepted to AAAI 2027.**

FGmark is a Wan2.2-based video watermarking evaluation framework. It embeds a
latent watermark into image-to-video (I2V) or text-to-video (T2V) generation,
extracts it by inversion, and evaluates robustness against spatial and
temporal attacks. Temporal recovery can detect and repair frame shuffle,
insertion, and deletion attacks.

This repository publishes a self-contained ten-sample reproduction input set
for the paper examples: five I2V and five T2V q10, single-880-bit samples. It
contains the exact prompts/images, keys, watermark bits, generation seeds, and
attack seeds needed to regenerate and evaluate the samples. Generated videos
and experiment results are intentionally excluded from Git. The formal
experiment launchers remain available for larger evaluations. VBench quality
evaluation is disabled by the launchers by default because it requires
additional metric checkpoints.

The ten-sample fixture is a functional reproducibility subset and is not
expected to reproduce the aggregate values in the paper tables.

## Repository Layout

```text
.gitignore                       Archive and generated-artifact policy
FGmark/                          Core package, evaluation, and temporal recovery
examples/public_temporal/        Five I2V + five T2V fixed reproduction inputs
manual_vbench/                   Local VBench bundle preparation utilities
scripts/                          Public and formal experiment launchers
README.md                         Reproduction and evaluation instructions
requirements.txt                 Core runtime dependencies
requirements-repro.txt           Locked versions used for the public fixture
```

This tree lists the top-level content of the submission archive. Model weights,
VBench assets, generated videos, and experiment outputs are not included. Run
all commands from the extracted archive root.

## Requirements

- Linux with a CUDA-capable GPU. The formal experiments are intended for a GPU
  with at least 40 GB of memory.
- Python 3.10.
- A working `ffmpeg` executable on `PATH`.
- CUDA-compatible PyTorch, matching the driver installed on the machine.

Create an environment, install a CUDA-compatible PyTorch build from the
package channel configured for the review environment, and then install the
core dependencies:

```bash
conda create -n fgmark python=3.10 -y
conda activate fgmark

python -m pip install -r requirements.txt
```

For the environment used to produce the public ten-sample reference result,
use the locked file instead:

```bash
pip install -r requirements-repro.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

The lock file records the tested Python package versions. PyTorch wheels are
selected for CUDA 12.1; use a matching NVIDIA driver or install the equivalent
PyTorch build for the target CUDA runtime before running the experiment.

For VBench quality metrics, install the additional dependency set as well:

```bash
pip install -r VBench/requirements.txt
```

`flash-attn` may need a machine-specific build. Install the other dependencies
first, then install a wheel or source build compatible with the local CUDA and
PyTorch versions if it is required by the selected Wan pipeline.

## Runtime Assets

Large third-party model weights, metric checkpoints, and the full VBench++
dataset are not stored in this submission archive. They must be placed locally
before running generation or the full formal evaluation.

Prepare the following paths relative to the extracted archive root:

```text
Wan2.2-TI2V-5B-Diffusers/
fg/models/Tartan-C-T-TSKH-spring540x960-M.pth
VBench/
  prompts/prompts_per_category/
  vbench2_beta_i2v/data/origin/
```

The exact Wan model file hashes used for the public fixture are recorded in
`examples/public_temporal/model_checksums.sha256`. After placing the local
runtime assets, verify them with:

```bash
sha256sum --check examples/public_temporal/model_checksums.sha256
echo 'adcc169244e99d4e6fe645b60aa8eaf3e4263698a3e870b8fbae618e3d2acc28  fg/models/Tartan-C-T-TSKH-spring540x960-M.pth' \
  | sha256sum --check
```

The temporal configuration is included at
`FGmark/temporal_recovery/config/eval/spring-M.json`.

## Ten-Sample Reproduction

The fixed inputs are organized by task and sample rank:

```text
examples/public_temporal/
  i2v/
    00/<sample name>/ ... 04/<sample name>/
  t2v/
    00/<sample name>/ ... 04/<sample name>/
  fixture.json
  model_checksums.sha256
```

Each sample includes `prompt.txt`, `key.txt`, `watermark_bits.txt`, and a
portable `manifest.json`. I2V samples also include
`conditioning_image.jpg`. The manifest records the original sample index,
base seed, attack seed, generation seed, and SHA-256 of every fixed input.
No generated MP4 or evaluation result is stored in this directory.

Run video generation and all temporal evaluations sequentially from the
repository root:

```bash
PYTHON_BIN="${CONDA_PREFIX}/bin/python" \
  bash scripts/run_public_temporal_10.sh
```

The launcher accepts an optional output directory and device as its first two
arguments. Extra arguments are forwarded to the evaluator:

```bash
PYTHON_BIN="${CONDA_PREFIX}/bin/python" \
  bash scripts/run_public_temporal_10.sh \
  outputs/public_temporal_repeat cuda:0 --rerun-existing
```

The script first validates every fixed input hash, regenerates all 10 q10
videos with their recorded generation seeds, and then runs
`full_frame_shuffle`, `insert_count40`, `delete_count28`, and
`frame_average2` for each sample with its recorded attack seed. The reference
run produced these aggregate final accuracies:

| Attack | Accuracy |
| --- | ---: |
| `full_frame_shuffle` | 0.9752272248 |
| `insert_count40` | 0.9999999404 |
| `delete_count28` | 0.9843181312 |
| `frame_average2` | 0.9999999404 |

A successful run ends with `status.json` set to `finished` and writes only
local, Git-ignored artifacts:

```text
outputs/public_temporal_reproduction/
  status.json                  # {"status": "finished", "completed": 10}
  summary.json                 # all sample metrics and aggregate accuracies
  generated_base/              # regenerated q10 I2V/T2V videos
  transcripts/                 # one complete log per sample
  i2v_00/ ... i2v_04/
  t2v_00/ ... t2v_04/
```

Re-running the same command reuses readable generated videos and completed
evaluation reports. Use a fresh output directory for an independent repeat,
`--regenerate-videos` to force generation again, or `--rerun-existing` to
repeat completed attacks/extraction. Matching the locked dependencies, model
checksums, prompts/images, keys, watermark bits, and seeds reproduces the
published procedure. CUDA kernels and video encoders can still produce small
cross-hardware numerical differences, so byte-identical MP4 output is not
claimed across different GPU, driver, or FFmpeg builds.

## Data Preparation

The archive includes all prompts, conditioning images, keys, watermark bits,
and seeds needed for the ten-sample fixture under
`examples/public_temporal/`. No external dataset is needed for that subset.

For a full formal run, prepare these local VBench++ inputs relative to the
archive root:

```text
I2V images: VBench/vbench2_beta_i2v/data/origin/
T2V prompts: VBench/prompts/prompts_per_category/
```

The formal T2V launcher reads the first 40 non-empty prompts from each of the
eight configured categories. The formal I2V launcher uniformly selects 300
images from the configured 355-image source pool.

## Reproducibility and Seeds

The launchers expose the experiment seed as a positional argument and pass it
to `formal_runner --seed`:

| Task | Default public seed | Use |
| --- | ---: | --- |
| I2V | `20260511` | spatial and temporal attack seed |
| T2V | `20260518` | spatial and temporal attack seed |

For a sample at index `i` in the selected source order, the attack seed is
`seed + i`. The base seed and selected sample names are written to
`watermarked_suite/config.json`. This makes frame attack generation and attack
retries deterministic.

Video generation has a separate optional `--generation-seed` argument. When it
is omitted, the current implementation derives a stable seed from the sample
name using SHA-256 and records it in each sample's `manifest.json`. To use one
explicit generation seed for all samples, pass it as the fifth positional
launcher argument. The generation seed is independent of the attack seed.

Keys and initial watermark bitmaps are generated once per sample and stored in
the sample directory. Existing videos and watermark files are reused on a
resume. Therefore, preserve the generated `base/` directory and its manifests
when exact bit-for-bit reproduction of an earlier run is required; setting the
attack seed alone does not recreate a previously generated random key or
watermark file.

For the published ten-sample input set, the keys, watermark bits,
conditioning images, prompts, generation seeds, and attack seeds are tracked
under `examples/public_temporal/`. The reproduction command therefore does
not depend on the original formal experiment directories used to select these
examples. Generated videos and results remain local under `outputs/`.

## I2V Evaluation

The formal I2V experiment uniformly selects 300 images from the 355-image
VBench++ I2V suite and uses 1280x704 resolution, 61 frames, 50 generation
steps, and 50 inversion steps. `single_880` is the 880-bit configuration.
`group12x4` is the grouped 12-way configuration used for the 880*12-bit
experiment.

### I2V 880 bits

```bash
bash scripts/run_i2v_single880.sh \
  formal_i2v_300_single880 \
  Wan2.2-TI2V-5B-Diffusers \
  single_880 \
  20260511
```

### I2V 880*12 bits

```bash
bash scripts/run_i2v_group12x4.sh \
  formal_i2v_300_group12x4 \
  Wan2.2-TI2V-5B-Diffusers \
  20260511
```

To override the generation seed as well, append it after the attack seed. For
example:

```bash
bash scripts/run_i2v_single880.sh \
  formal_i2v_300_single880_custom_seed \
  Wan2.2-TI2V-5B-Diffusers single_880 20260511 123456
```

## T2V Evaluation

The formal T2V experiment selects the first 40 non-empty prompts from each of
the eight configured categories (320 samples total) and uses 1280x704
resolution, 61 frames, 50 generation steps, and 50 inversion steps.

### T2V 880 bits

```bash
bash scripts/run_t2v_single880.sh \
  formal_t2v_320_single880 \
  Wan2.2-TI2V-5B-Diffusers \
  single_880 \
  20260518
```

### T2V 880*12 bits

```bash
bash scripts/run_t2v_group12x4.sh \
  formal_t2v_320_group12x4 \
  Wan2.2-TI2V-5B-Diffusers \
  20260518
```

The model argument is optional because all four launchers default to
`Wan2.2-TI2V-5B-Diffusers` in the repository root. It is shown explicitly in
the commands to make the model choice visible in a paper appendix.

The Python executable can also be overridden without editing the scripts:

```bash
PYTHON_BIN="$CONDA_PREFIX/bin/python" \
  bash scripts/run_i2v_single880.sh formal_i2v_300_single880
```

## Outputs and Resume Behavior

For an experiment named `EXP`, outputs are written under:

```text
VBench/vbench2_beta_i2v/data/experiment_data/EXP/
  watermarked_suite/
    config.json
    base/<sample_name>/
    spatial/<attack_name>/
    temporal/<attack_name>/
    overall_summary.json
  clean/
  formal_summary.json
```

Each sample directory contains the generated video, key, watermark bits,
prompt copy, `manifest.json`, and extraction reports. Attack videos are
removed after extraction by default to control disk usage; summaries and JSON
metadata are retained.

The runner is resume-safe. Re-running the same command reuses readable base
videos and completed extraction reports. Use a new `--experiment-name` when
changing a generation, watermark mode, model, resolution, or seed.

The four launchers pass `--skip-vbench`, so they perform generation, attacks,
temporal processing, and watermark extraction only. To run the optional VBench
comparison, remove `--skip-vbench` from the selected launcher and ensure the
VBench metric checkpoints are installed according to the VBench documentation.

## Direct Entry Points

For a single sample or custom batch, use the package CLI:

```bash
python -m FGmark.cli --help
python -m FGmark.evaluation.formal_runner --help
python -m FGmark.evaluation.robustness --help
```

The low-level CLI uses `--generation_seed` (underscore) for compatibility with
the existing single-sample interface. The formal and robustness runners use
the public `--generation-seed` spelling.

## Acknowledgements

FGmark uses Wan2.2, Hugging Face Diffusers, VBench, SEA-RAFT, and related
open-source components. Please cite the corresponding upstream projects and
follow their licenses when redistributing this repository.
