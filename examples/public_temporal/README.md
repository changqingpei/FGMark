# Public Temporal Examples

This directory contains the fixed inputs for ten q10, single-880-bit public
temporal robustness examples: five I2V samples and five T2V samples. Generated
videos and experiment results are intentionally not committed.

```text
examples/public_temporal/
  i2v/00..04/<sample name>/
  t2v/00..04/<sample name>/
  fixture.json
  model_checksums.sha256
```

Each sample directory contains the prompt, the fixed 880-bit ground truth,
the secret key, and a SHA-256-checked manifest. I2V directories also contain
`conditioning_image.jpg`. The manifests record both generation and temporal
attack seeds.

Run complete regeneration and evaluation from the repository root:

```bash
PYTHON_BIN="${CONDA_PREFIX}/bin/python" \
  bash scripts/run_public_temporal_10.sh
```

The command validates the fixture, generates all 10 videos at quality 10, and
runs these attacks sequentially for each sample:

- `full_frame_shuffle`
- `insert_count40`
- `delete_count28`
- `frame_average2`

It requires the Wan2.2 Diffusers model and the SEA-RAFT Spring-M checkpoint.
Verify the model files from the repository root with
`sha256sum --check examples/public_temporal/model_checksums.sha256`.
The evaluator removes temporary attack videos after extraction, while keeping
the regenerated base videos, JSON summaries, and per-sample transcripts under
`outputs/public_temporal_reproduction/`. That directory is ignored by Git.

The fixed inputs and seeds reproduce the published procedure without access
to the private 80-sample experiment directories. For closest numerical
agreement, use the locked dependency versions and model hashes documented in
the root README. Byte-identical MP4 files are not guaranteed across different
CUDA, driver, GPU, or FFmpeg builds.
