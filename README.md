# WanMark

WanMark is an experimental framework for robust watermarking in Wan2.2-based video generation. It combines latent watermarking, first-frame reference watermarking, temporal synchronization recovery, and clean-vs-watermarked quality evaluation for text-to-video and image-to-video generation.

## Highlights

- Diffusion-latent watermark embedding and inversion-based extraction for Wan2.2 Diffusers pipelines.
- Robustness evaluation under compression, noise, blur, frame averaging, full frame shuffle, random frame insertion, and random frame deletion.
- Temporal synchronization recovery module for detecting and repairing frame-order attacks.
- VBench-compatible clean-vs-watermarked evaluation workflow for measuring visual quality impact.

## Project Structure

```text
wanMark/
  Main paper source package. It contains the generation pipeline, watermark
  modules, temporal recovery modules, evaluation runners, and shared utilities.

manual_vbench/
  Utilities for preparing clean-vs-watermarked I2V VBench bundles and
  summarizing VBench results.


scripts/
  Shell entrypoints for i2v/t2v single_880 and group12x4 formal runs.

requirements.txt
  Core Python dependencies for the current experiments.
```

## Environment

Python 3.10 and a CUDA-capable GPU are recommended. Install PyTorch with wheels matching your CUDA version first, then install the project dependencies.

Example for CUDA 12.1:

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Some optional acceleration and metric packages, especially `flash-attn`, may require machine-specific CUDA builds. If installation fails, install the other packages first and then install `flash-attn` separately.

## Model Weights and External Assets

Full experiments expect these local assets under the repository root:

```text
Wan2.2-TI2V-5B-Diffusers/
wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth
```

Install the download helpers first:

```bash
pip install -U huggingface_hub gdown
```

Download the Wan2.2 Diffusers model used by the default I2V/T2V scripts:

```bash
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --local-dir Wan2.2-TI2V-5B-Diffusers
```


Download the SEA-RAFT optical-flow checkpoint required by temporal synchronization recovery. WanMark defaults to the local `.pth` path below:

```bash
mkdir -p wanMark/temporal_recovery/models /tmp/sea_raft_models
gdown --folder https://drive.google.com/drive/folders/1YLovlvUW94vciWvTyLf-p3uWscbOQRWW \
  -O /tmp/sea_raft_models
find /tmp/sea_raft_models -name 'Tartan-C-T-TSKH-spring540x960-M.pth' \
  -exec cp {} wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth \
  \;
```

The same SEA-RAFT model is also listed by the upstream project as `MemorySlices/Tartan-C-T-TSKH-spring540x960-M` on Hugging Face. The default WanMark runners use the local checkpoint file, so make sure this file exists before running temporal attacks:

```text
wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth
```

For I2V VBench experiments, prepare a local VBench checkout and origin images:

```text
VBench/
VBench/vbench2_beta_i2v/data/origin/
```

The default local experiment root is:

```text
VBench/vbench2_beta_i2v/data/experiment_data/
```

## Basic Usage

Run commands from the repository root.

### Batch Watermark Embedding

```bash
python -m wanMark.cli \
  --mode embed_batch \
  --batch_limit 5 \
  --batch_image_dir VBench/vbench2_beta_i2v/data/origin \
  --experiment_root_dir VBench/vbench2_beta_i2v/data/experiment_data/debug_run \
  --model_id Wan2.2-TI2V-5B-Diffusers \
  --num_frames 61 \
  --height 704 \
  --width 1280
```

### Batch Watermark Extraction

```bash
python -m wanMark.cli \
  --mode extract_batch \
  --batch_limit 5 \
  --experiment_root_dir VBench/vbench2_beta_i2v/data/experiment_data/debug_run \
  --model_id Wan2.2-TI2V-5B-Diffusers \
  --num_frames 61 \
  --height 704 \
  --width 1280
```

### Formal I2V Robustness Evaluation

```bash
bash scripts/run_i2v_single880.sh formal_eval80_single880
```

The formal runner generates watermarked videos, applies spatial and temporal attacks, runs extraction, invokes temporal recovery when needed, and writes JSON summaries under the selected experiment directory.

## Main Modules

- `wanMark/cli.py`: single-sample and batch embedding/extraction entrypoint.
- `wanMark/pipeline/embed.py`: watermark generation and Wan2.2 Diffusers video generation.
- `wanMark/pipeline/extract.py`: inversion-based latent watermark extraction and accuracy reporting.
- `wanMark/watermark/`: latent watermark codec and syndrome decoding utilities.
- `wanMark/temporal_recovery/`: frame shuffle, insertion, and deletion detection/recovery.
- `wanMark/evaluation/robustness.py`: spatial and temporal attack evaluation.
- `wanMark/evaluation/formal_runner.py`: clean generation, robustness evaluation, and optional VBench orchestration.

## Evaluation Notes

- Current latent watermark length: `880` bits.
- Exposed capacity modes: `single_880` and `group12x4`.
- Default resolution: `1280x704`.
- Default video length: `61` frames.
- Default generation and inversion steps: `50`.
- Timing attacks are evaluated as single attacks: shuffle, insertion, or deletion, without mixed temporal attacks.
- Frame insertion preserves the original order and inserts random frames.
- Frame deletion preserves the original order and randomly removes frames.

## Acknowledgements

WanMark builds on Wan2.2, Hugging Face Diffusers, VBench, and optical-flow based temporal recovery components.
