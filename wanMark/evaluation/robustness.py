from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image
import cv2

from wanMark.pipeline.embed import embed_batch
from wanMark.utils.experiment_io import ensure_dir, list_origin_samples, probe_video_readable, write_json
from wanMark.pipeline.extract import _load_extract_pipe, extract
from wanMark.temporal_recovery.adapter import (
    release_fg_cached_models,
    run_fg_delete_simulation,
    run_fg_full_shuffle_reorder,
    run_fg_insert_simulation,
)
from wanMark.cli import build_parser


SPATIAL_ATTACKS = ("no_attack", "crf30", "crf35", "gaussian_std5", "avg2", "gaussian_sigma1")
TEMPORAL_ATTACKS = ("full_frame_shuffle", "insert_count40", "delete_count28", "frame_average2")


def _log_progress(message: str) -> None:
    print(f"[robustness_eval] {message}", flush=True)


def _progress_tag(current: int, total: int) -> str:
    return f"[{current}/{total}]"


def _parse_attack_list(value: str | None, default: tuple[str, ...]) -> list[str]:
    if value is None:
        return list(default)
    if not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _uniform_subsample_names(sample_names: list[str], target_count: int) -> list[str]:
    if target_count <= 0 or len(sample_names) <= target_count:
        return list(sample_names)
    if target_count == 1:
        return [sample_names[0]]

    max_index = len(sample_names) - 1
    indices = sorted({int(round(i * max_index / (target_count - 1))) for i in range(target_count)})
    while len(indices) < target_count:
        for candidate in range(len(sample_names)):
            if candidate not in indices:
                indices.append(candidate)
                break
        indices = sorted(indices)
    return [sample_names[index] for index in indices[:target_count]]


def _resolve_attack_sample_names(
    all_sample_names: list[str],
    attack_name: str,
    cli_args,
) -> list[str]:
    reduced_attacks = {
        str(name).strip()
        for name in (getattr(cli_args, "reduced_attack_sample_attacks", []) or [])
        if str(name).strip()
    }
    reduced_count = getattr(cli_args, "reduced_attack_sample_count", None)
    if attack_name not in reduced_attacks or reduced_count is None:
        return list(all_sample_names)
    return _uniform_subsample_names(all_sample_names, int(reduced_count))


def _resolve_reuse_base_root(reuse_base_experiment_root: str | None) -> Path | None:
    if not reuse_base_experiment_root:
        return None

    reuse_path = Path(reuse_base_experiment_root).expanduser().resolve()
    if reuse_path.is_file():
        if reuse_path.name == "overall_summary.json":
            data = _load_json(reuse_path)
            reuse_root = data.get("experiment_root")
            if not reuse_root:
                raise ValueError(f"overall_summary.json missing experiment_root: {reuse_path}")
            reuse_path = Path(reuse_root).expanduser().resolve()
        else:
            raise ValueError(f"unsupported reuse base file: {reuse_path}")

    if (reuse_path / "base").is_dir():
        return reuse_path / "base"
    return reuse_path


def _list_reused_base_samples(base_root: Path, limit: int | None = None) -> list[str]:
    sample_names = [
        path.name
        for path in sorted(base_root.iterdir())
        if path.is_dir() and (path / "video.mp4").exists()
    ]
    if limit is not None:
        sample_names = sample_names[:limit]
    return sample_names


def _cleanup_cuda(device: str | None = None) -> None:
    if device is None:
        return
    if str(device).startswith("cuda"):
        try:
            import torch
        except Exception:
            return
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def _build_wan_args(mode: str, root_dir: Path, cli_args) -> Any:
    parser = build_parser()
    args = parser.parse_args(["--mode", mode])

    args.device = cli_args.device
    args.model_id = cli_args.model_id
    args.batch_image_dir = str(cli_args.batch_image_dir)
    args.prompt_dir = cli_args.prompt_dir
    args.task_type = getattr(cli_args, "task_type", "i2v")
    args.t2v_prompt_category_dir = getattr(cli_args, "t2v_prompt_category_dir", None)
    args.t2v_prompts_per_category = getattr(cli_args, "t2v_prompts_per_category", 10)
    args.experiment_root_dir = str(root_dir)
    args.batch_limit = cli_args.num_samples
    args.sample_selection_mode = getattr(cli_args, "sample_selection_mode", "head")
    args.selection_pool_limit = getattr(cli_args, "selection_pool_limit", None)
    args.overwrite_outputs = False

    args.width = cli_args.width
    args.height = cli_args.height
    args.num_frames = cli_args.num_frames
    args.num_inference_steps = cli_args.num_inference_steps
    args.num_inversion_steps = cli_args.num_inversion_steps
    args.video_fps = cli_args.video_fps

    args.use_chunkyseal = False
    # Full-frame shuffle now keeps the conditioning first frame fixed, so I2V
    # no longer needs a VideoSeal-embedded first-frame locator by default.
    args.use_first_frame_reference = bool(getattr(cli_args, "enable_first_frame_reference", False))
    args.first_frame_model_name = cli_args.first_frame_model_name
    args.videoseal_repo = cli_args.videoseal_repo
    args.first_frame_bits = cli_args.first_frame_bits

    args.first_frame_weight_temperature = cli_args.first_frame_weight_temperature
    args.first_frame_low_conf_threshold = cli_args.first_frame_low_conf_threshold
    args.first_frame_reference_conf_threshold = cli_args.first_frame_reference_conf_threshold
    args.first_frame_parity_margin = cli_args.first_frame_parity_margin
    args.first_frame_locator_threshold = cli_args.first_frame_locator_threshold
    args.first_frame_locator_margin = cli_args.first_frame_locator_margin
    args.first_frame_locator_score_threshold = cli_args.first_frame_locator_score_threshold
    args.latent_aggregate_mode = "bayes"
    args.watermark_capacity_mode = cli_args.watermark_capacity_mode

    args.compression_crf = None
    args.frame_deletion_ratio = 0.0
    args.frame_deletion_seed = None
    return args


def _load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _symlink_or_copy(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        return

    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _reset_attack_sample_dir(attack_sample_dir: Path) -> None:
    if attack_sample_dir.exists():
        shutil.rmtree(attack_sample_dir)
    ensure_dir(attack_sample_dir)


def _load_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    try:
        reader = imageio.get_reader(str(video_path), format="ffmpeg")
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 16))
        frames = [frame for frame in reader]
        reader.close()
        if frames:
            return frames, fps
    except Exception:
        pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 16)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise OSError(f"failed to read any frames from video: {video_path}")
    return frames, fps


def _save_video_frames(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    ensure_dir(output_path.parent)
    writer = imageio.get_writer(
        str(output_path),
        format="ffmpeg",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def _pad_video_to_wan_i2v_length(video_path: Path) -> dict[str, int]:
    frames, fps = _load_video_frames(video_path)
    if not frames:
        return {
            "original_frame_count": 0,
            "padded_zero_frame_count": 0,
            "final_frame_count": 0,
        }

    original_frame_count = int(len(frames))
    remainder = (original_frame_count - 1) % 4
    padded_zero_frame_count = int((4 - remainder) % 4)
    final_frame_count = int(original_frame_count + padded_zero_frame_count)

    if padded_zero_frame_count > 0:
        zero_frame = np.zeros_like(frames[0], dtype=np.uint8)
        frames = list(frames) + [np.asarray(zero_frame, dtype=np.uint8).copy() for _ in range(padded_zero_frame_count)]
        _save_video_frames(frames, video_path, fps=fps)

    return {
        "original_frame_count": original_frame_count,
        "padded_zero_frame_count": padded_zero_frame_count,
        "final_frame_count": final_frame_count,
    }


def _build_temporal_group_weight_payload(frame_validity_mask: list[int], group_size: int = 4) -> dict[str, Any]:
    extraction_mask = [int(value) for value in frame_validity_mask[1:]]
    group_count = int((len(extraction_mask) + group_size - 1) // group_size) if extraction_mask else 0
    weights: list[float] = []
    real_counts: list[int] = []
    synthetic_counts: list[int] = []

    for group_index in range(group_count):
        start = group_index * group_size
        chunk = extraction_mask[start : start + group_size]
        if len(chunk) < group_size:
            chunk = chunk + [0] * (group_size - len(chunk))
        real_count = int(sum(1 for value in chunk if int(value) > 0))
        synthetic_count = int(group_size - real_count)
        real_counts.append(real_count)
        synthetic_counts.append(synthetic_count)
        weights.append(float(real_count / group_size))

    return {
        "enabled": bool(weights),
        "strategy": "nearest_frame_fill_group_weight",
        "first_frame_excluded": True,
        "group_size": int(group_size),
        "weights": weights,
        "real_counts": real_counts,
        "synthetic_counts": synthetic_counts,
        "frame_validity_mask": [int(value) for value in frame_validity_mask],
    }


def _restore_delete_video_with_nearest_fill(
    *,
    raw_video_path: Path,
    gap_report_path: Path,
    output_video_path: Path,
    group_weights_path: Path | None = None,
) -> dict[str, Any]:
    frames, fps = _load_video_frames(raw_video_path)
    if not frames:
        _save_video_frames([], output_video_path, fps=fps)
        weight_payload = _build_temporal_group_weight_payload([])
        if group_weights_path is not None:
            write_json(weight_payload, group_weights_path)
        return {
            "restore_strategy": "nearest_frame_fill_group_weight",
            "raw_frame_count": 0,
            "gap_fill_copied_frame_count": 0,
            "end_pad_copied_frame_count": 0,
            "final_frame_count": 0,
            "gap_fill_positions": [],
            "copied_frame_positions": [],
            "gap_report_path": str(gap_report_path),
            "temporal_group_weights_path": None if group_weights_path is None else str(group_weights_path),
            "temporal_group_weight_meta": weight_payload,
        }

    gap_fill_counts: dict[int, int] = {}
    gap_fill_positions: list[dict[str, int]] = []
    if gap_report_path.exists():
        with open(gap_report_path, "r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                try:
                    predicted_gap = str(row.get("predicted_gap", "")).strip().lower() in {"1", "true", "yes"}
                    if not predicted_gap:
                        continue
                    gap_pos = int(float(row.get("from_input_pos", 0)))
                    gap_count = max(0, int(float(row.get("predicted_missing_count", 0))))
                except Exception:
                    continue
                if gap_count <= 0 or gap_pos < 0 or gap_pos >= len(frames):
                    continue
                gap_fill_counts[gap_pos] = gap_fill_counts.get(gap_pos, 0) + gap_count
                gap_fill_positions.append({"from_input_pos": gap_pos, "predicted_missing_count": gap_count})

    restored_frames: list[np.ndarray] = []
    frame_validity_mask: list[int] = []
    copied_frame_positions: list[dict[str, int | str]] = []
    gap_fill_copied_frame_count = 0
    for frame_index, frame in enumerate(frames):
        restored_frames.append(np.asarray(frame, dtype=np.uint8))
        frame_validity_mask.append(1)
        fill_count = int(gap_fill_counts.get(frame_index, 0))
        if fill_count > 0:
            next_frame = frames[frame_index + 1] if frame_index + 1 < len(frames) else None
            for fill_offset in range(1, fill_count + 1):
                use_next = next_frame is not None and (fill_count + 1 - fill_offset) < fill_offset
                source_pos = frame_index + 1 if use_next else frame_index
                source_frame = next_frame if use_next else frame
                restored_index = len(restored_frames)
                restored_frames.append(np.asarray(source_frame, dtype=np.uint8).copy())
                frame_validity_mask.append(0)
                copied_frame_positions.append(
                    {
                        "restored_index": int(restored_index),
                        "from_input_pos": int(frame_index),
                        "source_input_pos": int(source_pos),
                        "source_side": "next" if use_next else "previous",
                    }
                )
            gap_fill_copied_frame_count += fill_count

    remainder = (len(restored_frames) - 1) % 4
    end_pad_copied_frame_count = int((4 - remainder) % 4)
    if end_pad_copied_frame_count > 0:
        pad_source = restored_frames[-1]
        for _ in range(end_pad_copied_frame_count):
            restored_index = len(restored_frames)
            restored_frames.append(np.asarray(pad_source, dtype=np.uint8).copy())
            frame_validity_mask.append(0)
            copied_frame_positions.append(
                {
                    "restored_index": int(restored_index),
                    "from_input_pos": int(len(frames) - 1),
                    "source_input_pos": int(len(frames) - 1),
                    "source_side": "end_pad",
                }
            )

    weight_payload = _build_temporal_group_weight_payload(frame_validity_mask)
    if group_weights_path is not None:
        write_json(weight_payload, group_weights_path)
    _save_video_frames(restored_frames, output_video_path, fps=fps)
    return {
        "restore_strategy": "nearest_frame_fill_group_weight",
        "raw_frame_count": int(len(frames)),
        "gap_fill_copied_frame_count": int(gap_fill_copied_frame_count),
        "end_pad_copied_frame_count": int(end_pad_copied_frame_count),
        "final_frame_count": int(len(restored_frames)),
        "gap_fill_positions": gap_fill_positions,
        "copied_frame_positions": copied_frame_positions,
        "gap_report_path": str(gap_report_path),
        "temporal_group_weights_path": None if group_weights_path is None else str(group_weights_path),
        "temporal_group_weight_meta": {
            key: value
            for key, value in weight_payload.items()
            if key != "frame_validity_mask"
        },
    }


def _compress_video_with_crf(input_video_path: Path, output_video_path: Path, crf: int) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ensure_dir(output_video_path.parent)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_video_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _add_gaussian_noise(frames: list[np.ndarray], mean: float, std: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    attacked = []
    for frame in frames:
        noise = rng.normal(loc=mean, scale=std, size=frame.shape)
        noisy = np.clip(frame.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        attacked.append(noisy)
    return attacked


def _to_torch_frame(frame: np.ndarray, device: str):
    import torch

    tensor = torch.from_numpy(np.asarray(frame)).to(device=device, dtype=torch.float32)
    if tensor.ndim != 3:
        raise ValueError(f"expected HWC frame, got shape {tuple(tensor.shape)}")
    return tensor.permute(2, 0, 1).unsqueeze(0) / 255.0


def _to_numpy_frame(frame_tensor):
    import torch

    frame = frame_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0)
    return (frame * 255.0).round().to(torch.uint8).cpu().numpy()


def _gaussian_kernel1d(ksize: int, sigma: float, device: str):
    import torch

    coords = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) / 2.0
    kernel = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel


def _gaussian_blur_torch(frame_tensor, ksize: int = 5, sigma: float = 1.0):
    import torch
    import torch.nn.functional as F

    if frame_tensor.ndim != 4:
        raise ValueError(f"expected BCHW tensor, got shape {tuple(frame_tensor.shape)}")

    device = frame_tensor.device
    kernel_1d = _gaussian_kernel1d(ksize, sigma, device=device)
    kernel_x = kernel_1d.view(1, 1, 1, ksize)
    kernel_y = kernel_1d.view(1, 1, ksize, 1)

    channels = frame_tensor.shape[1]
    weight_x = kernel_x.repeat(channels, 1, 1, 1)
    weight_y = kernel_y.repeat(channels, 1, 1, 1)

    pad = ksize // 2
    x = F.pad(frame_tensor, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, weight_x, groups=channels)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, weight_y, groups=channels)
    return x


def _apply_avg2_only(frames: list[np.ndarray]) -> list[np.ndarray]:
    if not frames:
        return []
    attacked = list(frames)
    for idx in range(len(frames) - 1):
        attacked[idx] = np.clip(
            0.5 * frames[idx].astype(np.float32) + 0.5 * frames[idx + 1].astype(np.float32),
            0.0,
            255.0,
        ).astype(np.uint8)
    attacked[-1] = np.asarray(frames[-1], dtype=np.uint8)
    return attacked


def _prepare_avg2_temporal_attack(
    source_video_path: Path,
    attacked_video_path: Path,
) -> dict:
    frames, fps = _load_video_frames(source_video_path)
    attacked_frames = _apply_avg2_only(frames)
    _save_video_frames(attacked_frames, attacked_video_path, fps=fps)
    return {
        "attack_category": "temporal",
        "attack_name": "frame_average2",
        "avg_window": 2,
        "source_video_path": str(source_video_path),
        "output_video_path": str(attacked_video_path),
        "source_frame_count": len(frames),
        "output_frame_count": len(attacked_frames),
    }


def _apply_gaussian_sigma1_only(frames: list[np.ndarray], device: str = "cuda:0") -> list[np.ndarray]:
    import torch

    if not frames:
        return []

    tensors = [_to_torch_frame(frame, device=device) for frame in frames]
    stacked = torch.cat(tensors, dim=0)

    blurred = _gaussian_blur_torch(stacked, ksize=5, sigma=1.0)
    return [_to_numpy_frame(blurred[i:i + 1]) for i in range(blurred.shape[0])]


def _link_base_static_files(base_sample_dir: Path, attack_sample_dir: Path) -> None:
    for filename in (
        "key.txt",
        "watermark_bits.txt",
        "watermark_bits_8x6.txt",
        "watermark_bits_12x4.txt",
        "watermark_bits_16x3.txt",
        "first_frame_videoseal.png",
        "first_frame_chunkyseal.png",
        "first_frame_reference_bits.txt",
        "first_frame_payload_bits.txt",
        "prompt.txt",
        "manifest.json",
    ):
        src = base_sample_dir / filename
        if src.exists():
            _symlink_or_copy(src, attack_sample_dir / filename)


def _prepare_spatial_attack(
    base_root: Path,
    attack_root: Path,
    sample_names: list[str],
    attack_name: str,
    seed: int,
    device: str = "cuda:0",
    overwrite: bool = False,
) -> None:
    total_samples = len(sample_names)
    for sample_index, sample_name in enumerate(sample_names):
        sample_tag = _progress_tag(sample_index + 1, total_samples)
        base_sample_dir = base_root / sample_name
        attack_sample_dir = attack_root / sample_name
        if overwrite:
            _reset_attack_sample_dir(attack_sample_dir)
        else:
            ensure_dir(attack_sample_dir)
        _link_base_static_files(base_sample_dir, attack_sample_dir)

        attacked_video_path = attack_sample_dir / "video.mp4"
        meta_path = attack_sample_dir / "attack_prepare_meta.json"
        if attacked_video_path.exists() and meta_path.exists():
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: "
                "skip existing prepared attack video"
            )
            continue

        source_video_path = base_sample_dir / "video.mp4"
        _log_progress(
            f"spatial attack `{attack_name}` {sample_tag} {sample_name}: preparing attack video"
        )
        if attack_name == "no_attack":
            _symlink_or_copy(source_video_path, attacked_video_path)
            meta = {
                "attack_category": "spatial",
                "attack_name": attack_name,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
            }
            write_json(meta, meta_path)
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name in {"crf30", "crf35"}:
            crf = 30 if attack_name == "crf30" else 35
            _compress_video_with_crf(source_video_path, attacked_video_path, crf=crf)
            meta = {
                "attack_category": "spatial",
                "attack_name": attack_name,
                "crf": crf,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
            }
            write_json(meta, meta_path)
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        frames, fps = _load_video_frames(source_video_path)
        if attack_name == "gaussian_std5":
            attacked_frames = _add_gaussian_noise(frames, mean=0.0, std=5.0, seed=seed + sample_index)
            _save_video_frames(attacked_frames, attacked_video_path, fps=fps)
            meta = {
                "attack_category": "spatial",
                "attack_name": attack_name,
                "noise_mean": 0.0,
                "noise_std": 5.0,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
            }
            write_json(meta, meta_path)
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name == "avg2":
            attacked_frames = _apply_avg2_only(frames)
            _save_video_frames(attacked_frames, attacked_video_path, fps=fps)
            meta = {
                "attack_category": "spatial",
                "attack_name": attack_name,
                "avg_window": 2,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
            }
            write_json(meta, meta_path)
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name == "gaussian_sigma1":
            attacked_frames = _apply_gaussian_sigma1_only(frames, device=device)
            _save_video_frames(attacked_frames, attacked_video_path, fps=fps)
            meta = {
                "attack_category": "spatial",
                "attack_name": attack_name,
                "gaussian_ksize": 5,
                "gaussian_sigma": 1.0,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
                "device": str(device),
            }
            write_json(meta, meta_path)
            _log_progress(
                f"spatial attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        raise ValueError(f"unsupported spatial attack: {attack_name}")


def _run_extract_resume(attack_root: Path, sample_names: list[str], cli_args) -> None:
    args = _build_wan_args("extract_batch", attack_root, cli_args)
    attack_category = attack_root.parent.name
    attack_name = attack_root.name
    total_samples = len(sample_names)
    pipe = _load_extract_pipe(args)
    try:
        for sample_index, sample_name in enumerate(sample_names):
            sample_tag = _progress_tag(sample_index + 1, total_samples)
            sample_dir = attack_root / sample_name
            report_path = sample_dir / "extract_report.json"
            if report_path.exists():
                _log_progress(
                    f"extract {attack_category}:{attack_name} {sample_tag} {sample_name}: "
                    "skip existing extract report"
                )
                continue
            video_path = sample_dir / "video.mp4"
            if not video_path.exists():
                raise FileNotFoundError(f"missing attack video: {video_path}")
            ok, reason = probe_video_readable(video_path)
            if not ok:
                raise RuntimeError(
                    f"attack video unreadable before extraction: {video_path} ({reason})"
                )
            _log_progress(
                f"extract {attack_category}:{attack_name} {sample_tag} {sample_name}: "
                "running watermark extraction"
            )
            extract(args, sample_name=sample_name, pipe=pipe, evaluate=False)
            _log_progress(
                f"extract {attack_category}:{attack_name} {sample_tag} {sample_name}: finished"
            )
            _cleanup_cuda(cli_args.device)
    finally:
        try:
            pipe.to("cpu")
        except Exception:
            pass
        del pipe
        _cleanup_cuda(cli_args.device)


def _rebuild_single_base_video(
    sample_name: str,
    base_root: Path,
    cli_args,
) -> None:
    base_args = _build_wan_args("embed_batch", base_root, cli_args)
    base_args.experiment_root_dir = str(base_root)
    sample_names = [
        item["stem"]
        for item in list_origin_samples(base_args, limit=cli_args.num_samples)
    ]
    if sample_name not in sample_names:
        raise ValueError(f"sample `{sample_name}` not found in current batch selection")
    target_index = sample_names.index(sample_name) + 1
    sample_dir = base_root / sample_name
    video_path = sample_dir / "video.mp4"
    if video_path.exists():
        try:
            video_path.unlink()
        except Exception:
            pass
    manifest_path = sample_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest_path.unlink()
        except Exception:
            pass
    embed_batch(base_args, limit=target_index, overwrite=False)


def _repair_unreadable_attack_video(
    *,
    base_root: Path,
    attack_root: Path,
    attack_name: str,
    sample_name: str,
    cli_args,
) -> bool:
    sample_dir = attack_root / sample_name
    video_path = sample_dir / "video.mp4"
    meta_path = sample_dir / "attack_prepare_meta.json"
    if video_path.exists():
        try:
            video_path.unlink()
        except Exception:
            pass
    if meta_path.exists():
        try:
            meta_path.unlink()
        except Exception:
            pass

    if attack_name == "no_attack":
        _log_progress(
            f"repair spatial:no_attack {sample_name}: rebuilding corrupted base video"
        )
        _rebuild_single_base_video(sample_name, base_root, cli_args)

    _prepare_spatial_attack(
        base_root=base_root,
        attack_root=attack_root,
        sample_names=[sample_name],
        attack_name=attack_name,
        seed=cli_args.seed,
        device=cli_args.device,
        overwrite=True,
    )
    ok, _ = probe_video_readable(video_path)
    return ok


def _recover_unreadable_spatial_videos_before_extract(
    *,
    base_root: Path,
    attack_root: Path,
    attack_name: str,
    sample_names: list[str],
    cli_args,
) -> int:
    repaired = 0
    for sample_name in sample_names:
        video_path = attack_root / sample_name / "video.mp4"
        if not video_path.exists():
            continue
        ok, _ = probe_video_readable(video_path)
        if ok:
            continue
        _log_progress(
            f"spatial:{attack_name} {sample_name}: detected unreadable attack video, attempting repair"
        )
        if _repair_unreadable_attack_video(
            base_root=base_root,
            attack_root=attack_root,
            attack_name=attack_name,
            sample_name=sample_name,
            cli_args=cli_args,
        ):
            repaired += 1
            _log_progress(
                f"spatial:{attack_name} {sample_name}: repair succeeded"
            )
        else:
            _log_progress(
                f"spatial:{attack_name} {sample_name}: repair failed"
            )
    return repaired


def _cleanup_attack_videos(attack_root: Path, sample_names: list[str], keep_video_names: set[str] | None = None) -> None:
    keep_video_names = keep_video_names or set()
    for sample_name in sample_names:
        sample_dir = attack_root / sample_name
        report_path = sample_dir / "extract_report.json"
        if not report_path.exists():
            continue

        for video_name in ("video.mp4", "video_attacked_raw.mp4", "video_attacked.mp4"):
            if video_name in keep_video_names:
                continue
            path = sample_dir / video_name
            if path.is_symlink():
                path.unlink(missing_ok=True)
            elif path.exists():
                path.unlink()


def _free_space_gb(path: Path) -> float:
    resolved = path.resolve()
    while not resolved.exists():
        if resolved.parent == resolved:
            break
        resolved = resolved.parent
    stats = os.statvfs(str(resolved))
    return float(stats.f_bavail * stats.f_frsize / (1024 ** 3))


def _ensure_output_space(path: Path, min_free_gb: float) -> None:
    free_gb = _free_space_gb(path)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"output filesystem free space too low: {free_gb:.3f} GiB < required {min_free_gb:.3f} GiB. "
            f"Choose another --output-root or free disk space first."
        )


def _mean(values: list[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return float(sum(filtered) / len(filtered))


def _build_attack_summary(attack_root: Path, attack_name: str, attack_category: str, sample_names: list[str]) -> dict:
    samples = []
    for sample_name in sample_names:
        sample_dir = attack_root / sample_name
        report_path = sample_dir / "extract_report.json"
        if not report_path.exists():
            continue
        report = _load_json(report_path)
        sample_result = {
            "sample_name": sample_name,
            "avg_accuracy": report.get("avg_accuracy"),
            "bayes_accuracy": report.get("bayes_accuracy"),
            "videoseal_weighted_accuracy": report.get("videoseal_weighted_accuracy"),
            "final_accuracy": report.get("fused_accuracy"),
            "avg_mean_confidence": report.get("avg_mean_confidence"),
            "bayes_mean_confidence": report.get("bayes_mean_confidence"),
            "videoseal_weighted_mean_confidence": report.get("videoseal_weighted_mean_confidence"),
            "final_mean_confidence": report.get("final_mean_confidence"),
            "selected_result_source": report.get("selected_result_source"),
            "videoseal_switch_meta": report.get("videoseal_switch_meta"),
        }
        samples.append(sample_result)

    summary = {
        "attack_name": attack_name,
        "attack_category": attack_category,
        "num_samples": len(samples),
        "average_avg_accuracy": _mean([item.get("avg_accuracy") for item in samples]),
        "average_bayes_accuracy": _mean([item.get("bayes_accuracy") for item in samples]),
        "average_videoseal_weighted_accuracy": _mean([item.get("videoseal_weighted_accuracy") for item in samples]),
        "average_final_accuracy": _mean([item.get("final_accuracy") for item in samples]),
        "average_avg_mean_confidence": _mean([item.get("avg_mean_confidence") for item in samples]),
        "average_bayes_mean_confidence": _mean([item.get("bayes_mean_confidence") for item in samples]),
        "average_videoseal_weighted_mean_confidence": _mean(
            [item.get("videoseal_weighted_mean_confidence") for item in samples]
        ),
        "average_final_mean_confidence": _mean([item.get("final_mean_confidence") for item in samples]),
        "videoseal_switched_samples": sum(
            1 for item in samples if item.get("selected_result_source") == "videoseal_weighted"
        ),
        "samples": samples,
    }

    return summary


def _load_attack_prepare_meta(sample_dir: Path) -> dict | None:
    meta_path = sample_dir / "attack_prepare_meta.json"
    if not meta_path.exists():
        return None
    return _load_json(meta_path)


def _link_fg_static_files(base_sample_dir: Path, attack_sample_dir: Path) -> None:
    _link_base_static_files(base_sample_dir, attack_sample_dir)


def _copy_fg_video(src_video_path: Path, dst_video_path: Path) -> None:
    ensure_dir(dst_video_path.parent)
    if dst_video_path.exists() or dst_video_path.is_symlink():
        dst_video_path.unlink()
    shutil.copy2(src_video_path, dst_video_path)


def _load_key_bytes(key_path: Path) -> bytes:
    return bytes.fromhex(key_path.read_text(encoding="utf-8").strip())


def _prepare_temporal_attack(
    base_root: Path,
    attack_root: Path,
    sample_names: list[str],
    attack_name: str,
    cli_args,
    overwrite: bool = False,
) -> None:
    total_samples = len(sample_names)
    for sample_index, sample_name in enumerate(sample_names):
        sample_tag = _progress_tag(sample_index + 1, total_samples)
        base_sample_dir = base_root / sample_name
        attack_sample_dir = attack_root / sample_name
        if overwrite:
            _reset_attack_sample_dir(attack_sample_dir)
        else:
            ensure_dir(attack_sample_dir)
        _link_fg_static_files(base_sample_dir, attack_sample_dir)

        attacked_video_path = attack_sample_dir / "video.mp4"
        meta_path = attack_sample_dir / "attack_prepare_meta.json"
        fg_output_dir = attack_sample_dir / "fg_output"
        if attacked_video_path.exists() and meta_path.exists():
            if attack_name == "delete_count28":
                existing_meta = _load_json(meta_path)
                weights_path = attack_sample_dir / "temporal_group_weights.json"
                existing_restore_meta = existing_meta.get("gap_restore_meta") or {}
                if existing_restore_meta.get("restore_strategy") == "nearest_frame_fill_group_weight" and weights_path.exists():
                    gap_restore_meta = existing_restore_meta
                else:
                    raw_video_path = Path(existing_meta.get("fg_raw_video_path") or attacked_video_path)
                    if not raw_video_path.exists():
                        raw_video_path = attacked_video_path
                    gap_restore_meta = _restore_delete_video_with_nearest_fill(
                        raw_video_path=raw_video_path,
                        gap_report_path=fg_output_dir / "gap_report.csv",
                        output_video_path=attacked_video_path,
                        group_weights_path=weights_path,
                    )
                existing_meta["gap_restore_meta"] = gap_restore_meta
                existing_meta["frame_pad_meta"] = {
                    "pad_strategy": "handled_by_delete_nearest_fill",
                    "padded_zero_frame_count": 0,
                    "final_frame_count": gap_restore_meta["final_frame_count"],
                }
                write_json(existing_meta, meta_path)
            else:
                frame_pad_meta = _pad_video_to_wan_i2v_length(attacked_video_path)
                if frame_pad_meta["padded_zero_frame_count"] > 0:
                    existing_meta = _load_json(meta_path)
                    existing_meta["frame_pad_meta"] = frame_pad_meta
                    write_json(existing_meta, meta_path)
            _log_progress(
                f"temporal attack `{attack_name}` {sample_tag} {sample_name}: "
                "skip existing prepared attack video"
            )
            continue

        source_video_path = base_sample_dir / "video.mp4"
        _log_progress(
            f"temporal attack `{attack_name}` {sample_tag} {sample_name}: preparing attack video"
        )
        fg_common = {
            "fg_repo": cli_args.fg_repo,
            "fg_cfg": cli_args.fg_cfg,
            "fg_checkpoint": cli_args.fg_checkpoint,
            "device": cli_args.fg_device or cli_args.device,
            "input_video": source_video_path,
            "max_frames": cli_args.fg_max_frames,
        }
        source_frame_count = int(cli_args.num_frames)
        insert_ratio = float(cli_args.fg_insert_count) / max(source_frame_count, 1)
        delete_ratio = float(cli_args.fg_delete_count) / max(source_frame_count, 1)

        if attack_name == "full_frame_shuffle":
            use_fixed_first_frame = str(getattr(cli_args, "task_type", "i2v")).lower() != "t2v"
            fg_result = run_fg_full_shuffle_reorder(
                **fg_common,
                output_dir=fg_output_dir,
                seed=cli_args.seed + sample_index,
                pair_mode=cli_args.fg_reorder_pair_mode,
                visual_knn_neighbors=cli_args.fg_visual_knn_neighbors,
                visual_feature_size=cli_args.fg_visual_feature_size,
                adjacency_uncertainty_weight=cli_args.fg_adjacency_uncertainty_weight,
                two_opt_passes=cli_args.fg_two_opt_passes,
                fix_first_frame=use_fixed_first_frame,
                enable_first_frame_anchor=use_fixed_first_frame,
            )
            _copy_fg_video(fg_result["raw_video_path"], attack_sample_dir / "video_attacked_raw.mp4")
            _copy_fg_video(fg_result["processed_video_path"], attacked_video_path)
            frame_pad_meta = _pad_video_to_wan_i2v_length(attacked_video_path)
            summary = fg_result["summary"]
            summary_body = summary.get("summary", {}) or {}
            has_tail_recovery = bool(summary_body.get("tail_only_recovery"))
            first_frame_anchor = summary_body.get("first_frame_anchor", {}) or {}
            first_frame_anchor_selected_start = first_frame_anchor.get("selected_start") or {}
            meta = {
                "attack_category": "temporal",
                "attack_name": attack_name,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
                "fg_output_dir": str(fg_result["output_dir"]),
                "fg_summary_path": str(fg_result["summary_path"]),
                "fg_processed_video_path": str(fg_result["processed_video_path"]),
                "fg_raw_video_path": str(fg_result["raw_video_path"]),
                "fg_oracle_video_path": str(fg_result.get("oracle_video_path")) if fg_result.get("oracle_video_path") else None,
                "fixed_first_frame": summary.get("summary", {}).get("fixed_first_frame"),
                "tail_only_recovery": summary.get("summary", {}).get("tail_only_recovery"),
                "num_recovery_frames": summary.get("summary", {}).get("num_recovery_frames"),
                "no_reorder_probability": summary.get("summary", {}).get("reorder_detection", {}).get("no_reorder_probability"),
                "reorder_attack_probability": summary.get("summary", {}).get("reorder_detection", {}).get("reorder_attack_probability"),
                "should_apply_reordering": summary.get("summary", {}).get("reorder_detection", {}).get("should_apply_reordering"),
                "reorder_anomaly_score": summary.get("summary", {}).get("reorder_detection", {}).get("reorder_anomaly_score"),
                "pairwise_order_agreement": summary.get("summary", {}).get("reorder_detection", {}).get("pairwise_order_agreement"),
                "normalized_path_improvement": summary.get("summary", {}).get("reorder_detection", {}).get("normalized_path_improvement"),
                "heuristic_exact_match_ratio": summary.get("summary", {}).get("heuristic_orientation", {}).get("exact_match_ratio"),
                "heuristic_pairwise_order_accuracy": summary.get("summary", {}).get("heuristic_orientation", {}).get("pairwise_order_accuracy"),
                "oracle_exact_match_ratio": summary.get("summary", {}).get("oracle_best_orientation", {}).get("exact_match_ratio"),
                "oracle_pairwise_order_accuracy": summary.get("summary", {}).get("oracle_best_orientation", {}).get("pairwise_order_accuracy"),
                "oracle_used_full_reversal": summary.get("summary", {}).get("oracle_used_full_reversal"),
                "oracle_used_tail_reversal": summary.get("summary", {}).get("oracle_used_tail_reversal"),
                "pre_anchor_tail_heuristic_exact_match_ratio": summary_body.get("pre_anchor_tail_heuristic_orientation", {}).get("exact_match_ratio") if has_tail_recovery else None,
                "pre_anchor_tail_heuristic_pairwise_order_accuracy": summary_body.get("pre_anchor_tail_heuristic_orientation", {}).get("pairwise_order_accuracy") if has_tail_recovery else None,
                "tail_heuristic_exact_match_ratio": summary_body.get("tail_heuristic_orientation", {}).get("exact_match_ratio") if has_tail_recovery else None,
                "tail_heuristic_pairwise_order_accuracy": summary_body.get("tail_heuristic_orientation", {}).get("pairwise_order_accuracy") if has_tail_recovery else None,
                "tail_oracle_exact_match_ratio": summary_body.get("tail_oracle_best_orientation", {}).get("exact_match_ratio") if has_tail_recovery else None,
                "tail_oracle_pairwise_order_accuracy": summary_body.get("tail_oracle_best_orientation", {}).get("pairwise_order_accuracy") if has_tail_recovery else None,
                "first_frame_anchor_enabled": first_frame_anchor.get("enabled"),
                "first_frame_anchor_applied": first_frame_anchor.get("applied"),
                "first_frame_anchor_selected_orientation": first_frame_anchor.get("selected_orientation"),
                "first_frame_anchor_selected_rotation": first_frame_anchor.get("selected_rotation"),
                "first_frame_anchor_selected_start_original_idx": first_frame_anchor_selected_start.get("original_idx"),
                "first_frame_anchor_selected_start_shuffled_pos": first_frame_anchor_selected_start.get("shuffled_pos"),
                "first_frame_anchor_selected_total_score": first_frame_anchor.get("selected_total_score"),
                "first_frame_anchor_selected_anchor_cost": first_frame_anchor.get("selected_anchor_cost"),
                "first_frame_anchor_selected_tail_mean_path_cost": first_frame_anchor.get("selected_tail_mean_path_cost"),
                "first_frame_anchor_direction_endpoint_choice": first_frame_anchor.get("direction_endpoint_choice"),
                "first_frame_anchor_direction_endpoint_anchor_margin": first_frame_anchor.get("direction_endpoint_anchor_margin"),
                "videoseal_locator_enabled": False,
                "videoseal_locator_selected_frame_index": None,
                "videoseal_locator_meta": None,
                "videoseal_constrained_exact_match_ratio": None,
                "videoseal_constrained_pairwise_order_accuracy": None,
                "frame_pad_meta": frame_pad_meta,
            }
            write_json(meta, meta_path)
            _log_progress(
                f"temporal attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name == "insert_count40":
            fg_result = run_fg_insert_simulation(
                **fg_common,
                output_dir=fg_output_dir,
                clean_probability_keep_threshold=cli_args.fg_clean_probability_keep_threshold,
                insert_ratio=insert_ratio,
                insert_mode=cli_args.fg_insert_mode,
                seed=cli_args.seed + sample_index,
                feature_size=cli_args.fg_feature_size,
                knn_neighbors=cli_args.fg_knn_neighbors,
                edge_scale=cli_args.fg_edge_scale,
                flow_size=cli_args.fg_flow_size,
                rescue_z=cli_args.fg_rescue_z,
            )
            _copy_fg_video(fg_result["raw_video_path"], attack_sample_dir / "video_attacked_raw.mp4")
            _copy_fg_video(fg_result["processed_video_path"], attacked_video_path)
            frame_pad_meta = _pad_video_to_wan_i2v_length(attacked_video_path)
            summary = fg_result["summary"]
            prediction = summary.get("prediction", {})
            meta = {
                "attack_category": "temporal",
                "attack_name": attack_name,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
                "fg_output_dir": str(fg_result["output_dir"]),
                "fg_summary_path": str(fg_result["summary_path"]),
                "fg_processed_video_path": str(fg_result["processed_video_path"]),
                "fg_raw_video_path": str(fg_result["raw_video_path"]),
                "configured_insert_count": int(cli_args.fg_insert_count),
                "configured_insert_ratio": insert_ratio,
                "predicted_insert_count": prediction.get("predicted_insert_count"),
                "predicted_insert_fraction_observed_basis": prediction.get("predicted_insert_fraction_observed_basis"),
                "no_insertion_probability": prediction.get("no_insertion_probability"),
                "insertion_attack_probability": prediction.get("insertion_attack_probability"),
                "should_remove_insertions": prediction.get("should_remove_insertions"),
                "evaluation": prediction.get("evaluation"),
                "frame_pad_meta": frame_pad_meta,
            }
            write_json(meta, meta_path)
            _log_progress(
                f"temporal attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name == "delete_count28":
            fg_result = run_fg_delete_simulation(
                **fg_common,
                output_dir=fg_output_dir,
                clean_probability_keep_threshold=cli_args.fg_clean_probability_keep_threshold,
                missing_ratio=delete_ratio,
                seed=cli_args.seed + sample_index,
                flow_size=cli_args.fg_flow_size,
                baseline_lower_fraction=cli_args.fg_baseline_lower_fraction,
                static_percentile=cli_args.fg_static_percentile,
                window_size_frames=cli_args.fg_window_size_frames,
                subgroup_size_frames=cli_args.fg_subgroup_size_frames,
                window_stride_frames=cli_args.fg_window_stride_frames,
            )
            gap_restore_meta = _restore_delete_video_with_nearest_fill(
                raw_video_path=Path(fg_result["raw_video_path"]),
                gap_report_path=fg_result["output_dir"] / "gap_report.csv",
                output_video_path=attacked_video_path,
                group_weights_path=attack_sample_dir / "temporal_group_weights.json",
            )
            frame_pad_meta = {
                "pad_strategy": "handled_by_delete_nearest_fill",
                "padded_zero_frame_count": 0,
                "final_frame_count": gap_restore_meta["final_frame_count"],
            }
            summary = fg_result["summary"]
            prediction = summary.get("prediction", {})
            meta = {
                "attack_category": "temporal",
                "attack_name": attack_name,
                "source_video_path": str(source_video_path),
                "output_video_path": str(attacked_video_path),
                "fg_output_dir": str(fg_result["output_dir"]),
                "fg_summary_path": str(fg_result["summary_path"]),
                "fg_processed_video_path": str(fg_result["processed_video_path"]),
                "fg_raw_video_path": str(fg_result["raw_video_path"]),
                "configured_delete_count": int(cli_args.fg_delete_count),
                "configured_delete_ratio": delete_ratio,
                "predicted_missing_total": prediction.get("predicted_missing_total"),
                "predicted_missing_fraction_original_est": prediction.get("predicted_missing_fraction_original_est"),
                "no_deletion_probability": prediction.get("no_deletion_probability"),
                "deletion_attack_probability": prediction.get("deletion_attack_probability"),
                "should_keep_input": prediction.get("should_keep_input"),
                "evaluation": prediction.get("evaluation"),
                "gap_restore_meta": gap_restore_meta,
                "frame_pad_meta": frame_pad_meta,
            }
            write_json(meta, meta_path)
            _log_progress(
                f"temporal attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        if attack_name == "frame_average2":
            meta = _prepare_avg2_temporal_attack(
                source_video_path=source_video_path,
                attacked_video_path=attacked_video_path,
            )
            frame_pad_meta = _pad_video_to_wan_i2v_length(attacked_video_path)
            meta["frame_pad_meta"] = frame_pad_meta
            write_json(meta, meta_path)
            _log_progress(
                f"temporal attack `{attack_name}` {sample_tag} {sample_name}: prepared"
            )
            continue

        raise ValueError(f"unsupported temporal attack: {attack_name}")


def _build_temporal_attack_summary(attack_root: Path, attack_name: str, sample_names: list[str]) -> dict:
    base_summary = _build_attack_summary(attack_root, attack_name, "temporal", sample_names)
    for sample in base_summary["samples"]:
        sample_dir = attack_root / sample["sample_name"]
        meta = _load_attack_prepare_meta(sample_dir) or {}
        sample["attack_prepare_meta"] = meta

    if attack_name == "full_frame_shuffle":
        extras = {
            "average_heuristic_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("heuristic_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_no_reorder_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("no_reorder_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "average_reorder_attack_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("reorder_attack_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "reorder_trigger_count": sum(
                1
                for item in base_summary["samples"]
                if bool((item.get("attack_prepare_meta") or {}).get("should_apply_reordering"))
            ),
            "average_reorder_anomaly_score": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("reorder_anomaly_score")
                    for item in base_summary["samples"]
                ]
            ),
            "average_pairwise_order_agreement": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("pairwise_order_agreement")
                    for item in base_summary["samples"]
                ]
            ),
            "average_normalized_path_improvement": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("normalized_path_improvement")
                    for item in base_summary["samples"]
                ]
            ),
            "average_heuristic_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("heuristic_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "average_pre_anchor_tail_heuristic_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("pre_anchor_tail_heuristic_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_pre_anchor_tail_heuristic_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("pre_anchor_tail_heuristic_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "average_tail_heuristic_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("tail_heuristic_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_tail_heuristic_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("tail_heuristic_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "average_oracle_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("oracle_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_oracle_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("oracle_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "average_tail_oracle_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("tail_oracle_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_tail_oracle_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("tail_oracle_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "oracle_reversal_only_count": sum(
                1
                for item in base_summary["samples"]
                if bool((item.get("attack_prepare_meta") or {}).get("oracle_used_full_reversal"))
            ),
            "tail_oracle_reversal_only_count": sum(
                1
                for item in base_summary["samples"]
                if bool((item.get("attack_prepare_meta") or {}).get("oracle_used_tail_reversal"))
            ),
            "first_frame_anchor_enabled_count": sum(
                1
                for item in base_summary["samples"]
                if bool((item.get("attack_prepare_meta") or {}).get("first_frame_anchor_enabled"))
            ),
            "first_frame_anchor_applied_count": sum(
                1
                for item in base_summary["samples"]
                if bool((item.get("attack_prepare_meta") or {}).get("first_frame_anchor_applied"))
            ),
            "first_frame_anchor_reverse_selected_count": sum(
                1
                for item in base_summary["samples"]
                if (item.get("attack_prepare_meta") or {}).get("first_frame_anchor_selected_orientation") == "reverse"
            ),
            "first_frame_anchor_nonzero_rotation_count": sum(
                1
                for item in base_summary["samples"]
                if int((item.get("attack_prepare_meta") or {}).get("first_frame_anchor_selected_rotation") or 0) != 0
            ),
            "average_first_frame_anchor_selected_total_score": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("first_frame_anchor_selected_total_score")
                    for item in base_summary["samples"]
                ]
            ),
            "average_first_frame_anchor_selected_anchor_cost": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("first_frame_anchor_selected_anchor_cost")
                    for item in base_summary["samples"]
                ]
            ),
            "average_first_frame_anchor_selected_tail_mean_path_cost": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("first_frame_anchor_selected_tail_mean_path_cost")
                    for item in base_summary["samples"]
                ]
            ),
            "videoseal_locator_selected_count": sum(
                1
                for item in base_summary["samples"]
                if (item.get("attack_prepare_meta") or {}).get("videoseal_locator_selected_frame_index") is not None
            ),
            "average_videoseal_constrained_exact_match_ratio": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("videoseal_constrained_exact_match_ratio")
                    for item in base_summary["samples"]
                ]
            ),
            "average_videoseal_constrained_pairwise_order_accuracy": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("videoseal_constrained_pairwise_order_accuracy")
                    for item in base_summary["samples"]
                ]
            ),
        }
        base_summary.update(extras)
        return base_summary

    if attack_name == "insert_count40":
        extras = {
            "average_no_insertion_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("no_insertion_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "average_insertion_attack_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("insertion_attack_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "average_predicted_insert_count": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("predicted_insert_count")
                    for item in base_summary["samples"]
                ]
            ),
            "detection_accuracy": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "detection_precision": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("precision")
                    for item in base_summary["samples"]
                ]
            ),
            "detection_recall": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("recall")
                    for item in base_summary["samples"]
                ]
            ),
            "detection_f1": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("f1")
                    for item in base_summary["samples"]
                ]
            ),
        }
        base_summary.update(extras)
        return base_summary

    if attack_name == "delete_count28":
        extras = {
            "average_no_deletion_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("no_deletion_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "average_deletion_attack_probability": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("deletion_attack_probability")
                    for item in base_summary["samples"]
                ]
            ),
            "average_predicted_missing_total": _mean(
                [
                    (item.get("attack_prepare_meta") or {}).get("predicted_missing_total")
                    for item in base_summary["samples"]
                ]
            ),
            "gap_detection_accuracy": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("accuracy")
                    for item in base_summary["samples"]
                ]
            ),
            "gap_detection_precision": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("precision")
                    for item in base_summary["samples"]
                ]
            ),
            "gap_detection_recall": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("recall")
                    for item in base_summary["samples"]
                ]
            ),
            "gap_detection_f1": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("f1")
                    for item in base_summary["samples"]
                ]
            ),
            "average_missing_total_error": _mean(
                [
                    ((item.get("attack_prepare_meta") or {}).get("evaluation") or {}).get("missing_total_error")
                    for item in base_summary["samples"]
                ]
            ),
        }
        base_summary.update(extras)
        return base_summary

    return base_summary


def _write_overall_summary(
    experiment_root: Path,
    summaries: dict[str, dict],
    spatial_attacks: list[str],
    temporal_attacks: list[str],
) -> None:
    overall = {
        "experiment_root": str(experiment_root),
        "spatial": {name: summaries[name] for name in spatial_attacks if name in summaries},
        "temporal": {name: summaries[name] for name in temporal_attacks if name in summaries},
    }
    write_json(overall, experiment_root / "overall_summary.json")


def _write_config(
    experiment_root: Path,
    cli_args,
    sample_names: list[str],
    spatial_attacks: list[str],
    temporal_attacks: list[str],
    reuse_base_root: Path | None,
) -> None:
    config = {
        "experiment_name": cli_args.experiment_name,
        "num_samples": cli_args.num_samples,
        "device": cli_args.device,
        "model_id": cli_args.model_id,
        "batch_image_dir": str(cli_args.batch_image_dir),
        "prompt_dir": cli_args.prompt_dir,
        "videoseal_repo": cli_args.videoseal_repo,
        "first_frame_model_name": cli_args.first_frame_model_name,
        "first_frame_locator_threshold": cli_args.first_frame_locator_threshold,
        "first_frame_locator_margin": cli_args.first_frame_locator_margin,
        "first_frame_locator_score_threshold": cli_args.first_frame_locator_score_threshold,
        "width": cli_args.width,
        "height": cli_args.height,
        "num_frames": cli_args.num_frames,
        "num_inference_steps": cli_args.num_inference_steps,
        "num_inversion_steps": cli_args.num_inversion_steps,
        "video_fps": cli_args.video_fps,
        "sample_names": sample_names,
        "spatial_attacks": spatial_attacks,
        "temporal_attacks": temporal_attacks,
        "base_seed": cli_args.seed,
        "reuse_base_experiment_root": cli_args.reuse_base_experiment_root,
        "reuse_base_root": None if reuse_base_root is None else str(reuse_base_root),
        "fg_repo": str(cli_args.fg_repo),
        "fg_cfg": str(cli_args.fg_cfg),
        "fg_checkpoint": str(cli_args.fg_checkpoint),
        "fg_device": cli_args.fg_device,
        "fg_insert_count": int(cli_args.fg_insert_count),
        "fg_delete_count": int(cli_args.fg_delete_count),
    }
    write_json(config, experiment_root / "config.json")


def run(cli_args) -> None:
    experiment_root = cli_args.output_root / cli_args.experiment_name
    base_root = experiment_root / "base"
    spatial_root = experiment_root / "spatial"
    temporal_root = experiment_root / "temporal"
    spatial_attacks = _parse_attack_list(cli_args.spatial_attacks, SPATIAL_ATTACKS)
    temporal_attacks = _parse_attack_list(cli_args.temporal_attacks, TEMPORAL_ATTACKS)
    reuse_base_root = _resolve_reuse_base_root(cli_args.reuse_base_experiment_root)
    ensure_dir(experiment_root)
    _ensure_output_space(experiment_root, cli_args.min_free_gb)
    _log_progress(
        f"experiment `{cli_args.experiment_name}` start: "
        f"num_samples={cli_args.num_samples}, spatial_attacks={spatial_attacks}, temporal_attacks={temporal_attacks}"
    )

    if reuse_base_root is not None:
        sample_names = _list_reused_base_samples(reuse_base_root, limit=cli_args.num_samples)
        if len(sample_names) < cli_args.num_samples:
            raise RuntimeError(
                f"reuse base root only has {len(sample_names)} videos, but --num-samples={cli_args.num_samples}"
            )
        base_root = reuse_base_root
        _log_progress(
            f"reusing base videos from {base_root} for {len(sample_names)} samples"
        )
    else:
        sample_names = [
            item["stem"]
            for item in list_origin_samples(_build_wan_args("embed_batch", base_root, cli_args), limit=cli_args.num_samples)
        ]
        base_args = _build_wan_args("embed_batch", base_root, cli_args)
        _log_progress(
            f"base generation start: {len(sample_names)} samples will be embedded and rendered"
        )
        embed_batch(base_args, limit=cli_args.num_samples, overwrite=False)
        _log_progress("base generation finished")
        _cleanup_cuda(cli_args.device)

    _write_config(experiment_root, cli_args, sample_names, spatial_attacks, temporal_attacks, reuse_base_root)

    summaries: dict[str, dict] = {}

    for attack_index, attack_name in enumerate(spatial_attacks, start=1):
        attack_root = spatial_root / attack_name
        attack_sample_names = _resolve_attack_sample_names(sample_names, attack_name, cli_args)
        _log_progress(
            f"spatial stage {_progress_tag(attack_index, len(spatial_attacks))} `{attack_name}`: "
            f"prepare start on {len(attack_sample_names)}/{len(sample_names)} samples"
        )
        _prepare_spatial_attack(
            base_root,
            attack_root,
            attack_sample_names,
            attack_name,
            seed=cli_args.seed,
            device=cli_args.device,
            overwrite=cli_args.overwrite_attack_prep,
        )
        _log_progress(
            f"spatial stage {_progress_tag(attack_index, len(spatial_attacks))} `{attack_name}`: extraction start"
        )
        repaired_count = _recover_unreadable_spatial_videos_before_extract(
            base_root=base_root,
            attack_root=attack_root,
            attack_name=attack_name,
            sample_names=attack_sample_names,
            cli_args=cli_args,
        )
        if repaired_count > 0:
            _log_progress(
                f"spatial stage {_progress_tag(attack_index, len(spatial_attacks))} `{attack_name}`: "
                f"repaired {repaired_count} unreadable videos before extraction"
            )
        _run_extract_resume(attack_root, attack_sample_names, cli_args)
        summary = _build_attack_summary(attack_root, attack_name, "spatial", attack_sample_names)
        summary["attack_sample_count"] = len(attack_sample_names)
        summary["attack_sample_selection"] = "uniform_subset" if len(attack_sample_names) != len(sample_names) else "all_samples"
        write_json(summary, attack_root / "summary.json")
        _log_progress(
            f"spatial stage {_progress_tag(attack_index, len(spatial_attacks))} `{attack_name}`: "
            f"finished, avg_final_accuracy={summary.get('average_final_accuracy')}"
        )
        if cli_args.cleanup_attack_videos and attack_name != "no_attack":
            _cleanup_attack_videos(attack_root, attack_sample_names)
        summaries[attack_name] = summary

    for attack_index, attack_name in enumerate(temporal_attacks, start=1):
        attack_root = temporal_root / attack_name
        attack_sample_names = _resolve_attack_sample_names(sample_names, attack_name, cli_args)
        _log_progress(
            f"temporal stage {_progress_tag(attack_index, len(temporal_attacks))} `{attack_name}`: "
            f"prepare start on {len(attack_sample_names)}/{len(sample_names)} samples"
        )
        _prepare_temporal_attack(
            base_root,
            attack_root,
            attack_sample_names,
            attack_name,
            cli_args,
            overwrite=cli_args.overwrite_attack_prep,
        )
        release_fg_cached_models()
        _cleanup_cuda(cli_args.fg_device or cli_args.device)
        _cleanup_cuda(cli_args.device)
        _log_progress(
            f"temporal stage {_progress_tag(attack_index, len(temporal_attacks))} `{attack_name}`: extraction start"
        )
        _run_extract_resume(attack_root, attack_sample_names, cli_args)
        summary = _build_temporal_attack_summary(attack_root, attack_name, attack_sample_names)
        summary["attack_sample_count"] = len(attack_sample_names)
        summary["attack_sample_selection"] = "uniform_subset" if len(attack_sample_names) != len(sample_names) else "all_samples"
        write_json(summary, attack_root / "summary.json")
        _log_progress(
            f"temporal stage {_progress_tag(attack_index, len(temporal_attacks))} `{attack_name}`: "
            f"finished, avg_final_accuracy={summary.get('average_final_accuracy')}"
        )
        if cli_args.cleanup_attack_videos and attack_name != "delete_count28":
            _cleanup_attack_videos(attack_root, attack_sample_names, keep_video_names={"video.mp4"})
        summaries[attack_name] = summary

    release_fg_cached_models()
    _cleanup_cuda(cli_args.fg_device or cli_args.device)
    _cleanup_cuda(cli_args.device)
    _write_overall_summary(experiment_root, summaries, spatial_attacks, temporal_attacks)
    _log_progress(f"experiment `{cli_args.experiment_name}` finished")


def parse_args():
    parser = argparse.ArgumentParser(description="Resume-safe bulk robustness evaluation for WanMark")
    parser.add_argument(
        "--experiment-name",
        default="robustness_eval50_resume",
        type=str,
        help="实验输出目录名，保存到 experiment_data/<experiment-name>/",
    )
    parser.add_argument(
        "--output-root",
        default=Path("/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/experiment_data"),
        type=Path,
    )
    parser.add_argument(
        "--batch-image-dir",
        default=Path("/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/origin"),
        type=Path,
    )
    parser.add_argument("--task-type", default="i2v", choices=["i2v", "t2v"], type=str)
    parser.add_argument(
        "--t2v-prompt-category-dir",
        default=Path("/root/autodl-tmp/Wan2.2/VBench/prompts/prompts_per_category"),
        type=Path,
    )
    parser.add_argument("--t2v-prompts-per-category", default=10, type=int)
    parser.add_argument(
        "--reuse-base-experiment-root",
        default=None,
        type=str,
        help="复用已有实验的 base 视频目录，可传实验根目录或 overall_summary.json 路径",
    )
    parser.add_argument(
        "--sample-selection-mode",
        default="head",
        choices=["head", "uniform"],
        type=str,
        help="样本选择策略：head 表示取前 num_samples 个，uniform 表示从 selection_pool_limit 中均匀抽样",
    )
    parser.add_argument(
        "--selection-pool-limit",
        default=None,
        type=int,
        help="样本选择池大小；例如 200 表示从排序后的前 200 个样本中抽样",
    )
    parser.add_argument(
        "--spatial-attacks",
        default=None,
        type=str,
        help="逗号分隔的空间攻击列表；留空表示不跑空间攻击",
    )
    parser.add_argument(
        "--temporal-attacks",
        default=None,
        type=str,
        help="逗号分隔的时序攻击列表；留空表示不跑时序攻击",
    )
    parser.add_argument(
        "--overwrite-attack-prep",
        action="store_true",
        help="即使攻击目录已有 video.mp4/attack_prepare_meta.json，也强制重新生成攻击阶段输出",
    )
    parser.add_argument("--prompt-dir", default=None, type=str)
    parser.add_argument("--enable-first-frame-reference", action="store_true")
    parser.add_argument(
        "--reduced-attack-sample-attacks",
        nargs="*",
        default=[],
        help="只对这些攻击使用 reduced-attack-sample-count 个样本，样本从完整集合中均匀选取",
    )
    parser.add_argument(
        "--reduced-attack-sample-count",
        default=None,
        type=int,
        help="若设置，则对 reduced-attack-sample-attacks 中的攻击仅测试这么多样本",
    )
    parser.add_argument(
        "--model-id",
        default="/root/autodl-tmp/Wan2.2/Wan2.2-TI2V-5B-Diffusers",
        type=str,
    )
    parser.add_argument("--videoseal-repo", default="/root/autodl-tmp/Wan2.2/videoSeal", type=str)
    parser.add_argument("--first-frame-model-name", default="videoseal_1.0", type=str)
    parser.add_argument("--first-frame-bits", default=256, type=int)
    parser.add_argument("--num-samples", default=50, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=704, type=int)
    parser.add_argument("--num-frames", default=61, type=int)
    parser.add_argument("--num-inference-steps", default=50, type=int)
    parser.add_argument("--num-inversion-steps", default=50, type=int)
    parser.add_argument("--video-fps", default=16, type=int)
    parser.add_argument("--seed", default=20260511, type=int)
    parser.add_argument("--fg-repo", default="/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery", type=Path)
    parser.add_argument("--fg-cfg", default="/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery/config/eval/spring-M.json", type=Path)
    parser.add_argument(
        "--fg-checkpoint",
        default=Path("/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth"),
        type=Path,
    )
    parser.add_argument("--fg-device", default=None, type=str)
    parser.add_argument("--fg-max-frames", default=None, type=int)
    parser.add_argument("--fg-clean-probability-keep-threshold", default=0.75, type=float)
    parser.add_argument("--fg-reorder-pair-mode", default="visual_knn", choices=["visual_knn", "all_pairs"], type=str)
    parser.add_argument("--fg-visual-knn-neighbors", default=6, type=int)
    parser.add_argument("--fg-visual-feature-size", default=32, type=int)
    parser.add_argument("--fg-adjacency-uncertainty-weight", default=0.2, type=float)
    parser.add_argument("--fg-two-opt-passes", default=5, type=int)
    parser.add_argument("--fg-insert-count", default=40, type=int)
    parser.add_argument("--fg-insert-mode", default="noise", choices=["noise", "solid", "borrowed_original"], type=str)
    parser.add_argument("--fg-feature-size", default=48, type=int)
    parser.add_argument("--fg-knn-neighbors", default=5, type=int)
    parser.add_argument("--fg-edge-scale", default=1.0, type=float)
    parser.add_argument("--fg-flow-size", default=180, type=int)
    parser.add_argument("--fg-rescue-z", default=3.0, type=float)
    parser.add_argument("--fg-delete-count", default=28, type=int)
    parser.add_argument("--fg-baseline-lower-fraction", default=0.4, type=float)
    parser.add_argument("--fg-static-percentile", default=35.0, type=float)
    parser.add_argument("--fg-window-size-frames", default=12, type=int)
    parser.add_argument("--fg-subgroup-size-frames", default=4, type=int)
    parser.add_argument("--fg-window-stride-frames", default=4, type=int)

    parser.add_argument("--first-frame-weight-temperature", default=12.0, type=float)
    parser.add_argument("--first-frame-low-conf-threshold", default=0.6, type=float)
    parser.add_argument("--first-frame-reference-conf-threshold", default=0.6, type=float)
    parser.add_argument("--first-frame-parity-margin", default=0.005, type=float)
    parser.add_argument("--first-frame-locator-threshold", default=0.83, type=float)
    parser.add_argument("--first-frame-locator-margin", default=0.05, type=float)
    parser.add_argument("--first-frame-locator-score-threshold", default=0.66, type=float)
    parser.add_argument("--min-free-gb", default=1.0, type=float)
    parser.add_argument(
        "--watermark-capacity-mode",
        default="single_880",
        choices=["single_880", "group12x4"],
        type=str,
    )
    parser.add_argument("--cleanup-attack-videos", dest="cleanup_attack_videos", action="store_true")
    parser.add_argument("--no-cleanup-attack-videos", dest="cleanup_attack_videos", action="store_false")
    parser.set_defaults(cleanup_attack_videos=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
