import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline, WanPipeline
from diffusers.utils import load_image, load_video
from diffusers.video_processor import VideoProcessor

from wanMark.utils.experiment_io import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    build_sample_paths,
    ensure_dir,
    get_arg,
    get_experiment_root,
    is_t2v_task,
    list_experiment_samples,
    read_text,
    resolve_cli_path,
    resolve_prompt,
    write_json,
)
from wanMark.watermark.latent_codec import WanVideoMask, resolve_grouped_capacity_spec


def _cleanup_cuda(device=None):
    if device is None:
        return
    if str(device).startswith("cuda") and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _release_extract_pipe(pipe, device=None):
    if pipe is None:
        _cleanup_cuda(device)
        return

    try:
        pipe.to("cpu")
    except Exception:
        pass

    del pipe
    _cleanup_cuda(device)


def _load_bits(file_path):
    with open(file_path, "r") as f:
        return np.array([int(token) for token in f.read().split()], dtype=np.uint8)


def _load_grouped_bits(file_path):
    return _load_bits(file_path)


def _load_gt_bits(args, gt_path):
    watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
    if resolve_grouped_capacity_spec(watermark_mode) is not None:
        return _load_grouped_bits(gt_path)
    return _load_bits(gt_path)


def _load_key_bytes(key_path):
    return bytes.fromhex(read_text(key_path))


def _load_extract_pipe(args):
    device = get_arg(args, "device")
    dtype = torch.bfloat16
    if is_t2v_task(args):
        pipe = WanPipeline.from_pretrained(get_arg(args, "model_id"), torch_dtype=dtype).to(device)
    else:
        pipe = WanImageToVideoPipeline.from_pretrained(get_arg(args, "model_id"), torch_dtype=dtype).to(device)
    pipe.scheduler = FlowMatchEulerDiscreteInverseScheduler.from_config(pipe.scheduler.config)
    return pipe


def _mean_confidence(confidence_tensor: Optional[torch.Tensor]) -> Optional[float]:
    if confidence_tensor is None or confidence_tensor.numel() == 0:
        return None
    return float(confidence_tensor.detach().float().mean().item())


def _safe_mean(values):
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _aggregate_framewise_with_weights(
    framewise_bits: torch.Tensor,
    framewise_confidence: torch.Tensor,
    frame_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bits = framewise_bits.detach().float()
    confidence = framewise_confidence.detach().float().clamp(0.0, 1.0)
    signed = (bits * 2.0 - 1.0) * confidence
    weights = frame_weights.detach().float().view(-1, 1, 1)
    aggregate_score = (signed * weights).sum(dim=0)
    confidence_map = torch.tanh(aggregate_score.abs() * 4.0).clamp(0.0, 1.0)
    return (aggregate_score >= 0.0).to(torch.uint8), confidence_map


def _aggregate_frame_scores(
    frame_scores: torch.Tensor,
    aggregate_mode: str,
    aggregate_temperature: float,
    aggregate_clip: float,
    confidence_scale: float,
    device: Union[str, torch.device],
    frame_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if frame_scores.shape[0] == 0:
        empty_shape = frame_scores.shape[1:]
        return (
            torch.empty(empty_shape, dtype=torch.uint8, device=device),
            torch.empty(empty_shape, dtype=torch.float32, device=device),
        )

    weights = None
    weight_sum = None
    if frame_weights is not None:
        flat_weights = frame_weights.detach().float().to(device=frame_scores.device).view(-1)
        if flat_weights.numel() != frame_scores.shape[0]:
            raise ValueError(
                f"frame weight count mismatch: expected {frame_scores.shape[0]}, got {flat_weights.numel()}"
            )
        flat_weights = flat_weights.clamp_min(0.0)
        weight_sum = flat_weights.sum().clamp_min(1e-6)
        weights = flat_weights.view((frame_scores.shape[0],) + (1,) * (frame_scores.ndim - 1))

    if aggregate_mode == "bayes":
        llr_scores = torch.clamp(
            frame_scores * float(aggregate_temperature),
            min=-float(aggregate_clip),
            max=float(aggregate_clip),
        )
        if weights is None:
            aggregate_score = llr_scores.sum(dim=0)
            confidence_base = aggregate_score.abs() / frame_scores.shape[0]
        else:
            aggregate_score = (llr_scores * weights).sum(dim=0)
            confidence_base = aggregate_score.abs() / weight_sum
    else:
        if weights is None:
            aggregate_score = frame_scores.mean(dim=0)
        else:
            aggregate_score = (frame_scores * weights).sum(dim=0) / weight_sum
        confidence_base = aggregate_score.abs()

    confidence = torch.tanh(confidence_base * float(confidence_scale)).clamp(0.0, 1.0)
    return (aggregate_score >= 0.0).to(torch.uint8), confidence


def _load_temporal_group_weights(sample_paths, expected_count: int, device) -> tuple[Optional[torch.Tensor], dict]:
    meta = {
        "enabled": False,
        "path": None,
        "expected_count": int(expected_count),
        "used_count": 0,
        "reason": "missing_sample_paths" if sample_paths is None else "missing_weights_file",
    }
    if sample_paths is None:
        return None, meta

    weights_path = sample_paths["sample_dir"] / "temporal_group_weights.json"
    meta["path"] = str(weights_path)
    if not weights_path.exists():
        return None, meta

    try:
        payload = json.loads(weights_path.read_text(encoding="utf-8"))
    except Exception as exc:
        meta["reason"] = f"invalid_weights_file:{exc}"
        return None, meta

    raw_weights = payload.get("weights") or payload.get("temporal_group_weights") or []
    weights = [float(value) for value in raw_weights]
    original_count = len(weights)
    if expected_count <= 0:
        meta.update(
            {
                "enabled": False,
                "reason": "no_frame_scores",
                "original_count": int(original_count),
            }
        )
        return None, meta

    if original_count < expected_count:
        weights = weights + [1.0] * (expected_count - original_count)
        adjustment = "padded_with_unit_weights"
    elif original_count > expected_count:
        weights = weights[:expected_count]
        adjustment = "truncated_to_frame_scores"
    else:
        adjustment = "none"

    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    meta.update(
        {
            "enabled": True,
            "reason": "loaded",
            "strategy": payload.get("strategy"),
            "first_frame_excluded": bool(payload.get("first_frame_excluded", True)),
            "group_size": int(payload.get("group_size", 4)),
            "original_count": int(original_count),
            "used_count": int(tensor.numel()),
            "adjustment": adjustment,
            "min_weight": float(tensor.min().item()) if tensor.numel() else None,
            "max_weight": float(tensor.max().item()) if tensor.numel() else None,
            "mean_weight": float(tensor.mean().item()) if tensor.numel() else None,
            "zero_weight_count": int((tensor <= 0).sum().item()) if tensor.numel() else 0,
        }
    )
    return tensor, meta


def _resolve_sample_paths(args, sample_name):
    sample_stem = Path(sample_name).stem
    sample_paths = build_sample_paths(args, sample_stem)
    prompt_copy_path = sample_paths.get("prompt_copy_path")
    if prompt_copy_path is not None and Path(prompt_copy_path).exists():
        sample_paths["prompt"] = read_text(prompt_copy_path)
    else:
        sample_paths["prompt"] = resolve_prompt(args, sample_stem)
    return sample_paths


def _resolve_single_extract_paths(args):
    image_path = None
    if not is_t2v_task(args):
        image_path = resolve_cli_path(
            get_arg(args, "image_path"),
            get_arg(args, "single_image_name"),
            IMAGE_SUFFIXES,
        )
    video_path = resolve_cli_path(
        get_arg(args, "video_path"),
        get_arg(args, "single_video_name"),
        VIDEO_SUFFIXES,
    )
    return {
        "image_path": image_path,
        "video_path": video_path,
        "key_path": Path(get_arg(args, "secret_key_path")),
        "watermark_path": Path(get_arg(args, "watermark_gt_path")),
        "prompt": get_arg(args, "prompt", get_arg(args, "default_prompt")),
    }


def _prepare_condition_image(image_path, width, height):
    if image_path is None:
        return None

    image_path = Path(image_path)
    if not image_path.exists():
        return None

    image = load_image(str(image_path))
    return image.resize((width, height))


def _select_condition_image_path(sample_paths):
    if sample_paths.get("image_path") is None:
        return None
    first_frame_image_path = sample_paths.get("first_frame_image_path")
    if first_frame_image_path is not None and Path(first_frame_image_path).exists():
        return first_frame_image_path

    conditioning_image_path = sample_paths["conditioning_image_path"]
    if conditioning_image_path.exists():
        return conditioning_image_path
    return sample_paths["image_path"]


def _bits_from_tensor(watermark):
    return (watermark.detach().float().view(-1) > 0.5).to(torch.uint8)


def _compute_accuracy_from_bits(bits_tensor, gt_bits):
    gt = torch.from_numpy(gt_bits).to(bits_tensor.device)
    return (bits_tensor == gt).float().mean().item()


def _summary_from_float_values(values):
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "median": None,
            "std": None,
        }

    arr = torch.tensor(clean, dtype=torch.float32)
    return {
        "count": int(arr.numel()),
        "mean": float(arr.mean().item()),
        "min": float(arr.min().item()),
        "max": float(arr.max().item()),
        "median": float(arr.median().item()),
        "std": float(arr.std(unbiased=False).item()) if arr.numel() > 1 else 0.0,
    }


def _pearson_from_float_values(xs, ys):
    if xs is None or ys is None or len(xs) != len(ys) or len(xs) < 2:
        return None
    x = torch.tensor([float(value) for value in xs], dtype=torch.float32)
    y = torch.tensor([float(value) for value in ys], dtype=torch.float32)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum())
    if float(denom.item()) <= 1e-12:
        return None
    return float(((x * y).sum() / denom).item())


def _load_attack_prepare_diagnostic(sample_paths):
    if sample_paths is None:
        return None
    meta_path = sample_paths["sample_dir"] / "attack_prepare_meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"read_error": repr(exc), "path": str(meta_path)}

    keep_keys = (
        "attack_category",
        "attack_name",
        "ablation",
        "uses_temporal_recovery_adapter",
        "uses_reorder_recovery",
        "uses_insert_detection",
        "uses_delete_gap_detection",
        "uses_delete_nearest_fill",
        "uses_temporal_group_weights",
        "source_frame_count",
        "output_frame_count_before_padding",
        "output_frame_count",
        "exact_position_match_ratio",
        "pairwise_order_accuracy",
        "first_output_original_index",
        "frame_pad_meta",
    )
    return {
        "path": str(meta_path),
        **{key: meta.get(key) for key in keep_keys if key in meta},
    }


def _compute_framewise_latent_diagnostics(
    *,
    framewise_bits: torch.Tensor,
    framewise_confidence: torch.Tensor,
    gt_bits,
    final_bits_flat: torch.Tensor,
    avg_accuracy,
    bayes_accuracy,
    latent_accuracy,
    fused_accuracy,
):
    if framewise_bits is None or framewise_bits.numel() == 0:
        return {
            "enabled": False,
            "reason": "missing_framewise_bits",
        }

    frame_count = int(framewise_bits.shape[0])
    if frame_count <= 0:
        return {
            "enabled": False,
            "reason": "empty_framewise_bits",
        }

    bits_by_frame = framewise_bits.detach().to(torch.uint8).reshape(frame_count, -1)
    gt = torch.from_numpy(gt_bits).to(bits_by_frame.device).to(torch.uint8).view(-1)
    compare_bits = min(int(bits_by_frame.shape[1]), int(gt.numel()))
    if compare_bits <= 0:
        return {
            "enabled": False,
            "reason": "no_comparable_bits",
            "frame_count_excluding_first_latent": frame_count,
        }

    bits_by_frame = bits_by_frame[:, :compare_bits]
    gt = gt[:compare_bits]
    correct_by_frame_bit = (bits_by_frame == gt.view(1, -1)).float()
    accuracy_by_frame_tensor = correct_by_frame_bit.mean(dim=1).detach().cpu()
    accuracy_by_frame = [float(value) for value in accuracy_by_frame_tensor.tolist()]

    confidence_by_frame = None
    if framewise_confidence is not None and framewise_confidence.numel() > 0:
        confidence = framewise_confidence.detach().float().reshape(frame_count, -1)
        if confidence.shape[1] >= compare_bits:
            confidence_by_frame = [
                float(value)
                for value in confidence[:, :compare_bits].mean(dim=1).detach().cpu().tolist()
            ]

    bit_correct_fraction = correct_by_frame_bit.mean(dim=0)
    bit_correct_fraction_values = [float(value) for value in bit_correct_fraction.detach().cpu().tolist()]
    simple_majority_correct_strict = bit_correct_fraction > 0.5
    simple_majority_correct_tie_ok = bit_correct_fraction >= 0.5

    frame_vote_fraction_one = bits_by_frame.float().mean(dim=0)
    simple_majority_bits = (frame_vote_fraction_one >= 0.5).to(torch.uint8)
    final_bits = final_bits_flat.detach().to(torch.uint8).to(bits_by_frame.device).view(-1)[:compare_bits]

    sorted_indices = sorted(range(len(accuracy_by_frame)), key=lambda idx: accuracy_by_frame[idx])

    def _frame_rows(indices):
        rows = []
        for idx in indices:
            rows.append(
                {
                    "latent_frame_index_excluding_first": int(idx),
                    "source_latent_t": int(idx + 1),
                    "accuracy": float(accuracy_by_frame[idx]),
                    "mean_confidence": None
                    if confidence_by_frame is None
                    else float(confidence_by_frame[idx]),
                }
            )
        return rows

    framewise_mean_accuracy = (
        float(accuracy_by_frame_tensor.mean().item()) if accuracy_by_frame else None
    )
    framewise_best_accuracy = max(accuracy_by_frame) if accuracy_by_frame else None

    return {
        "enabled": True,
        "diagnostic_version": 1,
        "scope": (
            "latent framewise extraction before temporal aggregation; "
            "the first latent frame is excluded by the latent codec"
        ),
        "frame_count_excluding_first_latent": frame_count,
        "compare_bits": int(compare_bits),
        "accuracy_by_latent_frame_excluding_first": accuracy_by_frame,
        "mean_confidence_by_latent_frame_excluding_first": confidence_by_frame,
        "framewise_accuracy_stats": _summary_from_float_values(accuracy_by_frame),
        "framewise_confidence_stats": _summary_from_float_values(confidence_by_frame or []),
        "lowest_accuracy_frames": _frame_rows(sorted_indices[:5]),
        "highest_accuracy_frames": _frame_rows(list(reversed(sorted_indices[-5:]))),
        "best_frame_accuracy": None if framewise_best_accuracy is None else float(framewise_best_accuracy),
        "mean_frame_accuracy": None if framewise_mean_accuracy is None else float(framewise_mean_accuracy),
        "simple_majority_vote_accuracy_gt_strict": float(
            simple_majority_correct_strict.float().mean().item()
        ),
        "simple_majority_vote_accuracy_gt_tie_correct": float(
            simple_majority_correct_tie_ok.float().mean().item()
        ),
        "final_vs_simple_majority_agreement": float(
            (final_bits == simple_majority_bits).float().mean().item()
        ),
        "bit_correct_fraction_stats": _summary_from_float_values(bit_correct_fraction_values),
        "fraction_bits_correct_in_all_frames": float((bit_correct_fraction >= 1.0).float().mean().item()),
        "fraction_bits_wrong_in_all_frames": float((bit_correct_fraction <= 0.0).float().mean().item()),
        "fraction_bits_mixed_across_frames": float(
            ((bit_correct_fraction > 0.0) & (bit_correct_fraction < 1.0)).float().mean().item()
        ),
        "accuracy_confidence_pearson": _pearson_from_float_values(
            accuracy_by_frame,
            confidence_by_frame,
        ),
        "aggregate_accuracy": {
            "avg_accuracy": None if avg_accuracy is None else float(avg_accuracy),
            "bayes_accuracy": None if bayes_accuracy is None else float(bayes_accuracy),
            "latent_accuracy": None if latent_accuracy is None else float(latent_accuracy),
            "fused_accuracy": None if fused_accuracy is None else float(fused_accuracy),
        },
        "aggregate_gain": {
            "fused_minus_mean_frame_accuracy": None
            if fused_accuracy is None or framewise_mean_accuracy is None
            else float(fused_accuracy - framewise_mean_accuracy),
            "fused_minus_best_frame_accuracy": None
            if fused_accuracy is None or framewise_best_accuracy is None
            else float(fused_accuracy - framewise_best_accuracy),
            "bayes_minus_avg_accuracy": None
            if bayes_accuracy is None or avg_accuracy is None
            else float(bayes_accuracy - avg_accuracy),
        },
    }


def _video_frame_index_to_wan_latent_t(frame_index: int) -> int:
    if int(frame_index) <= 0:
        return 0
    return 1 + ((int(frame_index) - 1) // 4)


def _compute_shuffle_nonce_alignment_diagnostic(attack_prepare_diagnostic, framewise_latent_diagnostic):
    if not isinstance(attack_prepare_diagnostic, dict):
        return {
            "enabled": False,
            "reason": "missing_attack_prepare_diagnostic",
        }
    meta_path = attack_prepare_diagnostic.get("path")
    if not meta_path:
        return {
            "enabled": False,
            "reason": "missing_attack_prepare_path",
        }
    try:
        attack_meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "enabled": False,
            "reason": f"failed_to_read_attack_prepare_meta:{exc!r}",
            "path": str(meta_path),
        }

    permutation = attack_meta.get("permutation")
    if not isinstance(permutation, list) or not permutation:
        return {
            "enabled": False,
            "reason": "missing_permutation",
            "path": str(meta_path),
        }
    if not isinstance(framewise_latent_diagnostic, dict) or not framewise_latent_diagnostic.get("enabled"):
        return {
            "enabled": False,
            "reason": "missing_framewise_latent_diagnostic",
            "path": str(meta_path),
        }

    frame_accuracies = framewise_latent_diagnostic.get("accuracy_by_latent_frame_excluding_first") or []
    frame_confidences = framewise_latent_diagnostic.get("mean_confidence_by_latent_frame_excluding_first") or []
    latent_count = min(
        int(framewise_latent_diagnostic.get("frame_count_excluding_first_latent") or 0),
        len(frame_accuracies),
    )
    if latent_count <= 0:
        return {
            "enabled": False,
            "reason": "empty_framewise_latent_diagnostic",
            "path": str(meta_path),
        }

    rows = []
    majority_match_flags = []
    correct_nonce_fractions = []
    majority_purities = []
    abs_majority_offsets = []
    accuracy_by_group = []
    confidence_by_group = []

    for observed_latent_t in range(1, latent_count + 1):
        start_pos = 1 + 4 * (observed_latent_t - 1)
        end_pos = min(1 + 4 * observed_latent_t, len(permutation))
        observed_positions = list(range(start_pos, end_pos))
        original_frame_indices = [
            int(permutation[pos])
            for pos in observed_positions
            if 0 <= pos < len(permutation)
        ]
        original_latent_ts = [
            _video_frame_index_to_wan_latent_t(index)
            for index in original_frame_indices
        ]
        counts = {}
        for latent_t in original_latent_ts:
            counts[int(latent_t)] = counts.get(int(latent_t), 0) + 1

        if counts:
            majority_original_latent_t, majority_count = max(
                counts.items(),
                key=lambda item: (item[1], -abs(int(item[0]) - observed_latent_t)),
            )
            correct_count = int(counts.get(observed_latent_t, 0))
            majority_purity = float(majority_count / len(original_latent_ts))
            correct_fraction = float(correct_count / len(original_latent_ts))
            majority_match = bool(int(majority_original_latent_t) == int(observed_latent_t))
            abs_offset = abs(int(majority_original_latent_t) - int(observed_latent_t))
        else:
            majority_original_latent_t = None
            majority_purity = None
            correct_fraction = None
            majority_match = False
            abs_offset = None

        frame_idx = observed_latent_t - 1
        frame_accuracy = float(frame_accuracies[frame_idx])
        frame_confidence = (
            None
            if frame_idx >= len(frame_confidences)
            else float(frame_confidences[frame_idx])
        )
        rows.append(
            {
                "observed_latent_t": int(observed_latent_t),
                "observed_video_position_start": int(start_pos),
                "observed_video_position_end_exclusive": int(end_pos),
                "original_frame_indices": original_frame_indices,
                "original_latent_t_counts": {str(key): int(value) for key, value in sorted(counts.items())},
                "majority_original_latent_t": None
                if majority_original_latent_t is None
                else int(majority_original_latent_t),
                "majority_nonce_matches_observed": bool(majority_match),
                "correct_nonce_video_frame_fraction": correct_fraction,
                "majority_purity": majority_purity,
                "abs_majority_t_offset": None if abs_offset is None else int(abs_offset),
                "frame_accuracy": frame_accuracy,
                "frame_mean_confidence": frame_confidence,
            }
        )

        majority_match_flags.append(1.0 if majority_match else 0.0)
        correct_nonce_fractions.append(correct_fraction)
        majority_purities.append(majority_purity)
        abs_majority_offsets.append(None if abs_offset is None else float(abs_offset))
        accuracy_by_group.append(frame_accuracy)
        confidence_by_group.append(frame_confidence)

    matched_accuracies = [
        row["frame_accuracy"]
        for row in rows
        if row["majority_nonce_matches_observed"]
    ]
    mismatched_accuracies = [
        row["frame_accuracy"]
        for row in rows
        if not row["majority_nonce_matches_observed"]
    ]

    return {
        "enabled": True,
        "diagnostic_version": 1,
        "scope": (
            "Approximate mapping from shuffled video-frame positions to Wan latent time groups. "
            "A nonce is treated as aligned when the majority original latent group equals the observed latent t."
        ),
        "path": str(meta_path),
        "video_frame_to_latent_t_rule": "t=0 for frame 0, else t=1+floor((frame_index-1)/4)",
        "observed_latent_group_count": int(len(rows)),
        "majority_nonce_match_ratio": _safe_mean(majority_match_flags),
        "mean_correct_nonce_video_frame_fraction": _safe_mean(correct_nonce_fractions),
        "mean_majority_purity": _safe_mean(majority_purities),
        "mean_abs_majority_t_offset": _safe_mean(abs_majority_offsets),
        "mean_frame_accuracy_when_majority_nonce_matches": _safe_mean(matched_accuracies),
        "mean_frame_accuracy_when_majority_nonce_mismatches": _safe_mean(mismatched_accuracies),
        "frame_accuracy_correlation_with_correct_nonce_fraction": _pearson_from_float_values(
            accuracy_by_group,
            correct_nonce_fractions,
        ),
        "frame_accuracy_correlation_with_majority_purity": _pearson_from_float_values(
            accuracy_by_group,
            majority_purities,
        ),
        "frame_accuracy_correlation_with_abs_majority_t_offset": _pearson_from_float_values(
            accuracy_by_group,
            abs_majority_offsets,
        ),
        "frame_confidence_correlation_with_correct_nonce_fraction": _pearson_from_float_values(
            confidence_by_group,
            correct_nonce_fractions,
        ),
        "groups": rows,
    }


def _save_bits_tensor(bits_tensor, output_path):
    ensure_dir(Path(output_path).parent)
    flat_bits = bits_tensor.detach().to(torch.uint8).view(-1).cpu().tolist()
    with open(output_path, "w") as f:
        if flat_bits:
            f.write("\n".join(map(str, flat_bits)))
            f.write("\n")


def _compress_video_with_crf(input_video_path, output_video_path, crf):
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ensure_dir(Path(output_video_path).parent)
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
    return output_video_path


def _prepare_attack_video(args, sample_paths, video_path):
    compression_crf = get_arg(args, "compression_crf")
    if compression_crf is None:
        return Path(video_path), False

    attacked_video_path = sample_paths["attacked_video_path"]
    _compress_video_with_crf(video_path, attacked_video_path, compression_crf)
    return attacked_video_path, True

# 1. 定义逆向调度器
class FlowMatchEulerDiscreteInverseScheduler(FlowMatchEulerDiscreteScheduler):
    _compatibles = ["FlowMatchEulerDiscreteScheduler"]

    def set_timesteps(
            self,
            num_inference_steps: Optional[int] = None,
            device: Union[str, torch.device] = None,
            **kwargs
    ):
        # 先调用原有的 set_timesteps 生成 1.0 -> 0.0 的序列
        super().set_timesteps(num_inference_steps=num_inference_steps, device=device, **kwargs)

        # 翻转时间步，变为 0.0 -> 1.0 用于 Inversion
        self.timesteps = torch.flip(self.timesteps, dims=[0]).contiguous()
        self.sigmas = torch.flip(self.sigmas, dims=[0]).contiguous()

def apply_frame_deletion_attack(video, deletion_ratio=0.3, seed=None):
    """
    对视频执行“帧删除攻击”模拟：
    - 保留第 0 帧不变
    - 从剩余帧中随机抽取 deletion_ratio 比例的帧
    - 将这些被删除的帧替换为同尺寸的全 0 帧

    参数:
        video:
            load_video(video_path) 读取得到的视频帧序列。
            通常是 list[np.ndarray] / list[PIL.Image.Image] / list[torch.Tensor]。
        deletion_ratio:
            除首帧外需要替换为全 0 帧的比例，默认 0.3。
        seed:
            随机种子；传入后可复现实验。

    返回:
        attacked_video:
            替换后的新视频帧序列，长度与原视频一致。
        deleted_indices:
            被替换为全 0 帧的帧下标列表。
    """
    import random
    import numpy as np
    from PIL import Image

    if not 0.0 <= deletion_ratio <= 1.0:
        raise ValueError(f"deletion_ratio must be in [0, 1], got {deletion_ratio}")

    if len(video) <= 1:
        return list(video), []

    rng = random.Random(seed)
    candidate_indices = list(range(1, len(video)))
    num_delete = int(round(len(candidate_indices) * deletion_ratio))

    if num_delete == 0:
        return list(video), []

    deleted_indices = sorted(rng.sample(candidate_indices, num_delete))

    def build_zero_frame(frame):
        if isinstance(frame, Image.Image):
            zero_np = np.zeros((frame.height, frame.width, len(frame.getbands())), dtype=np.uint8)
            return Image.fromarray(zero_np, mode=frame.mode)

        if torch.is_tensor(frame):
            return torch.zeros_like(frame)

        frame_np = np.asarray(frame)
        return np.zeros_like(frame_np)

    attacked_video = list(video)
    for idx in deleted_indices:
        attacked_video[idx] = build_zero_frame(video[idx])

    return attacked_video, deleted_indices

def acc(args, watermark, gt_path=None):
    if gt_path is None:
        gt_path = get_arg(args, "watermark_gt_path")

    gt_bits = _load_bits(gt_path)
    wm_bits = _bits_from_tensor(watermark)

    assert wm_bits.numel() == len(gt_bits)

    accuracy = _compute_accuracy_from_bits(wm_bits, gt_bits)
    print("Accuracy:", accuracy)
    return accuracy

# 3. 主程序
@torch.inference_mode()
def extract_noise_from_video(args, model_id, image_path, video_path, prompt, pipe=None):
    device = get_arg(args, "device")
    dtype = torch.bfloat16

    if pipe is None:
        print(f"Loading model: {model_id}")
        pipe = _load_extract_pipe(args)

    print("Encoding video to latents...")

    video = load_video(video_path)
    deletion_ratio = get_arg(args, "frame_deletion_ratio")
    deletion_seed = get_arg(args, "frame_deletion_seed")
    if deletion_ratio > 0.0:
        video, deleted_indices = apply_frame_deletion_attack(
            video,
            deletion_ratio=deletion_ratio,
            seed=deletion_seed,
        )
        print(f"Applied frame deletion attack to {len(deleted_indices)} frames")

    video_process = VideoProcessor(vae_scale_factor=pipe.vae.config.scale_factor_spatial)
    video_tensor = video_process.preprocess_video(
        video,
        width=get_arg(args, "width"),
        height=get_arg(args, "height"),
    ).to(device, dtype=torch.bfloat16)
    latents = pipe.vae.encode(video_tensor).latent_dist.mode()

    z_dim = pipe.vae.config.z_dim
    latents_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, z_dim, 1, 1, 1).to(device, dtype)
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, z_dim, 1, 1, 1).to(device, dtype)

    latents = (latents - latents_mean) * latents_std

    condition_image = _prepare_condition_image(
        image_path=image_path,
        width=get_arg(args, "width"),
        height=get_arg(args, "height"),
    )
    if condition_image is None and not is_t2v_task(args):
        condition_image = video[0]

    observed_num_frames = int(len(video))
    kwargs = {
        "prompt": prompt,
        "negative_prompt": get_arg(args, "negative_prompt"),
        "height": get_arg(args, "height"),
        "width": get_arg(args, "width"),
        "num_frames": observed_num_frames,
        "num_inference_steps": get_arg(args, "num_inversion_steps"),
        "guidance_scale": get_arg(args, "extract_guidance_scale", get_arg(args, "guidance_scale")),
        "latents": latents,
        "output_type": "latent",
        "return_dict": False,
    }
    if not is_t2v_task(args):
        kwargs["image"] = condition_image

    autocast_device = "cuda" if str(device).startswith("cuda") else "cpu"
    with torch.inference_mode(), torch.autocast(autocast_device, dtype=dtype):
        inverted_noise = pipe(**kwargs)[0]

    return inverted_noise


def extract(args, key=None, sample_name=None, video_path=None, image_path=None, prompt=None, pipe=None, evaluate=True):
    print("start extract:")
    device = get_arg(args, "device")
    model_id = get_arg(args, "model_id")

    gt_path = None
    sample_paths = None
    if sample_name is not None:
        sample_paths = _resolve_sample_paths(args, sample_name)
        video_path = sample_paths["video_path"] if video_path is None else Path(video_path)
        image_path = _select_condition_image_path(sample_paths) if image_path is None else Path(image_path)
        prompt = sample_paths["prompt"] if prompt is None else prompt
        gt_path = sample_paths["watermark_path"]
        if key is None:
            key = _load_key_bytes(sample_paths["key_path"])
    else:
        single_paths = _resolve_single_extract_paths(args)
        video_path = single_paths["video_path"] if video_path is None else Path(video_path)
        image_path = single_paths["image_path"] if image_path is None else Path(image_path)
        prompt = single_paths["prompt"] if prompt is None else prompt
        gt_path = single_paths["watermark_path"]

    if key is None:
        secret_key_path = single_paths["key_path"] if sample_name is None else Path(get_arg(args, "secret_key_path"))
        key = _load_key_bytes(secret_key_path)

    attack_video_used = False
    if sample_paths is not None:
        video_path, attack_video_used = _prepare_attack_video(args, sample_paths, video_path)

    video_frames = load_video(str(video_path))
    inverted_noise = extract_noise_from_video(
        args,
        model_id,
        image_path=image_path,
        video_path=str(video_path),
        prompt=prompt,
        pipe=pipe,
    )
    extract_wm = WanVideoMask(
        key=key,
        device=device,
        aggregate_mode=get_arg(args, "latent_aggregate_mode", "bayes"),
    )
    watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
    grouped_spec = resolve_grouped_capacity_spec(watermark_mode)
    temporal_group_weights = None
    temporal_group_weight_meta = {"enabled": False, "reason": "not_loaded"}
    if watermark_mode == "group8x6":
        frame_scores = extract_wm._extract_framewise_group_scores_8x(inverted_noise)
        temporal_group_weights, temporal_group_weight_meta = _load_temporal_group_weights(
            sample_paths,
            expected_count=frame_scores.shape[0],
            device=device,
        )
        avg_watermark, avg_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="avg",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        bayes_watermark, bayes_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="bayes",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (0, 8, inverted_noise.shape[-2] // 2, inverted_noise.shape[-1] // 2)
            framewise_bits = torch.empty(empty_shape, dtype=torch.uint8, device=device)
            framewise_confidence = torch.empty(empty_shape, dtype=torch.float32, device=device)
        else:
            framewise_bits = (frame_scores >= 0.0).to(torch.uint8)
            framewise_confidence = torch.tanh(frame_scores.abs() * extract_wm.confidence_scale).clamp(0.0, 1.0)
        latent_mode = get_arg(args, "latent_aggregate_mode", "bayes")
        latent_watermark = avg_watermark if latent_mode == "avg" else bayes_watermark
        latent_confidence = avg_confidence if latent_mode == "avg" else bayes_confidence
    elif watermark_mode == "group12x4":
        frame_scores = extract_wm._extract_framewise_group_scores_12x(inverted_noise)
        temporal_group_weights, temporal_group_weight_meta = _load_temporal_group_weights(
            sample_paths,
            expected_count=frame_scores.shape[0],
            device=device,
        )
        avg_watermark, avg_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="avg",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        bayes_watermark, bayes_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="bayes",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (0, 12, inverted_noise.shape[-2] // 2, inverted_noise.shape[-1] // 2)
            framewise_bits = torch.empty(empty_shape, dtype=torch.uint8, device=device)
            framewise_confidence = torch.empty(empty_shape, dtype=torch.float32, device=device)
        else:
            framewise_bits = (frame_scores >= 0.0).to(torch.uint8)
            framewise_confidence = torch.tanh(frame_scores.abs() * extract_wm.confidence_scale).clamp(0.0, 1.0)
        latent_mode = get_arg(args, "latent_aggregate_mode", "bayes")
        latent_watermark = avg_watermark if latent_mode == "avg" else bayes_watermark
        latent_confidence = avg_confidence if latent_mode == "avg" else bayes_confidence
    elif watermark_mode == "group16x3":
        frame_scores = extract_wm._extract_framewise_group_scores_16x(inverted_noise)
        temporal_group_weights, temporal_group_weight_meta = _load_temporal_group_weights(
            sample_paths,
            expected_count=frame_scores.shape[0],
            device=device,
        )
        avg_watermark, avg_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="avg",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        bayes_watermark, bayes_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="bayes",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (0, 16, inverted_noise.shape[-2] // 2, inverted_noise.shape[-1] // 2)
            framewise_bits = torch.empty(empty_shape, dtype=torch.uint8, device=device)
            framewise_confidence = torch.empty(empty_shape, dtype=torch.float32, device=device)
        else:
            framewise_bits = (frame_scores >= 0.0).to(torch.uint8)
            framewise_confidence = torch.tanh(frame_scores.abs() * extract_wm.confidence_scale).clamp(0.0, 1.0)
        latent_mode = get_arg(args, "latent_aggregate_mode", "bayes")
        latent_watermark = avg_watermark if latent_mode == "avg" else bayes_watermark
        latent_confidence = avg_confidence if latent_mode == "avg" else bayes_confidence
    else:
        frame_scores = extract_wm._extract_framewise_group_scores(inverted_noise)
        temporal_group_weights, temporal_group_weight_meta = _load_temporal_group_weights(
            sample_paths,
            expected_count=frame_scores.shape[0],
            device=device,
        )
        avg_watermark, avg_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="avg",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        bayes_watermark, bayes_confidence = _aggregate_frame_scores(
            frame_scores,
            aggregate_mode="bayes",
            aggregate_temperature=extract_wm.aggregate_temperature,
            aggregate_clip=extract_wm.aggregate_clip,
            confidence_scale=extract_wm.confidence_scale,
            device=device,
            frame_weights=temporal_group_weights,
        )
        if frame_scores.shape[0] == 0:
            empty_shape = (0, inverted_noise.shape[-2] // 2, inverted_noise.shape[-1] // 2)
            framewise_bits = torch.empty(empty_shape, dtype=torch.uint8, device=device)
            framewise_confidence = torch.empty(empty_shape, dtype=torch.float32, device=device)
        else:
            framewise_bits = (frame_scores >= 0.0).to(torch.uint8)
            framewise_confidence = torch.tanh(frame_scores.abs() * extract_wm.confidence_scale).clamp(0.0, 1.0)

        latent_mode = get_arg(args, "latent_aggregate_mode", "bayes")
        latent_watermark = avg_watermark if latent_mode == "avg" else bayes_watermark
        latent_confidence = avg_confidence if latent_mode == "avg" else bayes_confidence
    watermark = latent_watermark
    original_latent_confidence = latent_confidence.clone()
    avg_bits_flat = _bits_from_tensor(avg_watermark)
    bayes_bits_flat = _bits_from_tensor(bayes_watermark)
    latent_bits_flat = _bits_from_tensor(latent_watermark)
    fused_bits_flat = _bits_from_tensor(watermark)
    repaired_meta = {
        "enabled": False,
        "repaired_groups": 0,
        "flipped_bit_indices": [],
    }
    base_parity_score = None
    weighted_parity_score = None
    frame_parity_scores = None
    avg_mean_confidence = _mean_confidence(avg_confidence)
    bayes_mean_confidence = _mean_confidence(bayes_confidence)
    latent_mean_confidence = float(original_latent_confidence.float().mean().item())
    final_mean_confidence = latent_mean_confidence
    selected_result_source = "latent"

    report = None
    if gt_path is not None:
        gt_bits = _load_gt_bits(args, gt_path)
        avg_accuracy = _compute_accuracy_from_bits(avg_bits_flat, gt_bits)
        bayes_accuracy = _compute_accuracy_from_bits(bayes_bits_flat, gt_bits)
        latent_accuracy = _compute_accuracy_from_bits(latent_bits_flat, gt_bits)
        fused_accuracy = _compute_accuracy_from_bits(fused_bits_flat, gt_bits)
        attack_prepare_diagnostic = _load_attack_prepare_diagnostic(sample_paths)
        framewise_latent_diagnostic = _compute_framewise_latent_diagnostics(
            framewise_bits=framewise_bits,
            framewise_confidence=framewise_confidence,
            gt_bits=gt_bits,
            final_bits_flat=fused_bits_flat,
            avg_accuracy=avg_accuracy,
            bayes_accuracy=bayes_accuracy,
            latent_accuracy=latent_accuracy,
            fused_accuracy=fused_accuracy,
        )
        shuffle_nonce_alignment_diagnostic = _compute_shuffle_nonce_alignment_diagnostic(
            attack_prepare_diagnostic,
            framewise_latent_diagnostic,
        )
        no_unified_temporal_diagnostic = {
            "enabled": bool(
                attack_prepare_diagnostic is not None
                and attack_prepare_diagnostic.get("ablation") == "no_unified_temporal_module"
            ),
            "purpose": (
                "Diagnose why watermark accuracy can remain high without the unified temporal "
                "recovery module."
            ),
            "interpretation_hint": (
                "If framewise mean accuracy is already high, the shuffled frames still carry "
                "detectable watermark bias individually. If fused accuracy is much higher than "
                "mean frame accuracy, the result is mainly from multi-frame aggregation."
            ),
            "attack_prepare": attack_prepare_diagnostic,
            "framewise_latent": framewise_latent_diagnostic,
            "shuffle_nonce_alignment": shuffle_nonce_alignment_diagnostic,
        }

        report = {
            "sample_stem": None if sample_paths is None else sample_paths["stem"],
            "prompt": prompt,
            "video_path": str(video_path),
            "conditioning_image_path": None if image_path is None else str(image_path),
            "watermark_path": str(gt_path),
            "observed_video_frame_count": int(len(video_frames)),
            "attack_video_used": attack_video_used,
            "compression_crf": get_arg(args, "compression_crf"),
            "temporal_group_weight_meta": temporal_group_weight_meta,
            "frame_parity_scores": None if frame_parity_scores is None else [float(x) for x in frame_parity_scores.tolist()],
            "base_parity_score": base_parity_score,
            "weighted_parity_score": weighted_parity_score,
            "syndrome_agreement_before": base_parity_score,
            "syndrome_agreement_after": weighted_parity_score,
            "repaired_meta": repaired_meta,
            "avg_mean_confidence": avg_mean_confidence,
            "bayes_mean_confidence": bayes_mean_confidence,
            "latent_mean_confidence": latent_mean_confidence,
            "final_mean_confidence": final_mean_confidence,
            "selected_result_source": selected_result_source,
            "avg_accuracy": avg_accuracy,
            "bayes_accuracy": bayes_accuracy,
            "latent_accuracy": latent_accuracy,
            "fused_accuracy": fused_accuracy,
            "no_unified_temporal_diagnostic": no_unified_temporal_diagnostic,
            "framewise_latent_diagnostic": framewise_latent_diagnostic,
            "shuffle_nonce_alignment_diagnostic": shuffle_nonce_alignment_diagnostic,
        }

        if sample_paths is not None:
            _save_bits_tensor(avg_bits_flat, sample_paths["avg_bits_path"])
            _save_bits_tensor(bayes_bits_flat, sample_paths["bayes_bits_path"])
            _save_bits_tensor(latent_bits_flat, sample_paths["latent_bits_path"])
            _save_bits_tensor(fused_bits_flat, sample_paths["fused_bits_path"])
            write_json(report, sample_paths["extract_report_path"])

        if evaluate:
            print("Accuracy:", fused_accuracy)

    return watermark if report is None else {"watermark": watermark, "report": report}


def extract_batch(args, limit=None):
    limit = get_arg(args, "batch_limit") if limit is None else limit
    pipe = _load_extract_pipe(args)
    results = []

    try:
        for sample_name in list_experiment_samples(args, limit=limit):
            sample_paths = _resolve_sample_paths(args, sample_name)
            key = _load_key_bytes(sample_paths["key_path"])
            prompt = sample_paths["prompt"]
            extract_result = extract(
                args,
                key=key,
                sample_name=sample_name,
                prompt=prompt,
                pipe=pipe,
                evaluate=False,
            )
            report = extract_result["report"] if isinstance(extract_result, dict) else None
            accuracy = None if report is None else report["fused_accuracy"]
            results.append(
                {
                    "stem": sample_name,
                    "accuracy": accuracy,
                    "avg_accuracy": None if report is None else report.get("avg_accuracy"),
                    "bayes_accuracy": None if report is None else report.get("bayes_accuracy"),
                    "latent_accuracy": None if report is None else report["latent_accuracy"],
                    "avg_mean_confidence": None if report is None else report.get("avg_mean_confidence"),
                    "bayes_mean_confidence": None if report is None else report.get("bayes_mean_confidence"),
                    "latent_mean_confidence": None if report is None else report.get("latent_mean_confidence"),
                    "final_mean_confidence": None if report is None else report.get("final_mean_confidence"),
                    "selected_result_source": None if report is None else report.get("selected_result_source"),
                }
            )
            _cleanup_cuda(get_arg(args, "device"))
    finally:
        _release_extract_pipe(pipe, device=get_arg(args, "device"))

    summary = {
        "num_samples": len(results),
        "compression_crf": get_arg(args, "compression_crf"),
        "latent_aggregate_mode": get_arg(args, "latent_aggregate_mode", "bayes"),
        "average_fused_accuracy": _safe_mean([item["accuracy"] for item in results]),
        "average_avg_accuracy": _safe_mean([item["avg_accuracy"] for item in results]),
        "average_bayes_accuracy": _safe_mean([item["bayes_accuracy"] for item in results]),
        "average_avg_mean_confidence": _safe_mean([item["avg_mean_confidence"] for item in results]),
        "average_bayes_mean_confidence": _safe_mean([item["bayes_mean_confidence"] for item in results]),
        "average_latent_mean_confidence": _safe_mean([item["latent_mean_confidence"] for item in results]),
        "average_final_mean_confidence": _safe_mean([item["final_mean_confidence"] for item in results]),
        "samples": results,
    }
    write_json(summary, get_experiment_root(args) / "batch_extract_summary.json")

    return results
