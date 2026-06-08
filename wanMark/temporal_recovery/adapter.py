from __future__ import annotations

import importlib
import gc
import json
import shutil
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from wanMark.watermark.videoseal_bridge import release_first_frame_model
from wanMark.watermark.first_frame_locator import (
    resolve_expected_first_frame_bits,
    scan_first_frame_reference_candidates,
)


_MODULE_CACHE: dict[str, Any] = {}
_REORDER_MODEL_CACHE: dict[tuple[str, str, str | None, str], tuple[Any, Any]] = {}

_MODULE_ALIASES = {
    "full_shuffle_no_anchor_reorder_test": "reorder_recovery",
    "segmented_shuffle_sort_test": "anchored_reorder_recovery",
    "knn_flow_insert_detection": "insertion_detection",
    "gap_flow_delete_detection": "deletion_detection",
    "shuffle_detection": "reorder_detection",
    "anchor_frame_flow_analysis": "flow_consistency",
    "no_anchor_reorder_core": "reorder_core",
}


def _cleanup_cuda(device: str | None = None) -> None:
    if device is None:
        return
    if str(device).startswith("cuda") and np is not None:
        try:
            import torch
        except Exception:
            return
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def release_fg_cached_models() -> None:
    devices: set[str] = set()
    for cache_key, cached_value in list(_REORDER_MODEL_CACHE.items()):
        device = None if len(cache_key) < 4 else cache_key[3]
        if device is not None:
            devices.add(str(device))
        model = cached_value[0] if isinstance(cached_value, tuple) and cached_value else None
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        del cached_value
    _REORDER_MODEL_CACHE.clear()
    gc.collect()
    for device in devices:
        _cleanup_cuda(device)


def _import_fg_module(fg_repo: str | Path, module_name: str):
    del fg_repo
    package_module = _MODULE_ALIASES.get(module_name, module_name)
    qualified_name = f"wanMark.temporal_recovery.{package_module}"
    if qualified_name not in _MODULE_CACHE:
        _MODULE_CACHE[qualified_name] = importlib.import_module(qualified_name)
    return _MODULE_CACHE[qualified_name]


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _reset_output_dir_for_fresh_fg_run(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def _load_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    reader = imageio.get_reader(str(video_path), format="ffmpeg")
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 16))
    frames = [frame for frame in reader]
    reader.close()
    return frames, fps


def _save_video_frames(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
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


def _build_first_frame_args(
    *,
    device: str,
    videoseal_repo: str | Path,
    first_frame_model_name: str,
    first_frame_bits: int,
    first_frame_locator_threshold: float,
    first_frame_locator_margin: float,
    first_frame_locator_score_threshold: float,
):
    class _Args:
        pass

    args = _Args()
    args.device = device
    args.videoseal_repo = str(Path(videoseal_repo).expanduser().resolve())
    args.first_frame_model_name = str(first_frame_model_name)
    args.first_frame_bits = int(first_frame_bits)
    args.first_frame_locator_threshold = float(first_frame_locator_threshold)
    args.first_frame_locator_margin = float(first_frame_locator_margin)
    args.first_frame_locator_score_threshold = float(first_frame_locator_score_threshold)
    return args


def _rotate_records_to_start_with_index(records: list[dict[str, Any]], start_index: int) -> list[dict[str, Any]]:
    if not records:
        return []
    if start_index < 0 or start_index >= len(records):
        raise IndexError(f"start_index out of range: {start_index}")
    return records[start_index:] + records[:start_index]


def _write_order_index_csv(path: Path, records: list[dict[str, Any]], index_name: str) -> None:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([index_name, "original_idx", "shuffled_pos"])
        for order_idx, record in enumerate(records):
            writer.writerow([order_idx, record.get("original_idx"), record.get("shuffled_pos")])


def _compute_pairwise_order_accuracy(records: list[dict[str, Any]]) -> float:
    original_indices = [int(record["original_idx"]) for record in records]
    correct = 0
    total = 0
    for i in range(len(original_indices)):
        for j in range(i + 1, len(original_indices)):
            total += 1
            if original_indices[i] <= original_indices[j]:
                correct += 1
    if total == 0:
        return 1.0
    return float(correct / total)


def _summarize_recovered_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "num_frames": 0,
            "exact_match_count": 0,
            "exact_match_ratio": 0.0,
            "mean_absolute_rank_error": 0.0,
            "max_absolute_rank_error": 0,
            "pairwise_order_accuracy": 1.0,
            "recovered_original_indices": [],
        }

    original_indices = [int(record["original_idx"]) for record in records]
    abs_rank_errors = [abs(rank - original_idx) for rank, original_idx in enumerate(original_indices)]
    exact_match_count = sum(1 for rank, original_idx in enumerate(original_indices) if rank == original_idx)
    return {
        "num_frames": int(len(records)),
        "exact_match_count": int(exact_match_count),
        "exact_match_ratio": float(exact_match_count / len(records)),
        "mean_absolute_rank_error": float(sum(abs_rank_errors) / len(abs_rank_errors)),
        "max_absolute_rank_error": int(max(abs_rank_errors)),
        "pairwise_order_accuracy": _compute_pairwise_order_accuracy(records),
        "recovered_original_indices": original_indices,
    }


def _apply_videoseal_first_frame_constraint(
    *,
    output_dir: Path,
    raw_video_path: Path,
    videoseal_repo: str | Path,
    device: str,
    first_frame_model_name: str,
    first_frame_bits: int,
    first_frame_payload_path: str | Path | None = None,
    key_bytes: bytes | None = None,
    first_frame_locator_threshold: float = 0.83,
    first_frame_locator_margin: float = 0.05,
    first_frame_locator_score_threshold: float = 0.66,
) -> dict[str, Any]:
    raw_frames, fps = _load_video_frames(raw_video_path)
    if not raw_frames:
        raise RuntimeError(f"raw shuffled video contains no frames: {raw_video_path}")

    first_frame_args = _build_first_frame_args(
        device=device,
        videoseal_repo=videoseal_repo,
        first_frame_model_name=first_frame_model_name,
        first_frame_bits=int(first_frame_bits),
        first_frame_locator_threshold=float(first_frame_locator_threshold),
        first_frame_locator_margin=float(first_frame_locator_margin),
        first_frame_locator_score_threshold=float(first_frame_locator_score_threshold),
    )
    expected_bits, expected_meta = resolve_expected_first_frame_bits(
        expected_payload_bits=int(first_frame_bits),
        payload_path=first_frame_payload_path,
        key_bytes=key_bytes,
    )

    try:
        selected_candidate, locator_meta = scan_first_frame_reference_candidates(
            args=first_frame_args,
            frames=raw_frames,
            expected_bits=expected_bits,
            force_best=True,
        )
    finally:
        release_first_frame_model(first_frame_args)

    selected_shuffled_pos = None if selected_candidate is None else int(selected_candidate["frame_index"])
    heuristic_records = []
    order_path = output_dir / "heuristic_recovered_order.csv"
    if order_path.exists():
        import csv

        with open(order_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                heuristic_records.append(
                    {
                        "original_idx": int(row["original_idx"]),
                        "shuffled_pos": int(row["shuffled_pos"]),
                    }
                )

    rotated_video_path = None
    constrained_order_path = None
    constrained_summary = None
    selected_rank_in_heuristic = None
    selected_rank_in_reverse = None
    source_order = "heuristic"
    used_reverse_orientation = False

    if selected_shuffled_pos is not None and heuristic_records:
        for idx, record in enumerate(heuristic_records):
            if int(record["shuffled_pos"]) == int(selected_shuffled_pos):
                selected_rank_in_heuristic = idx
                break

        reverse_records = list(reversed(heuristic_records))
        if selected_rank_in_heuristic is not None:
            selected_rank_in_reverse = len(heuristic_records) - 1 - selected_rank_in_heuristic
            chosen_records = heuristic_records
            chosen_rank = selected_rank_in_heuristic
            if selected_rank_in_reverse < selected_rank_in_heuristic:
                chosen_records = reverse_records
                chosen_rank = selected_rank_in_reverse
                source_order = "reverse"
                used_reverse_orientation = True

            rotated_records = _rotate_records_to_start_with_index(chosen_records, chosen_rank)
            rotated_frames = [raw_frames[int(record["shuffled_pos"])] for record in rotated_records]
            rotated_video_path = output_dir / "videoseal_first_frame_recovered.mp4"
            _save_video_frames(rotated_frames, rotated_video_path, fps=fps)

            constrained_order_path = output_dir / "videoseal_first_frame_recovered_order.csv"
            _write_order_index_csv(constrained_order_path, rotated_records, "recovered_rank")
            constrained_summary = _summarize_recovered_records(rotated_records)

    elif selected_shuffled_pos is not None:
        rotated_frames = raw_frames[selected_shuffled_pos:] + raw_frames[:selected_shuffled_pos]
        rotated_video_path = output_dir / "videoseal_first_frame_recovered.mp4"
        _save_video_frames(rotated_frames, rotated_video_path, fps=fps)

    return {
        "expected_meta": expected_meta,
        "locator_meta": locator_meta,
        "selected_frame_index": selected_shuffled_pos,
        "selected_rank_in_heuristic": selected_rank_in_heuristic,
        "selected_rank_in_reverse": selected_rank_in_reverse,
        "source_order": source_order,
        "used_reverse_orientation": used_reverse_orientation,
        "rotated_video_path": None if rotated_video_path is None else rotated_video_path,
        "constrained_order_path": None if constrained_order_path is None else constrained_order_path,
        "constrained_summary": constrained_summary,
    }


def _build_shared_overrides(
    *,
    fg_repo: str | Path,
    fg_cfg: str | Path,
    fg_checkpoint: str | Path,
    device: str,
    input_video: str | Path,
    output_dir: str | Path,
    max_frames: int | None,
) -> dict[str, Any]:
    _ensure_fg_repo_on_path(fg_repo)
    return {
        "cfg": str(Path(fg_cfg).expanduser().resolve()),
        "path": str(Path(fg_checkpoint).expanduser().resolve()),
        "url": None,
        "device": device,
        "input_video": str(Path(input_video).expanduser().resolve()),
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "max_frames": max_frames,
    }


def _get_reorder_model(task_module, args):
    cache_key = (
        str(getattr(args, "cfg", "")),
        str(getattr(args, "path", "")),
        None if getattr(args, "url", None) is None else str(getattr(args, "url")),
        str(getattr(args, "device", "")),
    )
    if cache_key not in _REORDER_MODEL_CACHE:
        _REORDER_MODEL_CACHE[cache_key] = task_module.load_model(args)
    return _REORDER_MODEL_CACHE[cache_key]


def run_fg_full_shuffle_reorder(
    *,
    fg_repo: str | Path,
    fg_cfg: str | Path,
    fg_checkpoint: str | Path,
    device: str,
    input_video: str | Path,
    output_dir: str | Path,
    max_frames: int | None = None,
    seed: int = 0,
    pair_mode: str = "visual_knn",
    visual_knn_neighbors: int = 6,
    visual_feature_size: int = 32,
    adjacency_uncertainty_weight: float = 0.2,
    two_opt_passes: int = 5,
) -> dict[str, Any]:
    reorder_task = _import_fg_module(fg_repo, "reorder_recovery")
    output_dir = Path(output_dir).expanduser().resolve()
    _reset_output_dir_for_fresh_fg_run(output_dir)

    args = reorder_task.build_reorder_args(
        shared_overrides=_build_shared_overrides(
            fg_repo=fg_repo,
            fg_cfg=fg_cfg,
            fg_checkpoint=fg_checkpoint,
            device=device,
            input_video=input_video,
            output_dir=output_dir,
            max_frames=max_frames,
        ),
        task_overrides={
            "seed": int(seed),
            "pair_mode": str(pair_mode),
            "visual_knn_neighbors": int(visual_knn_neighbors),
            "visual_feature_size": int(visual_feature_size),
            "adjacency_uncertainty_weight": float(adjacency_uncertainty_weight),
            "two_opt_passes": int(two_opt_passes),
        },
    )
    reorder_task.validate_args(args)
    model, model_device = _get_reorder_model(reorder_task, args)
    result = reorder_task.run_test(args, model=model, device=model_device, output_dir_override=output_dir)
    actual_output_dir = Path(result["output_dir"]).resolve()
    summary = _load_json(actual_output_dir / "summary.json")
    return {
        "output_dir": actual_output_dir,
        "summary_path": actual_output_dir / "summary.json",
        "summary": summary,
        "raw_video_path": actual_output_dir / "fully_shuffled.mp4",
        "processed_video_path": actual_output_dir / "heuristic_recovered.mp4",
        "oracle_video_path": actual_output_dir / "oracle_best_recovered.mp4",
    }


def run_fg_full_shuffle_reorder_with_videoseal_locator(
    *,
    fg_repo: str | Path,
    fg_cfg: str | Path,
    fg_checkpoint: str | Path,
    device: str,
    input_video: str | Path,
    output_dir: str | Path,
    videoseal_repo: str | Path,
    first_frame_model_name: str,
    first_frame_bits: int,
    first_frame_payload_path: str | Path | None = None,
    key_bytes: bytes | None = None,
    max_frames: int | None = None,
    seed: int = 0,
    pair_mode: str = "visual_knn",
    visual_knn_neighbors: int = 6,
    visual_feature_size: int = 32,
    adjacency_uncertainty_weight: float = 0.2,
    two_opt_passes: int = 5,
    first_frame_locator_threshold: float = 0.83,
    first_frame_locator_margin: float = 0.05,
    first_frame_locator_score_threshold: float = 0.66,
) -> dict[str, Any]:
    base_result = run_fg_full_shuffle_reorder(
        fg_repo=fg_repo,
        fg_cfg=fg_cfg,
        fg_checkpoint=fg_checkpoint,
        device=device,
        input_video=input_video,
        output_dir=output_dir,
        max_frames=max_frames,
        seed=seed,
        pair_mode=pair_mode,
        visual_knn_neighbors=visual_knn_neighbors,
        visual_feature_size=visual_feature_size,
        adjacency_uncertainty_weight=adjacency_uncertainty_weight,
        two_opt_passes=two_opt_passes,
    )

    locator_result = _apply_videoseal_first_frame_constraint(
        output_dir=base_result["output_dir"],
        raw_video_path=Path(base_result["raw_video_path"]),
        videoseal_repo=videoseal_repo,
        device=device,
        first_frame_model_name=first_frame_model_name,
        first_frame_bits=int(first_frame_bits),
        first_frame_payload_path=first_frame_payload_path,
        key_bytes=key_bytes,
        first_frame_locator_threshold=float(first_frame_locator_threshold),
        first_frame_locator_margin=float(first_frame_locator_margin),
        first_frame_locator_score_threshold=float(first_frame_locator_score_threshold),
    )

    summary = dict(base_result["summary"])
    summary_block = dict(summary.get("summary", {}))
    summary_block["videoseal_locator"] = {
        "enabled": True,
        "selected_frame_index": locator_result["selected_frame_index"],
        "selected_rank_in_heuristic": locator_result["selected_rank_in_heuristic"],
        "selected_rank_in_reverse": locator_result["selected_rank_in_reverse"],
        "source_order": locator_result["source_order"],
        "used_reverse_orientation": locator_result["used_reverse_orientation"],
        "locator_meta": locator_result["locator_meta"],
        "expected_meta": locator_result["expected_meta"],
        "constrained_summary": locator_result["constrained_summary"],
        "rotated_video_path": None
        if locator_result["rotated_video_path"] is None
        else str(locator_result["rotated_video_path"]),
    }
    summary["summary"] = summary_block

    with open(base_result["summary_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    processed_video_path = (
        locator_result["rotated_video_path"]
        if locator_result["rotated_video_path"] is not None
        else base_result["processed_video_path"]
    )
    return {
        **base_result,
        "summary": summary,
        "processed_video_path": processed_video_path,
        "videoseal_locator_meta": locator_result["locator_meta"],
        "videoseal_locator_selected_frame_index": locator_result["selected_frame_index"],
        "videoseal_constrained_order_path": locator_result["constrained_order_path"],
    }


def run_fg_insert_simulation(
    *,
    fg_repo: str | Path,
    fg_cfg: str | Path,
    fg_checkpoint: str | Path,
    device: str,
    input_video: str | Path,
    output_dir: str | Path,
    max_frames: int | None = None,
    clean_probability_keep_threshold: float = 0.75,
    insert_ratio: float = 40.0 / 61.0,
    insert_mode: str = "noise",
    seed: int = 0,
    feature_size: int = 48,
    knn_neighbors: int = 5,
    edge_scale: float = 1.0,
    flow_size: int = 180,
    rescue_z: float = 3.0,
) -> dict[str, Any]:
    insert_task = _import_fg_module(fg_repo, "insertion_detection")
    output_dir = Path(output_dir).expanduser().resolve()
    _reset_output_dir_for_fresh_fg_run(output_dir)

    args = insert_task.build_insert_args(
        shared_overrides=_build_shared_overrides(
            fg_repo=fg_repo,
            fg_cfg=fg_cfg,
            fg_checkpoint=fg_checkpoint,
            device=device,
            input_video=input_video,
            output_dir=output_dir,
            max_frames=max_frames,
        ),
        task_overrides={
            "clean_probability_keep_threshold": float(clean_probability_keep_threshold),
            "simulate_random_insertion": True,
            "insert_ratio": float(insert_ratio),
            "insert_mode": str(insert_mode),
            "seed": int(seed),
            "feature_size": int(feature_size),
            "knn_neighbors": int(knn_neighbors),
            "edge_scale": float(edge_scale),
            "flow_size": int(flow_size),
            "rescue_z": float(rescue_z),
        },
    )
    insert_task.validate_insert_args(args)
    insert_task.run_insert_mode(args)
    summary = _load_json(output_dir / "summary.json")
    return {
        "output_dir": output_dir,
        "summary_path": output_dir / "summary.json",
        "summary": summary,
        "raw_video_path": output_dir / "observed_input.mp4",
        "processed_video_path": output_dir / "recommended_output.mp4",
    }


def run_fg_delete_simulation(
    *,
    fg_repo: str | Path,
    fg_cfg: str | Path,
    fg_checkpoint: str | Path,
    device: str,
    input_video: str | Path,
    output_dir: str | Path,
    max_frames: int | None = None,
    clean_probability_keep_threshold: float = 0.75,
    missing_ratio: float = 28.0 / 61.0,
    seed: int = 0,
    flow_size: int = 180,
    baseline_lower_fraction: float = 0.4,
    static_percentile: float = 35.0,
    window_size_frames: int = 12,
    subgroup_size_frames: int = 4,
    window_stride_frames: int = 4,
) -> dict[str, Any]:
    delete_task = _import_fg_module(fg_repo, "deletion_detection")
    output_dir = Path(output_dir).expanduser().resolve()
    _reset_output_dir_for_fresh_fg_run(output_dir)

    args = delete_task.build_delete_args(
        shared_overrides=_build_shared_overrides(
            fg_repo=fg_repo,
            fg_cfg=fg_cfg,
            fg_checkpoint=fg_checkpoint,
            device=device,
            input_video=input_video,
            output_dir=output_dir,
            max_frames=max_frames,
        ),
        task_overrides={
            "clean_probability_keep_threshold": float(clean_probability_keep_threshold),
            "simulate_random_deletion": True,
            "missing_ratio": float(missing_ratio),
            "seed": int(seed),
            "flow_size": int(flow_size),
            "baseline_lower_fraction": float(baseline_lower_fraction),
            "static_percentile": float(static_percentile),
            "window_size_frames": int(window_size_frames),
            "subgroup_size_frames": int(subgroup_size_frames),
            "window_stride_frames": int(window_stride_frames),
        },
    )
    delete_task.validate_delete_args(args)
    delete_task.run_delete_mode(args)
    summary = _load_json(output_dir / "summary.json")
    return {
        "output_dir": output_dir,
        "summary_path": output_dir / "summary.json",
        "summary": summary,
        "raw_video_path": output_dir / "observed_input.mp4",
        "processed_video_path": output_dir / "observed_input.mp4",
    }
