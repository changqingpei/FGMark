from __future__ import annotations

import importlib
import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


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


def _ensure_fg_repo_on_path(fg_repo: str | Path) -> None:
    repo_path = Path(fg_repo).expanduser().resolve()
    candidates = [repo_path]
    if repo_path.name == "temporal_recovery" and repo_path.parent.name == "wanMark":
        candidates.append(repo_path.parent.parent)
    elif (repo_path / "wanMark").is_dir():
        candidates.append(repo_path)

    for candidate in reversed(candidates):
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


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
    fix_first_frame: bool = True,
    enable_first_frame_anchor: bool = True,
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
            "fix_first_frame": bool(fix_first_frame),
            "enable_first_frame_anchor": bool(enable_first_frame_anchor),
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
