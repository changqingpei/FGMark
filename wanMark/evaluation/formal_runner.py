from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from wanMark.evaluation.robustness import (
    _build_wan_args,
    _cleanup_cuda,
    _load_json,
    _log_progress,
    run as run_robustness_eval,
)
from wanMark.pipeline.embed import embed_batch
from wanMark.utils.experiment_io import ensure_dir, list_origin_samples, write_json
from wanMark.evaluation.vbench_export import prepare_vbench_i2v_eval


DEFAULT_SPATIAL_ATTACKS = ["no_attack", "crf30", "crf35", "gaussian_std5", "gaussian_sigma1"]
DEFAULT_TEMPORAL_ATTACKS = ["full_frame_shuffle", "insert_count40", "delete_count28", "frame_average2"]
DEFAULT_VBENCH_DIMENSIONS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "aesthetic_quality",
    "imaging_quality",
    "i2v_subject",
]


def _namespace_to_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {key: getattr(args, key) for key in vars(args)}


def _dict_to_namespace(data: dict[str, Any]) -> argparse.Namespace:
    return argparse.Namespace(**data)


def _results_exist(eval_results_dir: Path) -> bool:
    return eval_results_dir.exists() and any(eval_results_dir.glob("*_eval_results.json"))


def _find_latest_eval_result(eval_results_dir: Path) -> Path | None:
    candidates = sorted(eval_results_dir.glob("*_eval_results.json"))
    if not candidates:
        return None
    return candidates[-1]


def _extract_vbench_means(result_json: Path) -> dict[str, float | None]:
    data = json.loads(result_json.read_text(encoding="utf-8"))
    summary: dict[str, float | None] = {}
    for key, value in data.items():
        if isinstance(value, list) and value:
            try:
                summary[key] = float(value[0])
            except Exception:
                summary[key] = None
        else:
            summary[key] = None
    return summary


def _local_vbench_dimension_status() -> dict[str, bool]:
    checks = {
        "subject_consistency": Path("/root/.cache/vbench/dino_model/dino_vitbase16_pretrain.pth").exists()
        or Path("/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth").exists(),
        "background_consistency": Path("/root/.cache/vbench/clip_model/ViT-B-32.pt").exists(),
        "motion_smoothness": Path("/root/.cache/vbench/amt_model/amt-s.pth").exists(),
        "dynamic_degree": Path("/root/.cache/vbench/raft_model/models/raft-things.pth").exists(),
        "aesthetic_quality": Path("/root/.cache/vbench/clip_model/ViT-L-14.pt").exists(),
        "imaging_quality": Path("/root/.cache/vbench/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth").exists(),
        "i2v_subject": Path("/root/.cache/vbench/dino_model/dino_vitbase16_pretrain.pth").exists()
        or Path("/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth").exists(),
        "i2v_background": True,
    }
    return checks


def _resolve_vbench_dimensions(requested: list[str]) -> tuple[list[str], dict[str, bool]]:
    status = _local_vbench_dimension_status()
    dims = [dim for dim in requested if status.get(dim, False)]
    return dims, status


def _run_shell(script_path: Path, cwd: Path) -> None:
    subprocess.run(
        ["bash", str(script_path)],
        cwd=str(cwd),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _run_vbench_bundle(
    *,
    experiment_root_dir: Path,
    batch_image_dir: Path,
    prompt_dir: str | None,
    batch_limit: int,
    latent_watermark_mode: str,
    vbench_eval_name: str,
    vbench_dimensions: list[str],
    vbench_repo: Path,
    ratio: str,
    skip_if_done: bool = True,
) -> dict[str, Any]:
    parser_args = argparse.Namespace(
        experiment_root_dir=str(experiment_root_dir),
        batch_image_dir=str(batch_image_dir),
        prompt_dir=prompt_dir,
        batch_limit=batch_limit,
        vbench_repo=str(vbench_repo),
        vbench_eval_name=vbench_eval_name,
        vbench_ratio=ratio,
        vbench_dimensions=vbench_dimensions,
        vbench_output_dir=None,
        latent_watermark_mode=latent_watermark_mode,
    )

    bundle = prepare_vbench_i2v_eval(parser_args, limit=batch_limit)
    command_path = Path(bundle["command_path"])
    eval_results_dir = Path(bundle["output_root"]) / "eval_results"

    if skip_if_done and _results_exist(eval_results_dir):
        result_json = _find_latest_eval_result(eval_results_dir)
        return {
            "bundle": bundle,
            "skipped": True,
            "eval_results_json": None if result_json is None else str(result_json),
            "metrics": {} if result_json is None else _extract_vbench_means(result_json),
        }

    _run_shell(command_path, cwd=vbench_repo)
    result_json = _find_latest_eval_result(eval_results_dir)
    return {
        "bundle": bundle,
        "skipped": False,
        "eval_results_json": None if result_json is None else str(result_json),
        "metrics": {} if result_json is None else _extract_vbench_means(result_json),
    }


def _prepare_clean_generation(args, clean_root: Path) -> list[str]:
    clean_args = _build_wan_args("embed_batch", clean_root, args)
    clean_args.experiment_root_dir = str(clean_root)
    clean_args.latent_watermark_mode = "clean"
    clean_args.use_first_frame_reference = False
    clean_args.use_chunkyseal = False
    clean_args.overwrite_outputs = False

    sample_names = [
        item["stem"]
        for item in list_origin_samples(clean_args, limit=args.num_samples)
    ]
    _log_progress(f"clean generation start: {len(sample_names)} samples")
    embed_batch(clean_args, limit=args.num_samples, overwrite=False)
    _log_progress("clean generation finished")
    _cleanup_cuda(args.device)
    return sample_names


def _run_watermarked_suite(args, suite_root: Path) -> dict[str, Any]:
    child_args = _namespace_to_dict(args)
    child_args["experiment_name"] = suite_root.name
    child_args["output_root"] = suite_root.parent
    child_args["spatial_attacks"] = ",".join(args.spatial_attacks)
    child_args["temporal_attacks"] = ",".join(args.temporal_attacks)
    child_args["reuse_base_experiment_root"] = None
    run_robustness_eval(_dict_to_namespace(child_args))
    summary_path = suite_root / "overall_summary.json"
    return {} if not summary_path.exists() else _load_json(summary_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal 200-sample evaluation runner for WanMark")
    parser.add_argument(
        "--experiment-name",
        default="formal_eval200_single880",
        type=str,
        help="Formal experiment root name under experiment_data/",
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
    parser.add_argument("--prompt-dir", default=None, type=str)
    parser.add_argument("--task-type", default="i2v", choices=["i2v", "t2v"], type=str)
    parser.add_argument(
        "--t2v-prompt-category-dir",
        default=Path("/root/autodl-tmp/Wan2.2/VBench/prompts/prompts_per_category"),
        type=Path,
    )
    parser.add_argument("--t2v-prompts-per-category", default=10, type=int)
    parser.add_argument("--enable-first-frame-reference", action="store_true")
    parser.add_argument(
        "--model-id",
        default="/root/autodl-tmp/Wan2.2/Wan2.2-TI2V-5B-Diffusers",
        type=str,
    )
    parser.add_argument("--videoseal-repo", default="/root/autodl-tmp/Wan2.2/videoSeal", type=str)
    parser.add_argument("--first-frame-model-name", default="videoseal_1.0", type=str)
    parser.add_argument("--first-frame-bits", default=256, type=int)
    parser.add_argument("--num-samples", default=200, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--fg-device", default="cuda:0", type=str)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=704, type=int)
    parser.add_argument("--num-frames", default=61, type=int)
    parser.add_argument("--num-inference-steps", default=50, type=int)
    parser.add_argument("--num-inversion-steps", default=50, type=int)
    parser.add_argument("--video-fps", default=16, type=int)
    parser.add_argument("--seed", default=20260518, type=int)
    parser.add_argument("--fg-repo", default=Path("/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery"), type=Path)
    parser.add_argument("--fg-cfg", default=Path("/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery/config/eval/spring-M.json"), type=Path)
    parser.add_argument(
        "--fg-checkpoint",
        default=Path("/root/autodl-tmp/Wan2.2/wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth"),
        type=Path,
    )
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
    parser.add_argument(
        "--watermark-capacity-mode",
        default="single_880",
        choices=["single_880", "group12x4"],
        type=str,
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
        help="样本选择池大小；例如设为 200 且 sample-selection-mode=uniform 时，可从前 200 个样本均匀抽取 num_samples 个",
    )
    parser.add_argument("--min-free-gb", default=5.0, type=float)
    parser.add_argument("--cleanup-attack-videos", dest="cleanup_attack_videos", action="store_true")
    parser.add_argument("--no-cleanup-attack-videos", dest="cleanup_attack_videos", action="store_false")
    parser.set_defaults(cleanup_attack_videos=True)
    parser.add_argument("--overwrite-attack-prep", action="store_true")
    parser.add_argument("--reuse-base-experiment-root", default=None, type=str)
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
    parser.add_argument("--spatial-attacks", nargs="*", default=DEFAULT_SPATIAL_ATTACKS)
    parser.add_argument("--temporal-attacks", nargs="*", default=DEFAULT_TEMPORAL_ATTACKS)
    parser.add_argument("--vbench-repo", default=Path("/root/autodl-tmp/Wan2.2/VBench"), type=Path)
    parser.add_argument("--vbench-ratio", default="16-9", type=str)
    parser.add_argument("--vbench-dimensions", nargs="*", default=DEFAULT_VBENCH_DIMENSIONS)
    parser.add_argument("--skip-vbench", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    formal_root = args.output_root / args.experiment_name
    ensure_dir(formal_root)

    watermarked_root = formal_root / "watermarked_suite"
    clean_root = formal_root / "clean"
    final_summary_path = formal_root / "formal_summary.json"

    if final_summary_path.exists():
        _log_progress(f"formal summary already exists at {final_summary_path}, will refresh incrementally")

    _log_progress(f"formal experiment `{args.experiment_name}` start")

    watermarked_summary = _run_watermarked_suite(args, watermarked_root)

    clean_sample_names = _prepare_clean_generation(args, clean_root)

    requested_dims = list(args.vbench_dimensions)
    runnable_dims, local_status = _resolve_vbench_dimensions(requested_dims)
    skipped_dims = [dim for dim in requested_dims if dim not in runnable_dims]

    vbench_summary: dict[str, Any] = {
        "requested_dimensions": requested_dims,
        "runnable_dimensions": runnable_dims,
        "dimension_local_status": local_status,
        "skipped_dimensions": skipped_dims,
        "watermarked": None,
        "clean": None,
        "delta_watermarked_minus_clean": None,
    }

    if not args.skip_vbench and runnable_dims:
        _log_progress(f"VBench start: dimensions={runnable_dims}")
        watermarked_vbench = _run_vbench_bundle(
            experiment_root_dir=watermarked_root / "base",
            batch_image_dir=args.batch_image_dir,
            prompt_dir=args.prompt_dir,
            batch_limit=args.num_samples,
            latent_watermark_mode="watermarked",
            vbench_eval_name="watermarked_vbench",
            vbench_dimensions=runnable_dims,
            vbench_repo=args.vbench_repo,
            ratio=args.vbench_ratio,
            skip_if_done=True,
        )
        clean_vbench = _run_vbench_bundle(
            experiment_root_dir=clean_root,
            batch_image_dir=args.batch_image_dir,
            prompt_dir=args.prompt_dir,
            batch_limit=args.num_samples,
            latent_watermark_mode="clean",
            vbench_eval_name="clean_vbench",
            vbench_dimensions=runnable_dims,
            vbench_repo=args.vbench_repo,
            ratio=args.vbench_ratio,
            skip_if_done=True,
        )

        delta = {}
        for dim in runnable_dims:
            wm_value = watermarked_vbench["metrics"].get(dim)
            clean_value = clean_vbench["metrics"].get(dim)
            if wm_value is None or clean_value is None:
                delta[dim] = None
            else:
                delta[dim] = float(wm_value) - float(clean_value)

        vbench_summary["watermarked"] = watermarked_vbench
        vbench_summary["clean"] = clean_vbench
        vbench_summary["delta_watermarked_minus_clean"] = delta
        _log_progress("VBench finished")
    elif args.skip_vbench:
        _log_progress("VBench skipped by flag")
    else:
        _log_progress("VBench skipped because no requested dimensions are locally runnable")

    formal_summary = {
        "experiment_root": str(formal_root),
        "watermarked_suite_root": str(watermarked_root),
        "clean_root": str(clean_root),
        "num_samples": args.num_samples,
        "clean_num_samples": len(clean_sample_names),
        "spatial_attacks": list(args.spatial_attacks),
        "temporal_attacks": list(args.temporal_attacks),
        "watermarked_overall_summary": watermarked_summary,
        "vbench_summary": vbench_summary,
    }
    write_json(formal_summary, final_summary_path)
    _log_progress(f"formal experiment `{args.experiment_name}` finished")


if __name__ == "__main__":
    run(parse_args())
