#!/usr/bin/env python3
"""Reproduce the fixed public temporal robustness examples.

The self-contained fixture mode regenerates five I2V and five T2V videos from
fixed prompts/images, keys, watermark bits, and per-sample seeds, then runs the
temporal robustness evaluation. The legacy source-experiment mode can
regenerate the same selection from the original 80-sample experiment
directories. The temporal attack seed is always ``base_seed +
original_sample_index``; samples are never re-indexed to 0..4 for attack
randomness.

This script intentionally launches the existing robustness evaluator once per
sample.  That keeps the evaluator's current attack and extraction behavior
unchanged while preserving the original per-sample seed exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wanMark.cli import build_parser
from wanMark.pipeline.embed import (
    _load_embed_pipe,
    _load_model_specs,
    _release_embed_pipe,
    embed_single_sample,
)
from wanMark.utils.experiment_io import probe_video_readable
from wanMark.watermark.latent_codec import load_watermark_tensor

DEFAULT_EXPERIMENT_DATA = Path(
    REPO_ROOT / "VBench/vbench2_beta_i2v/data/experiment_data"
)
DEFAULT_I2V_SOURCE = DEFAULT_EXPERIMENT_DATA / "formal_i2v_80_single880_q10"
DEFAULT_T2V_SOURCE = DEFAULT_EXPERIMENT_DATA / "formal_t2v_80_single880_q10"
DEFAULT_FIXTURE_ROOT = REPO_ROOT / "examples/public_temporal"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs/public_temporal_reproduction"

TEMPORAL_ATTACKS = (
    "full_frame_shuffle",
    "insert_count40",
    "delete_count28",
    "frame_average2",
)

# These are fixed examples from the earlier robustness audit.  The T2V set is
# the first five samples in the source order among the samples that reached
# 1.0 on the three recorded temporal attacks.
DEFAULT_SELECTION: dict[str, list[str]] = {
    "i2v": [
        "a person riding a dirt bike",
        "a group of women sitting on the steps of a building",
        "a brown and white cow eating hay",
        "a large waterfall in the middle of a lush green hillside",
        "a blue train traveling through a lush green area",
    ],
    "t2v": [
        "animal_00_a black dog wearing halloween costume",
        "architecture_03_a wooden house overseeing the lake",
        "architecture_08_abandoned building in the woods",
        "architecture_09_drone video of an abandoned school building in pripyat ukraine",
        "lifestyle_00_kids celebrating halloween at home",
    ],
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_selection(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {key: list(value) for key, value in DEFAULT_SELECTION.items()}

    data = _read_json(path)
    selection: dict[str, list[str]] = {}
    for task_type in ("i2v", "t2v"):
        values = data.get(task_type)
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"selection file must contain a non-empty `{task_type}` list: {path}"
            )
        names: list[str] = []
        for value in values:
            if isinstance(value, str):
                names.append(value)
            elif isinstance(value, dict) and isinstance(value.get("sample_name"), str):
                names.append(value["sample_name"])
            else:
                raise ValueError(f"invalid {task_type} selection entry: {value!r}")
        selection[task_type] = names
    return selection


def _source_paths(source_root: Path) -> tuple[Path, Path]:
    source_root = source_root.expanduser().resolve()
    if (source_root / "watermarked_suite" / "config.json").exists():
        return source_root / "watermarked_suite", source_root / "watermarked_suite" / "config.json"
    if (source_root / "config.json").exists() and (source_root / "base").is_dir():
        return source_root, source_root / "config.json"
    raise FileNotFoundError(
        "source root must be a formal experiment root or watermarked_suite root: "
        f"{source_root}"
    )


def _resolve_source_image(
    config: dict[str, Any],
    manifest: dict[str, Any],
    sample_name: str,
) -> Path:
    candidates = []
    manifest_image = manifest.get("image_path")
    if manifest_image and str(manifest_image).lower() != "none":
        candidates.append(Path(manifest_image).expanduser())

    configured_dir = config.get("batch_image_dir")
    if configured_dir:
        configured_dir = Path(configured_dir).expanduser()
        candidates.extend(configured_dir / f"{sample_name}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".webp"))

    public_dir = REPO_ROOT / "VBench/vbench2_beta_i2v/data/origin"
    candidates.extend(public_dir / f"{sample_name}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".webp"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"missing source image for I2V sample: {sample_name}")


def _prepare_source_info(
    task_type: str,
    source_root: Path,
    selected_names: list[str],
) -> dict[str, Any]:
    suite_root, config_path = _source_paths(source_root)
    config = _read_json(config_path)
    source_names = list(config.get("sample_names") or [])
    if not source_names:
        raise ValueError(f"source config has no sample_names: {config_path}")

    base_root = suite_root / "base"
    samples: list[dict[str, Any]] = []
    for rank, sample_name in enumerate(selected_names):
        if sample_name not in source_names:
            raise ValueError(
                f"selected {task_type} sample is absent from source config: {sample_name}"
            )
        source_index = source_names.index(sample_name)
        source_sample_dir = base_root / sample_name
        manifest_path = source_sample_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing source manifest: {manifest_path}")
        manifest = _read_json(manifest_path)
        generation_seed = manifest.get("generation_seed")
        if generation_seed is None:
            raise ValueError(f"source manifest has no generation_seed: {manifest_path}")

        key_path = source_sample_dir / "key.txt"
        watermark_path = source_sample_dir / "watermark_bits.txt"
        if not key_path.is_file():
            raise FileNotFoundError(f"missing source key: {key_path}")
        if not watermark_path.is_file():
            raise FileNotFoundError(f"missing source watermark: {watermark_path}")

        prompt = manifest.get("prompt")
        if not prompt:
            prompt_path = source_sample_dir / "prompt.txt"
            prompt = prompt_path.read_text(encoding="utf-8").strip()
        image_path = None
        if task_type == "i2v":
            image_path = _resolve_source_image(config, manifest, sample_name)

        samples.append(
            {
                "selection_rank": rank,
                "sample_name": sample_name,
                "source_index": source_index,
                "attack_seed": int(config["base_seed"]) + source_index,
                "generation_seed": int(generation_seed),
                "source_sample_dir": str(source_sample_dir),
                "source_manifest_path": str(manifest_path),
                "source_key_path": str(key_path),
                "source_watermark_path": str(watermark_path),
                "prompt": str(prompt),
                "image_path": None if image_path is None else str(image_path),
            }
        )

    return {
        "task_type": task_type,
        "source_root": str(source_root.expanduser().resolve()),
        "suite_root": str(suite_root),
        "config_path": str(config_path),
        "base_seed": int(config["base_seed"]),
        "sample_count_in_source": len(source_names),
        "num_frames": int(config.get("num_frames", 61)),
        "samples": samples,
        "config": config,
    }


def _prepare_fixture_info(task_type: str, fixture_root: Path) -> dict[str, Any]:
    fixture_root = fixture_root.expanduser().resolve()
    config_path = fixture_root / "fixture.json"
    fixture = _read_json(config_path)
    task_data = fixture.get("tasks", {}).get(task_type)
    if not isinstance(task_data, dict):
        raise ValueError(f"fixture has no `{task_type}` task: {config_path}")

    config = dict(fixture.get("generation", {}))
    config.update(task_data.get("config", {}))
    base_seed = int(task_data["base_seed"])
    samples: list[dict[str, Any]] = []
    for rank, item in enumerate(task_data.get("samples", [])):
        sample_name = str(item["sample_name"])
        base_root = fixture_root / str(item["base_root"])
        sample_dir = base_root / sample_name
        manifest_path = sample_dir / "manifest.json"
        manifest = _read_json(manifest_path)
        prompt = str(manifest.get("prompt") or item.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"fixture sample has no prompt: {manifest_path}")

        image_path = None
        if task_type == "i2v":
            image_name = str(item.get("conditioning_image", "conditioning_image.jpg"))
            image_path = sample_dir / image_name
            if not image_path.is_file():
                raise FileNotFoundError(f"missing fixture conditioning image: {image_path}")

        generation_seed = int(item["generation_seed"])
        if int(manifest.get("generation_seed", -1)) != generation_seed:
            raise ValueError(f"generation seed mismatch in fixture: {manifest_path}")
        source_index = int(item["source_index"])
        attack_seed = int(item["attack_seed"])
        if attack_seed != base_seed + source_index:
            raise ValueError(f"invalid attack seed rule in fixture: {manifest_path}")
        if manifest.get("sample_stem") != sample_name or manifest.get("task_type") != task_type:
            raise ValueError(f"sample identity mismatch in fixture: {manifest_path}")
        if int(manifest.get("attack_seed", -1)) != attack_seed:
            raise ValueError(f"attack seed mismatch in fixture manifest: {manifest_path}")

        samples.append(
            {
                "selection_rank": rank,
                "sample_name": sample_name,
                "source_index": source_index,
                "attack_seed": attack_seed,
                "generation_seed": generation_seed,
                "source_sample_dir": str(sample_dir),
                "source_manifest_path": str(manifest_path),
                "source_key_path": str(sample_dir / "key.txt"),
                "source_watermark_path": str(sample_dir / "watermark_bits.txt"),
                "prompt": prompt,
                "image_path": None if image_path is None else str(image_path),
            }
        )

    if len(samples) != 5:
        raise ValueError(
            f"public fixture must contain exactly five {task_type} samples, "
            f"found {len(samples)}"
        )
    return {
        "task_type": task_type,
        "source_root": str(fixture_root),
        "suite_root": str(fixture_root / task_type),
        "config_path": str(config_path),
        "base_seed": base_seed,
        "sample_count_in_source": int(task_data.get("source_sample_count", 80)),
        "num_frames": int(config.get("num_frames", 61)),
        "samples": samples,
        "config": config,
        "fixture_root": str(fixture_root),
    }


def _generated_base_root(
    output_root: Path,
    source_info: dict[str, Any],
    sample: dict[str, Any],
) -> Path:
    return (
        output_root
        / "generated_base"
        / source_info["task_type"]
        / f"{sample['selection_rank']:02d}"
    )


def _build_generation_args(
    args: argparse.Namespace,
    source_info: dict[str, Any],
) -> argparse.Namespace:
    config = source_info["config"]
    wan_args = build_parser().parse_args(["--mode", "embed"])
    wan_args.device = args.device
    wan_args.model_id = _config_path_arg(
        config,
        "model_id",
        REPO_ROOT / "Wan2.2-TI2V-5B-Diffusers",
    )
    wan_args.task_type = source_info["task_type"]
    wan_args.width = int(config.get("width", 1280))
    wan_args.height = int(config.get("height", 704))
    wan_args.num_frames = int(source_info["num_frames"])
    wan_args.num_inference_steps = int(config.get("num_inference_steps", 50))
    wan_args.num_inversion_steps = int(config.get("num_inversion_steps", 50))
    wan_args.video_fps = int(config.get("video_fps", 16))
    wan_args.watermark_capacity_mode = "single_880"
    wan_args.latent_watermark_mode = "watermarked"
    return wan_args


def _generate_task_samples(
    args: argparse.Namespace,
    output_root: Path,
    source_info: dict[str, Any],
) -> None:
    wan_args = _build_generation_args(args, source_info)
    model_specs = _load_model_specs(wan_args.model_id)
    latent_height = wan_args.height // model_specs["vae_scale_factor_spatial"]
    latent_width = wan_args.width // model_specs["vae_scale_factor_spatial"]
    task_type = source_info["task_type"]
    print(f"[public_temporal_retest] {task_type} generation pipeline loading", flush=True)
    pipe = _load_embed_pipe(wan_args)

    try:
        total = len(source_info["samples"])
        for index, sample in enumerate(source_info["samples"], start=1):
            base_root = _generated_base_root(output_root, source_info, sample)
            sample_dir = base_root / sample["sample_name"]
            sample_dir.mkdir(parents=True, exist_ok=True)
            video_path = sample_dir / "video.mp4"
            manifest_path = sample_dir / "manifest.json"
            key_path = sample_dir / "key.txt"
            watermark_path = sample_dir / "watermark_bits.txt"
            prompt_path = sample_dir / "prompt.txt"

            shutil.copy2(sample["source_key_path"], key_path)
            shutil.copy2(sample["source_watermark_path"], watermark_path)
            prompt_path.write_text(sample["prompt"] + "\n", encoding="utf-8")
            if sample["image_path"] is not None:
                image_path = Path(sample["image_path"])
                conditioning_path = sample_dir / f"conditioning_image{image_path.suffix.lower()}"
                shutil.copy2(image_path, conditioning_path)

            if video_path.is_file() and not args.regenerate_videos:
                readable, _ = probe_video_readable(video_path)
                previous = _read_json(manifest_path) if manifest_path.is_file() else {}
                if readable and previous.get("generation_seed") == sample["generation_seed"]:
                    print(
                        f"[public_temporal_retest] {task_type} generation [{index}/{total}] "
                        f"{sample['sample_name']}: skip existing video",
                        flush=True,
                    )
                    continue

            if video_path.exists():
                video_path.unlink()

            key = bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
            watermark = load_watermark_tensor(
                str(watermark_path),
                latent_height=latent_height,
                latent_width=latent_width,
                device="cpu",
            )
            image_path = None if sample["image_path"] is None else Path(sample["image_path"])
            wan_args.generation_seed = int(sample["generation_seed"])
            print(
                f"[public_temporal_retest] {task_type} generation [{index}/{total}] "
                f"{sample['sample_name']}: start seed={wan_args.generation_seed}",
                flush=True,
            )
            embed_info = embed_single_sample(
                args=wan_args,
                pipe=pipe,
                image_path=image_path,
                prompt=sample["prompt"],
                video_path=video_path,
                key=key,
                watermark=watermark,
                sample_stem=sample["sample_name"],
            )
            _write_json(
                manifest_path,
                {
                    "sample_stem": sample["sample_name"],
                    "task_type": task_type,
                    "prompt": sample["prompt"],
                    "image_path": None if image_path is None else str(image_path),
                    "conditioning_image_path": None,
                    "video_path": str(video_path),
                    "key_path": str(key_path),
                    "watermark_path": str(watermark_path),
                    "watermark_bits": 880,
                    "latent_watermark_mode": "watermarked",
                    "generation_seed": embed_info["generation_seed"],
                    "source_sample_dir": sample["source_sample_dir"],
                    "source_manifest_path": sample["source_manifest_path"],
                },
            )
            print(
                f"[public_temporal_retest] {task_type} generation [{index}/{total}] "
                f"{sample['sample_name']}: finished",
                flush=True,
            )
    finally:
        _release_embed_pipe(pipe, device=args.device)


def _validate_generated_samples(
    output_root: Path,
    source_info: dict[str, Any],
) -> None:
    task_type = source_info["task_type"]
    for sample in source_info["samples"]:
        sample_dir = (
            _generated_base_root(output_root, source_info, sample)
            / sample["sample_name"]
        )
        required_paths = [
            sample_dir / "video.mp4",
            sample_dir / "manifest.json",
            sample_dir / "key.txt",
            sample_dir / "watermark_bits.txt",
            sample_dir / "prompt.txt",
        ]
        missing_paths = [str(path) for path in required_paths if not path.is_file()]
        if missing_paths:
            raise FileNotFoundError(
                f"missing generated {task_type} sample files: {missing_paths}"
            )

        manifest = _read_json(sample_dir / "manifest.json")
        if int(manifest.get("generation_seed", -1)) != int(sample["generation_seed"]):
            raise ValueError(
                f"generation seed mismatch for {task_type} sample "
                f"{sample['sample_name']}: expected {sample['generation_seed']}, "
                f"found {manifest.get('generation_seed')}"
            )
        readable, reason = probe_video_readable(sample_dir / "video.mp4")
        if not readable:
            raise RuntimeError(
                f"generated video is unreadable: {sample_dir / 'video.mp4'} ({reason})"
            )

        expected_hashes = manifest.get("fixture_sha256", {})
        if expected_hashes:
            for filename, expected in expected_hashes.items():
                path = sample_dir / filename
                if not path.is_file():
                    raise FileNotFoundError(f"missing hashed fixture file: {path}")
                actual = _sha256_file(path)
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {path}: expected {expected}, found {actual}"
                    )

    print(
        f"[public_temporal_retest] validated {len(source_info['samples'])} "
        f"existing {task_type} videos",
        flush=True,
    )


def _validate_fixture_inputs(source_info: dict[str, Any]) -> None:
    task_type = source_info["task_type"]
    for sample in source_info["samples"]:
        sample_dir = Path(sample["source_sample_dir"])
        manifest = _read_json(Path(sample["source_manifest_path"]))
        required_paths = [
            sample_dir / "manifest.json",
            sample_dir / "prompt.txt",
            sample_dir / "key.txt",
            sample_dir / "watermark_bits.txt",
        ]
        if task_type == "i2v":
            required_paths.append(Path(sample["image_path"]))
        missing_paths = [str(path) for path in required_paths if not path.is_file()]
        if missing_paths:
            raise FileNotFoundError(f"missing public fixture inputs: {missing_paths}")

        prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        if prompt != sample["prompt"]:
            raise ValueError(f"prompt mismatch in public fixture: {sample_dir}")
        for filename, expected in manifest.get("fixture_sha256", {}).items():
            path = sample_dir / filename
            actual = _sha256_file(path)
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: expected {expected}, found {actual}"
                )

    print(
        f"[public_temporal_retest] validated {len(source_info['samples'])} "
        f"public {task_type} inputs",
        flush=True,
    )


def _config_arg(config: dict[str, Any], key: str, fallback: str) -> str:
    value = config.get(key)
    return str(value) if value else fallback


def _config_path_arg(config: dict[str, Any], key: str, fallback: Path) -> str:
    value = config.get(key)
    if value:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.exists():
            return str(candidate)
    return str(fallback)


def _build_command(
    args: argparse.Namespace,
    source_info: dict[str, Any],
    sample: dict[str, Any],
    generated_base: Path,
    task_output_root: Path,
) -> list[str]:
    config = source_info["config"]
    task_type = source_info["task_type"]
    experiment_name = f"{task_type}_{sample['selection_rank']:02d}"
    command = [
        sys.executable,
        "-m",
        "wanMark.evaluation.robustness",
        "--experiment-name",
        experiment_name,
        "--output-root",
        str(task_output_root),
        "--reuse-base-experiment-root",
        str(generated_base),
        "--task-type",
        task_type,
        "--num-samples",
        "1",
        "--seed",
        str(sample["attack_seed"]),
        "--spatial-attacks",
        "",
        "--temporal-attacks",
        ",".join(args.temporal_attacks),
        "--model-id",
        _config_path_arg(config, "model_id", REPO_ROOT / "Wan2.2-TI2V-5B-Diffusers"),
        "--batch-image-dir",
        _config_path_arg(config, "batch_image_dir", REPO_ROOT / "VBench/vbench2_beta_i2v/data/origin"),
        "--width",
        str(config.get("width", 1280)),
        "--height",
        str(config.get("height", 704)),
        "--num-frames",
        str(source_info["num_frames"]),
        "--num-inference-steps",
        str(config.get("num_inference_steps", 50)),
        "--num-inversion-steps",
        str(config.get("num_inversion_steps", 50)),
        "--video-fps",
        str(config.get("video_fps", 16)),
        "--watermark-capacity-mode",
        "single_880",
        "--fg-repo",
        _config_path_arg(config, "fg_repo", REPO_ROOT / "wanMark/temporal_recovery"),
        "--fg-cfg",
        _config_path_arg(config, "fg_cfg", REPO_ROOT / "wanMark/temporal_recovery/config/eval/spring-M.json"),
        "--fg-checkpoint",
        _config_path_arg(config, "fg_checkpoint", REPO_ROOT / "fg/models/Tartan-C-T-TSKH-spring540x960-M.pth"),
        "--fg-device",
        _config_arg(config, "fg_device", args.device),
        "--fg-insert-count",
        str(config.get("fg_insert_count", 40)),
        "--fg-delete-count",
        str(config.get("fg_delete_count", 28)),
        "--fg-reorder-pair-mode",
        args.fg_reorder_pair_mode,
        "--fg-visual-knn-neighbors",
        str(args.fg_visual_knn_neighbors),
        "--fg-visual-feature-size",
        str(args.fg_visual_feature_size),
        "--fg-adjacency-uncertainty-weight",
        str(args.fg_adjacency_uncertainty_weight),
        "--fg-two-opt-passes",
        str(args.fg_two_opt_passes),
        "--fg-insert-mode",
        args.fg_insert_mode,
        "--fg-feature-size",
        str(args.fg_feature_size),
        "--fg-knn-neighbors",
        str(args.fg_knn_neighbors),
        "--fg-edge-scale",
        str(args.fg_edge_scale),
        "--fg-flow-size",
        str(args.fg_flow_size),
        "--fg-rescue-z",
        str(args.fg_rescue_z),
        "--fg-baseline-lower-fraction",
        str(args.fg_baseline_lower_fraction),
        "--fg-static-percentile",
        str(args.fg_static_percentile),
        "--fg-window-size-frames",
        str(args.fg_window_size_frames),
        "--fg-subgroup-size-frames",
        str(args.fg_subgroup_size_frames),
        "--fg-window-stride-frames",
        str(args.fg_window_stride_frames),
        "--device",
        args.device,
        "--cleanup-attack-videos",
    ]
    return command


def _run_command(command: list[str], transcript_path: Path, label: str, cwd: Path) -> int:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    with transcript_path.open("w", encoding="utf-8") as transcript:
        transcript.write("COMMAND: " + " ".join(command) + "\n\n")
        transcript.flush()
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{label}] {line}", end="")
            transcript.write(line)
        return process.wait()


def _extract_sample_results(
    task_output_root: Path,
    task_type: str,
    sample: dict[str, Any],
    attack_names: list[str],
) -> dict[str, Any]:
    experiment_root = task_output_root / f"{task_type}_{sample['selection_rank']:02d}"
    overall_path = experiment_root / "overall_summary.json"
    if not overall_path.is_file():
        raise FileNotFoundError(f"missing evaluator summary: {overall_path}")
    overall = _read_json(overall_path)
    attack_results: dict[str, Any] = {}
    for attack_name in attack_names:
        summary = (overall.get("temporal") or {}).get(attack_name) or {}
        entries = summary.get("samples") or []
        entry = entries[0] if entries else {}
        attack_results[attack_name] = {
            "final_accuracy": entry.get("final_accuracy"),
            "bayes_accuracy": entry.get("bayes_accuracy"),
            "avg_accuracy": entry.get("avg_accuracy"),
            "final_mean_confidence": entry.get("final_mean_confidence"),
            "bayes_mean_confidence": entry.get("bayes_mean_confidence"),
            "attack_prepare_meta": entry.get("attack_prepare_meta"),
        }
    return {
        "task_type": task_type,
        "selection_rank": sample["selection_rank"],
        "sample_name": sample["sample_name"],
        "source_index": sample["source_index"],
        "base_seed": sample["attack_seed"] - sample["source_index"],
        "attack_seed": sample["attack_seed"],
        "generation_seed": sample.get("generation_seed"),
        "experiment_root": str(experiment_root),
        "attacks": attack_results,
    }


def _write_aggregate(
    output_root: Path,
    source_infos: list[dict[str, Any]],
    attack_names: list[str],
    results: list[dict[str, Any]],
) -> None:
    aggregate: dict[str, Any] = {
        "experiment_name": output_root.name,
        "temporal_attacks": attack_names,
        "source_experiments": [
            {
                "task_type": info["task_type"],
                "source_root": info["source_root"],
                "config_path": info["config_path"],
                "base_seed": info["base_seed"],
                "sample_count_in_source": info["sample_count_in_source"],
                "num_frames": info["num_frames"],
            }
            for info in source_infos
        ],
        "completed_sample_count": len(results),
        "results": results,
        "average_final_accuracy_by_attack": {},
    }
    for attack_name in attack_names:
        values = [
            result["attacks"][attack_name]["final_accuracy"]
            for result in results
            if result["attacks"].get(attack_name, {}).get("final_accuracy") is not None
        ]
        if values:
            aggregate["average_final_accuracy_by_attack"][attack_name] = sum(values) / len(values)
    _write_json(output_root / "summary.json", aggregate)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i2v-source-root", type=Path, default=DEFAULT_I2V_SOURCE)
    parser.add_argument("--t2v-source-root", type=Path, default=DEFAULT_T2V_SOURCE)
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=None,
        help="use the self-contained public i2v/t2v fixture instead of 80-sample source experiments",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--selection-file", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--temporal-attacks",
        nargs="+",
        choices=TEMPORAL_ATTACKS,
        default=list(TEMPORAL_ATTACKS),
    )
    parser.add_argument("--keep-attack-videos", action="store_true")
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument("--regenerate-videos", action="store_true")
    parser.add_argument(
        "--evaluation-only",
        action="store_true",
        help="validate and evaluate already generated videos without loading generation pipelines",
    )
    parser.add_argument("--fg-reorder-pair-mode", choices=["visual_knn", "all_pairs"], default="visual_knn")
    parser.add_argument("--fg-visual-knn-neighbors", type=int, default=6)
    parser.add_argument("--fg-visual-feature-size", type=int, default=32)
    parser.add_argument("--fg-adjacency-uncertainty-weight", type=float, default=0.2)
    parser.add_argument("--fg-two-opt-passes", type=int, default=5)
    parser.add_argument("--fg-insert-mode", choices=["noise", "solid", "borrowed_original"], default="noise")
    parser.add_argument("--fg-feature-size", type=int, default=48)
    parser.add_argument("--fg-knn-neighbors", type=int, default=5)
    parser.add_argument("--fg-edge-scale", type=float, default=1.0)
    parser.add_argument("--fg-flow-size", type=int, default=180)
    parser.add_argument("--fg-rescue-z", type=float, default=3.0)
    parser.add_argument("--fg-baseline-lower-fraction", type=float, default=0.4)
    parser.add_argument("--fg-static-percentile", type=float, default=35.0)
    parser.add_argument("--fg-window-size-frames", type=int, default=12)
    parser.add_argument("--fg-subgroup-size-frames", type=int, default=4)
    parser.add_argument("--fg-window-stride-frames", type=int, default=4)
    args = parser.parse_args()
    if args.evaluation_only and args.regenerate_videos:
        parser.error("--evaluation-only cannot be combined with --regenerate-videos")
    if args.fixture_root is not None and args.selection_file is not None:
        parser.error("--fixture-root provides its own fixed selection; omit --selection-file")
    return args


def main() -> int:
    args = _parse_args()
    if args.fixture_root is not None:
        source_infos = [
            _prepare_fixture_info("i2v", args.fixture_root),
            _prepare_fixture_info("t2v", args.fixture_root),
        ]
        selection = {
            info["task_type"]: [sample["sample_name"] for sample in info["samples"]]
            for info in source_infos
        }
    else:
        selection = _load_selection(args.selection_file)
        source_infos = [
            _prepare_source_info("i2v", args.i2v_source_root, selection["i2v"]),
            _prepare_source_info("t2v", args.t2v_source_root, selection["t2v"]),
        ]
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.fixture_root is not None:
        for source_info in source_infos:
            _validate_fixture_inputs(source_info)

    _write_json(
        output_root / "selection.json",
        {
            "temporal_attacks": args.temporal_attacks,
            "selection": selection,
            "source_experiments": source_infos,
            "seed_rule": "attack_seed = source_config.base_seed + source_config.sample_names.index(sample_name)",
        },
    )

    status_path = output_root / "status.json"
    if args.evaluation_only:
        for source_info in source_infos:
            _validate_generated_samples(output_root, source_info)
    else:
        _write_json(status_path, {"status": "generating", "completed_tasks": []})
        completed_generation_tasks = []
        for source_info in source_infos:
            _generate_task_samples(args, output_root, source_info)
            completed_generation_tasks.append(source_info["task_type"])
            _write_json(
                status_path,
                {
                    "status": "generating",
                    "completed_tasks": completed_generation_tasks,
                },
            )

        # Start evaluation in a fresh process so both generation pipelines and
        # their CUDA/CPU state are fully released before the long-running stage.
        print(
            "[public_temporal_retest] generation complete; restarting in evaluation-only mode",
            flush=True,
        )
        os.execv(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--evaluation-only"],
        )

    results: list[dict[str, Any]] = []
    _write_json(status_path, {"status": "evaluating", "completed": []})
    for source_info in source_infos:
        task_type = source_info["task_type"]
        for sample in source_info["samples"]:
            label = f"{task_type}_{sample['selection_rank']:02d}"
            experiment_root = output_root / label
            overall_path = experiment_root / "overall_summary.json"
            if overall_path.exists() and not args.rerun_existing:
                print(f"[{label}] skip existing completed experiment")
                result = _extract_sample_results(output_root, task_type, sample, args.temporal_attacks)
                results.append(result)
                _write_aggregate(output_root, source_infos, args.temporal_attacks, results)
                continue

            if args.rerun_existing and experiment_root.exists():
                shutil.rmtree(experiment_root)


            generated_base = _generated_base_root(output_root, source_info, sample)
            command = _build_command(args, source_info, sample, generated_base, output_root)
            command_record = {
                "label": label,
                "task_type": task_type,
                "sample_name": sample["sample_name"],
                "source_index": sample["source_index"],
                "attack_seed": sample["attack_seed"],
                "generation_seed": sample.get("generation_seed"),
                "command": command,
            }
            with (output_root / "commands.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(command_record, ensure_ascii=False) + "\n")

            transcript_path = output_root / "transcripts" / f"{label}.log"
            return_code = _run_command(command, transcript_path, label, REPO_ROOT)
            if return_code != 0:
                _write_json(
                    status_path,
                    {"status": "failed", "label": label, "return_code": return_code},
                )
                return return_code

            result = _extract_sample_results(output_root, task_type, sample, args.temporal_attacks)
            results.append(result)
            _write_aggregate(output_root, source_infos, args.temporal_attacks, results)
            _write_json(status_path, {"status": "running", "completed": [item["task_type"] + ":" + item["sample_name"] for item in results]})

            if not args.keep_attack_videos:
                task_root = output_root / label
                for video_path in task_root.rglob("*.mp4"):
                    if video_path.is_file() or video_path.is_symlink():
                        video_path.unlink()

    _write_json(status_path, {"status": "finished", "completed": len(results)})
    print(f"[public_temporal_retest] finished: {len(results)} samples")
    print(f"[public_temporal_retest] summary: {output_root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
