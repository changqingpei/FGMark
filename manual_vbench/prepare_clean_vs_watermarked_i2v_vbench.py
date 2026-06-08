#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


WAN_ROOT = Path("/root/autodl-tmp/Wan2.2")
EXPERIMENT_DATA_ROOT = WAN_ROOT / "VBench/vbench2_beta_i2v/data/experiment_data"
DEFAULT_WATERMARKED_ROOT = (
    EXPERIMENT_DATA_ROOT
    / "formal_i2v_80_group12x4_q10_ffref/watermarked_suite/base"
)
DEFAULT_CLEAN_ROOT = EXPERIMENT_DATA_ROOT / "clean_i2v_uniform100"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_DATA_ROOT / "vbench_clean100_vs_wm80_i2v_q10"
DEFAULT_IMAGE_ROOT = WAN_ROOT / "VBench/vbench2_beta_i2v/data/origin"
DEFAULT_VBENCH_REPO = WAN_ROOT / "VBench"
DEFAULT_PYTHON_BIN = Path("/root/miniconda3/envs/wan22/bin/python")

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_SUFFIXES = (".mp4", ".gif")
# Generic custom-input I2V metrics. camera_motion is intentionally excluded
# because VBench parses the target motion from filenames such as
# "..., camera pans left-0.mp4"; our experiment filenames are ordinary prompts.
DEFAULT_DIMENSIONS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
    "i2v_subject",
    "i2v_background",
]
LOCAL_DIMENSION_CHECKS = {
    "i2v_subject": [
        Path("/root/.cache/vbench/dino_model/dino_vitbase16_pretrain.pth"),
        Path("/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth"),
    ],
    "i2v_background": [],
    "camera_motion": [],
    "subject_consistency": [
        Path("/root/.cache/vbench/dino_model/dino_vitbase16_pretrain.pth"),
        Path("/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth"),
    ],
    "background_consistency": [Path("/root/.cache/vbench/clip_model/ViT-B-32.pt")],
    "aesthetic_quality": [Path("/root/.cache/vbench/clip_model/ViT-L-14.pt")],
    "imaging_quality": [Path("/root/.cache/vbench/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth")],
    "temporal_flickering": [],
    "motion_smoothness": [Path("/root/.cache/vbench/amt_model/amt-s.pth")],
    "dynamic_degree": [Path("/root/.cache/vbench/raft_model/models/raft-things.pth")],
}


@dataclass(frozen=True)
class SourceSample:
    sample_stem: str
    video_path: Path
    sample_dir: Path | None
    prompt: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare isolated VBench-I2V bundles for watermarked-vs-clean generated videos."
    )
    parser.add_argument("--watermarked-root", type=Path, default=DEFAULT_WATERMARKED_ROOT)
    parser.add_argument("--clean-root", type=Path, default=DEFAULT_CLEAN_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--vbench-repo", type=Path, default=DEFAULT_VBENCH_REPO)
    parser.add_argument("--python-bin", type=Path, default=DEFAULT_PYTHON_BIN)
    parser.add_argument("--ratio", default="16-9")
    parser.add_argument("--watermarked-count", type=int, default=80)
    parser.add_argument("--clean-count", type=int, default=100)
    parser.add_argument("--dimensions", nargs="*", default=DEFAULT_DIMENSIONS)
    parser.add_argument(
        "--local-dims-only",
        action="store_true",
        help="Drop dimensions whose known local checkpoint is missing.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy videos/images instead of symlinking. Not recommended for large runs.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail if a target bundle already exists instead of refreshing it.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def strip_vbench_index(stem: str) -> str:
    return re.sub(r"-\d+$", "", stem)


def read_prompt(sample_dir: Path | None, sample_stem: str) -> str:
    if sample_dir is None:
        return sample_stem
    prompt_path = sample_dir / "prompt.txt"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8").strip()
    return sample_stem


def collect_samples(source_root: Path, expected_count: int, label: str) -> list[SourceSample]:
    if not source_root.exists():
        raise FileNotFoundError(f"{label} root does not exist: {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"{label} root is not a directory: {source_root}")

    child_videos = sorted(source_root.glob("*/video.mp4"), key=lambda path: path.parent.name)
    direct_videos = sorted(
        path
        for path in source_root.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )

    samples: list[SourceSample] = []
    if child_videos:
        for video_path in child_videos:
            sample_dir = video_path.parent
            sample_stem = sample_dir.name
            samples.append(
                SourceSample(
                    sample_stem=sample_stem,
                    video_path=video_path.resolve(),
                    sample_dir=sample_dir,
                    prompt=read_prompt(sample_dir, sample_stem),
                )
            )
    elif direct_videos:
        for video_path in direct_videos:
            sample_stem = strip_vbench_index(video_path.stem)
            samples.append(
                SourceSample(
                    sample_stem=sample_stem,
                    video_path=video_path.resolve(),
                    sample_dir=None,
                    prompt=sample_stem,
                )
            )
    else:
        raise FileNotFoundError(
            f"{label} root has no supported videos. Expected either */video.mp4 or direct *.mp4 files: {source_root}"
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for sample in samples:
        if sample.sample_stem in seen:
            duplicates.append(sample.sample_stem)
        seen.add(sample.sample_stem)
    if duplicates:
        raise ValueError(f"{label} root has duplicate sample names: {sorted(set(duplicates))[:20]}")

    if len(samples) < expected_count:
        raise ValueError(
            f"{label} root has only {len(samples)} videos, expected at least {expected_count}: {source_root}"
        )
    if len(samples) > expected_count:
        samples = samples[:expected_count]
    return samples


def resolve_image(image_root: Path, sample_stem: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        candidate = image_root / f"{sample_stem}{suffix}"
        if candidate.exists():
            return candidate.resolve()
    expected = [str(image_root / f"{sample_stem}{suffix}") for suffix in IMAGE_SUFFIXES]
    raise FileNotFoundError(f"Missing source image for '{sample_stem}'. Expected one of: {expected}")


def link_or_copy(src: Path, dst: Path, copy: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return "copy"
    try:
        dst.symlink_to(src)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def local_dimension_status(dimensions: list[str]) -> dict[str, bool]:
    status: dict[str, bool] = {}
    for dim in dimensions:
        checks = LOCAL_DIMENSION_CHECKS.get(dim)
        if checks is None:
            status[dim] = True
        elif not checks:
            status[dim] = True
        else:
            status[dim] = any(path.exists() for path in checks)
    return status


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def prepare_bundle(
    *,
    label: str,
    bundle_name: str,
    source_root: Path,
    samples: list[SourceSample],
    output_root: Path,
    image_root: Path,
    vbench_repo: Path,
    python_bin: Path,
    dimensions: list[str],
    dimension_status: dict[str, bool],
    ratio: str,
    copy: bool,
    overwrite: bool,
) -> dict:
    bundle_root = output_root / bundle_name
    if bundle_root.exists():
        if not overwrite:
            raise FileExistsError(f"Target bundle already exists: {bundle_root}")
        shutil.rmtree(bundle_root)

    videos_dir = bundle_root / "videos"
    images_dir = bundle_root / "images"
    meta_dir = bundle_root / "meta"
    eval_results_dir = bundle_root / "eval_results"
    videos_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    eval_results_dir.mkdir(parents=True, exist_ok=True)

    manifest_samples = []
    for sample in samples:
        image_path = resolve_image(image_root, sample.sample_stem)
        flat_video_path = videos_dir / f"{sample.sample_stem}-0.mp4"
        flat_image_path = images_dir / f"{sample.sample_stem}{image_path.suffix.lower()}"

        video_link_mode = link_or_copy(sample.video_path, flat_video_path, copy)
        image_link_mode = link_or_copy(image_path, flat_image_path, copy)
        manifest_samples.append(
            {
                "sample_stem": sample.sample_stem,
                "prompt": sample.prompt,
                "source_sample_dir": None if sample.sample_dir is None else str(sample.sample_dir),
                "source_video_path": str(sample.video_path),
                "source_image_path": str(image_path),
                "flat_video_path": str(flat_video_path),
                "flat_image_path": str(flat_image_path),
                "video_link_mode": video_link_mode,
                "image_link_mode": image_link_mode,
            }
        )

    run_script = meta_dir / "run_vbench_i2v_eval.sh"
    cmd = shell_join(
        [
            python_bin,
            "evaluate_i2v.py",
            "--videos_path",
            videos_dir,
            "--custom_image_folder",
            images_dir,
            "--mode",
            "custom_input",
            "--load_ckpt_from_local",
            "True",
            "--dimension",
            *dimensions,
            "--ratio",
            ratio,
            "--output_path",
            eval_results_dir,
        ]
    )
    write_executable(
        run_script,
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"cd {shlex.quote(str(vbench_repo.resolve()))}",
                f"PYTHONPATH={shlex.quote(str(vbench_repo.resolve()))} {cmd}",
                "",
            ]
        ),
    )

    manifest = {
        "created_at_utc": utc_now(),
        "label": label,
        "bundle_name": bundle_name,
        "source_root": str(source_root),
        "image_root": str(image_root),
        "vbench_repo": str(vbench_repo),
        "python_bin": str(python_bin),
        "videos_dir": str(videos_dir),
        "images_dir": str(images_dir),
        "eval_results_dir": str(eval_results_dir),
        "run_script": str(run_script),
        "num_samples": len(samples),
        "ratio": ratio,
        "dimensions": dimensions,
        "dimension_local_status": dimension_status,
        "samples": manifest_samples,
    }
    manifest_path = meta_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme = meta_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                f"label: {label}",
                f"source_root: {source_root}",
                f"num_samples: {len(samples)}",
                f"videos_dir: {videos_dir}",
                f"images_dir: {images_dir}",
                f"eval_results_dir: {eval_results_dir}",
                f"dimensions: {' '.join(dimensions)}",
                "",
                "Run:",
                str(run_script),
                "",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "label": label,
        "bundle_name": bundle_name,
        "bundle_root": str(bundle_root),
        "source_root": str(source_root),
        "num_samples": len(samples),
        "manifest_path": str(manifest_path),
        "run_script": str(run_script),
        "eval_results_dir": str(eval_results_dir),
    }


def write_run_all(output_root: Path, watermarked: dict, clean: dict) -> Path:
    run_all = output_root / "run_all_vbench_i2v.sh"
    log_dir = output_root / "logs"
    write_executable(
        run_all,
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"LOG_DIR={shlex.quote(str(log_dir))}",
                "mkdir -p \"$LOG_DIR\"",
                "echo \"[$(date -Is)] start watermarked VBench\"",
                f"{shlex.quote(watermarked['run_script'])} 2>&1 | tee -a \"$LOG_DIR/watermarked_i2v80_vbench.log\"",
                "echo \"[$(date -Is)] start clean VBench\"",
                f"{shlex.quote(clean['run_script'])} 2>&1 | tee -a \"$LOG_DIR/clean_i2v100_vbench.log\"",
                "echo \"[$(date -Is)] VBench finished\"",
                f"{shlex.quote(str(output_root / 'summarize_results.sh'))} || true",
                "",
            ]
        ),
    )
    return run_all


def write_summary_helpers(output_root: Path) -> Path:
    summarize = output_root / "summarize_results.sh"
    summary_script = Path(__file__).with_name("summarize_i2v_vbench_results.py")
    write_executable(
        summarize,
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                shell_join(["python3", summary_script, "--output-root", output_root]),
                "",
            ]
        ),
    )
    return summarize


def write_top_level_summary(output_root: Path, watermarked: dict, clean: dict, dimensions: list[str], status: dict[str, bool]) -> None:
    summary = {
        "created_at_utc": utc_now(),
        "output_root": str(output_root),
        "watermarked": watermarked,
        "clean": clean,
        "dimensions": dimensions,
        "dimension_local_status": status,
        "notes": [
            "This directory contains symlinked VBench inputs only; source videos are not duplicated unless --copy was used.",
            "Watermarked and clean samples can have different counts, so aggregate metrics should be compared as unpaired groups.",
        ],
    }
    (output_root / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = [
        ["group", "num_samples", "source_root", "bundle_root", "run_script", "eval_results_dir"],
        [
            "watermarked",
            str(watermarked["num_samples"]),
            watermarked["source_root"],
            watermarked["bundle_root"],
            watermarked["run_script"],
            watermarked["eval_results_dir"],
        ],
        [
            "clean",
            str(clean["num_samples"]),
            clean["source_root"],
            clean["bundle_root"],
            clean["run_script"],
            clean["eval_results_dir"],
        ],
    ]
    with (output_root / "prepare_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    dimensions = list(args.dimensions)
    dimension_status = local_dimension_status(dimensions)
    if args.local_dims_only:
        dimensions = [dim for dim in dimensions if dimension_status.get(dim, True)]
        dimension_status = local_dimension_status(dimensions)
    if not dimensions:
        raise ValueError("No VBench dimensions selected.")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    overwrite = not args.no_overwrite

    watermarked_samples = collect_samples(
        args.watermarked_root.resolve(),
        args.watermarked_count,
        "watermarked",
    )
    clean_samples = collect_samples(args.clean_root.resolve(), args.clean_count, "clean")

    watermarked = prepare_bundle(
        label="watermarked",
        bundle_name=f"watermarked_i2v{args.watermarked_count}_vbench",
        source_root=args.watermarked_root.resolve(),
        samples=watermarked_samples,
        output_root=output_root,
        image_root=args.image_root.resolve(),
        vbench_repo=args.vbench_repo.resolve(),
        python_bin=args.python_bin,
        dimensions=dimensions,
        dimension_status=dimension_status,
        ratio=args.ratio,
        copy=args.copy,
        overwrite=overwrite,
    )
    clean = prepare_bundle(
        label="clean",
        bundle_name=f"clean_i2v{args.clean_count}_vbench",
        source_root=args.clean_root.resolve(),
        samples=clean_samples,
        output_root=output_root,
        image_root=args.image_root.resolve(),
        vbench_repo=args.vbench_repo.resolve(),
        python_bin=args.python_bin,
        dimensions=dimensions,
        dimension_status=dimension_status,
        ratio=args.ratio,
        copy=args.copy,
        overwrite=overwrite,
    )
    summarize = write_summary_helpers(output_root)
    run_all = write_run_all(output_root, watermarked, clean)
    write_top_level_summary(output_root, watermarked, clean, dimensions, dimension_status)

    print(f"prepared output_root: {output_root}")
    print(f"watermarked samples: {watermarked['num_samples']} -> {watermarked['bundle_root']}")
    print(f"clean samples: {clean['num_samples']} -> {clean['bundle_root']}")
    print(f"run all: {run_all}")
    print(f"summarize: {summarize}")
    missing = [dim for dim, ok in dimension_status.items() if not ok]
    if missing:
        print(f"warning: local checkpoint status is missing for dimensions: {', '.join(missing)}")


if __name__ == "__main__":
    main()
