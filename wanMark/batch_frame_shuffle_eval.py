from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from embed import embed_batch
from experiment_utils import ensure_dir, list_origin_samples, write_json
from extract import _load_extract_pipe, extract
from main import build_parser


def _build_wan_args(mode: str, root_dir: Path, cli_args) -> Any:
    parser = build_parser()
    args = parser.parse_args(["--mode", mode])

    args.device = cli_args.device
    args.model_id = cli_args.model_id
    args.batch_image_dir = str(cli_args.batch_image_dir)
    args.prompt_dir = cli_args.prompt_dir
    args.experiment_root_dir = str(root_dir)
    args.batch_limit = cli_args.num_samples
    args.overwrite_outputs = False

    args.width = cli_args.width
    args.height = cli_args.height
    args.num_frames = cli_args.num_frames
    args.num_inference_steps = cli_args.num_inference_steps
    args.num_inversion_steps = cli_args.num_inversion_steps
    args.video_fps = cli_args.video_fps

    args.use_chunkyseal = False
    args.use_first_frame_reference = True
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


def _load_video_frames(video_path: Path) -> tuple[list[np.ndarray], float]:
    reader = imageio.get_reader(str(video_path), format="ffmpeg")
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 16))
    frames = [frame for frame in reader]
    reader.close()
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


def _permute_all_frames(frames: list[np.ndarray], seed: int) -> tuple[list[np.ndarray], list[int], int]:
    if not frames:
        return [], [], -1

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(frames)).tolist()
    shuffled_frames = [frames[idx] for idx in permutation]
    watermarked_frame_index = permutation.index(0)
    return shuffled_frames, permutation, watermarked_frame_index


def _prepare_shuffle_attack(
    base_root: Path,
    attack_root: Path,
    sample_names: list[str],
    seed: int,
) -> None:
    for sample_index, sample_name in enumerate(sample_names):
        base_sample_dir = base_root / sample_name
        attack_sample_dir = attack_root / sample_name
        ensure_dir(attack_sample_dir)
        _link_base_static_files(base_sample_dir, attack_sample_dir)

        attacked_video_path = attack_sample_dir / "video.mp4"
        meta_path = attack_sample_dir / "attack_prepare_meta.json"
        if attacked_video_path.exists() and meta_path.exists():
            continue

        source_video_path = base_sample_dir / "video.mp4"
        frames, fps = _load_video_frames(source_video_path)
        shuffled_frames, permutation, watermarked_frame_index = _permute_all_frames(
            frames,
            seed=seed + sample_index,
        )
        _save_video_frames(shuffled_frames, attacked_video_path, fps=fps)
        meta = {
            "attack_category": "temporal",
            "attack_name": "full_frame_shuffle",
            "source_video_path": str(source_video_path),
            "output_video_path": str(attacked_video_path),
            "num_frames": len(frames),
            "permutation": permutation,
            "watermarked_source_frame_index": 0,
            "watermarked_attacked_frame_index": watermarked_frame_index,
            "seed": seed + sample_index,
        }
        write_json(meta, meta_path)


def _run_extract_resume(attack_root: Path, sample_names: list[str], cli_args) -> None:
    args = _build_wan_args("extract_batch", attack_root, cli_args)
    pipe = _load_extract_pipe(args)
    try:
        for sample_name in sample_names:
            sample_dir = attack_root / sample_name
            report_path = sample_dir / "extract_report.json"
            if report_path.exists():
                continue
            if not (sample_dir / "video.mp4").exists():
                raise FileNotFoundError(f"missing attacked video: {sample_dir / 'video.mp4'}")
            extract(args, sample_name=sample_name, pipe=pipe, evaluate=False)
    finally:
        try:
            pipe.to("cpu")
        except Exception:
            pass


def _mean(values: list[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return float(sum(filtered) / len(filtered))


def _build_summary(attack_root: Path, sample_names: list[str]) -> dict:
    samples = []
    for sample_name in sample_names:
        sample_dir = attack_root / sample_name
        report_path = sample_dir / "extract_report.json"
        meta_path = sample_dir / "attack_prepare_meta.json"
        if not report_path.exists() or not meta_path.exists():
            continue

        report = _load_json(report_path)
        meta = _load_json(meta_path)
        locator_meta = report.get("first_frame_locator_meta") or {}
        selected_frame_index = locator_meta.get("selected_frame_index")
        true_frame_index = meta.get("watermarked_attacked_frame_index")
        hit = selected_frame_index == true_frame_index

        sample_result = {
            "sample_name": sample_name,
            "true_watermarked_frame_index": true_frame_index,
            "selected_frame_index": selected_frame_index,
            "detection_hit": hit,
            "selected_weighted_agreement": locator_meta.get("selected_weighted_agreement"),
            "selected_weighted_score": locator_meta.get("selected_weighted_score"),
            "top2_weighted_agreement_margin": locator_meta.get("top2_weighted_agreement_margin"),
            "top2_weighted_score_margin": locator_meta.get("top2_weighted_score_margin"),
            "avg_accuracy": report.get("avg_accuracy"),
            "bayes_accuracy": report.get("bayes_accuracy"),
            "videoseal_weighted_accuracy": report.get("videoseal_weighted_accuracy"),
            "final_accuracy": report.get("fused_accuracy"),
            "avg_mean_confidence": report.get("avg_mean_confidence"),
            "bayes_mean_confidence": report.get("bayes_mean_confidence"),
            "videoseal_weighted_mean_confidence": report.get("videoseal_weighted_mean_confidence"),
            "final_mean_confidence": report.get("final_mean_confidence"),
        }
        samples.append(sample_result)

    summary = {
        "attack_name": "full_frame_shuffle",
        "attack_category": "temporal",
        "num_samples": len(samples),
        "detection_hit_count": sum(1 for item in samples if item["detection_hit"]),
        "detection_accuracy": _mean([1.0 if item["detection_hit"] else 0.0 for item in samples]),
        "average_selected_weighted_agreement": _mean(
            [item.get("selected_weighted_agreement") for item in samples]
        ),
        "average_selected_weighted_score": _mean(
            [item.get("selected_weighted_score") for item in samples]
        ),
        "average_top2_weighted_agreement_margin": _mean(
            [item.get("top2_weighted_agreement_margin") for item in samples]
        ),
        "average_top2_weighted_score_margin": _mean(
            [item.get("top2_weighted_score_margin") for item in samples]
        ),
        "average_avg_accuracy": _mean([item.get("avg_accuracy") for item in samples]),
        "average_bayes_accuracy": _mean([item.get("bayes_accuracy") for item in samples]),
        "average_videoseal_weighted_accuracy": _mean(
            [item.get("videoseal_weighted_accuracy") for item in samples]
        ),
        "average_final_accuracy": _mean([item.get("final_accuracy") for item in samples]),
        "samples": samples,
    }
    return summary


def _write_config(experiment_root: Path, cli_args, sample_names: list[str]) -> None:
    config = {
        "experiment_name": cli_args.experiment_name,
        "num_samples": cli_args.num_samples,
        "device": cli_args.device,
        "model_id": cli_args.model_id,
        "batch_image_dir": str(cli_args.batch_image_dir),
        "prompt_dir": cli_args.prompt_dir,
        "videoseal_repo": cli_args.videoseal_repo,
        "first_frame_model_name": cli_args.first_frame_model_name,
        "width": cli_args.width,
        "height": cli_args.height,
        "num_frames": cli_args.num_frames,
        "num_inference_steps": cli_args.num_inference_steps,
        "num_inversion_steps": cli_args.num_inversion_steps,
        "video_fps": cli_args.video_fps,
        "sample_names": sample_names,
        "attack_name": "full_frame_shuffle",
        "base_seed": cli_args.seed,
    }
    write_json(config, experiment_root / "config.json")


def run(cli_args) -> None:
    experiment_root = cli_args.output_root / cli_args.experiment_name
    base_root = experiment_root / "base"
    attack_root = experiment_root / "temporal" / "full_frame_shuffle"
    ensure_dir(experiment_root)

    sample_names = [
        item["stem"]
        for item in list_origin_samples(
            _build_wan_args("embed_batch", base_root, cli_args),
            limit=cli_args.num_samples,
        )
    ]
    _write_config(experiment_root, cli_args, sample_names)

    base_args = _build_wan_args("embed_batch", base_root, cli_args)
    embed_batch(base_args, limit=cli_args.num_samples, overwrite=False)

    _prepare_shuffle_attack(base_root, attack_root, sample_names, seed=cli_args.seed)
    _run_extract_resume(attack_root, sample_names, cli_args)
    summary = _build_summary(attack_root, sample_names)
    write_json(summary, attack_root / "summary.json")
    write_json(
        {
            "experiment_root": str(experiment_root),
            "temporal": {
                "full_frame_shuffle": summary,
            },
        },
        experiment_root / "overall_summary.json",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Batch first-frame locator evaluation under full-frame shuffle")
    parser.add_argument(
        "--experiment-name",
        default="frame_shuffle_eval10",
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
    parser.add_argument("--prompt-dir", default=None, type=str)
    parser.add_argument(
        "--model-id",
        default="/root/autodl-tmp/Wan2.2/Wan2.2-TI2V-5B-Diffusers",
        type=str,
    )
    parser.add_argument("--videoseal-repo", default="/root/autodl-tmp/Wan2.2/videoSeal", type=str)
    parser.add_argument("--first-frame-model-name", default="videoseal_1.0", type=str)
    parser.add_argument("--first-frame-bits", default=256, type=int)
    parser.add_argument("--num-samples", default=10, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=704, type=int)
    parser.add_argument("--num-frames", default=61, type=int)
    parser.add_argument("--num-inference-steps", default=50, type=int)
    parser.add_argument("--num-inversion-steps", default=50, type=int)
    parser.add_argument("--video-fps", default=16, type=int)
    parser.add_argument("--seed", default=20260513, type=int)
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
        choices=["single_880", "group8x6", "group12x4", "group16x3"],
        type=str,
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
