#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from embed import _load_embed_pipe, _release_embed_pipe, embed_single_sample
from experiment_utils import ensure_dir, probe_video_readable, write_json
from main import DEFAULT_NEGATIVE_PROMPT


DEFAULT_REPO_ROOT = Path("/root/autodl-tmp/Wan2.2")
DEFAULT_EXPERIMENT_DATA = (
    DEFAULT_REPO_ROOT / "VBench/vbench2_beta_i2v/data/experiment_data"
)
DEFAULT_SOURCE_BASE = (
    DEFAULT_EXPERIMENT_DATA
    / "formal_t2v_80_single880/watermarked_suite/base"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_EXPERIMENT_DATA / "clean_t2v_uniform40_q10"
DEFAULT_MODEL_ID = DEFAULT_REPO_ROOT / "Wan2.2-TI2V-5B-Diffusers"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_source_samples(source_base: Path) -> list[dict[str, Any]]:
    if not source_base.is_dir():
        raise FileNotFoundError(f"source base directory not found: {source_base}")

    samples: list[dict[str, Any]] = []
    for source_sample_dir in sorted(path for path in source_base.iterdir() if path.is_dir()):
        prompt_path = source_sample_dir / "prompt.txt"
        if not prompt_path.exists():
            continue

        manifest = _read_json(source_sample_dir / "manifest.json") or {}
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        samples.append(
            {
                "index": len(samples),
                "stem": source_sample_dir.name,
                "prompt": prompt,
                "source_sample_dir": str(source_sample_dir),
                "source_prompt_path": str(prompt_path),
                "source_video_path": manifest.get("video_path")
                or str(source_sample_dir / "video.mp4"),
                "source_manifest_path": str(source_sample_dir / "manifest.json"),
                "source_generation_seed": manifest.get("generation_seed"),
                "source_latent_watermark_mode": manifest.get("latent_watermark_mode"),
            }
        )

    if not samples:
        raise RuntimeError(f"no prompt.txt files found under: {source_base}")
    return samples


def _uniform_subsample(items: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
    if target_count <= 0:
        raise ValueError("--num-samples must be positive")
    if len(items) <= target_count:
        return list(items)
    if target_count == 1:
        return [items[0]]

    max_index = len(items) - 1
    indices = [
        int(round(i * max_index / (target_count - 1)))
        for i in range(target_count)
    ]

    # round() can collide for some ratios; fill any gap deterministically.
    seen: set[int] = set()
    unique_indices: list[int] = []
    for index in indices:
        if index not in seen:
            unique_indices.append(index)
            seen.add(index)
    candidate = 0
    while len(unique_indices) < target_count:
        if candidate not in seen:
            unique_indices.append(candidate)
            seen.add(candidate)
        candidate += 1

    return [copy.deepcopy(items[index]) for index in sorted(unique_indices[:target_count])]


def _seed_for_sample(seed_mode: str, sample: dict[str, Any]) -> int | None:
    if seed_mode == "none":
        return None
    if seed_mode == "source":
        seed = sample.get("source_generation_seed")
        return None if seed is None else int(seed)
    if seed_mode == "random":
        return secrets.randbelow(2**31)
    raise ValueError(f"unsupported seed mode: {seed_mode}")


def _write_selection_files(
    output_root: Path,
    source_base: Path,
    all_samples: list[dict[str, Any]],
    selected_samples: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    ensure_dir(output_root)
    selected_manifest = {
        "purpose": "clean T2V generation without latent watermark",
        "source_base": str(source_base),
        "source_total_prompts": len(all_samples),
        "selected_count": len(selected_samples),
        "selection": "uniform over sorted source sample directories",
        "latent_watermark_mode": "clean",
        "latents_policy": "do not pass latents; Wan/diffusers creates standard random initial noise",
        "seed_mode": args.seed_mode,
        "samples": selected_samples,
    }
    write_json(selected_manifest, output_root / "selected_prompts.json")
    (output_root / "selected_prompts.txt").write_text(
        "\n".join(sample["prompt"] for sample in selected_samples) + "\n",
        encoding="utf-8",
    )


def _build_generation_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        task_type="t2v",
        model_id=str(args.model_id),
        device=args.device,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        negative_prompt=args.negative_prompt,
        guidance_scale=args.guidance_scale,
        embed_guidance_scale=None,
        video_fps=args.video_fps,
        latent_watermark_mode="clean",
        generation_seed=None,
        use_chunkyseal=False,
        use_first_frame_reference=False,
        first_frame_bits=0,
        watermark_capacity_mode="single_880",
    )


def _save_prompt(prompt: str, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    output_path.write_text(prompt + "\n", encoding="utf-8")


def _generate(args: argparse.Namespace) -> None:
    source_base = args.source_base.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    all_samples = _load_source_samples(source_base)
    selected_samples = _uniform_subsample(all_samples, args.num_samples)
    _write_selection_files(output_root, source_base, all_samples, selected_samples, args)

    run_config = {
        "output_root": str(output_root),
        "model_id": str(args.model_id),
        "device": args.device,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "video_fps": args.video_fps,
        "latent_watermark_mode": "clean",
        "seed_mode": args.seed_mode,
        "video_quality": 10,
        "dry_run": args.dry_run,
    }
    write_json(run_config, output_root / "run_config.json")

    print(
        f"[clean_t2v] selected {len(selected_samples)} / {len(all_samples)} prompts from {source_base}",
        flush=True,
    )
    print(f"[clean_t2v] output_root={output_root}", flush=True)
    if args.dry_run:
        print("[clean_t2v] dry-run only; no videos generated", flush=True)
        return

    gen_args = _build_generation_args(args)
    pipe = _load_embed_pipe(gen_args)
    generated = 0
    skipped = 0
    try:
        for item_index, sample in enumerate(selected_samples, start=1):
            stem = sample["stem"]
            sample_dir = output_root / stem
            video_path = sample_dir / "video.mp4"
            prompt_path = sample_dir / "prompt.txt"
            manifest_path = sample_dir / "manifest.json"

            if video_path.exists() and not args.overwrite:
                ok, reason = probe_video_readable(video_path)
                if ok:
                    print(
                        f"[clean_t2v] [{item_index}/{len(selected_samples)}] {stem}: skip existing video",
                        flush=True,
                    )
                    skipped += 1
                    continue
                print(
                    f"[clean_t2v] [{item_index}/{len(selected_samples)}] {stem}: existing video unreadable, regenerating ({reason})",
                    flush=True,
                )
                try:
                    video_path.unlink()
                except Exception:
                    pass

            seed = _seed_for_sample(args.seed_mode, sample)
            gen_args.generation_seed = seed

            print(
                f"[clean_t2v] [{item_index}/{len(selected_samples)}] {stem}: generating clean video seed={seed}",
                flush=True,
            )
            embed_info = embed_single_sample(
                args=gen_args,
                pipe=pipe,
                image_path=None,
                prompt=sample["prompt"],
                video_path=video_path,
                key=os.urandom(32),
                watermark=None,
                sample_stem=None,
            )

            _save_prompt(sample["prompt"], prompt_path)
            write_json(
                {
                    "sample_stem": stem,
                    "prompt": sample["prompt"],
                    "image_path": None,
                    "video_path": str(video_path),
                    "latent_watermark_mode": embed_info.get("latent_watermark_mode"),
                    "generation_seed": embed_info.get("generation_seed"),
                    "seed_mode": args.seed_mode,
                    "latents": "not provided; generated from random noise by Wan/diffusers",
                    "watermark_bits": 0,
                    "watermark_path": None,
                    "key_path": None,
                    "chunkyseal_enabled": False,
                    "first_frame_reference_enabled": False,
                    "source_sample_dir": sample["source_sample_dir"],
                    "source_prompt_path": sample["source_prompt_path"],
                    "source_manifest_path": sample["source_manifest_path"],
                    "source_generation_seed": sample.get("source_generation_seed"),
                    "source_latent_watermark_mode": sample.get("source_latent_watermark_mode"),
                },
                manifest_path,
            )
            generated += 1
            print(
                f"[clean_t2v] [{item_index}/{len(selected_samples)}] {stem}: finished",
                flush=True,
            )
    finally:
        _release_embed_pipe(pipe, device=args.device)

    print(f"[clean_t2v] finished: generated={generated}, skipped={skipped}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean/no-watermark T2V videos from a uniform subset of prior watermarked T2V prompts."
    )
    parser.add_argument("--source-base", default=DEFAULT_SOURCE_BASE, type=Path)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, type=Path)
    parser.add_argument("--num-samples", default=40, type=int)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, type=Path)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=704, type=int)
    parser.add_argument("--num-frames", default=61, type=int)
    parser.add_argument("--num-inference-steps", default=50, type=int)
    parser.add_argument("--video-fps", default=16, type=int)
    parser.add_argument("--guidance-scale", default=3.5, type=float)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, type=str)
    parser.add_argument(
        "--seed-mode",
        default="random",
        choices=["random", "source", "none"],
        help="random: per-sample random seed recorded in manifest; source: reuse old manifest seed; none: no generator seed",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    _generate(parse_args())
