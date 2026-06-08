from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import torch
from diffusers import WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from torchvision.transforms.functional import to_pil_image, to_tensor

from chunkyseal_bridge import (
    _as_pil_image,
    _normalize_confidence,
    load_chunkyseal_model,
    release_chunkyseal_model,
)
from experiment_utils import ensure_dir, get_arg, list_origin_samples, resolve_prompt, write_json


def _slugify_model_name(model_name: str) -> str:
    return model_name.replace(".", "p").replace("/", "_")


def _build_eval_paths(args: Any, sample_stem: str) -> Dict[str, Path]:
    sample_dir = Path(get_arg(args, "experiment_root_dir")) / sample_stem
    return {
        "sample_dir": sample_dir,
        "watermarked_image_path": sample_dir / "first_frame_seal.png",
        "raw_generated_frame_path": sample_dir / "generated_first_frame_raw.png",
        "video_path": sample_dir / "video.mp4",
        "reference_bits_path": sample_dir / "seal_bits.txt",
        "raw_detected_bits_path": sample_dir / "raw_generated_detected_bits.txt",
        "video_detected_bits_path": sample_dir / "video_detected_bits.txt",
        "report_path": sample_dir / "first_frame_seal_report.json",
        "manifest_path": sample_dir / "manifest.json",
    }


def _save_bits(bits: torch.Tensor, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    flat_bits = bits.detach().to(torch.uint8).view(-1).cpu().tolist()
    with open(output_path, "w") as f:
        if flat_bits:
            f.write("\n".join(map(str, flat_bits)))
            f.write("\n")


def _load_first_frame_with_av(video_path: Path):
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        frame = next(container.decode(stream))
        return frame.to_ndarray(format="rgb24")
    finally:
        container.close()


def _compress_video_with_crf(input_video_path: Path, output_video_path: Path, crf: int) -> Path:
    import imageio_ffmpeg
    import subprocess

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
    return output_video_path


@torch.inference_mode()
def _embed_message_on_image(model: torch.nn.Module, device: str, image, bits: torch.Tensor):
    image_tensor = to_tensor(image).unsqueeze(0).to(device)
    bits_tensor = bits.view(1, -1).to(device)
    outputs = model.embed(image_tensor, msgs=bits_tensor, is_video=False)
    return to_pil_image(outputs["imgs_w"][0].detach().cpu().clamp(0, 1))


@torch.inference_mode()
def _detect_message_from_frame(
    model: torch.nn.Module,
    device: str,
    frame: Any,
    expected_bits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    frame_image = _as_pil_image(frame)
    frame_tensor = to_tensor(frame_image).unsqueeze(0).to(device)
    outputs = model.detect(frame_tensor, is_video=False)
    logits = outputs["preds"][0, 1:].detach().float().cpu().view(-1)
    bits = (logits > 0).to(torch.uint8)
    confidence = _normalize_confidence(logits)

    if bits.numel() < expected_bits:
        raise ValueError(
            f"detected bit count {bits.numel()} is smaller than expected payload size {expected_bits}"
        )

    return bits[:expected_bits], confidence[:expected_bits]


def _compute_bit_accuracy(pred_bits: torch.Tensor, ref_bits: torch.Tensor) -> float:
    pred = pred_bits.detach().to(torch.uint8).view(-1).cpu()
    ref = ref_bits.detach().to(torch.uint8).view(-1).cpu()
    return (pred == ref).float().mean().item()


def _load_pipe(args: Any) -> WanImageToVideoPipeline:
    device = get_arg(args, "device")
    dtype = torch.bfloat16
    pipe = WanImageToVideoPipeline.from_pretrained(get_arg(args, "model_id"), torch_dtype=dtype)
    pipe.to(device)
    return pipe


def _run_generation(pipe: WanImageToVideoPipeline, args: Any, image, prompt: str):
    output = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=get_arg(args, "negative_prompt"),
        height=get_arg(args, "height"),
        width=get_arg(args, "width"),
        num_frames=get_arg(args, "num_frames"),
        guidance_scale=get_arg(args, "embed_guidance_scale", get_arg(args, "guidance_scale")),
        num_inference_steps=get_arg(args, "num_inference_steps"),
    ).frames[0]
    return output


def eval_first_frame_seal_batch(args: Any, limit=None) -> Dict[str, Any]:
    limit = get_arg(args, "batch_limit") if limit is None else limit
    model_name = get_arg(args, "first_frame_model_name", "videoseal_1.0")
    expected_bits = int(get_arg(args, "first_frame_bits", 256))
    device = get_arg(args, "device")

    samples = list_origin_samples(args, limit=limit)
    pipe = _load_pipe(args)
    seal_model = load_chunkyseal_model(args)
    results: List[Dict[str, Any]] = []

    try:
        for sample in samples:
            stem = sample["stem"]
            prompt = resolve_prompt(args, stem)
            sample_paths = _build_eval_paths(args, stem)
            ensure_dir(sample_paths["sample_dir"])

            ref_bits = torch.randint(0, 2, (expected_bits,), dtype=torch.uint8)
            image = load_image(str(sample["image_path"]))
            image = image.resize((get_arg(args, "width"), get_arg(args, "height")))

            watermarked_image = _embed_message_on_image(seal_model, device, image, ref_bits)
            watermarked_image.save(sample_paths["watermarked_image_path"])
            _save_bits(ref_bits, sample_paths["reference_bits_path"])

            frames = _run_generation(pipe, args, watermarked_image, prompt)
            raw_first_frame = _as_pil_image(frames[0])
            raw_first_frame.save(sample_paths["raw_generated_frame_path"])

            raw_bits, raw_conf = _detect_message_from_frame(
                seal_model,
                device,
                raw_first_frame,
                expected_bits=expected_bits,
            )
            _save_bits(raw_bits, sample_paths["raw_detected_bits_path"])

            export_to_video(frames, str(sample_paths["video_path"]), fps=get_arg(args, "video_fps"), quality=10)
            video_first_frame = _load_first_frame_with_av(sample_paths["video_path"])
            video_bits, video_conf = _detect_message_from_frame(
                seal_model,
                device,
                video_first_frame,
                expected_bits=expected_bits,
            )
            _save_bits(video_bits, sample_paths["video_detected_bits_path"])

            report = {
                "sample_stem": stem,
                "prompt": prompt,
                "image_path": str(sample["image_path"]),
                "first_frame_model_name": model_name,
                "first_frame_bits": expected_bits,
                "num_frames": get_arg(args, "num_frames"),
                "num_inference_steps": get_arg(args, "num_inference_steps"),
                "video_fps": get_arg(args, "video_fps"),
                "watermarked_image_path": str(sample_paths["watermarked_image_path"]),
                "raw_generated_frame_path": str(sample_paths["raw_generated_frame_path"]),
                "video_path": str(sample_paths["video_path"]),
                "reference_bits_path": str(sample_paths["reference_bits_path"]),
                "raw_detected_bits_path": str(sample_paths["raw_detected_bits_path"]),
                "video_detected_bits_path": str(sample_paths["video_detected_bits_path"]),
                "raw_generated_bit_accuracy": _compute_bit_accuracy(raw_bits, ref_bits),
                "video_bit_accuracy": _compute_bit_accuracy(video_bits, ref_bits),
                "raw_generated_avg_confidence": float(raw_conf.mean().item()),
                "video_avg_confidence": float(video_conf.mean().item()),
            }
            write_json(report, sample_paths["report_path"])
            write_json(
                {
                    "sample_stem": stem,
                    "prompt": prompt,
                    "image_path": str(sample["image_path"]),
                    "first_frame_model_name": model_name,
                    "reference_bits_path": str(sample_paths["reference_bits_path"]),
                    "video_path": str(sample_paths["video_path"]),
                    "raw_generated_frame_path": str(sample_paths["raw_generated_frame_path"]),
                    "report_path": str(sample_paths["report_path"]),
                },
                sample_paths["manifest_path"],
            )
            results.append(report)
            print(
                "First-frame seal eval:",
                {
                    "sample": stem,
                    "raw_generated_bit_accuracy": report["raw_generated_bit_accuracy"],
                    "video_bit_accuracy": report["video_bit_accuracy"],
                },
            )
    finally:
        release_chunkyseal_model(args)

    summary = {
        "first_frame_model_name": model_name,
        "first_frame_bits": expected_bits,
        "num_samples": len(results),
        "num_frames": get_arg(args, "num_frames"),
        "num_inference_steps": get_arg(args, "num_inference_steps"),
        "average_raw_generated_bit_accuracy": None
        if not results
        else sum(item["raw_generated_bit_accuracy"] for item in results) / len(results),
        "average_video_bit_accuracy": None
        if not results
        else sum(item["video_bit_accuracy"] for item in results) / len(results),
        "results": results,
    }
    summary_path = Path(get_arg(args, "experiment_root_dir")) / "summary.json"
    write_json(summary, summary_path)
    print(f"First-frame seal batch summary saved to {summary_path}")
    return summary


def eval_existing_first_frame_seal_with_crf(args: Any) -> Dict[str, Any]:
    experiment_root = Path(get_arg(args, "experiment_root_dir"))
    model_name = get_arg(args, "first_frame_model_name", "videoseal_1.0")
    expected_bits = int(get_arg(args, "first_frame_bits", 256))
    device = get_arg(args, "device")
    crf = int(get_arg(args, "compression_crf"))

    seal_model = load_chunkyseal_model(args)
    results: List[Dict[str, Any]] = []

    try:
        for sample_dir in sorted(path for path in experiment_root.iterdir() if path.is_dir()):
            reference_bits_path = sample_dir / "seal_bits.txt"
            video_path = sample_dir / "video.mp4"
            report_path = sample_dir / "first_frame_seal_report.json"
            attacked_video_path = sample_dir / f"video_crf{crf}.mp4"
            attacked_bits_path = sample_dir / f"video_crf{crf}_detected_bits.txt"
            attacked_report_path = sample_dir / f"first_frame_seal_report_crf{crf}.json"

            if not reference_bits_path.exists() or not video_path.exists() or not report_path.exists():
                continue

            ref_bits = torch.tensor(
                [int(token) for token in reference_bits_path.read_text().split()],
                dtype=torch.uint8,
            )
            _compress_video_with_crf(video_path, attacked_video_path, crf)
            attacked_first_frame = _load_first_frame_with_av(attacked_video_path)
            attacked_bits, attacked_conf = _detect_message_from_frame(
                seal_model,
                device,
                attacked_first_frame,
                expected_bits=expected_bits,
            )
            _save_bits(attacked_bits, attacked_bits_path)
            attacked_accuracy = _compute_bit_accuracy(attacked_bits, ref_bits)

            base_report = {}
            try:
                import json

                with open(report_path, "r") as f:
                    base_report = json.load(f)
            except Exception:
                base_report = {}

            attacked_report = {
                "sample_stem": sample_dir.name,
                "first_frame_model_name": model_name,
                "first_frame_bits": expected_bits,
                "compression_crf": crf,
                "video_path": str(video_path),
                "attacked_video_path": str(attacked_video_path),
                "reference_bits_path": str(reference_bits_path),
                "attacked_detected_bits_path": str(attacked_bits_path),
                "pre_attack_video_bit_accuracy": base_report.get("video_bit_accuracy"),
                "attacked_video_bit_accuracy": attacked_accuracy,
                "attacked_video_avg_confidence": float(attacked_conf.mean().item()),
            }
            write_json(attacked_report, attacked_report_path)
            results.append(attacked_report)
            print(
                "First-frame seal CRF eval:",
                {
                    "sample": sample_dir.name,
                    "compression_crf": crf,
                    "attacked_video_bit_accuracy": attacked_accuracy,
                },
            )
    finally:
        release_chunkyseal_model(args)

    summary = {
        "first_frame_model_name": model_name,
        "first_frame_bits": expected_bits,
        "compression_crf": crf,
        "num_samples": len(results),
        "average_attacked_video_bit_accuracy": None
        if not results
        else sum(item["attacked_video_bit_accuracy"] for item in results) / len(results),
        "results": results,
    }
    summary_path = experiment_root / f"summary_crf{crf}.json"
    write_json(summary, summary_path)
    print(f"First-frame seal CRF batch summary saved to {summary_path}")
    return summary
