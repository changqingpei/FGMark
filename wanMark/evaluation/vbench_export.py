import json
import shlex
from pathlib import Path

from wanMark.utils.experiment_io import (
    IMAGE_SUFFIXES,
    ensure_dir,
    get_arg,
    list_experiment_samples,
    read_text,
    resolve_image_path,
    write_json,
)


def _default_vbench_output_dir(args) -> Path:
    configured = get_arg(args, "vbench_output_dir")
    if configured:
        return Path(configured)
    experiment_root = Path(get_arg(args, "experiment_root_dir"))
    eval_name = get_arg(args, "vbench_eval_name", "wanmark_i2v_eval")
    return experiment_root / "_vbench_i2v" / eval_name


def _build_flat_name(sample_stem: str, index: int = 0) -> str:
    return f"{sample_stem}-{index}"


def _link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
        return "symlink"
    except OSError:
        import shutil

        shutil.copy2(src, dst)
        return "copy"


def prepare_vbench_i2v_eval(args, limit=None):
    experiment_root = Path(get_arg(args, "experiment_root_dir"))
    output_root = _default_vbench_output_dir(args)
    videos_dir = output_root / "videos"
    images_dir = output_root / "images"
    meta_dir = output_root / "meta"
    ensure_dir(videos_dir)
    ensure_dir(images_dir)
    ensure_dir(meta_dir)

    sample_stems = list_experiment_samples(args, limit=limit)
    samples = []

    for sample_stem in sample_stems:
        sample_dir = experiment_root / sample_stem
        video_path = sample_dir / "video.mp4"
        if not video_path.exists():
            continue

        prompt_path = sample_dir / "prompt.txt"
        prompt = read_text(prompt_path) if prompt_path.exists() else sample_stem

        image_path = resolve_image_path(get_arg(args, "batch_image_dir"), sample_stem)
        if not image_path.exists():
            missing = []
            for suffix in IMAGE_SUFFIXES:
                missing.append(str(Path(get_arg(args, "batch_image_dir")) / f"{sample_stem}{suffix}"))
            raise FileNotFoundError(
                f"missing source image for sample '{sample_stem}', expected one of: {missing}"
            )

        flat_name = _build_flat_name(sample_stem, index=0)
        flat_video_path = videos_dir / f"{flat_name}.mp4"
        flat_image_path = images_dir / f"{sample_stem}{image_path.suffix.lower()}"

        video_link_mode = _link_or_copy(video_path.resolve(), flat_video_path)
        image_link_mode = _link_or_copy(image_path.resolve(), flat_image_path)

        samples.append(
            {
                "sample_stem": sample_stem,
                "prompt": prompt,
                "source_sample_dir": str(sample_dir),
                "source_video_path": str(video_path),
                "source_image_path": str(image_path),
                "flat_name": flat_name,
                "flat_video_path": str(flat_video_path),
                "flat_image_path": str(flat_image_path),
                "video_link_mode": video_link_mode,
                "image_link_mode": image_link_mode,
            }
        )

    manifest = {
        "experiment_root": str(experiment_root),
        "vbench_repo": str(Path(get_arg(args, "vbench_repo")).resolve()),
        "videos_dir": str(videos_dir),
        "images_dir": str(images_dir),
        "num_samples": len(samples),
        "ratio": get_arg(args, "vbench_ratio", "16-9"),
        "dimensions": list(get_arg(args, "vbench_dimensions", [])),
        "latent_watermark_mode": get_arg(args, "latent_watermark_mode", "watermarked"),
        "samples": samples,
    }
    manifest_path = meta_dir / "manifest.json"
    write_json(manifest, manifest_path)

    eval_results_dir = output_root / "eval_results"
    dimensions = list(get_arg(args, "vbench_dimensions", []))
    dim_args = " ".join(shlex.quote(dim) for dim in dimensions)
    command = (
        f"cd {shlex.quote(str(Path(get_arg(args, 'vbench_repo')).resolve()))}\n"
        f"PYTHONPATH={shlex.quote(str(Path(get_arg(args, 'vbench_repo')).resolve()))} "
        f"/root/miniconda3/envs/wan22/bin/python evaluate_i2v.py "
        f"--videos_path {shlex.quote(str(videos_dir))} "
        f"--custom_image_folder {shlex.quote(str(images_dir))} "
        f"--mode custom_input "
        f"--load_ckpt_from_local True "
        f"--dimension {dim_args} "
        f"--ratio {shlex.quote(str(get_arg(args, 'vbench_ratio', '16-9')))} "
        f"--output_path {shlex.quote(str(eval_results_dir))}"
    )
    command_path = meta_dir / "run_vbench_i2v_eval.sh"
    command_path.write_text(command + "\n", encoding="utf-8")

    summary_txt = meta_dir / "README.txt"
    summary_txt.write_text(
        "\n".join(
            [
                f"experiment_root: {experiment_root}",
                f"videos_dir: {videos_dir}",
                f"images_dir: {images_dir}",
                f"num_samples: {len(samples)}",
                f"latent_watermark_mode: {get_arg(args, 'latent_watermark_mode', 'watermarked')}",
                f"ratio: {get_arg(args, 'vbench_ratio', '16-9')}",
                f"dimensions: {', '.join(dimensions)}",
                "",
                "Run command:",
                command,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "num_samples": len(samples),
        "videos_dir": str(videos_dir),
        "images_dir": str(images_dir),
        "manifest_path": str(manifest_path),
        "command_path": str(command_path),
        "output_root": str(output_root),
    }
