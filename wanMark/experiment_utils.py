import json
from pathlib import Path


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def get_arg(args, name, default=None):
    value = getattr(args, name, default)
    return default if value is None else value


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def read_text(path):
    with open(path, "r") as f:
        return f.read().strip()


def write_json(data, output_path):
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with open(output_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def probe_video_readable(video_path, read_first_frame=True):
    path = Path(video_path)
    if not path.exists():
        return False, "missing video file"

    try:
        import imageio.v2 as imageio

        with imageio.get_reader(str(path), format="ffmpeg") as reader:
            reader.get_meta_data()
            if read_first_frame:
                reader.get_data(0)
        return True, None
    except Exception as exc:
        return False, repr(exc)


def prompt_from_stem(sample_stem):
    return sample_stem


def task_type(args):
    return str(get_arg(args, "task_type", "i2v")).lower()


def is_t2v_task(args):
    return task_type(args) == "t2v"


def resolve_image_path(image_dir, sample_stem):
    image_dir = Path(image_dir)
    for suffix in IMAGE_SUFFIXES:
        candidate = image_dir / f"{sample_stem}{suffix}"
        if candidate.exists():
            return candidate
    return image_dir / f"{sample_stem}.png"


def resolve_cli_path(path_value, default_filename, valid_suffixes):
    path = Path(path_value)

    if path.exists():
        return path / default_filename if path.is_dir() else path

    if path.suffix.lower() in valid_suffixes:
        return path

    return path / default_filename


def resolve_prompt_path(args, sample_stem):
    prompt_dir = get_arg(args, "prompt_dir")
    if not prompt_dir:
        return None

    prompt_path = Path(prompt_dir) / f"{sample_stem}.txt"
    return prompt_path if prompt_path.exists() else None


def resolve_prompt(args, sample_stem, prompt=None):
    if prompt is not None:
        return prompt

    prompt_path = resolve_prompt_path(args, sample_stem)
    if prompt_path is not None:
        return read_text(prompt_path)

    return prompt_from_stem(sample_stem)


def get_experiment_root(args):
    return Path(get_arg(args, "experiment_root_dir", get_arg(args, "video_output_dir")))


def build_sample_paths(args, sample_stem):
    sample_dir = get_experiment_root(args) / sample_stem
    prompt_path = resolve_prompt_path(args, sample_stem)
    watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
    if watermark_mode == "group8x6":
        watermark_path = sample_dir / "watermark_bits_8x6.txt"
    elif watermark_mode == "group12x4":
        watermark_path = sample_dir / "watermark_bits_12x4.txt"
    elif watermark_mode == "group16x3":
        watermark_path = sample_dir / "watermark_bits_16x3.txt"
    else:
        watermark_path = sample_dir / "watermark_bits.txt"

    return {
        "stem": sample_stem,
        "sample_dir": sample_dir,
        "image_path": None if is_t2v_task(args) else resolve_image_path(get_arg(args, "batch_image_dir"), sample_stem),
        "prompt_path": prompt_path,
        "prompt_copy_path": sample_dir / "prompt.txt",
        "video_path": sample_dir / "video.mp4",
        "key_path": sample_dir / "key.txt",
        "watermark_path": watermark_path,
        "watermark_capacity_mode": watermark_mode,
        "conditioning_image_path": sample_dir / "first_frame_chunkyseal.png",
        "first_frame_image_path": sample_dir / "first_frame_videoseal.png",
        "first_frame_payload_path": sample_dir / "first_frame_payload_bits.txt",
        "first_frame_reference_bits_path": sample_dir / "first_frame_reference_bits.txt",
        "manifest_path": sample_dir / "manifest.json",
        "extract_report_path": sample_dir / "extract_report.json",
        "attacked_video_path": sample_dir / "video_attacked.mp4",
        "avg_bits_path": sample_dir / "avg_extracted_bits.txt",
        "bayes_bits_path": sample_dir / "bayes_extracted_bits.txt",
        "latent_bits_path": sample_dir / "latent_extracted_bits.txt",
        "fused_bits_path": sample_dir / "fused_extracted_bits.txt",
        "chunkyseal_bits_path": sample_dir / "chunkyseal_extracted_bits.txt",
        "first_frame_detected_payload_path": sample_dir / "first_frame_detected_payload_bits.txt",
        "first_frame_detected_reference_bits_path": sample_dir / "first_frame_detected_reference_bits.txt",
    }


def _sanitize_prompt_to_stem(prompt: str, max_length: int = 120) -> str:
    stem = "".join(ch if ch.isalnum() or ch in (" ", "-", "_") else "_" for ch in prompt.strip())
    stem = " ".join(stem.split()).strip(" ._")
    if not stem:
        stem = "sample"
    if len(stem) > max_length:
        stem = stem[:max_length].rstrip(" ._")
    return stem or "sample"


def _load_t2v_prompt_samples(args, limit=None):
    category_dir = Path(get_arg(args, "t2v_prompt_category_dir"))
    categories = [path for path in sorted(category_dir.glob("*.txt")) if path.is_file()]
    per_category_limit = int(get_arg(args, "t2v_prompts_per_category", 10))
    samples = []

    for category_path in categories:
        lines = [line.strip() for line in category_path.read_text().splitlines() if line.strip()]
        selected = lines[:per_category_limit]
        for idx, prompt in enumerate(selected):
            stem = f"{category_path.stem}_{idx:02d}_{_sanitize_prompt_to_stem(prompt, max_length=96)}"
            samples.append(
                {
                    "stem": stem,
                    "image_path": None,
                    "prompt": prompt,
                    "prompt_path": None,
                    "category": category_path.stem,
                    "category_index": idx,
                }
            )

    if limit is not None:
        samples = samples[:limit]
    return samples


def list_origin_samples(args, limit=None):
    if is_t2v_task(args):
        return _load_t2v_prompt_samples(args, limit=limit)

    image_dir = Path(get_arg(args, "batch_image_dir"))
    image_paths = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]

    selection_pool_limit = get_arg(args, "selection_pool_limit", None)
    if selection_pool_limit is not None:
        selection_pool_limit = int(selection_pool_limit)
        if selection_pool_limit > 0:
            image_paths = image_paths[:selection_pool_limit]

    selection_mode = get_arg(args, "sample_selection_mode", "head")
    if selection_mode == "uniform":
        target_limit = limit
        if target_limit is None:
            target_limit = get_arg(args, "batch_limit", None)
        if target_limit is not None:
            target_limit = int(target_limit)
        if target_limit is not None and target_limit > 0 and len(image_paths) > target_limit:
            if target_limit == 1:
                indices = [0]
            else:
                max_index = len(image_paths) - 1
                indices = sorted(
                    {
                        int(round(i * max_index / (target_limit - 1)))
                        for i in range(target_limit)
                    }
                )
                while len(indices) < target_limit:
                    for candidate in range(len(image_paths)):
                        if candidate not in indices:
                            indices.append(candidate)
                            break
                    indices = sorted(indices)
            image_paths = [image_paths[index] for index in indices[:target_limit]]

    if limit is not None:
        image_paths = image_paths[:limit]

    return [
        {
            "stem": path.stem,
            "image_path": path,
            "prompt": None,
            "prompt_path": resolve_prompt_path(args, path.stem),
        }
        for path in image_paths
    ]


def list_experiment_samples(args, limit=None):
    experiment_root = get_experiment_root(args)
    sample_stems = []

    if experiment_root.exists():
        sample_stems = [
            path.name
            for path in sorted(experiment_root.iterdir())
            if path.is_dir() and (path / "video.mp4").exists()
        ]

    if not sample_stems:
        video_dir = Path(get_arg(args, "video_output_dir"))
        sample_stems = sorted([path.stem for path in video_dir.glob("*.mp4") if path.is_file()])

    if limit is not None:
        sample_stems = sample_stems[:limit]

    return sample_stems
