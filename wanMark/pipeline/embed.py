import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from diffusers import WanImageToVideoPipeline, WanPipeline
from diffusers.utils import export_to_video, load_image

from wanMark.watermark.videoseal_bridge import (
    embed_chunkyseal_on_image,
    embed_first_frame_message_on_image,
    release_chunkyseal_model,
    release_first_frame_model,
)
from wanMark.utils.experiment_io import (
    VIDEO_SUFFIXES,
    build_sample_paths,
    ensure_dir,
    get_arg,
    is_t2v_task,
    list_origin_samples,
    probe_video_readable,
    resolve_cli_path,
    resolve_prompt,
    write_json,
)
from wanMark.watermark.first_frame_reference import pack_first_frame_locator_payload
from wanMark.watermark.latent_codec import (
    WanVideoMask,
    generate_grouped_random_watermark,
    generate_random_watermark,
    flatten_watermark_bits,
    load_grouped_watermark_tensor,
    load_watermark_tensor,
    resolve_grouped_capacity_spec,
    save_watermark_bits,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _cleanup_cuda(device=None):
    if device is None:
        return
    if str(device).startswith("cuda") and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _release_embed_pipe(pipe, device=None):
    if pipe is None:
        _cleanup_cuda(device)
        return

    try:
        pipe.to("cpu")
    except Exception:
        pass

    del pipe
    _cleanup_cuda(device)


def _load_model_specs(model_id):
    model_dir = Path(model_id).expanduser().resolve()
    vae_config_path = model_dir / "vae" / "config.json"
    transformer_config_path = model_dir / "transformer" / "config.json"

    if not vae_config_path.exists() or not transformer_config_path.exists():
        raise FileNotFoundError(
            "failed to load Wan model configs. "
            f"Expected {vae_config_path} and {transformer_config_path}"
        )

    with open(vae_config_path, "r") as f:
        vae_config = json.load(f)

    with open(transformer_config_path, "r") as f:
        transformer_config = json.load(f)

    return {
        "vae_scale_factor_spatial": vae_config["scale_factor_spatial"],
        "vae_scale_factor_temporal": vae_config["scale_factor_temporal"],
        "transformer_patch_size_spatial": transformer_config["patch_size"][1],
    }


def _resolve_single_embed_paths(args):
    sample_name = get_arg(args, "sample_name")
    if sample_name:
        sample_stem = Path(sample_name).stem
        sample_paths = build_sample_paths(args, sample_stem)
        prompt = resolve_prompt(args, sample_stem, prompt=get_arg(args, "prompt"))
        sample_paths["sample_stem"] = sample_stem
        sample_paths["prompt"] = prompt
        return sample_paths

    image_path = None
    if not is_t2v_task(args):
        image_path = resolve_cli_path(
            get_arg(args, "image_path"),
            get_arg(args, "single_image_name"),
            IMAGE_SUFFIXES,
        )
    video_path = resolve_cli_path(
        get_arg(args, "video_path"),
        get_arg(args, "single_video_name"),
        VIDEO_SUFFIXES,
    )
    return {
        "sample_stem": "t2v_sample" if image_path is None else image_path.stem,
        "image_path": image_path,
        "prompt": get_arg(args, "prompt", get_arg(args, "default_prompt")),
        "video_path": video_path,
        "key_path": Path(get_arg(args, "secret_key_path")),
        "watermark_path": Path(get_arg(args, "watermark_gt_path")),
    }


def _load_or_create_key(key_path, overwrite=False, key=None):
    if key is not None:
        return key

    key_path = Path(key_path)
    if key_path.exists() and not overwrite:
        with open(key_path, "r") as f:
            return bytes.fromhex(f.read().strip())

    key = os.urandom(32)
    _save_key(key, key_path)
    return key


def _load_or_create_watermark(args, watermark_path, latent_height, latent_width, overwrite=False):
    watermark_path = Path(watermark_path)
    watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
    grouped_spec = resolve_grouped_capacity_spec(watermark_mode)
    if watermark_path.exists() and not overwrite:
        if grouped_spec is not None:
            return load_grouped_watermark_tensor(
                str(watermark_path),
                latent_height=latent_height,
                latent_width=latent_width,
                group_count=grouped_spec["group_count"],
                device="cpu",
            )
        return load_watermark_tensor(
            str(watermark_path),
            latent_height=latent_height,
            latent_width=latent_width,
            device="cpu",
        )

    if grouped_spec is not None:
        watermark = generate_grouped_random_watermark(
            latent_height,
            latent_width,
            group_count=grouped_spec["group_count"],
            device="cpu",
        )
    else:
        watermark = generate_random_watermark(latent_height, latent_width, device="cpu")
    save_watermark_bits(watermark, str(watermark_path))
    return watermark


def _prepare_image(image_path, target_width, target_height):
    image = load_image(str(image_path))
    image = image.resize((target_width, target_height))
    return image, target_height, target_width


def _resolve_generation_seed(args, sample_stem=None):
    seed = get_arg(args, "generation_seed")
    if seed is not None:
        return int(seed)
    if sample_stem is None:
        return None
    digest = hashlib.sha256(sample_stem.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2 ** 31)


def _build_generator(args, seed):
    if seed is None:
        return None
    device = str(get_arg(args, "device"))
    try:
        return torch.Generator(device=device).manual_seed(int(seed))
    except Exception:
        return torch.Generator().manual_seed(int(seed))


def _compute_latent_shape(args, image_path, model_specs):
    del image_path
    height = get_arg(args, "height")
    width = get_arg(args, "width")

    latent_height = height // model_specs["vae_scale_factor_spatial"]
    latent_width = width // model_specs["vae_scale_factor_spatial"]
    latent_frames = 1 + (
        (get_arg(args, "num_frames") - 1) // model_specs["vae_scale_factor_temporal"]
    )
    return height, width, latent_height, latent_width, latent_frames


def _load_embed_pipe(args):
    dtype = torch.bfloat16
    if is_t2v_task(args):
        pipe = WanPipeline.from_pretrained(get_arg(args, "model_id"), torch_dtype=dtype)
    else:
        pipe = WanImageToVideoPipeline.from_pretrained(get_arg(args, "model_id"), torch_dtype=dtype)
    pipe.to(get_arg(args, "device"))
    return pipe


def _use_chunkyseal(args):
    return (not is_t2v_task(args)) and bool(get_arg(args, "use_chunkyseal", False))


def _use_first_frame_reference(args):
    return (not is_t2v_task(args)) and bool(get_arg(args, "use_first_frame_reference", False))


def _save_key(key_bytes, output_path):
    ensure_dir(Path(output_path).parent)
    with open(output_path, "w") as f:
        f.write(key_bytes.hex())


def _save_prompt(prompt, output_path):
    ensure_dir(Path(output_path).parent)
    with open(output_path, "w") as f:
        f.write(prompt)
        f.write("\n")


def _save_bits(bits, output_path):
    ensure_dir(Path(output_path).parent)
    if torch.is_tensor(bits):
        flat_bits = bits.detach().to(torch.uint8).view(-1).cpu().tolist()
    else:
        flat_bits = [int(bit) for bit in bits]

    with open(output_path, "w") as f:
        if flat_bits:
            f.write("\n".join(map(str, flat_bits)))
            f.write("\n")


def prepare_batch_watermarks(args, limit=None, overwrite=False):
    limit = get_arg(args, "batch_limit") if limit is None else limit
    model_specs = _load_model_specs(get_arg(args, "model_id"))

    samples = list_origin_samples(args, limit=limit)
    watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
    grouped_spec = resolve_grouped_capacity_spec(watermark_mode)

    for sample in samples:
        sample_paths = build_sample_paths(args, sample["stem"])
        watermark_path = sample_paths["watermark_path"]
        if watermark_path.exists() and not overwrite:
            continue

        _, _, latent_height, latent_width, _ = _compute_latent_shape(args, sample["image_path"], model_specs)
        if grouped_spec is not None:
            watermark = generate_grouped_random_watermark(
                latent_height,
                latent_width,
                group_count=grouped_spec["group_count"],
                device="cpu",
            )
        else:
            watermark = generate_random_watermark(latent_height, latent_width, device="cpu")
        save_watermark_bits(watermark, str(watermark_path))

    return samples


def embed_single_sample(
    args,
    pipe,
    image_path,
    prompt,
    video_path,
    key,
    watermark,
    conditioning_image_path=None,
    first_frame_image_path=None,
    first_frame_payload_path=None,
    first_frame_reference_bits_path=None,
    sample_stem=None,
):
    device = get_arg(args, "device")
    height = get_arg(args, "height")
    width = get_arg(args, "width")
    image = None
    if not is_t2v_task(args):
        image, height, width = _prepare_image(
            image_path,
            target_width=width,
            target_height=height,
        )

    chunkyseal_meta = None
    if _use_chunkyseal(args):
        image, chunkyseal_meta = embed_chunkyseal_on_image(
            args=args,
            image=image,
            watermark=watermark,
        )
        release_chunkyseal_model(args)
        if conditioning_image_path is not None:
            ensure_dir(Path(conditioning_image_path).parent)
            image.save(conditioning_image_path)

    first_frame_reference_meta = None
    if _use_first_frame_reference(args):
        payload_bits, payload_meta = pack_first_frame_locator_payload(
            key_bytes=key,
            payload_bits=int(get_arg(args, "first_frame_bits", 256)),
        )
        image, first_frame_embed_meta = embed_first_frame_message_on_image(
            args=args,
            image=image,
            bits=payload_bits,
        )
        release_first_frame_model(args)
        if first_frame_image_path is not None:
            ensure_dir(Path(first_frame_image_path).parent)
            image.save(first_frame_image_path)
        if first_frame_payload_path is not None:
            _save_bits(payload_bits, first_frame_payload_path)
        if first_frame_reference_bits_path is not None:
            _save_bits(payload_bits, first_frame_reference_bits_path)
        first_frame_reference_meta = {
            "type": payload_meta["type"],
            "reference_bits": 0,
            "locator_bits": int(payload_meta["locator_bits"]),
            "payload_bits": int(payload_bits.numel()),
            "payload_meta": payload_meta,
            "embed_meta": first_frame_embed_meta,
        }

    latent_watermark_mode = get_arg(args, "latent_watermark_mode", "watermarked")
    latents = None
    if latent_watermark_mode == "watermarked":
        wm_model = WanVideoMask(
            ch_factor=4,
            hw_factor=4,
            frame_factor=0,
            height=height // pipe.vae_scale_factor_spatial,
            width=width // pipe.vae_scale_factor_spatial,
            num_frames=1 + ((get_arg(args, "num_frames") - 1) // pipe.vae.config.scale_factor_temporal),
            local_copy=1,
            same_frames=True,
            device=device,
            key=key,
        )
        watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
        if watermark_mode == "group8x6":
            latents = wm_model.watermark_return_w_48_8x(watermark=watermark)
        elif watermark_mode == "group12x4":
            latents = wm_model.watermark_return_w_48_12x(watermark=watermark)
        elif watermark_mode == "group16x3":
            latents = wm_model.watermark_return_w_48_16x(watermark=watermark)
        else:
            latents = wm_model.watermark_return_w_48(watermark=watermark)
    elif latent_watermark_mode != "clean":
        raise ValueError(f"unsupported latent_watermark_mode: {latent_watermark_mode}")

    negative_prompt = get_arg(args, "negative_prompt")
    guidance_scale = get_arg(args, "embed_guidance_scale", get_arg(args, "guidance_scale"))
    num_inference_steps = get_arg(args, "num_inference_steps")
    fps = get_arg(args, "video_fps")
    generation_seed = _resolve_generation_seed(args, sample_stem=sample_stem)
    generator = _build_generator(args, generation_seed)

    pipe_kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": height,
        "width": width,
        "num_frames": get_arg(args, "num_frames"),
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
    }
    if not is_t2v_task(args):
        pipe_kwargs["image"] = image
    if latents is not None:
        pipe_kwargs["latents"] = latents
    if generator is not None:
        pipe_kwargs["generator"] = generator

    output = pipe(**pipe_kwargs).frames[0]

    ensure_dir(Path(video_path).parent)
    export_to_video(output, str(video_path), fps=fps, quality=10)
    return {
        "chunkyseal_meta": chunkyseal_meta,
        "first_frame_reference_meta": first_frame_reference_meta,
        "latent_watermark_mode": latent_watermark_mode,
        "generation_seed": generation_seed,
    }


def embed_batch(args, limit=None, overwrite=False):
    limit = get_arg(args, "batch_limit") if limit is None else limit
    model_specs = _load_model_specs(get_arg(args, "model_id"))

    samples = prepare_batch_watermarks(args, limit=limit, overwrite=overwrite)
    pipe = _load_embed_pipe(args)
    results = []
    total_samples = len(samples)

    try:
        for sample_index, sample in enumerate(samples, start=1):
            stem = sample["stem"]
            sample_paths = build_sample_paths(args, stem)
            prompt = sample.get("prompt") or resolve_prompt(args, stem)
            video_path = sample_paths["video_path"]
            key_path = sample_paths["key_path"]
            watermark_mode = get_arg(args, "watermark_capacity_mode", "single_880")
            grouped_spec = resolve_grouped_capacity_spec(watermark_mode)

            _, _, latent_height, latent_width, _ = _compute_latent_shape(args, sample["image_path"], model_specs)
            watermark_path = sample_paths["watermark_path"]
            if grouped_spec is not None:
                watermark = load_grouped_watermark_tensor(
                    str(watermark_path),
                    latent_height=latent_height,
                    latent_width=latent_width,
                    group_count=grouped_spec["group_count"],
                    device="cpu",
                )
            else:
                watermark = load_watermark_tensor(
                    str(watermark_path),
                    latent_height=latent_height,
                    latent_width=latent_width,
                    device="cpu",
                )

            key = _load_or_create_key(key_path, overwrite=overwrite)
            if video_path.exists() and not overwrite:
                ok, reason = probe_video_readable(video_path)
                if ok:
                    print(
                        f"[embed_batch] [{sample_index}/{total_samples}] {stem}: skip existing video",
                        flush=True,
                    )
                    results.append({"stem": stem, "video_path": str(video_path), "status": "skipped"})
                    continue
                print(
                    f"[embed_batch] [{sample_index}/{total_samples}] {stem}: existing video unreadable, regenerating ({reason})",
                    flush=True,
                )
                try:
                    video_path.unlink()
                except Exception:
                    pass

            print(
                f"[embed_batch] [{sample_index}/{total_samples}] {stem}: generating video",
                flush=True,
            )
            embed_info = embed_single_sample(
                args=args,
                pipe=pipe,
                image_path=sample["image_path"],
                prompt=prompt,
                video_path=video_path,
                key=key,
                watermark=watermark,
                conditioning_image_path=sample_paths["conditioning_image_path"],
                first_frame_image_path=sample_paths["first_frame_image_path"],
                first_frame_payload_path=sample_paths["first_frame_payload_path"],
                first_frame_reference_bits_path=sample_paths["first_frame_reference_bits_path"],
                sample_stem=stem,
            )
            ensure_dir(sample_paths["sample_dir"])
            _save_prompt(prompt, sample_paths["prompt_copy_path"])
            write_json(
                {
                    "sample_stem": stem,
                    "prompt": prompt,
                    "image_path": str(sample["image_path"]),
                    "conditioning_image_path": str(sample_paths["conditioning_image_path"]) if _use_chunkyseal(args) else None,
                    "video_path": str(video_path),
                    "key_path": str(key_path),
                    "watermark_path": str(watermark_path),
                    "watermark_bits": len(flatten_watermark_bits(watermark)),
                    "latent_watermark_mode": embed_info.get("latent_watermark_mode"),
                    "generation_seed": embed_info.get("generation_seed"),
                    "chunkyseal_enabled": _use_chunkyseal(args),
                    "chunkyseal_meta": embed_info.get("chunkyseal_meta"),
                    "first_frame_reference_enabled": _use_first_frame_reference(args),
                    "first_frame_image_path": str(sample_paths["first_frame_image_path"]) if _use_first_frame_reference(args) else None,
                    "first_frame_payload_path": str(sample_paths["first_frame_payload_path"]) if _use_first_frame_reference(args) else None,
                    "first_frame_reference_bits_path": str(sample_paths["first_frame_reference_bits_path"]) if _use_first_frame_reference(args) else None,
                    "first_frame_reference_meta": embed_info.get("first_frame_reference_meta"),
                },
                sample_paths["manifest_path"],
            )
            results.append(
                {
                    "stem": stem,
                    "video_path": str(video_path),
                    "status": "generated",
                    "chunkyseal_meta": embed_info.get("chunkyseal_meta"),
                    "first_frame_reference_meta": embed_info.get("first_frame_reference_meta"),
                    "latent_watermark_mode": embed_info.get("latent_watermark_mode"),
                    "generation_seed": embed_info.get("generation_seed"),
                }
            )
            print(
                f"[embed_batch] [{sample_index}/{total_samples}] {stem}: finished",
                flush=True,
            )
    finally:
        _release_embed_pipe(pipe, device=get_arg(args, "device"))

    return results


def embed(args, key=None):
    """
    保留原有单样本入口，同时兼容新的批处理流程。
    所有路径、prompt、默认文件名和输出目录都由 main.py 传入配置统一管理。
    """
    overwrite = get_arg(args, "overwrite_outputs")
    model_specs = _load_model_specs(get_arg(args, "model_id"))
    sample_config = _resolve_single_embed_paths(args)
    image_path = sample_config["image_path"]
    video_path = sample_config["video_path"]
    prompt = sample_config["prompt"]
    key_path = sample_config["key_path"]
    watermark_path = sample_config["watermark_path"]

    _, _, latent_height, latent_width, _ = _compute_latent_shape(args, image_path, model_specs)
    key = _load_or_create_key(key_path, overwrite=overwrite, key=key)
    watermark = _load_or_create_watermark(
        args,
        watermark_path=watermark_path,
        latent_height=latent_height,
        latent_width=latent_width,
        overwrite=overwrite,
    )

    pipe = _load_embed_pipe(args)
    try:
        embed_info = embed_single_sample(
            args=args,
            pipe=pipe,
            image_path=image_path,
            prompt=prompt,
            video_path=video_path,
            key=key,
            watermark=watermark,
            conditioning_image_path=sample_config.get("conditioning_image_path"),
            first_frame_image_path=sample_config.get("first_frame_image_path"),
            first_frame_payload_path=sample_config.get("first_frame_payload_path"),
            first_frame_reference_bits_path=sample_config.get("first_frame_reference_bits_path"),
            sample_stem=sample_config["sample_stem"],
        )
    finally:
        _release_embed_pipe(pipe, device=get_arg(args, "device"))
    sample_dir = sample_config.get("sample_dir")
    if sample_dir is not None:
        ensure_dir(sample_dir)
        _save_prompt(prompt, sample_config["prompt_copy_path"])
        write_json(
            {
                "sample_stem": sample_config["sample_stem"],
                "prompt": prompt,
                "image_path": str(image_path),
                "conditioning_image_path": str(sample_config["conditioning_image_path"]) if _use_chunkyseal(args) else None,
                "video_path": str(video_path),
                "key_path": str(key_path),
                "watermark_path": str(watermark_path),
                "watermark_bits": len(flatten_watermark_bits(watermark)),
                "latent_watermark_mode": embed_info.get("latent_watermark_mode"),
                "generation_seed": embed_info.get("generation_seed"),
                "chunkyseal_enabled": _use_chunkyseal(args),
                "chunkyseal_meta": embed_info.get("chunkyseal_meta"),
                "first_frame_reference_enabled": _use_first_frame_reference(args),
                "first_frame_image_path": str(sample_config["first_frame_image_path"]) if sample_config.get("first_frame_image_path") and _use_first_frame_reference(args) else None,
                "first_frame_payload_path": str(sample_config["first_frame_payload_path"]) if sample_config.get("first_frame_payload_path") and _use_first_frame_reference(args) else None,
                "first_frame_reference_bits_path": str(sample_config["first_frame_reference_bits_path"]) if sample_config.get("first_frame_reference_bits_path") and _use_first_frame_reference(args) else None,
                "first_frame_reference_meta": embed_info.get("first_frame_reference_meta"),
            },
            sample_config["manifest_path"],
        )
    return {
        "sample_stem": sample_config["sample_stem"],
        "video_path": str(video_path),
        "key": key.hex(),
        "key_path": str(key_path),
        "watermark_path": str(watermark_path),
        "latent_watermark_mode": embed_info.get("latent_watermark_mode"),
        "generation_seed": embed_info.get("generation_seed"),
        "chunkyseal_meta": embed_info.get("chunkyseal_meta"),
        "first_frame_reference_meta": embed_info.get("first_frame_reference_meta"),
        "conditioning_image_path": str(sample_config["conditioning_image_path"]) if sample_config.get("conditioning_image_path") else None,
        "manifest_path": str(sample_config["manifest_path"]) if sample_config.get("manifest_path") else None,
    }


