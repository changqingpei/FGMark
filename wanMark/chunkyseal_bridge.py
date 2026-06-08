import importlib
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEOSEAL_REPO = PROJECT_ROOT / "videoSeal"
CHUNKYSEAL_CAPACITY_BITS = 1024
PACKET_MAGIC = 0xC551
MAGIC_BITS = 16
LENGTH_BITS = 16
CRC_BITS = 16
HEADER_BITS = MAGIC_BITS + LENGTH_BITS + CRC_BITS
MAX_DIRECT_PAYLOAD_BITS = CHUNKYSEAL_CAPACITY_BITS - HEADER_BITS

_MODEL_CACHE: Dict[Tuple[str, str, str], torch.nn.Module] = {}


def _get_arg(args: Any, name: str, default: Any = None) -> Any:
    value = getattr(args, name, default)
    return default if value is None else value


def _ensure_videoseal_on_path(repo_path: Path) -> None:
    repo_str = str(repo_path.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _load_videoseal_module(repo_path: Path):
    _ensure_videoseal_on_path(repo_path)
    return importlib.import_module("videoseal")


def _load_videoseal_checkpoint_loader(repo_path: Path):
    _ensure_videoseal_on_path(repo_path)
    cfg_module = importlib.import_module("videoseal.utils.cfg")
    return cfg_module.setup_model_from_checkpoint


def _int_to_bits(value: int, width: int) -> torch.Tensor:
    return torch.tensor(
        [(value >> shift) & 1 for shift in reversed(range(width))],
        dtype=torch.uint8,
    )


def _bits_to_int(bits: torch.Tensor) -> int:
    value = 0
    for bit in bits.tolist():
        value = (value << 1) | int(bit)
    return value


def _crc16_from_bits(bits: torch.Tensor) -> int:
    packed = np.packbits(bits.detach().cpu().numpy().astype(np.uint8)).tobytes()
    return zlib.crc32(packed) & 0xFFFF


def _as_pil_image(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame

    if torch.is_tensor(frame):
        tensor = frame.detach().cpu()
        if tensor.ndim != 3:
            raise ValueError(f"expected 3D tensor frame, got shape {tuple(tensor.shape)}")
        if tensor.shape[0] not in (1, 3):
            tensor = tensor.permute(2, 0, 1)
        if tensor.dtype.is_floating_point:
            tensor = tensor.clamp(0, 1)
        else:
            max_value = float(tensor.max().item()) if tensor.numel() else 0.0
            if max_value > 1.0:
                tensor = tensor.float() / 255.0
            else:
                tensor = tensor.float()
        return to_pil_image(tensor)

    frame_np = np.asarray(frame)
    if frame_np.dtype != np.uint8:
        if np.issubdtype(frame_np.dtype, np.floating):
            frame_np = np.clip(frame_np, 0.0, 1.0)
            frame_np = (frame_np * 255.0).round().astype(np.uint8)
        else:
            frame_np = frame_np.astype(np.uint8)
    return Image.fromarray(frame_np)


def _resolve_model_ref(repo_path: Path, model_name: str | Path) -> str | Path:
    if isinstance(model_name, Path):
        return model_name.expanduser().resolve()

    if isinstance(model_name, str):
        if "/" not in model_name and not model_name.endswith((".yaml", ".yml")):
            candidate_card = repo_path / "videoseal" / "cards" / f"{model_name}.yaml"
            if candidate_card.exists():
                return candidate_card.resolve()

        if "/" in model_name or model_name.endswith((".yaml", ".yml")):
            return Path(model_name).expanduser().resolve()

    return str(model_name)


def _resolve_cache_key(repo_path: Path, model_ref: str, device: str) -> Tuple[str, str, str]:
    return (str(repo_path.resolve()), str(model_ref), str(device))


def _load_videoseal_model(repo_path: Path, model_ref: str | Path):
    model_ref_path = None
    if isinstance(model_ref, Path):
        model_ref_path = model_ref
    elif isinstance(model_ref, str) and model_ref.endswith(".pth"):
        model_ref_path = Path(model_ref).expanduser().resolve()

    if model_ref_path is not None and model_ref_path.suffix == ".pth":
        setup_model_from_checkpoint = _load_videoseal_checkpoint_loader(repo_path)
        return setup_model_from_checkpoint(str(model_ref_path))

    videoseal = _load_videoseal_module(repo_path)
    return videoseal.load(model_ref)


def load_chunkyseal_model(args: Any) -> torch.nn.Module:
    repo_path = Path(_get_arg(args, "videoseal_repo", DEFAULT_VIDEOSEAL_REPO)).expanduser()
    model_name = _get_arg(args, "chunkyseal_model_name", "chunkyseal")
    device = _get_arg(args, "device", "cuda:0")
    model_ref = _resolve_model_ref(repo_path, model_name)
    cache_key = _resolve_cache_key(repo_path, model_ref, device)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = _load_videoseal_model(repo_path, model_ref)
    model.eval()
    model.to(device)

    scaling_w = _get_arg(args, "chunkyseal_scaling_w")
    if scaling_w is None:
        scaling_w = _get_arg(args, "first_frame_scaling_w")
    if scaling_w is not None:
        model.blender.scaling_w = scaling_w

    _MODEL_CACHE[cache_key] = model
    return model


def load_first_frame_model(args: Any) -> torch.nn.Module:
    repo_path = Path(_get_arg(args, "videoseal_repo", DEFAULT_VIDEOSEAL_REPO)).expanduser()
    model_name = _get_arg(
        args,
        "first_frame_model_name",
        _get_arg(args, "chunkyseal_model_name", "videoseal_1.0"),
    )
    device = _get_arg(args, "device", "cuda:0")
    model_ref = _resolve_model_ref(repo_path, model_name)
    cache_key = _resolve_cache_key(repo_path, model_ref, device)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = _load_videoseal_model(repo_path, model_ref)
    model.eval()
    model.to(device)

    scaling_w = _get_arg(args, "first_frame_scaling_w")
    if scaling_w is None:
        scaling_w = _get_arg(args, "chunkyseal_scaling_w")
    if scaling_w is not None:
        model.blender.scaling_w = scaling_w

    _MODEL_CACHE[cache_key] = model
    return model


def release_chunkyseal_model(args: Any) -> None:
    repo_path = Path(_get_arg(args, "videoseal_repo", DEFAULT_VIDEOSEAL_REPO)).expanduser()
    model_name = _get_arg(args, "chunkyseal_model_name", "chunkyseal")
    device = _get_arg(args, "device", "cuda:0")
    model_ref = _resolve_model_ref(repo_path, model_name)
    cache_key = _resolve_cache_key(repo_path, model_ref, device)

    model = _MODEL_CACHE.pop(cache_key, None)
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_first_frame_model(args: Any) -> None:
    repo_path = Path(_get_arg(args, "videoseal_repo", DEFAULT_VIDEOSEAL_REPO)).expanduser()
    model_name = _get_arg(
        args,
        "first_frame_model_name",
        _get_arg(args, "chunkyseal_model_name", "videoseal_1.0"),
    )
    device = _get_arg(args, "device", "cuda:0")
    model_ref = _resolve_model_ref(repo_path, model_name)
    cache_key = _resolve_cache_key(repo_path, model_ref, device)

    model = _MODEL_CACHE.pop(cache_key, None)
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare_chunkyseal_payload(
    watermark: torch.Tensor,
    capacity_bits: int = CHUNKYSEAL_CAPACITY_BITS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    payload_bits = watermark.detach().to(torch.uint8).view(-1).cpu()
    payload_len = int(payload_bits.numel())

    if capacity_bits != CHUNKYSEAL_CAPACITY_BITS:
        raise ValueError(
            f"only {CHUNKYSEAL_CAPACITY_BITS}-bit ChunkySeal payloads are supported, got {capacity_bits}"
        )

    if payload_len > MAX_DIRECT_PAYLOAD_BITS:
        raise ValueError(
            f"ChunkySeal direct side-channel supports at most {MAX_DIRECT_PAYLOAD_BITS} bits "
            f"after header/CRC, got {payload_len}. Current 880-bit watermark fits, but larger "
            "payloads need a seed-based side-channel design."
        )

    crc16 = _crc16_from_bits(payload_bits)
    packet = torch.zeros(capacity_bits, dtype=torch.uint8)
    packet[0:MAGIC_BITS] = _int_to_bits(PACKET_MAGIC, MAGIC_BITS)
    packet[MAGIC_BITS:MAGIC_BITS + LENGTH_BITS] = _int_to_bits(payload_len, LENGTH_BITS)
    packet[MAGIC_BITS + LENGTH_BITS:HEADER_BITS] = _int_to_bits(crc16, CRC_BITS)
    packet[HEADER_BITS:HEADER_BITS + payload_len] = payload_bits

    meta = {
        "payload_bits": payload_len,
        "capacity_bits": capacity_bits,
        "header_bits": HEADER_BITS,
        "crc16": crc16,
    }
    return packet, meta


@torch.inference_mode()
def embed_chunkyseal_on_image(
    args: Any,
    image: Image.Image,
    watermark: torch.Tensor,
) -> Tuple[Image.Image, Dict[str, Any]]:
    payload, meta = prepare_chunkyseal_payload(watermark)
    device = _get_arg(args, "device", "cuda:0")
    model = load_chunkyseal_model(args)

    image_tensor = to_tensor(image).unsqueeze(0).to(device)
    payload_tensor = payload.unsqueeze(0).to(device)
    outputs = model.embed(image_tensor, msgs=payload_tensor, is_video=False)
    watermarked_tensor = outputs["imgs_w"][0].detach().cpu()
    watermarked_image = to_pil_image(watermarked_tensor.clamp(0, 1))
    return watermarked_image, meta


def replace_first_frame(frames: list[Any], frame_image: Image.Image) -> list[Any]:
    if not frames:
        return frames

    first_frame = frames[0]
    if isinstance(first_frame, Image.Image):
        frames[0] = frame_image.copy()
        return frames

    if torch.is_tensor(first_frame):
        replacement = to_tensor(frame_image)
        if not first_frame.dtype.is_floating_point:
            replacement = (replacement * 255.0).round().to(first_frame.dtype)
        else:
            replacement = replacement.to(first_frame.dtype)
        frames[0] = replacement
        return frames

    replacement_np = np.asarray(frame_image)
    if isinstance(first_frame, np.ndarray):
        replacement_np = replacement_np.astype(first_frame.dtype, copy=False)
    frames[0] = replacement_np
    return frames


def _normalize_confidence(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.detach().float().cpu()
    return (2.0 * torch.sigmoid(logits.abs()) - 1.0).clamp(0.0, 1.0)


@torch.inference_mode()
def embed_first_frame_message_on_image(
    args: Any,
    image: Image.Image,
    bits: torch.Tensor,
) -> Tuple[Image.Image, Dict[str, Any]]:
    device = _get_arg(args, "device", "cuda:0")
    model = load_first_frame_model(args)

    payload_bits = bits.detach().to(torch.uint8).view(-1).cpu()
    image_tensor = to_tensor(image).unsqueeze(0).to(device)
    payload_tensor = payload_bits.unsqueeze(0).to(device)
    outputs = model.embed(image_tensor, msgs=payload_tensor, is_video=False)
    watermarked_tensor = outputs["imgs_w"][0].detach().cpu()
    watermarked_image = to_pil_image(watermarked_tensor.clamp(0, 1))
    return watermarked_image, {
        "payload_bits": int(payload_bits.numel()),
        "model_name": _get_arg(args, "first_frame_model_name", None),
    }


@torch.inference_mode()
def extract_first_frame_message_from_frame(
    args: Any,
    frame: Any,
    expected_bits: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    model = load_first_frame_model(args)
    device = _get_arg(args, "device", "cuda:0")

    frame_image = _as_pil_image(frame)
    frame_tensor = to_tensor(frame_image).unsqueeze(0).to(device)
    outputs = model.detect(frame_tensor, is_video=False)
    logits = outputs["preds"][0, 1:].detach().float().cpu().view(-1)
    bits = (logits > 0).to(torch.uint8)
    confidence = _normalize_confidence(logits)

    usable = bits.numel() >= expected_bits
    meta = {
        "usable": usable,
        "detected_bits": int(bits.numel()),
        "expected_bits": int(expected_bits),
    }
    if not usable:
        return None, None, meta

    return bits[:expected_bits], confidence[:expected_bits], meta


@torch.inference_mode()
def extract_chunkyseal_from_frame(
    args: Any,
    frame: Any,
    expected_payload_bits: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    model = load_chunkyseal_model(args)
    device = _get_arg(args, "device", "cuda:0")
    require_crc = bool(_get_arg(args, "chunkyseal_require_crc", False))

    frame_image = _as_pil_image(frame)
    frame_tensor = to_tensor(frame_image).unsqueeze(0).to(device)
    outputs = model.detect(frame_tensor, is_video=False)
    logits = outputs["preds"][0, 1:].detach().float().cpu()
    bits = (logits > 0).to(torch.uint8)
    confidence = _normalize_confidence(logits)

    if bits.numel() != CHUNKYSEAL_CAPACITY_BITS:
        raise ValueError(
            f"unexpected ChunkySeal output length {bits.numel()}, expected {CHUNKYSEAL_CAPACITY_BITS}"
        )

    magic = _bits_to_int(bits[0:MAGIC_BITS])
    declared_bits = _bits_to_int(bits[MAGIC_BITS:MAGIC_BITS + LENGTH_BITS])
    declared_crc = _bits_to_int(bits[MAGIC_BITS + LENGTH_BITS:HEADER_BITS])

    payload_bits = bits[HEADER_BITS:HEADER_BITS + expected_payload_bits]
    payload_confidence = confidence[HEADER_BITS:HEADER_BITS + expected_payload_bits]
    header_valid = magic == PACKET_MAGIC and declared_bits >= expected_payload_bits
    crc_ok = False

    if declared_bits <= MAX_DIRECT_PAYLOAD_BITS:
        crc_payload = bits[HEADER_BITS:HEADER_BITS + declared_bits]
        crc_ok = _crc16_from_bits(crc_payload) == declared_crc

    usable = header_valid and (crc_ok or not require_crc)
    meta = {
        "header_valid": header_valid,
        "crc_ok": crc_ok,
        "usable": usable,
        "declared_payload_bits": declared_bits,
        "expected_payload_bits": expected_payload_bits,
    }

    if not usable:
        return None, None, meta

    if not crc_ok:
        payload_confidence = payload_confidence * 0.75

    return payload_bits, payload_confidence, meta


def fuse_chunkyseal_with_latent(
    latent_bits: torch.Tensor,
    latent_confidence: torch.Tensor,
    chunky_bits: Optional[torch.Tensor],
    chunky_confidence: Optional[torch.Tensor],
    chunky_meta: Optional[Dict[str, Any]],
    fusion_bias: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    flat_latent_bits = latent_bits.detach().to(torch.uint8).view(-1)
    flat_latent_conf = latent_confidence.detach().float().view(-1)

    if chunky_bits is None or chunky_confidence is None or not chunky_meta or not chunky_meta.get("usable", False):
        return latent_bits, {
            "used_chunkyseal": False,
            "agreement_rate": None,
            "replaced_bits": 0,
        }

    flat_chunky_bits = chunky_bits.detach().to(torch.uint8).view(-1).to(flat_latent_bits.device)
    flat_chunky_conf = chunky_confidence.detach().float().view(-1).to(flat_latent_conf.device)

    if flat_chunky_bits.numel() != flat_latent_bits.numel():
        raise ValueError(
            f"chunkyseal payload size {flat_chunky_bits.numel()} does not match latent watermark size {flat_latent_bits.numel()}"
        )

    agreement = (flat_latent_bits == flat_chunky_bits).float().mean().item()
    use_chunky = flat_chunky_conf * float(fusion_bias) > flat_latent_conf

    fused_bits = flat_latent_bits.clone()
    fused_bits[use_chunky] = flat_chunky_bits[use_chunky]

    return fused_bits.view_as(latent_bits), {
        "used_chunkyseal": True,
        "agreement_rate": agreement,
        "replaced_bits": int(use_chunky.sum().item()),
    }
