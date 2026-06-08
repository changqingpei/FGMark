from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple

import numpy as np
import torch


DEFAULT_GROUP_SIZE = 4
DEFAULT_EFFECTIVE_BITS = 220
DEFAULT_PAYLOAD_BITS = 256
DEFAULT_SAMPLE_STRIDE = 4
DEFAULT_SAMPLE_OFFSET = 3
DEFAULT_LOCATOR_DOMAIN = b"wanmark_first_frame_locator_v1"


def flatten_bits(bits: torch.Tensor) -> torch.Tensor:
    return bits.detach().to(torch.uint8).view(-1).cpu()


def _bytes_to_bits(buffer: bytes, num_bits: int) -> torch.Tensor:
    if num_bits <= 0:
        return torch.empty(0, dtype=torch.uint8)

    packed = np.frombuffer(buffer, dtype=np.uint8)
    bits = torch.from_numpy(np.unpackbits(packed, bitorder="big")).to(torch.uint8)
    return bits[:num_bits].clone()


def derive_locator_bits(
    key_bytes: bytes,
    num_bits: int,
    domain: bytes = DEFAULT_LOCATOR_DOMAIN,
) -> torch.Tensor:
    if num_bits <= 0:
        return torch.empty(0, dtype=torch.uint8)

    chunks = []
    counter = 0
    bits_needed = num_bits
    while bits_needed > 0:
        digest = hashlib.sha256(domain + key_bytes + counter.to_bytes(4, "big")).digest()
        chunk = _bytes_to_bits(digest, min(bits_needed, len(digest) * 8))
        chunks.append(chunk)
        bits_needed -= int(chunk.numel())
        counter += 1

    return torch.cat(chunks, dim=0)[:num_bits].clone()


def pack_first_frame_locator_payload(
    key_bytes: bytes,
    payload_bits: int = DEFAULT_PAYLOAD_BITS,
    domain: bytes = DEFAULT_LOCATOR_DOMAIN,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    locator_bits = derive_locator_bits(
        key_bytes=key_bytes,
        num_bits=payload_bits,
        domain=domain,
    )
    meta = {
        "type": "locator_only",
        "payload_bits": int(payload_bits),
        "locator_bits": int(locator_bits.numel()),
        "locator_domain": domain.decode("utf-8", errors="ignore"),
    }
    return locator_bits, meta


def pack_sparse_reference_payload(
    source_bits: torch.Tensor,
    key_bytes: bytes,
    payload_bits: int = DEFAULT_PAYLOAD_BITS,
    sample_stride: int = DEFAULT_SAMPLE_STRIDE,
    sample_offset: int = DEFAULT_SAMPLE_OFFSET,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    flat_source = flatten_bits(source_bits)
    if sample_stride <= 0:
        raise ValueError(f"sample_stride must be positive, got {sample_stride}")
    if not 0 <= sample_offset < sample_stride:
        raise ValueError(
            f"sample_offset must be in [0, {sample_stride}), got {sample_offset}"
        )

    sampled_bits = flat_source[sample_offset::sample_stride].clone()
    if sampled_bits.numel() > payload_bits:
        raise ValueError(
            f"sparse payload has {sampled_bits.numel()} bits, exceeds payload capacity {payload_bits}"
        )

    locator_bits = derive_locator_bits(key_bytes, payload_bits - int(sampled_bits.numel()))
    payload = torch.zeros(payload_bits, dtype=torch.uint8)
    payload[: sampled_bits.numel()] = sampled_bits
    if locator_bits.numel() > 0:
        payload[sampled_bits.numel() : sampled_bits.numel() + locator_bits.numel()] = locator_bits

    meta = {
        "type": "sparse_stride_locator",
        "source_total_bits": int(flat_source.numel()),
        "sampled_bits": int(sampled_bits.numel()),
        "payload_bits": int(payload_bits),
        "sample_stride": int(sample_stride),
        "sample_offset": int(sample_offset),
        "locator_bits": int(locator_bits.numel()),
        "sample_indices": list(range(sample_offset, int(flat_source.numel()), sample_stride)),
    }
    return payload, meta


def split_sparse_reference_payload(
    payload_bits: torch.Tensor,
    payload_confidence: torch.Tensor,
    effective_bits: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    bits = flatten_bits(payload_bits)
    confidence = payload_confidence.detach().float().view(-1).cpu()

    if bits.numel() != confidence.numel():
        raise ValueError("payload bit/confidence length mismatch")
    if bits.numel() < effective_bits:
        raise ValueError(
            f"payload bit count {bits.numel()} is smaller than effective bit count {effective_bits}"
        )

    reference_bits = bits[:effective_bits].clone()
    reference_confidence = confidence[:effective_bits].clone()
    locator_bits = bits[effective_bits:].clone()
    locator_confidence = confidence[effective_bits:].clone()
    meta = {
        "effective_bits": int(effective_bits),
        "payload_bits": int(bits.numel()),
        "locator_bits": int(locator_bits.numel()),
    }
    return reference_bits, reference_confidence, locator_bits, locator_confidence, meta


def compute_locator_match(
    detected_locator_bits: torch.Tensor,
    detected_locator_confidence: torch.Tensor,
    expected_locator_bits: torch.Tensor,
) -> Dict[str, Any]:
    detected_bits = flatten_bits(detected_locator_bits)
    detected_confidence = detected_locator_confidence.detach().float().view(-1).cpu().clamp(0.0, 1.0)
    expected_bits = flatten_bits(expected_locator_bits)

    usable_count = min(
        int(detected_bits.numel()),
        int(detected_confidence.numel()),
        int(expected_bits.numel()),
    )
    if usable_count <= 0:
        return {
            "usable_bits": 0,
            "unweighted_agreement": None,
            "weighted_agreement": None,
            "weighted_score": None,
            "locator_confidence_mean": 0.0,
        }

    detected_bits = detected_bits[:usable_count]
    detected_confidence = detected_confidence[:usable_count]
    expected_bits = expected_bits[:usable_count]
    agreements = (detected_bits == expected_bits).float()
    weights = detected_confidence.clamp_min(1e-8)
    weight_sum = float(weights.sum().item())

    weighted_agreement = float((agreements * weights).sum().item() / weight_sum)
    weighted_score = float((((agreements * 2.0) - 1.0) * weights).sum().item() / weight_sum)
    return {
        "usable_bits": usable_count,
        "unweighted_agreement": float(agreements.mean().item()),
        "weighted_agreement": weighted_agreement,
        "weighted_score": weighted_score,
        "locator_confidence_mean": float(detected_confidence.mean().item()),
    }


def compute_group_parity(bits: torch.Tensor, group_size: int = DEFAULT_GROUP_SIZE) -> torch.Tensor:
    flat_bits = flatten_bits(bits)
    if flat_bits.numel() % group_size != 0:
        raise ValueError(
            f"bit count {flat_bits.numel()} is not divisible by group size {group_size}"
        )

    reshaped = flat_bits.view(-1, group_size)
    parity = (reshaped.sum(dim=1) % 2).to(torch.uint8)
    return parity


def _repeat_indices(effective_bits: int, payload_bits: int) -> torch.Tensor:
    if payload_bits < effective_bits:
        raise ValueError(
            f"payload bits {payload_bits} must be >= effective bits {effective_bits}"
        )

    num_extra = payload_bits - effective_bits
    if num_extra == 0:
        return torch.empty(0, dtype=torch.long)

    values = np.linspace(0, effective_bits - 1, num=num_extra, dtype=np.int64)
    return torch.from_numpy(values.astype(np.int64))


def pack_reference_payload(
    effective_bits: torch.Tensor,
    payload_bits: int = DEFAULT_PAYLOAD_BITS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    effective_bits = flatten_bits(effective_bits)
    num_effective = int(effective_bits.numel())

    repeat_indices = _repeat_indices(num_effective, payload_bits)
    payload = torch.zeros(payload_bits, dtype=torch.uint8)
    payload[:num_effective] = effective_bits

    if repeat_indices.numel() > 0:
        payload[num_effective:] = effective_bits[repeat_indices]

    meta = {
        "effective_bits": num_effective,
        "payload_bits": payload_bits,
        "repeated_positions": repeat_indices.tolist(),
    }
    return payload, meta


def unpack_reference_payload(
    payload_bits: torch.Tensor,
    payload_confidence: torch.Tensor,
    effective_bits: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    bits = flatten_bits(payload_bits)
    confidence = payload_confidence.detach().float().view(-1).cpu()

    if bits.numel() != confidence.numel():
        raise ValueError("payload bit/confidence length mismatch")
    if bits.numel() < effective_bits:
        raise ValueError(
            f"payload bit count {bits.numel()} is smaller than effective bit count {effective_bits}"
        )

    repeat_indices = _repeat_indices(effective_bits, int(bits.numel()))
    signed_scores = (bits[:effective_bits].float() * 2.0 - 1.0) * confidence[:effective_bits]
    total_weight = confidence[:effective_bits].clone()

    if repeat_indices.numel() > 0:
        extra_bits = bits[effective_bits:]
        extra_conf = confidence[effective_bits:]
        for offset, target_idx in enumerate(repeat_indices.tolist()):
            signed_scores[target_idx] += (float(extra_bits[offset]) * 2.0 - 1.0) * float(extra_conf[offset])
            total_weight[target_idx] += float(extra_conf[offset])

    decoded_bits = (signed_scores >= 0.0).to(torch.uint8)
    decoded_confidence = torch.where(
        total_weight > 0.0,
        (signed_scores.abs() / total_weight.clamp_min(1e-8)).clamp(0.0, 1.0),
        torch.zeros_like(total_weight),
    )
    meta = {
        "effective_bits": effective_bits,
        "payload_bits": int(bits.numel()),
        "repeated_positions": repeat_indices.tolist(),
    }
    return decoded_bits, decoded_confidence, meta


def compute_group_parity_accuracy(
    candidate_bits: torch.Tensor,
    reference_bits: torch.Tensor,
    reference_confidence: torch.Tensor | None = None,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> float:
    candidate_parity = compute_group_parity(candidate_bits, group_size=group_size)
    reference = flatten_bits(reference_bits)
    if candidate_parity.numel() != reference.numel():
        raise ValueError(
            f"candidate parity length {candidate_parity.numel()} does not match reference length {reference.numel()}"
        )

    agreements = (candidate_parity == reference).float()
    if reference_confidence is None:
        return float(agreements.mean().item())

    weights = reference_confidence.detach().float().view(-1).cpu()
    if weights.numel() != agreements.numel():
        raise ValueError("reference confidence length mismatch")

    total = float(weights.sum().item())
    if total <= 0.0:
        return float(agreements.mean().item())
    return float((agreements * weights).sum().item() / total)


def combine_frame_candidates(
    frame_bits: torch.Tensor,
    frame_confidence: torch.Tensor,
    frame_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if frame_bits.ndim != 3 or frame_confidence.ndim != 3:
        raise ValueError("frame_bits and frame_confidence must have shape [num_frames, H, W]")
    if frame_bits.shape != frame_confidence.shape:
        raise ValueError("frame_bits/frame_confidence shape mismatch")
    if frame_bits.shape[0] != frame_weights.numel():
        raise ValueError("frame_weights length mismatch")

    bits = frame_bits.detach().float().cpu()
    confidence = frame_confidence.detach().float().cpu().clamp(0.0, 1.0)
    weights = frame_weights.detach().float().view(-1, 1, 1).cpu().clamp_min(0.0)

    signed = (bits * 2.0 - 1.0) * confidence * weights
    total_weight = (confidence * weights).sum(dim=0)
    score = signed.sum(dim=0)

    fused_bits = (score >= 0.0).to(torch.uint8)
    fused_confidence = torch.where(
        total_weight > 0.0,
        (score.abs() / total_weight.clamp_min(1e-8)).clamp(0.0, 1.0),
        torch.zeros_like(total_weight),
    )
    return fused_bits, fused_confidence


def conservative_parity_repair(
    bits: torch.Tensor,
    confidence: torch.Tensor,
    reference_bits: torch.Tensor,
    reference_confidence: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
    bit_conf_threshold: float = 0.6,
    reference_conf_threshold: float = 0.6,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    flat_bits = bits.detach().to(torch.uint8).view(-1).cpu()
    flat_conf = confidence.detach().float().view(-1).cpu()
    ref_bits = flatten_bits(reference_bits)
    ref_conf = reference_confidence.detach().float().view(-1).cpu()

    if flat_bits.numel() % group_size != 0:
        raise ValueError(
            f"bit count {flat_bits.numel()} is not divisible by group size {group_size}"
        )

    num_groups = flat_bits.numel() // group_size
    if ref_bits.numel() != num_groups or ref_conf.numel() != num_groups:
        raise ValueError("reference parity shape mismatch")

    repaired = flat_bits.clone()
    flipped_indices = []

    for group_idx in range(num_groups):
        if float(ref_conf[group_idx]) < reference_conf_threshold:
            continue

        start = group_idx * group_size
        end = start + group_size
        group_bits = repaired[start:end]
        group_conf = flat_conf[start:end]
        parity = int(group_bits.sum().item() % 2)
        target = int(ref_bits[group_idx].item())

        if parity == target:
            continue

        low_conf_mask = group_conf < bit_conf_threshold
        low_conf_indices = torch.nonzero(low_conf_mask, as_tuple=False).view(-1)
        if low_conf_indices.numel() != 1:
            continue

        local_idx = int(low_conf_indices[0].item())
        repaired[start + local_idx] = 1 - repaired[start + local_idx]
        flipped_indices.append(start + local_idx)

    meta = {
        "repaired_groups": len(flipped_indices),
        "flipped_bit_indices": flipped_indices,
    }
    return repaired.view_as(bits), meta
