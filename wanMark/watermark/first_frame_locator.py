from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from wanMark.watermark.videoseal_bridge import extract_first_frame_message_from_frame
from wanMark.utils.experiment_io import get_arg
from wanMark.watermark.first_frame_reference import compute_locator_match, derive_locator_bits


def _load_bits_file(payload_path: str | Path) -> torch.Tensor:
    tokens = Path(payload_path).read_text(encoding="utf-8").split()
    if not tokens:
        return torch.empty(0, dtype=torch.uint8)
    return torch.tensor([int(token) for token in tokens], dtype=torch.uint8)


def resolve_expected_first_frame_bits(
    *,
    expected_payload_bits: int,
    payload_path: str | Path | None = None,
    key_bytes: bytes | None = None,
) -> tuple[torch.Tensor, dict]:
    if expected_payload_bits <= 0:
        raise ValueError(f"expected_payload_bits must be positive, got {expected_payload_bits}")

    if payload_path is not None:
        payload_path = Path(payload_path)
        if payload_path.exists():
            bits = _load_bits_file(payload_path)
            if bits.numel() < expected_payload_bits:
                raise ValueError(
                    f"payload file {payload_path} contains only {bits.numel()} bits, "
                    f"expected at least {expected_payload_bits}"
                )
            return bits[:expected_payload_bits].clone(), {
                "source": "payload_file",
                "payload_path": str(payload_path),
                "expected_payload_bits": int(expected_payload_bits),
            }

    if key_bytes is not None:
        return derive_locator_bits(key_bytes, int(expected_payload_bits)), {
            "source": "key_derived_locator",
            "expected_payload_bits": int(expected_payload_bits),
        }

    raise ValueError("either payload_path or key_bytes must be provided to resolve expected first-frame bits")


def scan_first_frame_reference_candidates(
    args: Any,
    frames,
    expected_bits: torch.Tensor,
    locator_threshold: Optional[float] = None,
    locator_margin: Optional[float] = None,
    locator_score_threshold: Optional[float] = None,
    force_best: bool = False,
):
    expected_bits = expected_bits.detach().to(torch.uint8).view(-1).cpu()
    if expected_bits.numel() == 0:
        raise ValueError("expected_bits must be non-empty")

    candidates = []
    for frame_idx, frame in enumerate(frames):
        payload_bits, payload_confidence, payload_meta = extract_first_frame_message_from_frame(
            args=args,
            frame=frame,
            expected_bits=int(expected_bits.numel()),
        )
        candidate = {
            "frame_index": int(frame_idx),
            "payload_bits": payload_bits,
            "payload_confidence": payload_confidence,
            "payload_meta": payload_meta,
            "locator_match": None,
        }
        if payload_bits is not None and payload_confidence is not None:
            candidate["locator_match"] = compute_locator_match(
                detected_locator_bits=payload_bits,
                detected_locator_confidence=payload_confidence,
                expected_locator_bits=expected_bits,
            )
        candidates.append(candidate)

    def _sort_key(item):
        match = item.get("locator_match") or {}
        weighted_agreement = match.get("weighted_agreement")
        weighted_score = match.get("weighted_score")
        confidence_mean = match.get("locator_confidence_mean")
        return (
            -1.0 if weighted_agreement is None else float(weighted_agreement),
            -1.0 if weighted_score is None else float(weighted_score),
            -1.0 if confidence_mean is None else float(confidence_mean),
            -int(item["frame_index"]),
        )

    sorted_candidates = sorted(candidates, key=_sort_key, reverse=True)
    best = sorted_candidates[0] if sorted_candidates else None
    second = sorted_candidates[1] if len(sorted_candidates) > 1 else None

    best_match = None if best is None else best.get("locator_match")
    second_match = None if second is None else second.get("locator_match")
    best_agreement = None if best_match is None else best_match.get("weighted_agreement")
    second_agreement = None if second_match is None else second_match.get("weighted_agreement")
    best_score = None if best_match is None else best_match.get("weighted_score")
    second_score = None if second_match is None else second_match.get("weighted_score")

    locator_threshold = float(
        locator_threshold
        if locator_threshold is not None
        else get_arg(args, "first_frame_locator_threshold", 0.83)
    )
    locator_margin = float(
        locator_margin
        if locator_margin is not None
        else get_arg(args, "first_frame_locator_margin", 0.05)
    )
    locator_score_threshold = float(
        locator_score_threshold
        if locator_score_threshold is not None
        else get_arg(args, "first_frame_locator_score_threshold", 0.66)
    )

    selected = None
    if (
        best is not None
        and best.get("payload_bits") is not None
        and best_agreement is not None
        and best_score is not None
        and float(best_agreement) >= locator_threshold
        and float(best_score) >= locator_score_threshold
        and (
            second_agreement is None
            or float(best_agreement) - float(second_agreement) >= locator_margin
        )
    ):
        selected = best

    selection_mode = "thresholded"
    if selected is None and force_best and best is not None and best.get("payload_bits") is not None:
        selected = best
        selection_mode = "best_fallback"
    elif selected is None:
        selection_mode = "none"

    selection_meta = {
        "num_frames_scanned": len(frames),
        "locator_threshold": locator_threshold,
        "locator_margin": locator_margin,
        "locator_score_threshold": locator_score_threshold,
        "best_frame_index": None if best is None else int(best["frame_index"]),
        "selected_frame_index": None if selected is None else int(selected["frame_index"]),
        "selection_mode": selection_mode,
        "force_best": bool(force_best),
        "selected_weighted_agreement": best_agreement,
        "selected_weighted_score": best_score,
        "top2_weighted_agreement_margin": None
        if best_agreement is None or second_agreement is None
        else float(best_agreement) - float(second_agreement),
        "top2_weighted_score_margin": None
        if best_score is None or second_score is None
        else float(best_score) - float(second_score),
        "frame_scores": [
            {
                "frame_index": int(item["frame_index"]),
                "usable": bool(item["payload_meta"].get("usable", False)) if item.get("payload_meta") else False,
                "weighted_agreement": None
                if item.get("locator_match") is None
                else item["locator_match"].get("weighted_agreement"),
                "weighted_score": None
                if item.get("locator_match") is None
                else item["locator_match"].get("weighted_score"),
                "locator_confidence_mean": None
                if item.get("locator_match") is None
                else item["locator_match"].get("locator_confidence_mean"),
            }
            for item in candidates
        ],
    }
    return selected, selection_meta
