from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


DEFAULT_PAYLOAD_BITS = 256


def flatten_bits(bits: torch.Tensor) -> torch.Tensor:
    return bits.detach().to(torch.uint8).view(-1).cpu()


def flatten_soft_bits(scores: torch.Tensor) -> torch.Tensor:
    return scores.detach().float().view(-1).cpu()


def confidence_to_llr(confidence: torch.Tensor, bits: torch.Tensor, llr_scale: float = 6.0) -> torch.Tensor:
    confidence = confidence.detach().float().view(-1).cpu().clamp(0.0, 1.0)
    bits = flatten_bits(bits).float()
    magnitude = confidence.clamp_min(1e-6) * float(llr_scale)
    sign = bits * 2.0 - 1.0
    return sign * magnitude


def signed_score_to_llr(score: torch.Tensor, llr_scale: float = 6.0) -> torch.Tensor:
    score = score.detach().float().view(-1).cpu().clamp(-1.0, 1.0)
    return score * float(llr_scale)


def llr_to_bits_and_confidence(llr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    llr = llr.detach().float().view(-1).cpu()
    bits = (llr >= 0.0).to(torch.uint8)
    confidence = torch.tanh(llr.abs() / 2.0).clamp(0.0, 1.0)
    return bits, confidence


@dataclass
class SparseSyndromeMatrix:
    num_checks: int
    num_variables: int
    rows_to_cols: List[List[int]]
    cols_to_rows: List[List[int]]


def _derive_seed(key_bytes: bytes, namespace: str) -> int:
    digest = hashlib.sha256(key_bytes + namespace.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def build_sparse_syndrome_matrix(
    key_bytes: bytes,
    num_variables: int,
    num_checks: int = DEFAULT_PAYLOAD_BITS,
    row_weight: int = 12,
) -> SparseSyndromeMatrix:
    if row_weight <= 0 or row_weight > num_variables:
        raise ValueError(f"invalid row_weight={row_weight} for num_variables={num_variables}")

    rng = np.random.default_rng(_derive_seed(key_bytes, f"syndrome-{num_checks}-{num_variables}-{row_weight}"))

    rows_to_cols: List[List[int]] = []
    cols_to_rows: List[List[int]] = [[] for _ in range(num_variables)]

    for row_idx in range(num_checks):
        cols = sorted(rng.choice(num_variables, size=row_weight, replace=False).tolist())
        rows_to_cols.append(cols)
        for col_idx in cols:
            cols_to_rows[col_idx].append(row_idx)

    return SparseSyndromeMatrix(
        num_checks=num_checks,
        num_variables=num_variables,
        rows_to_cols=rows_to_cols,
        cols_to_rows=cols_to_rows,
    )


def compute_syndrome(bits: torch.Tensor, matrix: SparseSyndromeMatrix) -> torch.Tensor:
    flat_bits = flatten_bits(bits)
    if flat_bits.numel() != matrix.num_variables:
        raise ValueError(
            f"bit count mismatch: expected {matrix.num_variables}, got {flat_bits.numel()}"
        )

    syndrome = torch.zeros(matrix.num_checks, dtype=torch.uint8)
    for row_idx, cols in enumerate(matrix.rows_to_cols):
        syndrome[row_idx] = int(flat_bits[cols].sum().item() % 2)
    return syndrome


def compute_local_check_agreement(
    predicted_syndrome: torch.Tensor,
    target_syndrome: torch.Tensor,
    matrix: SparseSyndromeMatrix,
) -> torch.Tensor:
    predicted = flatten_bits(predicted_syndrome)
    target = flatten_bits(target_syndrome)

    if predicted.numel() != matrix.num_checks or target.numel() != matrix.num_checks:
        raise ValueError(
            "syndrome length mismatch: "
            f"predicted={predicted.numel()}, target={target.numel()}, expected={matrix.num_checks}"
        )

    local_agreement = torch.zeros(matrix.num_variables, dtype=torch.float32)
    for var_idx, rows in enumerate(matrix.cols_to_rows):
        if not rows:
            continue
        local_agreement[var_idx] = (predicted[rows] == target[rows]).float().mean()
    return local_agreement


def pack_syndrome_payload(syndrome_bits: torch.Tensor, payload_bits: int = DEFAULT_PAYLOAD_BITS) -> Tuple[torch.Tensor, Dict[str, Any]]:
    syndrome_bits = flatten_bits(syndrome_bits)
    if syndrome_bits.numel() != payload_bits:
        raise ValueError(
            f"expected syndrome length {payload_bits}, got {syndrome_bits.numel()}"
        )

    return syndrome_bits.clone(), {
        "effective_bits": int(syndrome_bits.numel()),
        "payload_bits": int(payload_bits),
    }


def unpack_syndrome_payload(
    payload_bits: torch.Tensor,
    payload_confidence: torch.Tensor,
    expected_bits: int = DEFAULT_PAYLOAD_BITS,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    bits = flatten_bits(payload_bits)
    confidence = payload_confidence.detach().float().view(-1).cpu()

    if bits.numel() < expected_bits or confidence.numel() < expected_bits:
        raise ValueError(
            f"payload shorter than expected bits: bits={bits.numel()}, conf={confidence.numel()}, expected={expected_bits}"
        )

    bits = bits[:expected_bits]
    confidence = confidence[:expected_bits].clamp(0.0, 1.0)
    return bits, confidence, {
        "effective_bits": int(expected_bits),
        "payload_bits": int(expected_bits),
    }


def weighted_min_sum_decode(
    latent_llr: torch.Tensor,
    syndrome_llr: torch.Tensor,
    matrix: SparseSyndromeMatrix,
    num_iterations: int = 6,
    check_weight: float = 0.75,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    latent_llr = latent_llr.detach().float().view(-1).cpu()
    syndrome_llr = syndrome_llr.detach().float().view(-1).cpu()

    if latent_llr.numel() != matrix.num_variables:
        raise ValueError(
            f"latent_llr length mismatch: expected {matrix.num_variables}, got {latent_llr.numel()}"
        )
    if syndrome_llr.numel() != matrix.num_checks:
        raise ValueError(
            f"syndrome_llr length mismatch: expected {matrix.num_checks}, got {syndrome_llr.numel()}"
        )

    c_to_v: Dict[Tuple[int, int], float] = {}
    v_to_c: Dict[Tuple[int, int], float] = {}

    for var_idx, rows in enumerate(matrix.cols_to_rows):
        for row_idx in rows:
            v_to_c[(var_idx, row_idx)] = float(latent_llr[var_idx].item())
            c_to_v[(row_idx, var_idx)] = 0.0

    posterior = latent_llr.clone()
    best_posterior = latent_llr.clone()
    best_satisfied = float("-inf")
    best_iteration = 0
    iteration_summaries = []

    for iteration_idx in range(num_iterations):
        for row_idx, cols in enumerate(matrix.rows_to_cols):
            target_bit = 1.0 if syndrome_llr[row_idx].item() >= 0.0 else -1.0
            incoming = [v_to_c[(col_idx, row_idx)] for col_idx in cols]
            incoming_signs = [1.0 if value >= 0.0 else -1.0 for value in incoming]
            incoming_mags = [abs(value) for value in incoming]

            for local_idx, col_idx in enumerate(cols):
                other_sign = target_bit
                other_mins = []
                for other_idx, other_col in enumerate(cols):
                    if other_idx == local_idx:
                        continue
                    other_sign *= incoming_signs[other_idx]
                    other_mins.append(incoming_mags[other_idx])

                min_mag = min(other_mins) if other_mins else 0.0
                msg = float(check_weight) * other_sign * min(min_mag, abs(float(syndrome_llr[row_idx].item())))
                c_to_v[(row_idx, col_idx)] = msg

        for var_idx, rows in enumerate(matrix.cols_to_rows):
            posterior_value = float(latent_llr[var_idx].item()) + sum(c_to_v[(row_idx, var_idx)] for row_idx in rows)
            posterior[var_idx] = posterior_value
            for row_idx in rows:
                extrinsic = posterior_value - c_to_v[(row_idx, var_idx)]
                v_to_c[(var_idx, row_idx)] = extrinsic

        hard_bits = (posterior >= 0.0).to(torch.uint8)
        predicted_syndrome = compute_syndrome(hard_bits, matrix)
        syndrome_bits = (syndrome_llr >= 0.0).to(torch.uint8)
        satisfied = float((predicted_syndrome == syndrome_bits).float().mean().item())
        iteration_summaries.append(satisfied)
        if satisfied > best_satisfied:
            best_satisfied = satisfied
            best_iteration = iteration_idx + 1
            best_posterior = posterior.clone()

    return best_posterior, {
        "num_iterations": int(num_iterations),
        "check_weight": float(check_weight),
        "syndrome_agreement_by_iter": iteration_summaries,
        "best_iteration": int(best_iteration),
        "best_syndrome_agreement": None if best_satisfied == float("-inf") else float(best_satisfied),
        "final_syndrome_agreement": None if not iteration_summaries else float(iteration_summaries[-1]),
    }


def build_latent_llr_from_framewise(
    frame_bits: torch.Tensor,
    frame_confidence: torch.Tensor,
) -> torch.Tensor:
    if frame_bits.shape != frame_confidence.shape:
        raise ValueError("frame_bits/frame_confidence shape mismatch")
    if frame_bits.ndim != 3:
        raise ValueError("expected frame_bits shape [num_frames, H, W]")

    bits = frame_bits.detach().float().cpu()
    confidence = frame_confidence.detach().float().cpu().clamp(0.0, 1.0)
    signed = (bits * 2.0 - 1.0) * confidence
    return signed.sum(dim=0).reshape(-1)


def selective_syndrome_repair(
    latent_bits: torch.Tensor,
    latent_confidence: torch.Tensor,
    posterior_bits: torch.Tensor,
    posterior_confidence: torch.Tensor,
    target_syndrome_bits: torch.Tensor,
    matrix: SparseSyndromeMatrix,
    low_conf_threshold: float = 0.6,
    min_conf_gain: float = 0.05,
    min_local_agreement_gain: float = 0.2,
    max_replacement_ratio: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    latent_bits_cpu = latent_bits.detach().to(torch.uint8).cpu()
    posterior_bits_cpu = posterior_bits.detach().to(torch.uint8).cpu()
    latent_conf_cpu = latent_confidence.detach().float().cpu().clamp(0.0, 1.0)
    posterior_conf_cpu = posterior_confidence.detach().float().cpu().clamp(0.0, 1.0)
    target_syndrome_bits = flatten_bits(target_syndrome_bits)

    latent_bits_flat = latent_bits_cpu.view(-1)
    posterior_bits_flat = posterior_bits_cpu.view(-1)
    latent_conf_flat = latent_conf_cpu.view(-1)
    posterior_conf_flat = posterior_conf_cpu.view(-1)

    base_predicted_syndrome = compute_syndrome(latent_bits_flat, matrix)
    posterior_predicted_syndrome = compute_syndrome(posterior_bits_flat, matrix)
    base_local_agreement = compute_local_check_agreement(base_predicted_syndrome, target_syndrome_bits, matrix)
    posterior_local_agreement = compute_local_check_agreement(posterior_predicted_syndrome, target_syndrome_bits, matrix)

    diff_mask = posterior_bits_flat != latent_bits_flat
    low_conf_mask = latent_conf_flat <= float(low_conf_threshold)
    confidence_gain = posterior_conf_flat - latent_conf_flat
    local_agreement_gain = posterior_local_agreement - base_local_agreement

    candidate_mask = (
        diff_mask
        & low_conf_mask
        & (confidence_gain >= float(min_conf_gain))
        & (local_agreement_gain >= float(min_local_agreement_gain))
    )
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).view(-1)

    selected_indices = candidate_indices
    if candidate_indices.numel() > 0 and max_replacement_ratio is not None and max_replacement_ratio > 0:
        max_replacements = max(1, int(round(matrix.num_variables * float(max_replacement_ratio))))
        if candidate_indices.numel() > max_replacements:
            candidate_scores = local_agreement_gain[candidate_indices] * 2.0 + confidence_gain[candidate_indices]
            topk = torch.argsort(candidate_scores, descending=True)[:max_replacements]
            selected_indices = candidate_indices[topk]

    repaired_bits_flat = latent_bits_flat.clone()
    repaired_conf_flat = latent_conf_flat.clone()
    if selected_indices.numel() > 0:
        repaired_bits_flat[selected_indices] = posterior_bits_flat[selected_indices]
        repaired_conf_flat[selected_indices] = torch.maximum(
            repaired_conf_flat[selected_indices],
            posterior_conf_flat[selected_indices],
        )

    repaired_predicted_syndrome = compute_syndrome(repaired_bits_flat, matrix)
    repaired_local_agreement = compute_local_check_agreement(repaired_predicted_syndrome, target_syndrome_bits, matrix)

    def _agreement_score(predicted: torch.Tensor) -> float:
        return float((predicted == target_syndrome_bits).float().mean().item())

    repaired_bits = repaired_bits_flat.view_as(latent_bits_cpu)
    repaired_confidence = repaired_conf_flat.view_as(latent_conf_cpu)

    selected_conf_gain = confidence_gain[selected_indices] if selected_indices.numel() > 0 else torch.empty(0)
    selected_local_gain = local_agreement_gain[selected_indices] if selected_indices.numel() > 0 else torch.empty(0)

    return repaired_bits, repaired_confidence, {
        "enabled": True,
        "low_conf_threshold": float(low_conf_threshold),
        "min_conf_gain": float(min_conf_gain),
        "min_local_agreement_gain": float(min_local_agreement_gain),
        "max_replacement_ratio": float(max_replacement_ratio) if max_replacement_ratio is not None else None,
        "candidate_bits": int(candidate_indices.numel()),
        "replaced_bits": int(selected_indices.numel()),
        "selected_bit_indices": [int(index) for index in selected_indices.tolist()],
        "base_global_agreement": _agreement_score(base_predicted_syndrome),
        "posterior_global_agreement": _agreement_score(posterior_predicted_syndrome),
        "repaired_global_agreement": _agreement_score(repaired_predicted_syndrome),
        "selected_conf_gain_mean": None if selected_conf_gain.numel() == 0 else float(selected_conf_gain.mean().item()),
        "selected_local_gain_mean": None if selected_local_gain.numel() == 0 else float(selected_local_gain.mean().item()),
        "selected_local_agreement_after_mean": None
        if selected_indices.numel() == 0
        else float(repaired_local_agreement[selected_indices].mean().item()),
    }
