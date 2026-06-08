import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from entrypoint_utils import (
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    build_runtime_args,
    namespace_to_overrides,
)
from no_anchor_reorder_core import (
    build_knn_indices,
    build_visual_features,
    compute_feature_distance_matrix,
)
from segmented_shuffle_sort_test import load_video_frames


DEFAULT_TEST_OUTPUT_ROOT = Path('test_output_set')


TASK_DEFAULTS = {
    'clean_probability_keep_threshold': 0.75,
    'simulate_shuffle': False,
    'shuffle_ratio': 1.0,
    'feature_size': 32,
    'knn_neighbors': 6,
    'seed': 0,
}

TASK_ARG_KEYS = tuple(TASK_DEFAULTS.keys())


def make_records(frames):
    records = []
    for idx, frame_bgr in enumerate(frames):
        records.append({
            'record_uid': f'frame_{idx:06d}',
            'original_idx': idx,
            'frame_bgr': frame_bgr,
        })
    return records


def partial_shuffle_records(records, shuffle_ratio, seed):
    """Shuffle a fraction of frames. ratio=1.0 means full shuffle."""
    rng = random.Random(seed)
    n = len(records)
    num_to_shuffle = max(2, int(round(n * shuffle_ratio)))
    indices_to_shuffle = sorted(rng.sample(range(n), num_to_shuffle))
    shuffled = records.copy()
    subset = [shuffled[i] for i in indices_to_shuffle]
    rng.shuffle(subset)
    for pos, idx in enumerate(indices_to_shuffle):
        shuffled[idx] = subset[pos]
    return shuffled, indices_to_shuffle


def compute_adjacent_distance_ratio(distance_matrix):
    """Ratio of mean adjacent-frame distance to mean global distance."""
    n = distance_matrix.shape[0]
    if n < 2:
        return 0.0
    adjacent_distances = []
    for i in range(n - 1):
        adjacent_distances.append(float(distance_matrix[i, i + 1]))
    mean_adjacent = float(np.mean(adjacent_distances))

    triu_indices = np.triu_indices(n, k=1)
    all_distances = distance_matrix[triu_indices]
    mean_global = float(np.mean(all_distances))
    if mean_global <= 1e-8:
        return 0.0
    return mean_adjacent / mean_global


def compute_adjacent_rank_ratio(distance_matrix):
    """Mean normalized rank of the next frame among all frames sorted by distance."""
    n = distance_matrix.shape[0]
    if n < 2:
        return 0.0
    ranks = []
    for i in range(n - 1):
        row = distance_matrix[i].copy()
        row[i] = np.inf
        sorted_indices = np.argsort(row)
        rank = int(np.where(sorted_indices == (i + 1))[0][0])
        ranks.append(rank / (n - 1))
    return float(np.mean(ranks))


def compute_knn_temporal_coherence(knn_indices, temporal_radius=2):
    """Fraction of KNN edges connecting temporally close frames."""
    n = len(knn_indices)
    if n < 2:
        return 1.0
    total_edges = 0
    temporal_edges = 0
    for i, neighbors in enumerate(knn_indices):
        for j in neighbors:
            total_edges += 1
            if abs(i - j) <= temporal_radius:
                temporal_edges += 1
    if total_edges == 0:
        return 1.0
    return float(temporal_edges / total_edges)


def detect_shuffle(records, feature_size=32, knn_neighbors=6):
    """
    Detect whether frames are shuffled using visual feature statistics.
    Returns a dict with detection metrics and final decision.
    """
    features = build_visual_features(records, feature_size)
    distance_matrix = compute_feature_distance_matrix(features)
    knn_neighbors_effective = min(knn_neighbors, len(records) - 1)
    knn_indices, effective_k = build_knn_indices(distance_matrix, knn_neighbors_effective)

    adjacent_distance_ratio = compute_adjacent_distance_ratio(distance_matrix)
    adjacent_rank_ratio = compute_adjacent_rank_ratio(distance_matrix)
    knn_temporal_coherence = compute_knn_temporal_coherence(knn_indices)

    distance_signal = min(adjacent_distance_ratio / 0.8, 1.0)
    rank_signal = min(adjacent_rank_ratio / 0.3, 1.0)
    coherence_signal = 1.0 - min(knn_temporal_coherence / 0.8, 1.0)

    shuffle_score = (
        0.40 * distance_signal
        + 0.40 * rank_signal
        + 0.20 * coherence_signal
    )
    shuffle_score = max(0.0, min(1.0, shuffle_score))

    return {
        'adjacent_distance_ratio': float(adjacent_distance_ratio),
        'adjacent_rank_ratio': float(adjacent_rank_ratio),
        'knn_temporal_coherence': float(knn_temporal_coherence),
        'shuffle_score': float(shuffle_score),
        'feature_size': int(feature_size),
        'knn_neighbors': int(effective_k),
        'num_frames': len(records),
    }


def probability_from_shuffle_score(shuffle_score):
    """Convert shuffle_score to no-shuffle probability.

    Uses a Gaussian decay centered at 0.15 so that:
    - score <= 0.15 (clean video noise floor) → probability ~1.0
    - score ~0.20 → probability ~0.96
    - score ~0.35 → probability ~0.53
    - score ~0.50 → probability ~0.14
    - score >= 0.70 → probability ~0.01
    """
    offset = max(0.0, float(shuffle_score) - 0.15)
    return float(math.exp(-(offset * 4.0) ** 2))


def build_shuffle_check_args(shared_overrides=None, task_overrides=None):
    return build_runtime_args(
        task_defaults=TASK_DEFAULTS,
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )


def validate_shuffle_check_args(args):
    if not getattr(args, 'input_video', None):
        raise ValueError('--input_video must be provided.')
    if args.feature_size <= 0:
        raise ValueError('--feature_size must be >= 1')
    if args.knn_neighbors <= 0:
        raise ValueError('--knn_neighbors must be >= 1')
    if args.max_frames is not None and args.max_frames <= 1:
        raise ValueError('--max_frames must be > 1 when provided')
    if args.shuffle_ratio <= 0.0 or args.shuffle_ratio > 1.0:
        raise ValueError('--shuffle_ratio must be in (0, 1]')


def build_strategy_config(args):
    return {
        'task': 'shuffle_detection',
        'description': (
            'Detect whether a video has been subjected to frame shuffle attack '
            'using visual feature distance statistics and KNN temporal coherence.'
        ),
        'feature_size': int(args.feature_size),
        'knn_neighbors': int(args.knn_neighbors),
        'clean_probability_keep_threshold': float(args.clean_probability_keep_threshold),
        'metrics': [
            'adjacent_distance_ratio',
            'adjacent_rank_ratio',
            'knn_temporal_coherence',
        ],
        'decision_rule': (
            'Combine metrics into shuffle_score, convert to no_shuffle_probability '
            'via exponential decay, compare against clean_probability_keep_threshold.'
        ),
    }


def resolve_output_dir(output_dir, default_name):
    if output_dir is None:
        return DEFAULT_TEST_OUTPUT_ROOT / default_name
    resolved = Path(output_dir)
    if resolved.is_absolute():
        return resolved
    return DEFAULT_TEST_OUTPUT_ROOT / resolved


def run_shuffle_check(args):
    started_at = time.perf_counter()
    validate_shuffle_check_args(args)

    video_path = Path(args.input_video)
    strategy_config = build_strategy_config(args)
    output_dir = resolve_output_dir(args.output_dir, f'shuffle_check_{video_path.stem}')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'strategy.json', 'w', encoding='utf-8') as f:
        json.dump(strategy_config, f, indent=2, ensure_ascii=False)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    records = make_records(frames)

    shuffled_indices = []
    if args.simulate_shuffle:
        records, shuffled_indices = partial_shuffle_records(records, args.shuffle_ratio, args.seed)

    detection = detect_shuffle(records, args.feature_size, args.knn_neighbors)

    no_shuffle_probability = probability_from_shuffle_score(detection['shuffle_score'])
    shuffle_attack_probability = 1.0 - no_shuffle_probability
    is_shuffled = bool(no_shuffle_probability < args.clean_probability_keep_threshold)

    elapsed = float(time.perf_counter() - started_at)

    summary_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'summary': {
            'num_frames': detection['num_frames'],
            'adjacent_distance_ratio': detection['adjacent_distance_ratio'],
            'adjacent_rank_ratio': detection['adjacent_rank_ratio'],
            'knn_temporal_coherence': detection['knn_temporal_coherence'],
            'shuffle_score': detection['shuffle_score'],
            'no_shuffle_probability': float(no_shuffle_probability),
            'shuffle_attack_probability': float(shuffle_attack_probability),
            'clean_probability_keep_threshold': float(args.clean_probability_keep_threshold),
            'is_shuffled': is_shuffled,
            'elapsed_sec': elapsed,
        },
    }

    if args.simulate_shuffle:
        summary_payload['simulation'] = {
            'simulate_shuffle': True,
            'shuffle_ratio': float(args.shuffle_ratio),
            'seed': int(args.seed),
            'num_shuffled_frames': len(shuffled_indices),
        }

    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    s = summary_payload['summary']
    lines = [
        f"Video: {video_path}",
        f"Frames: {s['num_frames']}",
        f"Adjacent distance ratio: {s['adjacent_distance_ratio']:.4f}",
        f"Adjacent rank ratio: {s['adjacent_rank_ratio']:.4f}",
        f"KNN temporal coherence: {s['knn_temporal_coherence']:.4f}",
        f"Shuffle score: {s['shuffle_score']:.4f}",
        f"No-shuffle probability: {s['no_shuffle_probability']:.4f}",
        f"Shuffle attack probability: {s['shuffle_attack_probability']:.4f}",
        f"Threshold: {s['clean_probability_keep_threshold']}",
        f"Decision: {'SHUFFLED (attack detected)' if is_shuffled else 'CLEAN (no attack)'}",
        f"Elapsed: {elapsed:.2f}s",
    ]
    if args.simulate_shuffle:
        lines.append(f"Simulation: shuffle_ratio={args.shuffle_ratio}, seed={args.seed}")
    (output_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(f'[shuffle-check] output: {output_dir}')
    print(f'[shuffle-check] frames={s["num_frames"]} | shuffle_score={s["shuffle_score"]:.4f}')
    print(f'[shuffle-check] no_shuffle_probability={s["no_shuffle_probability"]:.4f}')
    print(f'[shuffle-check] decision: {"SHUFFLED" if is_shuffled else "CLEAN"}')

    return {
        'output_dir': output_dir,
        'summary_payload': summary_payload,
    }
