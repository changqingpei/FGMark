import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT_DIR / 'core'
if str(CORE_DIR) not in sys.path:
    sys.path.append(str(CORE_DIR))

from entrypoint_utils import (
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    build_runtime_args,
    namespace_to_overrides,
)
from anchor_frame_flow_analysis import (
    calc_flow,
    frame_to_tensor,
    load_model,
    prepare_output_dir,
    resolve_output_dir,
    save_strategy_notes,
    summarize_flow,
)
from no_anchor_reorder_core import (
    build_order_report_rows as build_no_anchor_order_report_rows,
    recover_no_anchor_order,
    save_coordinate_plot as save_no_anchor_coordinate_plot,
)
from segmented_shuffle_sort_test import (
    compute_pairwise_accuracy,
    load_video_frames,
    save_order_plot,
    summarize_reordering,
    write_video,
)

TASK_DEFAULTS = {
    'seed': 0,
    'pair_mode': 'visual_knn',
    'visual_knn_neighbors': 6,
    'visual_feature_size': 32,
    'adjacency_uncertainty_weight': 0.2,
    'two_opt_passes': 5,
    'clean_probability_keep_threshold': 0.75,
}

TASK_ARG_KEYS = tuple(TASK_DEFAULTS.keys())


def add_task_arguments(parser):
    parser.add_argument(
        '--seed',
        help='random seed used to fully shuffle all frames',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--pair_mode',
        help='visual_knn uses a sparse no-anchor graph; all_pairs uses every unordered frame pair',
        choices=['visual_knn', 'all_pairs'],
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--visual_knn_neighbors',
        help='number of visual nearest neighbors kept per frame before optical-flow evaluation',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--visual_feature_size',
        help='grayscale downsample size used to build the cheap visual neighbor graph',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--adjacency_uncertainty_weight',
        help='weight assigned to mean_uncertainty inside the symmetric adjacency cost',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--two_opt_passes',
        help='maximum 2-opt refinement passes',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--clean_probability_keep_threshold',
        help='if the estimated no-reorder probability stays above this value, treat the input as already clean',
        default=argparse.SUPPRESS,
        type=float,
    )


def build_reorder_args(shared_overrides=None, task_overrides=None):
    return build_runtime_args(
        task_defaults=TASK_DEFAULTS,
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )


def validate_args(args):
    if not getattr(args, 'input_video', None):
        raise ValueError('--input_video must be provided either in main.py or on the command line.')
    if args.two_opt_passes < 0:
        raise ValueError('--two_opt_passes must be >= 0')
    if args.visual_knn_neighbors <= 0:
        raise ValueError('--visual_knn_neighbors must be >= 1')
    if args.visual_feature_size <= 0:
        raise ValueError('--visual_feature_size must be >= 1')
    if not (0.0 <= args.clean_probability_keep_threshold <= 1.0):
        raise ValueError('--clean_probability_keep_threshold must be in [0, 1].')
    if args.max_frames is not None and args.max_frames <= 1:
        raise ValueError('--max_frames must be > 1 when provided')


def build_parser():
    parser = argparse.ArgumentParser()
    add_shared_runtime_arguments(parser)
    add_task_arguments(parser)
    return parser


def parse_runtime_args(argv=None):
    parser = build_parser()
    cli_args = parser.parse_args(argv)
    args = build_reorder_args(
        shared_overrides=namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
        task_overrides=namespace_to_overrides(cli_args, TASK_ARG_KEYS),
    )
    validate_args(args)
    return args


def build_strategy_config(args):
    return {
        'flow_strategy': 'full_shuffle_no_anchor_global_coordinate',
        'description': (
            'Shuffle all frames, build a sparse no-anchor frame graph from visual nearest neighbors plus an MST, '
            'compute optical flow only on those graph edges, solve a global 1D coordinate from pairwise signed progress, '
            'then refine the path with local swaps.'
        ),
        'frame_stride': 1,
        'segment_length': 0,
        'segment_anchor_backtrack': 0,
        'progress_metric': 'pairwise_global_coordinate',
        'sorting_hint': (
            'Frames are sorted by a least-squares global coordinate inferred from all unordered pairwise flow relations.'
        ),
        'seed': int(args.seed),
        'pair_mode': args.pair_mode,
        'visual_knn_neighbors': int(args.visual_knn_neighbors),
        'visual_feature_size': int(args.visual_feature_size),
        'pair_weight_definition': 'log1p(weighted_mean_magnitude) / mean_uncertainty',
        'adjacency_cost_definition': 'weighted_mean_magnitude + adjacency_uncertainty_weight * mean_uncertainty',
        'orientation_rule': 'Choose the endpoint with smaller mean symmetric adjacency cost to all other frames as the start.',
        'best_case_rule': 'Also report the better of the recovered order and its full reversal.',
        'overwrite_policy': 'Existing outputs are preserved by writing a timestamped run directory when needed.',
    }


def make_records(frames):
    records = []
    for idx, frame_bgr in enumerate(frames):
        records.append({
            'record_uid': f'frame_{idx:06d}',
            'original_idx': idx,
            'frame_bgr': frame_bgr,
        })
    return records


def fully_shuffle_records(records, seed):
    rng = random.Random(seed)
    shuffled = records.copy()
    rng.shuffle(shuffled)
    for shuffled_pos, record in enumerate(shuffled):
        record['shuffled_pos'] = shuffled_pos
    return shuffled


def get_tensor_for_record(record, device, tensor_cache):
    key = record['record_uid']
    if key not in tensor_cache:
        tensor, _ = frame_to_tensor(record['frame_bgr'], device)
        tensor_cache[key] = tensor
    return tensor_cache[key]


def flow_metrics_between(args, model, device, tensor_cache, record_a, record_b, fps):
    tensor_a = get_tensor_for_record(record_a, device, tensor_cache)
    tensor_b = get_tensor_for_record(record_b, device, tensor_cache)
    flow, info = calc_flow(args, model, tensor_a, tensor_b)
    metrics, _, _ = summarize_flow(flow, info, args, record_b['original_idx'], fps)
    return metrics


def build_visual_features(shuffled_records, feature_size):
    features = []
    for record in shuffled_records:
        gray = cv2.cvtColor(record['frame_bgr'], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (feature_size, feature_size), interpolation=cv2.INTER_AREA)
        vector = small.astype(np.float32).reshape(-1)
        vector = (vector - vector.mean()) / (vector.std() + 1e-6)
        features.append(vector)
    return np.stack(features, axis=0)


def compute_feature_distance_matrix(features):
    squared_norm = np.sum(features * features, axis=1, keepdims=True)
    distance_matrix = squared_norm + squared_norm.T - 2.0 * np.matmul(features, features.T)
    distance_matrix = np.maximum(distance_matrix, 0.0)
    np.fill_diagonal(distance_matrix, np.inf)
    return distance_matrix.astype(np.float32)


def build_mst_pairs(distance_matrix):
    num_frames = distance_matrix.shape[0]
    if num_frames <= 1:
        return set()

    visited = np.zeros(num_frames, dtype=bool)
    visited[0] = True
    pairs = set()

    while not np.all(visited):
        best_cost = np.inf
        best_pair = None
        for i in np.where(visited)[0]:
            for j in np.where(~visited)[0]:
                cost = float(distance_matrix[i, j])
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (min(i, j), max(i, j))
        if best_pair is None:
            break
        pairs.add(best_pair)
        visited[best_pair[0]] = True
        visited[best_pair[1]] = True
    return pairs


def select_pair_indices(shuffled_records, pair_mode, visual_knn_neighbors, visual_feature_size):
    num_frames = len(shuffled_records)
    if pair_mode == 'all_pairs':
        return [(i, j) for i in range(num_frames) for j in range(i + 1, num_frames)]

    features = build_visual_features(shuffled_records, visual_feature_size)
    distance_matrix = compute_feature_distance_matrix(features)
    pairs = build_mst_pairs(distance_matrix)
    k = min(max(int(visual_knn_neighbors), 1), max(num_frames - 1, 1))

    for i in range(num_frames):
        nearest = np.argsort(distance_matrix[i])[:k]
        for j in nearest.tolist():
            if i == j:
                continue
            pairs.add((min(i, j), max(i, j)))

    return sorted(pairs)


def compute_unordered_pair_rows(args, model, device, tensor_cache, shuffled_records, fps, pair_indices):
    pair_rows = []
    with torch.no_grad():
        for i, j in pair_indices:
            record_i = shuffled_records[i]
            record_j = shuffled_records[j]
            metrics = flow_metrics_between(args, model, device, tensor_cache, record_i, record_j, fps)
            pair_rows.append({
                'i': i,
                'j': j,
                'record_uid_i': record_i['record_uid'],
                'record_uid_j': record_j['record_uid'],
                'original_idx_i': record_i['original_idx'],
                'original_idx_j': record_j['original_idx'],
                'weighted_mean_dx': metrics['weighted_mean_dx'],
                'weighted_mean_dy': metrics['weighted_mean_dy'],
                'weighted_mean_magnitude': metrics['weighted_mean_magnitude'],
                'mean_uncertainty': metrics['mean_uncertainty'],
                'motion_ratio_gt_3px': metrics['motion_ratio_gt_3px'],
            })
    return pair_rows


def infer_pair_axis(pair_rows):
    vectors = np.array(
        [[row['weighted_mean_dx'], row['weighted_mean_dy']] for row in pair_rows],
        dtype=np.float32,
    )
    if len(vectors) == 0:
        return np.array([1.0, 0.0], dtype=np.float32)

    _, _, vh = np.linalg.svd(vectors, full_matrices=False)
    axis = vh[0].astype(np.float32)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-8:
        return np.array([1.0, 0.0], dtype=np.float32)
    return axis / norm


def attach_pair_scores(pair_rows, pair_axis, adjacency_uncertainty_weight):
    for row in pair_rows:
        vector = np.array([row['weighted_mean_dx'], row['weighted_mean_dy']], dtype=np.float32)
        row['pair_progress'] = float(np.dot(vector, pair_axis))
        row['pair_weight'] = float(
            np.log1p(max(row['weighted_mean_magnitude'], 0.0)) / (row['mean_uncertainty'] + 1e-6)
        )
        row['adjacency_cost'] = float(
            row['weighted_mean_magnitude'] + adjacency_uncertainty_weight * row['mean_uncertainty']
        )
    return pair_rows


def solve_global_coordinates(pair_rows, num_frames):
    laplacian = np.zeros((num_frames, num_frames), dtype=np.float64)
    rhs = np.zeros(num_frames, dtype=np.float64)

    for row in pair_rows:
        i = row['i']
        j = row['j']
        weight = max(float(row['pair_weight']), 1e-6)
        progress = float(row['pair_progress'])

        laplacian[i, i] += weight
        laplacian[j, j] += weight
        laplacian[i, j] -= weight
        laplacian[j, i] -= weight

        rhs[i] -= weight * progress
        rhs[j] += weight * progress

    coordinates = np.zeros(num_frames, dtype=np.float64)
    if num_frames > 1:
        reduced = laplacian[1:, 1:]
        reduced_rhs = rhs[1:]
        coordinates[1:] = np.linalg.lstsq(reduced, reduced_rhs, rcond=None)[0]

    coordinates -= coordinates.mean()
    return coordinates.astype(np.float32)


def build_symmetric_cost_matrix(pair_rows, num_frames):
    matrix = np.full((num_frames, num_frames), np.inf, dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    for row in pair_rows:
        i = row['i']
        j = row['j']
        matrix[i, j] = row['adjacency_cost']
        matrix[j, i] = row['adjacency_cost']
    return matrix


def total_path_cost(order, cost_matrix):
    if len(order) <= 1:
        return 0.0
    if torch.is_tensor(cost_matrix):
        values = [float(cost_matrix[order[k], order[k + 1]].item()) for k in range(len(order) - 1)]
        return float(sum(values))
    return float(sum(cost_matrix[order[k], order[k + 1]] for k in range(len(order) - 1)))


def two_opt_refine(order, cost_matrix, max_passes=5):
    order = order.copy()
    if len(order) < 4:
        return order

    for _ in range(max_passes):
        improved = False
        for i in range(len(order) - 3):
            a = order[i]
            b = order[i + 1]
            for k in range(i + 2, len(order) - 1):
                c = order[k]
                d = order[k + 1]
                if torch.is_tensor(cost_matrix):
                    current_cost = float(cost_matrix[a, b].item() + cost_matrix[c, d].item())
                    swapped_cost = float(cost_matrix[a, c].item() + cost_matrix[b, d].item())
                else:
                    current_cost = cost_matrix[a, b] + cost_matrix[c, d]
                    swapped_cost = cost_matrix[a, c] + cost_matrix[b, d]
                if swapped_cost + 1e-6 < current_cost:
                    order[i + 1:k + 1] = reversed(order[i + 1:k + 1])
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return order


def choose_orientation(order, cost_matrix):
    first = order[0]
    last = order[-1]

    if torch.is_tensor(cost_matrix):
        first_values = torch.stack([cost_matrix[first, idx] for idx in order[1:]])
        last_values = torch.stack([cost_matrix[last, idx] for idx in order[:-1]])
        first_score = float(first_values.mean().item()) if len(order) > 1 else 0.0
        last_score = float(last_values.mean().item()) if len(order) > 1 else 0.0
    else:
        first_score = float(np.mean([cost_matrix[first, idx] for idx in order[1:]]))
        last_score = float(np.mean([cost_matrix[last, idx] for idx in order[:-1]]))

    if last_score + 1e-6 < first_score:
        return list(reversed(order)), {
            'chosen_start_frame_shuffled_pos': int(last),
            'chosen_start_mean_cost': last_score,
            'rejected_start_frame_shuffled_pos': int(first),
            'rejected_start_mean_cost': first_score,
            'reversed': True,
        }

    return order, {
        'chosen_start_frame_shuffled_pos': int(first),
        'chosen_start_mean_cost': first_score,
        'rejected_start_frame_shuffled_pos': int(last),
        'rejected_start_mean_cost': last_score,
        'reversed': False,
    }


def records_from_order(shuffled_records, order):
    return [shuffled_records[idx] for idx in order]


def build_order_report_rows(shuffled_records, recovered_records, coordinate_map):
    shuffled_pos_by_idx = {record['original_idx']: record['shuffled_pos'] for record in shuffled_records}
    rows = []
    for recovered_rank, record in enumerate(recovered_records):
        original_idx = record['original_idx']
        row = {
            'recovered_rank': recovered_rank,
            'original_idx': original_idx,
            'shuffled_pos': shuffled_pos_by_idx[original_idx],
            'rank_error': recovered_rank - original_idx,
            'abs_rank_error': abs(recovered_rank - original_idx),
            'global_coordinate': float(coordinate_map[record['record_uid']]),
        }
        rows.append(row)
    return rows


def save_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_order_index_csv(path, records, index_name):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([index_name, 'original_idx', 'shuffled_pos'])
        for order_idx, record in enumerate(records):
            writer.writerow([order_idx, record['original_idx'], record['shuffled_pos']])


def save_coordinate_plot(output_path, recovered_records, coordinate_map, title):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    ranks = np.arange(len(recovered_records))
    original_idx = np.array([record['original_idx'] for record in recovered_records], dtype=np.int32)
    coordinates = np.array([coordinate_map[record['record_uid']] for record in recovered_records], dtype=np.float32)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(ranks, original_idx, marker='o', markersize=3, linewidth=1.2)
    axes[0].plot(ranks, ranks, linestyle='--', linewidth=1.0, color='tab:gray')
    axes[0].set_ylabel('Original frame index')
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ranks, coordinates, marker='o', markersize=3, linewidth=1.2, color='tab:green')
    axes[1].set_xlabel('Recovered rank')
    axes[1].set_ylabel('Global coordinate')
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def choose_best_orientation_for_evaluation(recovered_records):
    forward_summary = summarize_reordering(recovered_records, recovered_records)
    reverse_records = list(reversed(recovered_records))
    reverse_summary = summarize_reordering(reverse_records, reverse_records)
    if reverse_summary['exact_match_ratio'] > forward_summary['exact_match_ratio']:
        return reverse_records, reverse_summary, True
    if reverse_summary['exact_match_ratio'] < forward_summary['exact_match_ratio']:
        return recovered_records, forward_summary, False
    if reverse_summary['pairwise_order_accuracy'] > forward_summary['pairwise_order_accuracy']:
        return reverse_records, reverse_summary, True
    return recovered_records, forward_summary, False


def summarize_against_ground_truth(shuffled_records, recovered_records):
    summary = summarize_reordering(shuffled_records, recovered_records)
    summary['pairwise_order_accuracy'] = float(compute_pairwise_accuracy(recovered_records))
    return summary


def _original_indices(records):
    return [int(record['original_idx']) for record in records]


def _pairwise_order_agreement(candidate_records, observed_records):
    candidate_rank_map = {
        int(record['original_idx']): int(rank)
        for rank, record in enumerate(candidate_records)
    }
    observed_original_indices = _original_indices(observed_records)
    correct = 0
    total = 0
    for i in range(len(observed_original_indices)):
        for j in range(i + 1, len(observed_original_indices)):
            total += 1
            left_idx = observed_original_indices[i]
            right_idx = observed_original_indices[j]
            if candidate_rank_map[left_idx] <= candidate_rank_map[right_idx]:
                correct += 1
    if total == 0:
        return 1.0
    return float(correct / total)


def _path_cost_for_records(records, cost_matrix, index_field='shuffled_pos'):
    if len(records) <= 1:
        return 0.0
    order = [int(record[index_field]) for record in records]
    costs = []
    for k in range(len(order) - 1):
        if torch.is_tensor(cost_matrix):
            value = float(cost_matrix[order[k], order[k + 1]].item())
        else:
            value = float(cost_matrix[order[k], order[k + 1]])
        if not np.isfinite(value):
            return None
        costs.append(value)
    return float(sum(costs))


def build_reorder_detection_summary(observed_records, candidate_records, cost_matrix, clean_probability_keep_threshold):
    if len(observed_records) <= 1:
        return {
            'candidate_rank_map': {int(record['original_idx']): int(rank) for rank, record in enumerate(candidate_records)},
            'candidate_ranks_in_observed_order': [0],
            'mean_absolute_rank_error_ratio': 0.0,
            'max_absolute_rank_error_ratio': 0.0,
            'pairwise_order_agreement': 1.0,
            'observed_path_cost': 0.0,
            'candidate_path_cost': 0.0,
            'path_cost_ratio_observed_over_candidate': 1.0,
            'normalized_path_improvement': 0.0,
            'reorder_anomaly_score': 0.0,
            'no_reorder_probability': 1.0,
            'reorder_attack_probability': 0.0,
            'should_apply_reordering': False,
            'clean_probability_keep_threshold': float(clean_probability_keep_threshold),
        }

    candidate_rank_map = {
        int(record['original_idx']): int(rank)
        for rank, record in enumerate(candidate_records)
    }
    observed_original_indices = _original_indices(observed_records)
    candidate_ranks_in_observed_order = [candidate_rank_map[idx] for idx in observed_original_indices]
    normalizer = float(max(len(observed_records) - 1, 1))
    abs_rank_errors = [
        abs(candidate_rank - observed_pos)
        for observed_pos, candidate_rank in enumerate(candidate_ranks_in_observed_order)
    ]
    mean_absolute_rank_error_ratio = float(sum(abs_rank_errors) / len(abs_rank_errors) / normalizer)
    max_absolute_rank_error_ratio = float(max(abs_rank_errors) / normalizer)
    pairwise_order_agreement = _pairwise_order_agreement(candidate_records, observed_records)

    observed_path_cost = _path_cost_for_records(observed_records, cost_matrix, index_field='shuffled_pos')
    candidate_path_cost = _path_cost_for_records(candidate_records, cost_matrix, index_field='shuffled_pos')
    finite_observed = observed_path_cost is not None and np.isfinite(observed_path_cost)
    finite_candidate = candidate_path_cost is not None and np.isfinite(candidate_path_cost)

    if finite_observed and finite_candidate and candidate_path_cost > 1e-8:
        path_cost_ratio = float(observed_path_cost / candidate_path_cost)
    elif finite_observed and finite_candidate and candidate_path_cost <= 1e-8:
        path_cost_ratio = 1.0 if observed_path_cost <= 1e-8 else None
    else:
        path_cost_ratio = None

    if not finite_observed or not finite_candidate or observed_path_cost <= 1e-8:
        normalized_path_improvement = 0.0
    else:
        normalized_path_improvement = float(
            max(observed_path_cost - candidate_path_cost, 0.0) / max(observed_path_cost, 1e-8)
        )

    reorder_anomaly_score = float(
        0.45 * mean_absolute_rank_error_ratio
        + 0.35 * (1.0 - pairwise_order_agreement)
        + 0.20 * normalized_path_improvement
    )
    no_reorder_probability = float(np.exp(-3.5 * reorder_anomaly_score))
    reorder_attack_probability = float(1.0 - no_reorder_probability)
    should_apply_reordering = bool(no_reorder_probability < clean_probability_keep_threshold)

    return {
        'candidate_rank_map': candidate_rank_map,
        'candidate_ranks_in_observed_order': candidate_ranks_in_observed_order,
        'mean_absolute_rank_error_ratio': mean_absolute_rank_error_ratio,
        'max_absolute_rank_error_ratio': max_absolute_rank_error_ratio,
        'pairwise_order_agreement': pairwise_order_agreement,
        'observed_path_cost': None if observed_path_cost is None else float(observed_path_cost),
        'candidate_path_cost': None if candidate_path_cost is None else float(candidate_path_cost),
        'path_cost_ratio_observed_over_candidate': path_cost_ratio,
        'normalized_path_improvement': normalized_path_improvement,
        'reorder_anomaly_score': reorder_anomaly_score,
        'no_reorder_probability': no_reorder_probability,
        'reorder_attack_probability': reorder_attack_probability,
        'should_apply_reordering': should_apply_reordering,
        'clean_probability_keep_threshold': float(clean_probability_keep_threshold),
    }


def save_summary(output_dir, payload):
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    heuristic = payload['summary']['heuristic_orientation']
    oracle = payload['summary']['oracle_best_orientation']
    lines = [
        f"Flow strategy: {payload['strategy']['flow_strategy']}",
        f"Frames: {payload['summary']['num_frames']}",
        f"Pair count: {payload['summary']['num_pairs']}",
        '',
        'Heuristic orientation result',
        f"Exact match ratio: {heuristic['exact_match_ratio']:.4f}",
        f"Mean absolute rank error: {heuristic['mean_absolute_rank_error']:.4f}",
        f"Max absolute rank error: {heuristic['max_absolute_rank_error']}",
        f"Pairwise order accuracy: {heuristic['pairwise_order_accuracy']:.4f}",
        '',
        'Best-case orientation result',
        f"Exact match ratio: {oracle['exact_match_ratio']:.4f}",
        f"Mean absolute rank error: {oracle['mean_absolute_rank_error']:.4f}",
        f"Max absolute rank error: {oracle['max_absolute_rank_error']}",
        f"Pairwise order accuracy: {oracle['pairwise_order_accuracy']:.4f}",
        f"Best case uses full reversal: {payload['summary']['oracle_used_full_reversal']}",
    ]
    (output_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_video_output_dir(base_output_dir, video_path):
    video_stem = video_path.stem
    return Path(base_output_dir) / video_stem


def run_test(args, model=None, device=None, output_dir_override=None):
    started_at = time.perf_counter()
    video_path = Path(args.input_video)
    strategy_config = build_strategy_config(args)
    if output_dir_override is not None:
        base_output_dir = Path(output_dir_override)
    else:
        base_output_dir = resolve_output_dir(args.output_dir, f'full_shuffle_no_anchor_{video_path.stem}')
    output_dir = prepare_output_dir(base_output_dir, strategy_config)
    save_strategy_notes(output_dir, strategy_config)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    original_records = make_records(frames)
    shuffled_records = fully_shuffle_records(original_records, args.seed)

    if model is None or device is None:
        model, device = load_model(args)
    tensor_cache = {}
    recovery = recover_no_anchor_order(
        args,
        model,
        device,
        shuffled_records,
        fps,
        tensor_cache=tensor_cache,
    )

    num_frames = len(shuffled_records)
    pair_rows = recovery['pair_rows']
    pair_axis = recovery['pair_axis']
    raw_order = recovery['raw_order']
    cost_matrix = recovery['cost_matrix']
    refined_order = recovery['refined_order']
    orientation_meta = recovery['orientation']
    heuristic_records = recovery['primary_records']
    heuristic_summary = summarize_against_ground_truth(shuffled_records, heuristic_records)
    reorder_detection = build_reorder_detection_summary(
        shuffled_records,
        heuristic_records,
        cost_matrix,
        clean_probability_keep_threshold=float(args.clean_probability_keep_threshold),
    )

    oracle_records, oracle_summary, oracle_used_reversal = choose_best_orientation_for_evaluation(heuristic_records)
    oracle_summary = summarize_against_ground_truth(shuffled_records, oracle_records)
    coordinate_map = recovery['coordinate_map']
    core_report_rows = build_no_anchor_order_report_rows(
        shuffled_records,
        heuristic_records,
        coordinate_map,
        input_position_field='shuffled_pos',
    )
    report_rows = []
    for row in core_report_rows:
        report_rows.append({
            'recovered_rank': row['recovered_rank'],
            'original_idx': row['original_idx'],
            'shuffled_pos': row['input_pos'],
            'rank_error': row['rank_error'],
            'abs_rank_error': row['abs_rank_error'],
            'global_coordinate': row['global_coordinate'],
        })

    save_csv(
        output_dir / 'pairwise_metrics.csv',
        pair_rows,
        [
            'i',
            'j',
            'record_uid_i',
            'record_uid_j',
            'original_idx_i',
            'original_idx_j',
            'weighted_mean_dx',
            'weighted_mean_dy',
            'weighted_mean_magnitude',
            'mean_uncertainty',
            'motion_ratio_gt_3px',
            'pair_progress',
            'pair_weight',
            'adjacency_cost',
        ],
    )
    save_csv(
        output_dir / 'heuristic_frame_order_report.csv',
        report_rows,
        [
            'recovered_rank',
            'original_idx',
            'shuffled_pos',
            'rank_error',
            'abs_rank_error',
            'global_coordinate',
        ],
    )
    save_order_index_csv(output_dir / 'shuffled_order.csv', shuffled_records, 'shuffled_pos')
    save_order_index_csv(output_dir / 'heuristic_recovered_order.csv', heuristic_records, 'recovered_rank')
    save_order_index_csv(output_dir / 'oracle_best_order.csv', oracle_records, 'recovered_rank')

    write_video(shuffled_records, output_dir / 'fully_shuffled.mp4', fps, width, height)
    write_video(heuristic_records, output_dir / 'heuristic_recovered.mp4', fps, width, height)
    write_video(oracle_records, output_dir / 'oracle_best_recovered.mp4', fps, width, height)

    order_plot_saved = save_order_plot(
        output_dir / 'heuristic_order_plot.png',
        heuristic_records,
        title='Full Shuffle No-Anchor Recovery',
    )
    coordinate_plot_saved = save_no_anchor_coordinate_plot(
        output_dir / 'global_coordinate_plot.png',
        heuristic_records,
        coordinate_map,
        title='Recovered Order And Global Coordinates',
    )

    summary_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'summary': {
            'num_frames': num_frames,
            'num_pairs': len(pair_rows),
            'solver_backend': recovery.get('solver_backend', 'cpu_numpy'),
            'pair_mode': args.pair_mode,
            'pair_axis': [float(pair_axis[0]), float(pair_axis[1])],
            'raw_path_cost': total_path_cost(raw_order, cost_matrix),
            'refined_path_cost': total_path_cost(refined_order, cost_matrix),
            'orientation': orientation_meta,
            'reorder_detection': reorder_detection,
            'heuristic_orientation': heuristic_summary,
            'oracle_best_orientation': oracle_summary,
            'oracle_used_full_reversal': bool(oracle_used_reversal),
            'order_plot_saved': bool(order_plot_saved),
            'coordinate_plot_saved': bool(coordinate_plot_saved),
            'elapsed_sec': float(time.perf_counter() - started_at),
        },
    }
    save_summary(output_dir, summary_payload)

    print(f'Full-shuffle no-anchor output: {output_dir}')
    print(f'Summary: {output_dir / "summary.json"}')
    print(f'Heuristic exact match ratio: {heuristic_summary["exact_match_ratio"]:.4f}')
    print(f'Heuristic pairwise order accuracy: {heuristic_summary["pairwise_order_accuracy"]:.4f}')
    print(f'Best-case exact match ratio: {oracle_summary["exact_match_ratio"]:.4f}')
    print(f'Best-case pairwise order accuracy: {oracle_summary["pairwise_order_accuracy"]:.4f}')
    return {
        'output_dir': output_dir,
        'summary_payload': summary_payload,
        'model': model,
        'device': device,
    }


def main(argv=None, args=None):
    if args is None:
        args = parse_runtime_args(argv)
    else:
        validate_args(args)
    run_test(args)


if __name__ == '__main__':
    main()
