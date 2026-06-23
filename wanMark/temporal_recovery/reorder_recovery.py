import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from .runtime_config import (
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    build_runtime_args,
    namespace_to_overrides,
)
from .flow_consistency import (
    calc_flow,
    frame_to_tensor,
    load_model,
    prepare_output_dir,
    resolve_output_dir,
    save_strategy_notes,
    summarize_flow,
)
from .reorder_core import (
    build_order_report_rows as build_no_anchor_order_report_rows,
    recover_no_anchor_order,
    save_coordinate_plot as save_no_anchor_coordinate_plot,
)
from .anchored_reorder_recovery import (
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
    'fix_first_frame': True,
    'enable_first_frame_anchor': True,
    'first_frame_anchor_candidate_count': 0,
    'first_frame_anchor_weight': 1.0,
    'first_frame_anchor_path_weight': 1.0,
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
    parser.add_argument(
        '--fix_first_frame',
        help='keep frame 0 fixed and shuffle/recover only frames 1..N-1',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--no_fix_first_frame',
        help='shuffle/recover every frame; use this for T2V full-frame shuffle',
        dest='fix_first_frame',
        action='store_false',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--enable_first_frame_anchor',
        help='use fixed frame 0 to select tail orientation/rotation',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--disable_first_frame_anchor',
        help='disable first-frame anchoring during reorder recovery',
        dest='enable_first_frame_anchor',
        action='store_false',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--first_frame_anchor_candidate_count',
        help='number of start candidates per tail orientation; <=0 evaluates every tail frame',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--first_frame_anchor_weight',
        help='weight for the first-frame-to-tail-start transition cost',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--first_frame_anchor_path_weight',
        help='weight for the mean tail path cost when selecting the anchored tail start',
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
    if args.first_frame_anchor_candidate_count < 0:
        raise ValueError('--first_frame_anchor_candidate_count must be >= 0; use 0 to evaluate all tail frames.')
    if args.first_frame_anchor_weight < 0.0:
        raise ValueError('--first_frame_anchor_weight must be >= 0.')
    if args.first_frame_anchor_path_weight < 0.0:
        raise ValueError('--first_frame_anchor_path_weight must be >= 0.')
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
    fix_first_frame = bool(getattr(args, 'fix_first_frame', True))
    enable_first_frame_anchor = bool(getattr(args, 'enable_first_frame_anchor', True)) and fix_first_frame
    if fix_first_frame:
        description = (
            'Keep the first frame fixed, shuffle the remaining frames, build a sparse no-anchor frame graph '
            'from visual nearest neighbors plus an MST, '
            'compute optical flow only on those graph edges, solve a global 1D coordinate from pairwise signed progress, '
            'then refine the path with local swaps.'
        )
        first_frame_policy = 'Frame 0 is fixed in place; only frames 1..N-1 are shuffled and recovered.'
        first_frame_anchor_rule = (
            'Score forward/reversed tail candidates and possible tail starts using the fixed first-frame transition '
            'cost plus the mean tail path cost.'
        ) if enable_first_frame_anchor else 'Disabled by configuration.'
        orientation_rule = 'Choose the tail endpoint with smaller mean symmetric adjacency cost to other tail frames as the tail start.'
        best_case_rule = 'Also report the better of the recovered tail and its reversal while keeping frame 0 fixed.'
    else:
        description = (
            'Shuffle every frame, build a sparse no-anchor frame graph from visual nearest neighbors plus an MST, '
            'compute optical flow only on those graph edges, solve a global 1D coordinate from pairwise signed progress, '
            'then refine the path with local swaps.'
        )
        first_frame_policy = 'No fixed first frame; every frame is shuffled and recovered.'
        first_frame_anchor_rule = 'Disabled because there is no fixed first frame.'
        orientation_rule = 'Choose the sequence endpoint with smaller mean symmetric adjacency cost as the recovered start.'
        best_case_rule = 'Also report the better of the recovered sequence and its full reversal.'

    return {
        'flow_strategy': 'first_frame_fixed_tail_shuffle_global_coordinate' if fix_first_frame else 'full_shuffle_no_anchor_global_coordinate',
        'description': description,
        'frame_stride': 1,
        'segment_length': 0,
        'segment_anchor_backtrack': 0,
        'progress_metric': 'pairwise_global_coordinate',
        'sorting_hint': (
            'Frames are sorted by a least-squares global coordinate inferred from all unordered pairwise flow relations.'
        ),
        'seed': int(args.seed),
        'fix_first_frame': fix_first_frame,
        'enable_first_frame_anchor': enable_first_frame_anchor,
        'pair_mode': args.pair_mode,
        'visual_knn_neighbors': int(args.visual_knn_neighbors),
        'visual_feature_size': int(args.visual_feature_size),
        'pair_weight_definition': 'log1p(weighted_mean_magnitude) / mean_uncertainty',
        'adjacency_cost_definition': 'weighted_mean_magnitude + adjacency_uncertainty_weight * mean_uncertainty',
        'first_frame_policy': first_frame_policy,
        'orientation_rule': orientation_rule,
        'first_frame_anchor_rule': first_frame_anchor_rule,
        'first_frame_anchor_candidate_count': int(args.first_frame_anchor_candidate_count),
        'first_frame_anchor_weight': float(args.first_frame_anchor_weight),
        'first_frame_anchor_path_weight': float(args.first_frame_anchor_path_weight),
        'best_case_rule': best_case_rule,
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


def fully_shuffle_records(records, seed, fix_first_frame=True):
    if len(records) <= 1:
        shuffled = records.copy()
        for shuffled_pos, record in enumerate(shuffled):
            record['shuffled_pos'] = shuffled_pos
            record['input_pos'] = shuffled_pos
        return shuffled

    rng = random.Random(seed)
    if fix_first_frame:
        first = records[0]
        tail = records[1:].copy()
        rng.shuffle(tail)
        shuffled = [first] + tail
    else:
        shuffled = records.copy()
        rng.shuffle(shuffled)
    for shuffled_pos, record in enumerate(shuffled):
        record['shuffled_pos'] = shuffled_pos
        record['input_pos'] = shuffled_pos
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


def choose_best_orientation_for_evaluation(observed_records, recovered_records):
    forward_records = list(recovered_records)
    reverse_records = list(reversed(recovered_records))
    forward_summary = summarize_against_ground_truth(observed_records, forward_records)
    reverse_summary = summarize_against_ground_truth(observed_records, reverse_records)
    if reverse_summary['exact_match_ratio'] > forward_summary['exact_match_ratio']:
        return reverse_records, reverse_summary, True
    if reverse_summary['exact_match_ratio'] < forward_summary['exact_match_ratio']:
        return forward_records, forward_summary, False
    if reverse_summary['pairwise_order_accuracy'] > forward_summary['pairwise_order_accuracy']:
        return reverse_records, reverse_summary, True
    return forward_records, forward_summary, False


def summarize_against_ground_truth(shuffled_records, recovered_records):
    summary = summarize_reordering(shuffled_records, recovered_records)
    summary['pairwise_order_accuracy'] = float(compute_pairwise_accuracy(recovered_records))
    return summary


def summarize_tail_order(recovered_tail_records):
    if not recovered_tail_records:
        return {
            'num_frames': 0,
            'exact_match_count': 0,
            'exact_match_ratio': 1.0,
            'mean_absolute_rank_error': 0.0,
            'max_absolute_rank_error': 0,
            'pairwise_order_accuracy': 1.0,
            'recovered_original_indices': [],
        }

    original_indices = [int(record['original_idx']) for record in recovered_tail_records]
    rank_errors = [
        recovered_tail_rank - (original_idx - 1)
        for recovered_tail_rank, original_idx in enumerate(original_indices)
    ]
    abs_rank_errors = [abs(value) for value in rank_errors]
    exact_match_count = sum(1 for value in rank_errors if value == 0)
    return {
        'num_frames': len(recovered_tail_records),
        'exact_match_count': int(exact_match_count),
        'exact_match_ratio': float(exact_match_count / len(recovered_tail_records)),
        'mean_absolute_rank_error': float(np.mean(abs_rank_errors)),
        'max_absolute_rank_error': int(max(abs_rank_errors)),
        'pairwise_order_accuracy': float(compute_pairwise_accuracy(recovered_tail_records)),
        'recovered_original_indices': original_indices,
    }


def choose_best_tail_orientation_for_evaluation(first_record, recovered_tail_records, observed_records):
    forward_records = [first_record] + list(recovered_tail_records)
    reverse_records = [first_record] + list(reversed(recovered_tail_records))
    forward_summary = summarize_against_ground_truth(observed_records, forward_records)
    reverse_summary = summarize_against_ground_truth(observed_records, reverse_records)
    if reverse_summary['exact_match_ratio'] > forward_summary['exact_match_ratio']:
        return reverse_records, reverse_summary, True
    if reverse_summary['exact_match_ratio'] < forward_summary['exact_match_ratio']:
        return forward_records, forward_summary, False
    if reverse_summary['pairwise_order_accuracy'] > forward_summary['pairwise_order_accuracy']:
        return reverse_records, reverse_summary, True
    return forward_records, forward_summary, False


def _fixed_first_coordinate(coordinate_map):
    values = [float(value) for value in coordinate_map.values() if np.isfinite(float(value))]
    if not values:
        return 0.0
    return float(min(values) - 1.0)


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



def _rotate_tail_records(records, start_index):
    if not records:
        return []
    start_index = int(start_index) % len(records)
    return list(records[start_index:]) + list(records[:start_index])


def _record_anchor_meta(record):
    if record is None:
        return None
    return {
        'record_uid': record.get('record_uid'),
        'original_idx': int(record.get('original_idx', -1)),
        'shuffled_pos': int(record.get('shuffled_pos', -1)),
        'tail_pos': None if record.get('tail_pos') is None else int(record.get('tail_pos')),
    }


def _score_anchor_candidate(anchor_cost, tail_mean_path_cost, anchor_weight, path_weight):
    if anchor_weight > 0.0 and (anchor_cost is None or not np.isfinite(anchor_cost)):
        return None
    if path_weight > 0.0 and (tail_mean_path_cost is None or not np.isfinite(tail_mean_path_cost)):
        return None
    return float(anchor_weight * (0.0 if anchor_cost is None else anchor_cost) + path_weight * (0.0 if tail_mean_path_cost is None else tail_mean_path_cost))


def _anchor_transition_cost(args, model, device, tensor_cache, first_record, start_record, fps):
    metrics = flow_metrics_between(args, model, device, tensor_cache, first_record, start_record, fps)
    anchor_cost = float(
        metrics['weighted_mean_magnitude']
        + float(args.adjacency_uncertainty_weight) * metrics['mean_uncertainty']
    )
    return {
        'anchor_cost': anchor_cost,
        'weighted_mean_dx': float(metrics['weighted_mean_dx']),
        'weighted_mean_dy': float(metrics['weighted_mean_dy']),
        'weighted_mean_magnitude': float(metrics['weighted_mean_magnitude']),
        'mean_uncertainty': float(metrics['mean_uncertainty']),
        'motion_ratio_gt_3px': float(metrics['motion_ratio_gt_3px']),
    }


def _candidate_score_sort_key(candidate):
    score = candidate.get('total_score')
    if score is None or not np.isfinite(float(score)):
        return (1, float('inf'))
    return (0, float(score))


def apply_first_frame_anchor_to_tail(
    args,
    model,
    device,
    tensor_cache,
    first_record,
    recovered_tail_records,
    cost_matrix,
    fps,
):
    tail_records = list(recovered_tail_records)
    if first_record is None:
        return tail_records, {
            'enabled': False,
            'reason': 'missing_fixed_first_frame',
        }
    if len(tail_records) <= 1:
        return tail_records, {
            'enabled': False,
            'reason': 'tail_too_short',
            'num_tail_frames': int(len(tail_records)),
        }
    if model is None or device is None:
        return tail_records, {
            'enabled': False,
            'reason': 'missing_flow_model',
            'num_tail_frames': int(len(tail_records)),
        }

    num_tail_frames = len(tail_records)
    requested_candidate_count = int(getattr(args, 'first_frame_anchor_candidate_count', 0))
    candidate_count = num_tail_frames if requested_candidate_count <= 0 else min(requested_candidate_count, num_tail_frames)
    anchor_weight = float(getattr(args, 'first_frame_anchor_weight', 1.0))
    path_weight = float(getattr(args, 'first_frame_anchor_path_weight', 1.0))
    anchor_cache = {}
    candidates = []

    for orientation, base_records in (
        ('forward', tail_records),
        ('reverse', list(reversed(tail_records))),
    ):
        for rotation in range(candidate_count):
            candidate_records = _rotate_tail_records(base_records, rotation)
            start_record = candidate_records[0]
            start_uid = start_record['record_uid']
            if start_uid not in anchor_cache:
                anchor_cache[start_uid] = _anchor_transition_cost(
                    args,
                    model,
                    device,
                    tensor_cache,
                    first_record,
                    start_record,
                    fps,
                )
            anchor_metrics = anchor_cache[start_uid]
            tail_path_cost = _path_cost_for_records(candidate_records, cost_matrix, index_field='tail_pos')
            tail_mean_path_cost = None if tail_path_cost is None else float(tail_path_cost / max(num_tail_frames - 1, 1))
            total_score = _score_anchor_candidate(
                anchor_metrics['anchor_cost'],
                tail_mean_path_cost,
                anchor_weight,
                path_weight,
            )
            candidates.append({
                'orientation': orientation,
                'rotation': int(rotation),
                'start': _record_anchor_meta(start_record),
                'anchor_cost': float(anchor_metrics['anchor_cost']),
                'tail_path_cost': None if tail_path_cost is None else float(tail_path_cost),
                'tail_mean_path_cost': tail_mean_path_cost,
                'total_score': total_score,
                'weighted_mean_dx': anchor_metrics['weighted_mean_dx'],
                'weighted_mean_dy': anchor_metrics['weighted_mean_dy'],
                'weighted_mean_magnitude': anchor_metrics['weighted_mean_magnitude'],
                'mean_uncertainty': anchor_metrics['mean_uncertainty'],
                'motion_ratio_gt_3px': anchor_metrics['motion_ratio_gt_3px'],
                'tail_original_indices_head': [int(record['original_idx']) for record in candidate_records[:8]],
            })

    finite_candidates = [candidate for candidate in candidates if candidate.get('total_score') is not None]
    if finite_candidates:
        selected = min(finite_candidates, key=lambda candidate: float(candidate['total_score']))
    else:
        selected = next(
            candidate
            for candidate in candidates
            if candidate['orientation'] == 'forward' and candidate['rotation'] == 0
        )

    selected_base_records = tail_records if selected['orientation'] == 'forward' else list(reversed(tail_records))
    selected_tail_records = _rotate_tail_records(selected_base_records, selected['rotation'])
    forward_endpoint = next(
        candidate
        for candidate in candidates
        if candidate['orientation'] == 'forward' and candidate['rotation'] == 0
    )
    reverse_endpoint = next(
        candidate
        for candidate in candidates
        if candidate['orientation'] == 'reverse' and candidate['rotation'] == 0
    )
    direction_choice = 'forward'
    if reverse_endpoint['anchor_cost'] + 1e-6 < forward_endpoint['anchor_cost']:
        direction_choice = 'reverse'

    ranked_candidates = sorted(candidates, key=_candidate_score_sort_key)
    meta = {
        'enabled': True,
        'num_tail_frames': int(num_tail_frames),
        'candidate_count_requested': int(requested_candidate_count),
        'candidate_count_per_orientation': int(candidate_count),
        'candidate_count_total': int(len(candidates)),
        'anchor_weight': anchor_weight,
        'tail_path_weight': path_weight,
        'score_definition': 'anchor_weight * first_frame_to_start_cost + tail_path_weight * mean_tail_path_cost',
        'direction_endpoint_choice': direction_choice,
        'direction_endpoint_anchor_margin': float(abs(reverse_endpoint['anchor_cost'] - forward_endpoint['anchor_cost'])),
        'forward_endpoint_candidate': forward_endpoint,
        'reverse_endpoint_candidate': reverse_endpoint,
        'selected_candidate': selected,
        'selected_orientation': selected['orientation'],
        'selected_rotation': int(selected['rotation']),
        'selected_start': selected['start'],
        'selected_total_score': selected.get('total_score'),
        'selected_anchor_cost': selected.get('anchor_cost'),
        'selected_tail_mean_path_cost': selected.get('tail_mean_path_cost'),
        'applied': bool(selected['orientation'] != 'forward' or int(selected['rotation']) != 0),
        'top_candidates': ranked_candidates[:10],
    }
    if not finite_candidates:
        meta['fallback_reason'] = 'no_finite_anchor_candidate_score'
    return selected_tail_records, meta


def build_reorder_detection_summary(
    observed_records,
    candidate_records,
    cost_matrix,
    clean_probability_keep_threshold,
    cost_index_field='shuffled_pos',
):
    if len(observed_records) <= 1:
        return {
            'candidate_rank_map': {int(record['original_idx']): int(rank) for rank, record in enumerate(candidate_records)},
            'candidate_ranks_in_observed_order': [0] if observed_records else [],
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

    observed_path_cost = _path_cost_for_records(observed_records, cost_matrix, index_field=cost_index_field)
    candidate_path_cost = _path_cost_for_records(candidate_records, cost_matrix, index_field=cost_index_field)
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
    pre_anchor_tail_heuristic = payload['summary'].get('pre_anchor_tail_heuristic_orientation', {})
    tail_heuristic = payload['summary'].get('tail_heuristic_orientation', {})
    tail_oracle = payload['summary'].get('tail_oracle_best_orientation', {})
    first_frame_anchor = payload['summary'].get('first_frame_anchor', {}) or {}
    lines = [
        f"Flow strategy: {payload['strategy']['flow_strategy']}",
        f"Frames: {payload['summary']['num_frames']}",
        f"Recovery frames: {payload['summary'].get('num_recovery_frames', payload['summary'].get('num_frames', 0))}",
        f"Tail frames recovered: {payload['summary'].get('num_tail_frames', 0)}",
        f"Pair count: {payload['summary']['num_pairs']}",
        f"First-frame anchor enabled: {first_frame_anchor.get('enabled', False)}",
        f"First-frame anchor applied: {first_frame_anchor.get('applied', False)}",
        f"First-frame anchor orientation: {first_frame_anchor.get('selected_orientation')}",
        f"First-frame anchor rotation: {first_frame_anchor.get('selected_rotation')}",
        '',
        'Heuristic orientation result',
        f"Exact match ratio: {heuristic['exact_match_ratio']:.4f}",
        f"Mean absolute rank error: {heuristic['mean_absolute_rank_error']:.4f}",
        f"Max absolute rank error: {heuristic['max_absolute_rank_error']}",
        f"Pairwise order accuracy: {heuristic['pairwise_order_accuracy']:.4f}",
        f"Pre-anchor tail exact match ratio: {pre_anchor_tail_heuristic.get('exact_match_ratio', 0.0):.4f}",
        f"Pre-anchor tail pairwise order accuracy: {pre_anchor_tail_heuristic.get('pairwise_order_accuracy', 0.0):.4f}",
        f"Tail exact match ratio: {tail_heuristic.get('exact_match_ratio', 0.0):.4f}",
        f"Tail pairwise order accuracy: {tail_heuristic.get('pairwise_order_accuracy', 0.0):.4f}",
        '',
        'Best-case orientation result',
        f"Exact match ratio: {oracle['exact_match_ratio']:.4f}",
        f"Mean absolute rank error: {oracle['mean_absolute_rank_error']:.4f}",
        f"Max absolute rank error: {oracle['max_absolute_rank_error']}",
        f"Pairwise order accuracy: {oracle['pairwise_order_accuracy']:.4f}",
        f"Tail exact match ratio: {tail_oracle.get('exact_match_ratio', 0.0):.4f}",
        f"Tail pairwise order accuracy: {tail_oracle.get('pairwise_order_accuracy', 0.0):.4f}",
        f"Best case uses full reversal: {payload['summary'].get('oracle_used_full_reversal', False)}",
        f"Best case uses tail reversal: {payload['summary'].get('oracle_used_tail_reversal', False)}",
    ]
    (output_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_video_output_dir(base_output_dir, video_path):
    video_stem = video_path.stem
    return Path(base_output_dir) / video_stem


def run_test(args, model=None, device=None, output_dir_override=None):
    started_at = time.perf_counter()
    video_path = Path(args.input_video)
    fix_first_frame = bool(getattr(args, 'fix_first_frame', True))
    enable_first_frame_anchor = bool(getattr(args, 'enable_first_frame_anchor', True)) and fix_first_frame
    strategy_config = build_strategy_config(args)
    if output_dir_override is not None:
        base_output_dir = Path(output_dir_override)
    else:
        base_output_dir = resolve_output_dir(args.output_dir, f'full_shuffle_no_anchor_{video_path.stem}')
    output_dir = prepare_output_dir(base_output_dir, strategy_config)
    save_strategy_notes(output_dir, strategy_config)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    original_records = make_records(frames)
    shuffled_records = fully_shuffle_records(original_records, args.seed, fix_first_frame=fix_first_frame)
    fixed_first_record = shuffled_records[0] if fix_first_frame and shuffled_records else None
    if fix_first_frame:
        recovery_records = shuffled_records[1:] if len(shuffled_records) > 1 else []
        recovery_position_field = 'tail_pos'
        for recovery_pos, record in enumerate(recovery_records):
            record['tail_pos'] = recovery_pos
    else:
        recovery_records = list(shuffled_records)
        recovery_position_field = 'shuffled_pos'

    tensor_cache = {}
    if len(recovery_records) > 1:
        if model is None or device is None:
            model, device = load_model(args)
        recovery = recover_no_anchor_order(
            args,
            model,
            device,
            recovery_records,
            fps,
            tensor_cache=tensor_cache,
        )
    else:
        recovery = {
            'pair_rows': [],
            'pair_axis': np.array([1.0, 0.0], dtype=np.float32),
            'raw_order': list(range(len(recovery_records))),
            'cost_matrix': np.zeros((len(recovery_records), len(recovery_records)), dtype=np.float32),
            'refined_order': list(range(len(recovery_records))),
            'orientation': {
                'chosen_start_frame_shuffled_pos': None,
                'chosen_start_mean_cost': 0.0,
                'rejected_start_frame_shuffled_pos': None,
                'rejected_start_mean_cost': 0.0,
                'reversed': False,
            },
            'primary_records': list(recovery_records),
            'coordinate_map': {},
            'solver_backend': 'not_needed_single_frame_or_empty_recovery_set',
        }

    num_frames = len(shuffled_records)
    num_recovery_frames = len(recovery_records)
    num_tail_frames = num_recovery_frames if fix_first_frame else 0
    pair_rows = recovery['pair_rows']
    pair_axis = recovery['pair_axis']
    raw_order = recovery['raw_order']
    cost_matrix = recovery['cost_matrix']
    refined_order = recovery['refined_order']
    orientation_meta = recovery['orientation']
    pre_anchor_recovered_records = list(recovery['primary_records'])

    if fix_first_frame:
        pre_anchor_tail_records = pre_anchor_recovered_records
        pre_anchor_tail_summary = summarize_tail_order(pre_anchor_tail_records)
        if enable_first_frame_anchor:
            heuristic_tail_records, first_frame_anchor_meta = apply_first_frame_anchor_to_tail(
                args,
                model,
                device,
                tensor_cache,
                fixed_first_record,
                pre_anchor_tail_records,
                cost_matrix,
                fps,
            )
        else:
            heuristic_tail_records = pre_anchor_tail_records
            first_frame_anchor_meta = {
                'enabled': False,
                'reason': 'disabled_by_configuration',
                'num_tail_frames': int(len(pre_anchor_tail_records)),
            }
        heuristic_records = [] if fixed_first_record is None else [fixed_first_record] + heuristic_tail_records
        heuristic_tail_summary = summarize_tail_order(heuristic_tail_records)
        reorder_detection = build_reorder_detection_summary(
            recovery_records,
            heuristic_tail_records,
            cost_matrix,
            clean_probability_keep_threshold=float(args.clean_probability_keep_threshold),
            cost_index_field=recovery_position_field,
        )
        if fixed_first_record is None:
            oracle_records = []
            oracle_summary = summarize_against_ground_truth(shuffled_records, oracle_records) if shuffled_records else heuristic_tail_summary
            oracle_used_full_reversal = False
            oracle_used_tail_reversal = False
            oracle_tail_summary = heuristic_tail_summary
        else:
            oracle_records, oracle_summary, oracle_used_tail_reversal = choose_best_tail_orientation_for_evaluation(
                fixed_first_record,
                heuristic_tail_records,
                shuffled_records,
            )
            oracle_used_full_reversal = False
            oracle_tail_summary = summarize_tail_order(oracle_records[1:])
    else:
        pre_anchor_tail_records = []
        pre_anchor_tail_summary = summarize_tail_order([])
        heuristic_records = pre_anchor_recovered_records
        first_frame_anchor_meta = {
            'enabled': False,
            'reason': 'no_fixed_first_frame',
            'num_tail_frames': 0,
        }
        heuristic_tail_summary = summarize_tail_order([])
        reorder_detection = build_reorder_detection_summary(
            recovery_records,
            heuristic_records,
            cost_matrix,
            clean_probability_keep_threshold=float(args.clean_probability_keep_threshold),
            cost_index_field=recovery_position_field,
        )
        oracle_records, oracle_summary, oracle_used_full_reversal = choose_best_orientation_for_evaluation(
            shuffled_records,
            heuristic_records,
        )
        oracle_used_tail_reversal = False
        oracle_tail_summary = summarize_tail_order([])

    heuristic_summary = summarize_against_ground_truth(shuffled_records, heuristic_records)
    coordinate_map = dict(recovery['coordinate_map'])
    if fixed_first_record is not None:
        coordinate_map[fixed_first_record['record_uid']] = _fixed_first_coordinate(coordinate_map)
    for record in heuristic_records:
        coordinate_map.setdefault(record['record_uid'], float(record.get('shuffled_pos', 0)))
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
        title='First-Frame Fixed Tail Recovery' if fix_first_frame else 'Full-Frame No-Anchor Recovery',
    )
    coordinate_plot_saved = save_no_anchor_coordinate_plot(
        output_dir / 'global_coordinate_plot.png',
        heuristic_records,
        coordinate_map,
        title='Recovered Order And Global Coordinates',
    )

    path_cost = total_path_cost(raw_order, cost_matrix)
    refined_path_cost = total_path_cost(refined_order, cost_matrix)
    summary_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'summary': {
            'num_frames': num_frames,
            'num_recovery_frames': num_recovery_frames,
            'num_tail_frames': num_tail_frames,
            'fixed_first_frame': bool(fix_first_frame),
            'tail_only_recovery': bool(fix_first_frame),
            'num_pairs': len(pair_rows),
            'solver_backend': recovery.get('solver_backend', 'cpu_numpy'),
            'pair_mode': args.pair_mode,
            'pair_axis': [float(pair_axis[0]), float(pair_axis[1])],
            'raw_path_cost': path_cost,
            'refined_path_cost': refined_path_cost,
            'tail_raw_path_cost': path_cost if fix_first_frame else None,
            'tail_refined_path_cost': refined_path_cost if fix_first_frame else None,
            'orientation': orientation_meta,
            'first_frame_anchor': first_frame_anchor_meta,
            'reorder_detection': reorder_detection,
            'pre_anchor_tail_heuristic_orientation': pre_anchor_tail_summary,
            'heuristic_orientation': heuristic_summary,
            'tail_heuristic_orientation': heuristic_tail_summary,
            'oracle_best_orientation': oracle_summary,
            'tail_oracle_best_orientation': oracle_tail_summary,
            'oracle_used_full_reversal': bool(oracle_used_full_reversal),
            'oracle_used_tail_reversal': bool(oracle_used_tail_reversal),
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
