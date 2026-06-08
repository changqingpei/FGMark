import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from anchor_frame_flow_analysis import prepare_output_dir, resolve_output_dir, save_strategy_notes
from entrypoint_utils import (
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    build_runtime_args,
    namespace_to_overrides,
)
from segmented_shuffle_sort_test import load_video_frames, write_video


TASK_DEFAULTS = {
    'clean_probability_keep_threshold': 0.75,
    'simulate_random_insertion': False,
    'insert_ratio': 0.6,
    'insert_mode': 'noise',
    'seed': 0,
    'feature_size': 48,
    'knn_neighbors': 5,
    'edge_scale': 1.0,
    'flow_size': 180,
    'rescue_z': 3.0,
}

TASK_ARG_KEYS = tuple(TASK_DEFAULTS.keys())
EXPECTED_INSERT_RATIO_RANGE = (0.50, 0.70)


def clone_record(record):
    return {
        key: value
        for key, value in record.items()
    }


def make_original_records(frames):
    records = []
    for idx, frame in enumerate(frames):
        records.append({
            'record_uid': f'orig_{idx:06d}',
            'source_type': 'original',
            'original_idx': idx,
            'insert_after_original_idx': None,
            'gt_inserted': False,
            'frame_bgr': frame,
        })
    return records


def assign_input_positions(records):
    for idx, record in enumerate(records):
        record['input_pos'] = idx
    return records


def choose_insert_count(num_original_frames, insert_ratio):
    if num_original_frames < 2:
        raise ValueError('Need at least two frames to simulate random insertion.')
    count = int(round(num_original_frames * insert_ratio))
    return max(1, min(num_original_frames - 1, count))


def make_noise_insert_frame(rng, height, width):
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def make_solid_insert_frame(rng, height, width):
    color = rng.integers(0, 256, size=(1, 1, 3), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    frame = np.clip(color.astype(np.int16) + noise, 0, 255)
    return frame.astype(np.uint8)


def make_borrowed_original_insert_frame(rng, original_records, insert_after_idx):
    choices = [
        idx for idx in range(len(original_records))
        if abs(idx - insert_after_idx) > 2
    ]
    if not choices:
        choices = list(range(len(original_records)))
    source_idx = int(rng.choice(np.asarray(choices, dtype=np.int32)))
    return original_records[source_idx]['frame_bgr'].copy()


def build_insert_attack_records(original_records, insert_ratio, seed, insert_mode):
    rng = np.random.default_rng(seed)
    num_original = len(original_records)
    insert_count = choose_insert_count(num_original, insert_ratio)
    selected_slots = sorted(rng.choice(num_original - 1, size=insert_count, replace=False).tolist())
    selected_slot_set = set(selected_slots)
    height, width = original_records[0]['frame_bgr'].shape[:2]
    attacked_records = []
    inserted_counter = 0

    for original_idx, record in enumerate(original_records):
        attacked_records.append(clone_record(record))
        if original_idx not in selected_slot_set:
            continue

        if insert_mode == 'noise':
            inserted_frame = make_noise_insert_frame(rng, height, width)
            source_type = 'inserted_noise'
        elif insert_mode == 'solid':
            inserted_frame = make_solid_insert_frame(rng, height, width)
            source_type = 'inserted_solid'
        elif insert_mode == 'borrowed_original':
            inserted_frame = make_borrowed_original_insert_frame(rng, original_records, original_idx)
            source_type = 'inserted_borrowed_original'
        else:
            raise ValueError(f'Unknown insert mode: {insert_mode}')

        attacked_records.append({
            'record_uid': f'inserted_{inserted_counter:06d}',
            'source_type': source_type,
            'original_idx': None,
            'insert_after_original_idx': original_idx,
            'gt_inserted': True,
            'frame_bgr': inserted_frame,
        })
        inserted_counter += 1

    assign_input_positions(attacked_records)
    return attacked_records, selected_slots


def preprocess_gray(frame_bgr, size):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def build_visual_features(records, feature_size):
    features = []
    for record in records:
        small = preprocess_gray(record['frame_bgr'], feature_size).astype(np.float32)
        vector = small.reshape(-1)
        vector = (vector - float(vector.mean())) / (float(vector.std()) + 1e-6)
        features.append(vector)
    return np.stack(features, axis=0)


def compute_distance_matrix(features):
    squared_norm = np.sum(features * features, axis=1, keepdims=True)
    distances = squared_norm + squared_norm.T - 2.0 * np.matmul(features, features.T)
    distances = np.maximum(distances, 0.0).astype(np.float32)
    np.fill_diagonal(distances, np.inf)
    return distances


def build_mutual_knn_components(distance_matrix, knn_neighbors, edge_scale):
    num_frames = int(distance_matrix.shape[0])
    if num_frames == 1:
        return [0], [[]], [[]]

    k = min(max(int(knn_neighbors), 1), num_frames - 1)
    knn_indices = []
    local_radius = np.zeros(num_frames, dtype=np.float32)
    for idx in range(num_frames):
        nearest = np.argsort(distance_matrix[idx])[:k]
        knn_indices.append([int(item) for item in nearest.tolist()])
        local_radius[idx] = float(distance_matrix[idx, nearest[-1]])

    adjacency = [[] for _ in range(num_frames)]
    for idx, neighbors in enumerate(knn_indices):
        for neighbor in neighbors:
            if idx not in knn_indices[neighbor]:
                continue
            cutoff = float(edge_scale * max(local_radius[idx], local_radius[neighbor]))
            if float(distance_matrix[idx, neighbor]) <= cutoff:
                adjacency[idx].append(neighbor)
                adjacency[neighbor].append(idx)

    component_ids = [-1] * num_frames
    component_id = 0
    for start in range(num_frames):
        if component_ids[start] >= 0:
            continue
        stack = [start]
        component_ids[start] = component_id
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if component_ids[neighbor] >= 0:
                    continue
                component_ids[neighbor] = component_id
                stack.append(neighbor)
        component_id += 1

    return component_ids, knn_indices, adjacency


def robust_location_scale(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0, 1.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median, float(1.4826 * mad + 1e-6)


def flow_ready_gray(frame_bgr, flow_size):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    long_side = max(height, width)
    if long_side > flow_size:
        scale = float(flow_size) / float(long_side)
        new_width = max(2, int(round(width * scale)))
        new_height = max(2, int(round(height * scale)))
        gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return gray


def calc_farneback_metrics(frame_a, frame_b, flow_size):
    gray_a = flow_ready_gray(frame_a, flow_size)
    gray_b = flow_ready_gray(frame_b, flow_size)
    flow = cv2.calcOpticalFlowFarneback(
        gray_a,
        gray_b,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )
    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude = np.sqrt(dx * dx + dy * dy)
    weights = magnitude + 1e-6
    weighted_dx = float(np.sum(dx * weights) / np.sum(weights))
    weighted_dy = float(np.sum(dy * weights) / np.sum(weights))
    return {
        'mean_magnitude': float(np.mean(magnitude)),
        'median_magnitude': float(np.median(magnitude)),
        'p90_magnitude': float(np.percentile(magnitude, 90)),
        'weighted_dx': weighted_dx,
        'weighted_dy': weighted_dy,
        'vector_norm': float(math.sqrt(weighted_dx * weighted_dx + weighted_dy * weighted_dy)),
        'flow_cost': float(np.median(magnitude) + 0.25 * np.percentile(magnitude, 90)),
    }


def cosine_between(vec_a, vec_b):
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def summarize_flow_sequence(records, flow_size):
    if len(records) < 2:
        return [], {
            'pair_count': 0,
            'median_flow_cost': 0.0,
            'mean_flow_cost': 0.0,
            'flow_cost_cv': 0.0,
            'direction_consistency': 0.0,
            'smoothness': 1.0,
        }

    pair_rows = []
    vectors = []
    costs = []
    for idx in range(1, len(records)):
        previous_record = records[idx - 1]
        current_record = records[idx]
        metrics = calc_farneback_metrics(
            previous_record['frame_bgr'],
            current_record['frame_bgr'],
            flow_size,
        )
        vector = np.array([metrics['weighted_dx'], metrics['weighted_dy']], dtype=np.float32)
        vectors.append(vector)
        costs.append(float(metrics['flow_cost']))
        pair_rows.append({
            'from_record_uid': previous_record['record_uid'],
            'to_record_uid': current_record['record_uid'],
            'from_input_pos': int(previous_record['input_pos']),
            'to_input_pos': int(current_record['input_pos']),
            'input_gap': int(current_record['input_pos'] - previous_record['input_pos']),
            **metrics,
        })

    cost_array = np.asarray(costs, dtype=np.float32)
    median_cost = float(np.median(cost_array))
    mean_cost = float(np.mean(cost_array))
    flow_cost_cv = float(np.std(cost_array) / (mean_cost + 1e-6))

    if len(vectors) >= 2:
        cosines = [
            cosine_between(vectors[idx - 1], vectors[idx])
            for idx in range(1, len(vectors))
        ]
        direction_consistency = float(np.mean(cosines))
        diffs = [
            float(np.linalg.norm(vectors[idx] - vectors[idx - 1]))
            for idx in range(1, len(vectors))
        ]
        smoothness = float(np.median(diffs) / (np.median([np.linalg.norm(v) for v in vectors]) + 1e-6))
    else:
        direction_consistency = 0.0
        smoothness = 1.0

    return pair_rows, {
        'pair_count': int(len(pair_rows)),
        'median_flow_cost': median_cost,
        'mean_flow_cost': mean_cost,
        'flow_cost_cv': flow_cost_cv,
        'direction_consistency': direction_consistency,
        'smoothness': smoothness,
    }


def build_component_report(records, component_ids, flow_size):
    component_to_records = {}
    for record, component_id in zip(records, component_ids):
        component_to_records.setdefault(int(component_id), []).append(record)

    expected_original_fraction_min = 1.0 / (1.0 + EXPECTED_INSERT_RATIO_RANGE[1])
    expected_original_fraction_max = 1.0 / (1.0 + EXPECTED_INSERT_RATIO_RANGE[0])
    expected_original_fraction_mid = 0.5 * (expected_original_fraction_min + expected_original_fraction_max)
    num_records = len(records)
    component_rows = []
    all_component_pair_rows = []

    for component_id, component_records in sorted(component_to_records.items()):
        ordered = sorted(component_records, key=lambda item: item['input_pos'])
        pair_rows, flow_summary = summarize_flow_sequence(ordered, flow_size)
        for row in pair_rows:
            row['component_id'] = int(component_id)
        all_component_pair_rows.extend(pair_rows)

        input_positions = [int(record['input_pos']) for record in ordered]
        input_gaps = np.diff(input_positions) if len(input_positions) >= 2 else np.asarray([], dtype=np.float32)
        size_fraction = float(len(ordered) / max(num_records, 1))
        size_prior_error = abs(size_fraction - expected_original_fraction_mid)
        if expected_original_fraction_min <= size_fraction <= expected_original_fraction_max:
            size_prior_score = 1.0
        else:
            size_prior_score = max(0.0, 1.0 - size_prior_error / expected_original_fraction_mid)

        continuity_score = float(
            0.55 * max(flow_summary['direction_consistency'], 0.0)
            + 0.30 / (1.0 + flow_summary['flow_cost_cv'])
            + 0.15 / (1.0 + flow_summary['smoothness'])
        )
        primary_score = float(
            2.0 * size_fraction
            + 0.9 * size_prior_score
            + 0.7 * continuity_score
        )

        component_rows.append({
            'component_id': int(component_id),
            'size': int(len(ordered)),
            'size_fraction': size_fraction,
            'first_input_pos': int(min(input_positions)),
            'last_input_pos': int(max(input_positions)),
            'median_input_gap': float(np.median(input_gaps)) if input_gaps.size else 0.0,
            'max_input_gap': int(np.max(input_gaps)) if input_gaps.size else 0,
            'pair_count': int(flow_summary['pair_count']),
            'median_flow_cost': float(flow_summary['median_flow_cost']),
            'mean_flow_cost': float(flow_summary.get('mean_flow_cost', 0.0)),
            'flow_cost_cv': float(flow_summary['flow_cost_cv']),
            'direction_consistency': float(flow_summary['direction_consistency']),
            'smoothness': float(flow_summary['smoothness']),
            'size_prior_score': float(size_prior_score),
            'continuity_score': float(continuity_score),
            'primary_score': float(primary_score),
            'gt_original_count': int(sum(not record.get('gt_inserted', False) for record in ordered)),
            'gt_inserted_count': int(sum(record.get('gt_inserted', False) for record in ordered)),
        })

    component_rows.sort(key=lambda row: row['primary_score'], reverse=True)
    primary_component_id = int(component_rows[0]['component_id'])
    return component_rows, all_component_pair_rows, primary_component_id


def find_bracketing_main_records(main_records, input_pos):
    left = None
    right = None
    for record in main_records:
        if int(record['input_pos']) < input_pos:
            left = record
        elif int(record['input_pos']) > input_pos:
            right = record
            break
    return left, right


def evaluate_candidate_insertability(candidate_record, main_records, natural_cutoff, flow_size):
    input_pos = int(candidate_record['input_pos'])
    left, right = find_bracketing_main_records(main_records, input_pos)
    result = {
        'left_main_uid': left['record_uid'] if left is not None else '',
        'right_main_uid': right['record_uid'] if right is not None else '',
        'left_candidate_cost': 0.0,
        'candidate_right_cost': 0.0,
        'left_right_skip_cost': 0.0,
        'bridge_ratio': 999.0,
        'bridge_direction_cosine': 0.0,
        'rescue_as_original': False,
    }

    if left is None and right is None:
        return result

    if left is not None:
        left_candidate = calc_farneback_metrics(left['frame_bgr'], candidate_record['frame_bgr'], flow_size)
        result['left_candidate_cost'] = float(left_candidate['flow_cost'])
        left_vec = np.array([left_candidate['weighted_dx'], left_candidate['weighted_dy']], dtype=np.float32)
    else:
        left_vec = None

    if right is not None:
        candidate_right = calc_farneback_metrics(candidate_record['frame_bgr'], right['frame_bgr'], flow_size)
        result['candidate_right_cost'] = float(candidate_right['flow_cost'])
        right_vec = np.array([candidate_right['weighted_dx'], candidate_right['weighted_dy']], dtype=np.float32)
    else:
        right_vec = None

    if left is not None and right is not None:
        skip_metrics = calc_farneback_metrics(left['frame_bgr'], right['frame_bgr'], flow_size)
        skip_cost = float(skip_metrics['flow_cost'])
        bridge_cost = float(result['left_candidate_cost'] + result['candidate_right_cost'])
        result['left_right_skip_cost'] = skip_cost
        result['bridge_ratio'] = float(bridge_cost / (skip_cost + natural_cutoff + 1e-6))
        result['bridge_direction_cosine'] = cosine_between(left_vec, right_vec)
        result['rescue_as_original'] = bool(
            max(result['left_candidate_cost'], result['candidate_right_cost']) <= natural_cutoff
            and result['bridge_direction_cosine'] >= -0.15
            and result['bridge_ratio'] <= 1.65
        )
    else:
        single_cost = result['left_candidate_cost'] if left is not None else result['candidate_right_cost']
        result['bridge_ratio'] = float(single_cost / (natural_cutoff + 1e-6))
        result['rescue_as_original'] = bool(single_cost <= natural_cutoff)

    return result


def build_frame_report(records, component_ids, knn_indices, distance_matrix, primary_component_id, flow_size, rescue_z):
    main_records = [
        record for record, component_id in zip(records, component_ids)
        if int(component_id) == int(primary_component_id)
    ]
    main_records = sorted(main_records, key=lambda item: item['input_pos'])

    main_pair_rows, main_flow_summary = summarize_flow_sequence(main_records, flow_size)
    main_costs = [row['flow_cost'] for row in main_pair_rows]
    median_cost, scale_cost = robust_location_scale(main_costs)
    natural_cutoff = float(max(median_cost + rescue_z * scale_cost, np.percentile(main_costs, 90) if main_costs else 0.0))
    if natural_cutoff <= 1e-6:
        natural_cutoff = 1.0

    frame_rows = []
    for idx, record in enumerate(records):
        component_id = int(component_ids[idx])
        neighbor_indices = knn_indices[idx]
        neighbor_distances = [float(distance_matrix[idx, neighbor]) for neighbor in neighbor_indices]
        is_primary = component_id == int(primary_component_id)
        rescue_result = {
            'left_main_uid': '',
            'right_main_uid': '',
            'left_candidate_cost': 0.0,
            'candidate_right_cost': 0.0,
            'left_right_skip_cost': 0.0,
            'bridge_ratio': 0.0,
            'bridge_direction_cosine': 0.0,
            'rescue_as_original': False,
        }
        if not is_primary:
            rescue_result = evaluate_candidate_insertability(
                record,
                main_records,
                natural_cutoff,
                flow_size,
            )

        predicted_inserted = bool(not is_primary and not rescue_result['rescue_as_original'])
        frame_rows.append({
            'input_pos': int(record['input_pos']),
            'record_uid': record['record_uid'],
            'source_type': record.get('source_type', ''),
            'original_idx': '' if record.get('original_idx') is None else int(record['original_idx']),
            'insert_after_original_idx': (
                '' if record.get('insert_after_original_idx') is None
                else int(record.get('insert_after_original_idx'))
            ),
            'gt_inserted': bool(record.get('gt_inserted', False)),
            'component_id': component_id,
            'is_primary_component': bool(is_primary),
            'knn_neighbor_uids': '|'.join(records[neighbor]['record_uid'] for neighbor in neighbor_indices),
            'knn_mean_distance': float(np.mean(neighbor_distances)) if neighbor_distances else 0.0,
            'knn_min_distance': float(np.min(neighbor_distances)) if neighbor_distances else 0.0,
            'natural_flow_cutoff': natural_cutoff,
            **rescue_result,
            'predicted_inserted': predicted_inserted,
        })

    return frame_rows, main_pair_rows, {
        'primary_component_id': int(primary_component_id),
        'primary_component_size': int(len(main_records)),
        'main_flow_median_cost': float(median_cost),
        'main_flow_cost_scale': float(scale_cost),
        'natural_flow_cutoff': float(natural_cutoff),
        **main_flow_summary,
    }


def evaluate_predictions(frame_rows):
    total = len(frame_rows)
    positives = [row for row in frame_rows if row['gt_inserted']]
    predicted = [row for row in frame_rows if row['predicted_inserted']]
    true_positive = sum(row['gt_inserted'] and row['predicted_inserted'] for row in frame_rows)
    false_positive = sum((not row['gt_inserted']) and row['predicted_inserted'] for row in frame_rows)
    false_negative = sum(row['gt_inserted'] and (not row['predicted_inserted']) for row in frame_rows)
    true_negative = sum((not row['gt_inserted']) and (not row['predicted_inserted']) for row in frame_rows)
    precision = float(true_positive / max(true_positive + false_positive, 1))
    recall = float(true_positive / max(true_positive + false_negative, 1))
    f1 = float(0.0 if precision + recall <= 1e-8 else 2.0 * precision * recall / (precision + recall))
    accuracy = float((true_positive + true_negative) / max(total, 1))
    return {
        'positive_count': int(len(positives)),
        'predicted_count': int(len(predicted)),
        'true_positive': int(true_positive),
        'false_positive': int(false_positive),
        'false_negative': int(false_negative),
        'true_negative': int(true_negative),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'predicted_input_positions': [int(row['input_pos']) for row in predicted],
        'ground_truth_input_positions': [int(row['input_pos']) for row in positives],
    }


def save_csv(path, rows, fieldnames=None):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path, frame_rows, component_rows):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    x = np.asarray([row['input_pos'] for row in frame_rows], dtype=np.int32)
    component = np.asarray([row['component_id'] for row in frame_rows], dtype=np.int32)
    gt_inserted_x = np.asarray([row['input_pos'] for row in frame_rows if row['gt_inserted']], dtype=np.int32)
    pred_inserted_x = np.asarray([row['input_pos'] for row in frame_rows if row['predicted_inserted']], dtype=np.int32)
    rescue_x = np.asarray([
        row['input_pos'] for row in frame_rows
        if (not row['is_primary_component']) and row['rescue_as_original']
    ], dtype=np.int32)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    axes[0].scatter(x, component, s=26, color='tab:blue', label='KNN component')
    if gt_inserted_x.size:
        axes[0].scatter(gt_inserted_x, component[gt_inserted_x], s=48, marker='x', color='tab:red', label='GT inserted')
    if pred_inserted_x.size:
        axes[0].scatter(
            pred_inserted_x,
            component[pred_inserted_x],
            s=64,
            facecolors='none',
            edgecolors='tab:green',
            label='Predicted inserted',
        )
    if rescue_x.size:
        axes[0].scatter(rescue_x, component[rescue_x], s=58, marker='D', color='tab:orange', label='Rescued original')
    axes[0].set_xlabel('Input frame index')
    axes[0].set_ylabel('Component ID')
    axes[0].set_title('KNN Components and Inserted-Frame Decisions')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='best')

    component_ids = [row['component_id'] for row in component_rows]
    primary_scores = [row['primary_score'] for row in component_rows]
    sizes = [row['size'] for row in component_rows]
    axes[1].bar([str(item) for item in component_ids], primary_scores, color='tab:cyan')
    for idx, (score, size) in enumerate(zip(primary_scores, sizes)):
        axes[1].text(idx, score, f'n={size}', ha='center', va='bottom', fontsize=9)
    axes[1].set_xlabel('Component ID')
    axes[1].set_ylabel('Primary-class score')
    axes[1].set_title('Component Ranking')
    axes[1].grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def build_insert_args(shared_overrides=None, task_overrides=None):
    return build_runtime_args(
        task_defaults=TASK_DEFAULTS,
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )


def validate_insert_args(args):
    if not getattr(args, 'input_video', None):
        raise ValueError('--input_video must be provided.')
    if args.max_frames is not None and args.max_frames < 2:
        raise ValueError('--max_frames must be >= 2')
    if not (0.0 < args.insert_ratio <= 1.0):
        raise ValueError('--insert_ratio must be in (0, 1]')
    if not (0.0 <= args.clean_probability_keep_threshold <= 1.0):
        raise ValueError('--clean_probability_keep_threshold must be in [0, 1]')
    if args.feature_size < 8:
        raise ValueError('--feature_size must be >= 8')
    if args.knn_neighbors < 1:
        raise ValueError('--knn_neighbors must be >= 1')
    if args.edge_scale <= 0.0:
        raise ValueError('--edge_scale must be > 0')
    if args.flow_size < 32:
        raise ValueError('--flow_size must be >= 32')
    if args.rescue_z < 0.0:
        raise ValueError('--rescue_z must be >= 0')
    if args.insert_mode not in {'noise', 'solid', 'borrowed_original'}:
        raise ValueError('--insert_mode must be one of noise, solid, borrowed_original')


def build_strategy_config(args):
    return {
        'flow_strategy': 'knn_component_flow_insert_detection',
        'description': (
            'Assume the original frame order is preserved, build a mutual-KNN graph over the observed frames, '
            'treat the largest and most temporally coherent component as the original-video class, then test '
            'frames from the other components with local optical-flow bridge checks to decide whether they can '
            'be naturally inserted back into the main sequence.'
        ),
        'input_order_assumption': 'Original video order is preserved; only random frames may be inserted.',
        'attack_strength_focus': 'Designed for random inserted-frame attacks with original-basis insert ratio in 0.5 to 0.7.',
        'expected_insert_ratio_range_original_basis': list(EXPECTED_INSERT_RATIO_RANGE),
        'frame_stride': 1,
        'segment_length': 0,
        'segment_anchor_backtrack': 0,
        'progress_metric': 'component_primary_score_then_local_bridge_flow',
        'knn_feature': 'Grayscale resized feature vectors with per-frame standardization.',
        'classification_rule': (
            'Rank KNN components by primary_score = 2.0*size_fraction + 0.9*size_prior_score + 0.7*continuity_score.'
        ),
        'rescue_rule': (
            'A non-primary frame is rescued as original only when its local bridge costs stay below the natural '
            'flow cutoff and the left/right bridge direction remains sufficiently consistent.'
        ),
        'clean_probability_definition': (
            'no_insertion_probability = exp(-(predicted_insert_fraction_observed_basis / expected_insert_fraction_mid_observed_basis))'
        ),
        'sorting_hint': (
            'Keep the primary component as the original-video class, then try to rescue non-primary frames back into '
            'the main sequence with local bridge-flow checks before declaring them inserted.'
        ),
        'keep_decision_rule': (
            'Keep the input unchanged only when no_insertion_probability >= clean_probability_keep_threshold; '
            'otherwise remove predicted inserted frames.'
        ),
        'overwrite_policy': 'Existing outputs are preserved by writing a timestamped run directory when needed.',
    }


def save_summary(output_dir, summary_payload, lines):
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    (output_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def probability_from_predicted_fraction(predicted_insert_fraction, expected_fraction_mid):
    if expected_fraction_mid <= 1e-6:
        return 1.0
    normalized = max(0.0, float(predicted_insert_fraction) / float(expected_fraction_mid))
    return float(math.exp(-normalized))


def run_insert_mode(args):
    started_at = time.perf_counter()
    validate_insert_args(args)

    video_path = Path(args.input_video)
    strategy_config = build_strategy_config(args)
    output_dir = prepare_output_dir(
        resolve_output_dir(args.output_dir, f'knn_flow_insert_{video_path.stem}'),
        strategy_config,
    )
    save_strategy_notes(output_dir, strategy_config)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    original_records = make_original_records(frames)
    if args.simulate_random_insertion:
        records, selected_slots = build_insert_attack_records(
            original_records,
            args.insert_ratio,
            args.seed,
            args.insert_mode,
        )
    else:
        records = [clone_record(record) for record in original_records]
        assign_input_positions(records)
        selected_slots = []

    features = build_visual_features(records, args.feature_size)
    distance_matrix = compute_distance_matrix(features)
    component_ids, knn_indices, adjacency = build_mutual_knn_components(
        distance_matrix,
        args.knn_neighbors,
        args.edge_scale,
    )

    component_rows, component_pair_rows, primary_component_id = build_component_report(
        records,
        component_ids,
        args.flow_size,
    )
    frame_rows, main_pair_rows, primary_summary = build_frame_report(
        records,
        component_ids,
        knn_indices,
        distance_matrix,
        primary_component_id,
        args.flow_size,
        args.rescue_z,
    )

    evaluation = evaluate_predictions(frame_rows) if args.simulate_random_insertion else None
    expected_observed_fraction_range = [
        EXPECTED_INSERT_RATIO_RANGE[0] / (1.0 + EXPECTED_INSERT_RATIO_RANGE[0]),
        EXPECTED_INSERT_RATIO_RANGE[1] / (1.0 + EXPECTED_INSERT_RATIO_RANGE[1]),
    ]
    expected_observed_fraction_mid = 0.5 * (
        expected_observed_fraction_range[0] + expected_observed_fraction_range[1]
    )
    predicted_insert_count = int(sum(row['predicted_inserted'] for row in frame_rows))
    predicted_insert_fraction = float(predicted_insert_count / max(len(records), 1))
    no_insertion_probability = probability_from_predicted_fraction(
        predicted_insert_fraction,
        expected_observed_fraction_mid,
    )
    insertion_attack_probability = float(1.0 - no_insertion_probability)
    should_remove_insertions = bool(no_insertion_probability < args.clean_probability_keep_threshold)

    primary_component_records = [
        record
        for record, component_id in zip(records, component_ids)
        if int(component_id) == int(primary_component_id)
    ]
    recommended_records = [
        record
        for record, row in zip(records, frame_rows)
        if not bool(row['predicted_inserted'])
    ]

    summary_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'video': {
            'fps': fps,
            'width': width,
            'height': height,
            'original_frame_count': len(original_records),
            'observed_frame_count': len(records),
        },
        'config': {
            'simulate_random_insertion': bool(args.simulate_random_insertion),
            'insert_ratio': float(args.insert_ratio),
            'insert_mode': str(args.insert_mode),
            'seed': int(args.seed),
            'feature_size': int(args.feature_size),
            'knn_neighbors': int(args.knn_neighbors),
            'edge_scale': float(args.edge_scale),
            'flow_size': int(args.flow_size),
            'rescue_z': float(args.rescue_z),
            'clean_probability_keep_threshold': float(args.clean_probability_keep_threshold),
            'expected_insert_ratio_range_original_basis': list(EXPECTED_INSERT_RATIO_RANGE),
            'expected_insert_fraction_range_observed_basis': expected_observed_fraction_range,
            'expected_insert_fraction_mid_observed_basis': float(expected_observed_fraction_mid),
        },
        'attack': {
            'selected_insert_slots_after_original_idx': selected_slots,
            'inserted_count': len(selected_slots),
        },
        'primary_component': primary_summary,
        'graph': {
            'component_count': int(len(component_rows)),
            'primary_component_id': int(primary_component_id),
            'component_adjacency_nonempty_count': int(sum(1 for neighbors in adjacency if neighbors)),
        },
        'prediction': {
            'predicted_insert_count': predicted_insert_count,
            'predicted_insert_fraction_observed_basis': predicted_insert_fraction,
            'no_insertion_probability': no_insertion_probability,
            'insertion_attack_probability': insertion_attack_probability,
            'should_remove_insertions': should_remove_insertions,
            'predicted_inserted_input_positions': [
                int(row['input_pos'])
                for row in frame_rows
                if row['predicted_inserted']
            ],
            'rescued_input_positions': [
                int(row['input_pos'])
                for row in frame_rows
                if (not row['is_primary_component']) and row['rescue_as_original']
            ],
            'evaluation': evaluation,
        },
        'component_rows': component_rows,
        'elapsed_sec': float(time.perf_counter() - started_at),
    }

    save_csv(output_dir / 'frame_report.csv', frame_rows)
    save_csv(output_dir / 'component_report.csv', component_rows)
    save_csv(output_dir / 'component_flow_pairs.csv', component_pair_rows)
    save_csv(output_dir / 'primary_component_flow_pairs.csv', main_pair_rows)
    plot_saved = save_plot(output_dir / 'knn_flow_insert_plot.png', frame_rows, component_rows)

    write_video(records, output_dir / 'observed_input.mp4', fps, width, height)
    write_video(primary_component_records, output_dir / 'primary_component.mp4', fps, width, height)
    write_video(recommended_records, output_dir / 'recommended_output.mp4', fps, width, height)

    lines = [
        f"Flow strategy: {strategy_config['flow_strategy']}",
        f"Frames: {len(records)}",
        f"Simulate random insertion: {bool(args.simulate_random_insertion)}",
        f"Insert mode: {args.insert_mode}",
        f"Component count: {len(component_rows)}",
        f"Primary component id: {primary_component_id}",
        f"Primary component size: {primary_summary['primary_component_size']}",
        f"Predicted inserted frames: {predicted_insert_count}",
        f"Predicted insert fraction (observed basis): {predicted_insert_fraction:.4f}",
        f"No-insertion probability: {no_insertion_probability:.4f}",
        f"Insertion-attack probability: {insertion_attack_probability:.4f}",
        f"Keep threshold: {float(args.clean_probability_keep_threshold):.4f}",
        f"Recommended action: {'keep_input_order' if not should_remove_insertions else 'remove_predicted_insertions'}",
        f"Plot saved: {bool(plot_saved)}",
    ]
    if evaluation is not None:
        lines.extend([
            '',
            'Simulated random-insertion evaluation',
            f"Accuracy: {evaluation['accuracy']:.4f}",
            f"Precision: {evaluation['precision']:.4f}",
            f"Recall: {evaluation['recall']:.4f}",
            f"F1: {evaluation['f1']:.4f}",
        ])
    save_summary(output_dir, summary_payload, lines)

    print(f'KNN-flow insert output: {output_dir}')
    print(f'Component count: {len(component_rows)} | primary component: {primary_component_id}')
    print(f'Predicted inserted frames: {predicted_insert_count}')
    print(f'No-insertion probability: {no_insertion_probability:.4f}')
    print(f'Insertion-attack probability: {insertion_attack_probability:.4f}')
    print(f'Recommended action: {"keep_input_order" if not should_remove_insertions else "remove_predicted_insertions"}')
    return {
        'output_dir': output_dir,
        'summary_payload': summary_payload,
    }


def add_task_arguments(parser):
    parser.add_argument(
        '--clean_probability_keep_threshold',
        help='if the estimated no-insertion probability stays above this value, keep the input unchanged',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--simulate_random_insertion',
        help='simulate random frame insertion before detection for evaluation',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--insert_ratio',
        help='ratio of inserted random frames relative to original frame count; current experiments mainly use 0.5 to 0.7',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--insert_mode',
        help='how to synthesize inserted random frames during evaluation',
        choices=['noise', 'solid', 'borrowed_original'],
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--seed',
        help='random seed for inserted-frame generation',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--feature_size',
        help='grayscale resize used for KNN feature extraction',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--knn_neighbors',
        help='number of nearest neighbors kept in the mutual-KNN graph',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--edge_scale',
        help='local-radius multiplier used to keep mutual-KNN edges',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--flow_size',
        help='max resized long side used by the Farneback bridge-flow check',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--rescue_z',
        help='median-plus-z*MAD threshold for rescuing a non-primary frame back into the original class',
        default=argparse.SUPPRESS,
        type=float,
    )


def build_parser():
    parser = argparse.ArgumentParser()
    add_shared_runtime_arguments(parser)
    add_task_arguments(parser)
    return parser


def parse_runtime_args(argv=None):
    parser = build_parser()
    cli_args = parser.parse_args(argv)
    args = build_insert_args(
        shared_overrides=namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
        task_overrides=namespace_to_overrides(cli_args, TASK_ARG_KEYS),
    )
    validate_insert_args(args)
    return args


def main(argv=None):
    args = parse_runtime_args(argv)
    run_insert_mode(args)


if __name__ == '__main__':
    main()
