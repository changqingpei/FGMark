import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from anchor_frame_flow_analysis import prepare_output_dir, resolve_output_dir, save_strategy_notes
from entrypoint_utils import (
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    build_runtime_args,
    namespace_to_overrides,
)
from knn_flow_insert_detection import (
    assign_input_positions,
    calc_farneback_metrics,
    clone_record,
    make_original_records,
    robust_location_scale,
    save_csv,
)
from segmented_shuffle_sort_test import load_video_frames, write_video


TASK_DEFAULTS = {
    'clean_probability_keep_threshold': 0.75,
    'simulate_random_deletion': False,
    'missing_ratio': 0.5,
    'seed': 0,
    'flow_size': 180,
    'baseline_lower_fraction': 0.4,
    'static_percentile': 35.0,
    'window_size_frames': 12,
    'subgroup_size_frames': 4,
    'window_stride_frames': 4,
}

TASK_ARG_KEYS = tuple(TASK_DEFAULTS.keys())
EXPECTED_MISSING_RATIO_RANGE = (0.50, 0.70)


def choose_delete_count(num_original_frames, missing_ratio):
    if num_original_frames < 4:
        raise ValueError('Need at least four frames to simulate deletion.')
    count = int(round(num_original_frames * missing_ratio))
    return max(1, min(num_original_frames - 2, count))


def build_delete_attack_records(original_records, missing_ratio, seed):
    rng = np.random.default_rng(seed)
    num_original = len(original_records)
    delete_count = choose_delete_count(num_original, missing_ratio)
    candidate_indices = np.arange(1, num_original - 1, dtype=np.int32)
    deleted_indices = sorted(rng.choice(candidate_indices, size=delete_count, replace=False).tolist())
    deleted_set = set(deleted_indices)

    attacked_records = [
        clone_record(record)
        for idx, record in enumerate(original_records)
        if idx not in deleted_set
    ]
    assign_input_positions(attacked_records)
    return attacked_records, deleted_indices


def cosine_between(vec_a, vec_b):
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def infer_dominant_motion_axis(pair_rows):
    accumulator = np.zeros(2, dtype=np.float32)
    for row in pair_rows:
        vector = np.array([row['weighted_dx'], row['weighted_dy']], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-6:
            continue
        weight = max(float(row['vector_norm']), 1e-6)
        accumulator += (vector / norm) * weight

    axis_norm = float(np.linalg.norm(accumulator))
    if axis_norm <= 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)
    return accumulator / axis_norm


def compute_adjacent_pair_rows(records, flow_size):
    pair_rows = []
    if len(records) < 2:
        return pair_rows

    for idx in range(1, len(records)):
        left = records[idx - 1]
        right = records[idx]
        metrics = calc_farneback_metrics(left['frame_bgr'], right['frame_bgr'], flow_size)
        pair_rows.append({
            'from_input_pos': int(left['input_pos']),
            'to_input_pos': int(right['input_pos']),
            'from_record_uid': left['record_uid'],
            'to_record_uid': right['record_uid'],
            'from_original_idx': int(left['original_idx']),
            'to_original_idx': int(right['original_idx']),
            'gt_missing_count': int(right['original_idx'] - left['original_idx'] - 1),
            **metrics,
        })
    return pair_rows


def lower_band_baseline(values, lower_fraction):
    values = [float(value) for value in values if float(value) > 1e-6]
    if not values:
        return 1.0, 1.0
    values = sorted(values)
    keep = max(1, int(math.ceil(len(values) * lower_fraction)))
    band = np.asarray(values[:keep], dtype=np.float32)
    median = float(np.median(band))
    _, scale = robust_location_scale(band)
    return max(median, 1e-6), max(scale, 1e-6)


def robust_upper_threshold(values, z=3.0, fallback_floor=None):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return float(fallback_floor if fallback_floor is not None else 1.0), 0.0, 1.0
    median, scale = robust_location_scale(values)
    threshold = float(median + z * scale)
    if fallback_floor is not None:
        threshold = max(float(fallback_floor), threshold)
    return threshold, float(median), float(scale)


def flow_cost_autocorrelation(flow_costs):
    x = np.asarray(flow_costs, dtype=np.float64)
    if x.size < 4:
        return 1.0
    x = x - x.mean()
    var = float(np.var(x))
    if var < 1e-12:
        return 1.0
    return float(np.dot(x[:-1], x[1:]) / (var * (len(x) - 1)))


def flow_cost_cv(flow_costs):
    x = np.asarray(flow_costs, dtype=np.float64)
    if x.size < 2:
        return 0.0
    m = float(x.mean())
    if m < 1e-12:
        return 0.0
    return float(x.std() / m)


def build_frame_windows(num_frames, window_size_frames, window_stride_frames, min_window_frames):
    windows = []
    if num_frames <= 1:
        return windows

    start = 0
    while start < num_frames:
        end = min(num_frames, start + window_size_frames)
        if end - start >= min_window_frames:
            windows.append((start, end))
        if end == num_frames:
            break
        start += window_stride_frames
    return windows


def attach_gap_features(
    pair_rows,
    baseline_lower_fraction,
    static_percentile,
    window_size_frames,
    subgroup_size_frames,
    window_stride_frames,
):
    if not pair_rows:
        return {
            'dominant_motion_axis': [1.0, 0.0],
            'baseline_progress': 1.0,
            'baseline_progress_scale': 1.0,
            'baseline_flow_cost': 1.0,
            'baseline_flow_cost_scale': 1.0,
            'baseline_effective_gap_ratio': 1.0,
            'baseline_effective_gap_ratio_scale': 1.0,
            'adaptive_gap_ratio_threshold': 1.5,
            'adaptive_gap_score_threshold': 1.0,
            'soft_gap_ratio_floor': 1.15,
            'global_deletion_detected': False,
            'global_ac': 1.0,
            'global_cv': 0.0,
            'static_progress_threshold': 0.0,
            'static_flow_cost_threshold': 0.0,
            'near_static_gap_count': 0,
            'baseline_source_gap_count': 0,
            'window_count': 0,
            'window_size_frames': int(window_size_frames),
            'subgroup_size_frames': int(subgroup_size_frames),
            'window_stride_frames': int(window_stride_frames),
        }

    for row in pair_rows:
        row['_local_direction_cosines'] = []
        row['_local_direction_progresses'] = []
        row['_local_effective_progresses'] = []
        row['_local_progress_ratios'] = []
        row['_local_flow_cost_ratios'] = []
        row['_local_gap_ratios'] = []
        row['_local_direction_penalties'] = []
        row['_window_count'] = 0

    num_frames = int(pair_rows[-1]['to_input_pos']) + 1
    windows = build_frame_windows(
        num_frames=num_frames,
        window_size_frames=window_size_frames,
        window_stride_frames=window_stride_frames,
        min_window_frames=max(4, subgroup_size_frames),
    )

    global_axis = infer_dominant_motion_axis(pair_rows)
    all_window_static_progress_thresholds = []
    all_window_static_flow_thresholds = []
    near_static_count = 0
    baseline_source_gap_count = 0

    for window_start, window_end in windows:
        window_rows = [
            row for row in pair_rows
            if int(row['from_input_pos']) >= window_start and int(row['to_input_pos']) < window_end
        ]
        if not window_rows:
            continue

        local_axis = infer_dominant_motion_axis(window_rows)
        axis_norm = float(np.linalg.norm(local_axis))
        if axis_norm <= 1e-6:
            local_axis = global_axis

        subgroup_summaries = []
        for subgroup_start in range(window_start, window_end, subgroup_size_frames):
            subgroup_end = min(window_end, subgroup_start + subgroup_size_frames)
            subgroup_rows = [
                row for row in window_rows
                if subgroup_start <= 0.5 * (float(row['from_input_pos']) + float(row['to_input_pos'])) < subgroup_end
            ]
            if not subgroup_rows:
                continue

            subgroup_effective_progresses = []
            subgroup_flow_costs = []
            for row in subgroup_rows:
                vector = np.array([row['weighted_dx'], row['weighted_dy']], dtype=np.float32)
                vector_norm = float(np.linalg.norm(vector))
                direction_cosine = cosine_between(vector, local_axis)
                direction_progress = float(np.dot(vector, local_axis))
                effective_progress = float(max(abs(direction_progress), 0.35 * vector_norm))
                subgroup_effective_progresses.append(effective_progress)
                subgroup_flow_costs.append(float(row['flow_cost']))
                row['_local_direction_cosines'].append(direction_cosine)
                row['_local_direction_progresses'].append(direction_progress)
                row['_local_effective_progresses'].append(effective_progress)

            subgroup_summaries.append({
                'rows': subgroup_rows,
                'mean_effective_progress': float(np.mean(subgroup_effective_progresses)),
                'mean_flow_cost': float(np.mean(subgroup_flow_costs)),
            })

        if not subgroup_summaries:
            continue

        subgroup_progress_values = [item['mean_effective_progress'] for item in subgroup_summaries]
        subgroup_flow_values = [item['mean_flow_cost'] for item in subgroup_summaries]
        static_progress_threshold = float(np.percentile(subgroup_progress_values, static_percentile))
        static_flow_cost_threshold = float(np.percentile(subgroup_flow_values, static_percentile))
        all_window_static_progress_thresholds.append(static_progress_threshold)
        all_window_static_flow_thresholds.append(static_flow_cost_threshold)

        baseline_rows = []
        min_baseline_rows = max(2, int(math.ceil(len(window_rows) * 0.35)))
        for subgroup in subgroup_summaries:
            is_near_static_group = bool(
                subgroup['mean_effective_progress'] <= static_progress_threshold
                and subgroup['mean_flow_cost'] <= static_flow_cost_threshold
            )
            if is_near_static_group:
                near_static_count += len(subgroup['rows'])
                continue
            baseline_rows.extend(subgroup['rows'])

        if len(baseline_rows) < min_baseline_rows:
            baseline_rows = list(window_rows)

        baseline_source_gap_count += len(baseline_rows)
        baseline_progress, _ = lower_band_baseline(
            [row['_local_effective_progresses'][-1] for row in baseline_rows],
            baseline_lower_fraction,
        )
        baseline_flow_cost, _ = lower_band_baseline(
            [row['flow_cost'] for row in baseline_rows],
            baseline_lower_fraction,
        )

        for row in window_rows:
            effective_progress = float(row['_local_effective_progresses'][-1])
            progress_ratio = float(effective_progress / baseline_progress)
            flow_cost_ratio = float(row['flow_cost'] / baseline_flow_cost)
            effective_gap_ratio = float(0.7 * progress_ratio + 0.3 * flow_cost_ratio)
            direction_penalty = max(0.0, 0.85 - float(row['_local_direction_cosines'][-1]))
            row['_local_progress_ratios'].append(progress_ratio)
            row['_local_flow_cost_ratios'].append(flow_cost_ratio)
            row['_local_gap_ratios'].append(effective_gap_ratio)
            row['_local_direction_penalties'].append(direction_penalty)
            row['_window_count'] += 1

    effective_gap_ratios = []
    global_effective_progresses = []
    global_flow_costs = []
    for row in pair_rows:
        if row['_local_gap_ratios']:
            row['direction_cosine'] = float(np.median(np.asarray(row['_local_direction_cosines'], dtype=np.float32)))
            row['direction_progress'] = float(np.median(np.asarray(row['_local_direction_progresses'], dtype=np.float32)))
            row['effective_progress'] = float(np.median(np.asarray(row['_local_effective_progresses'], dtype=np.float32)))
            row['progress_ratio'] = float(np.median(np.asarray(row['_local_progress_ratios'], dtype=np.float32)))
            row['flow_cost_ratio'] = float(np.median(np.asarray(row['_local_flow_cost_ratios'], dtype=np.float32)))
            row['effective_gap_ratio'] = float(np.median(np.asarray(row['_local_gap_ratios'], dtype=np.float32)))
            direction_penalty = float(np.median(np.asarray(row['_local_direction_penalties'], dtype=np.float32)))
        else:
            vector = np.array([row['weighted_dx'], row['weighted_dy']], dtype=np.float32)
            vector_norm = float(np.linalg.norm(vector))
            row['direction_cosine'] = cosine_between(vector, global_axis)
            row['direction_progress'] = float(np.dot(vector, global_axis))
            row['effective_progress'] = float(max(abs(row['direction_progress']), 0.35 * vector_norm))
            row['progress_ratio'] = 1.0
            row['flow_cost_ratio'] = 1.0
            row['effective_gap_ratio'] = 1.0
            direction_penalty = max(0.0, 0.85 - float(row['direction_cosine']))

        row['direction_penalty'] = direction_penalty
        row['window_count'] = int(row['_window_count'])
        effective_gap_ratios.append(float(row['effective_gap_ratio']))
        global_effective_progresses.append(float(row['effective_progress']))
        global_flow_costs.append(float(row['flow_cost']))

    baseline_progress, baseline_progress_scale = lower_band_baseline(global_effective_progresses, baseline_lower_fraction)
    baseline_flow_cost, baseline_flow_cost_scale = lower_band_baseline(global_flow_costs, baseline_lower_fraction)
    gap_ratio_median, gap_ratio_scale = lower_band_baseline(effective_gap_ratios, baseline_lower_fraction)

    local_peak_values = []
    local_second_diff_values = []
    for idx, row in enumerate(pair_rows):
        left_ratio = float(pair_rows[idx - 1]['effective_gap_ratio']) if idx > 0 else None
        right_ratio = float(pair_rows[idx + 1]['effective_gap_ratio']) if idx + 1 < len(pair_rows) else None
        if left_ratio is not None and right_ratio is not None:
            local_peak_ratio = float(row['effective_gap_ratio'] - np.median([left_ratio, right_ratio]))
            local_second_diff = float(abs(right_ratio - 2.0 * float(row['effective_gap_ratio']) + left_ratio))
        else:
            local_peak_ratio = 0.0
            local_second_diff = 0.0
        row['local_peak_ratio'] = local_peak_ratio
        row['local_second_diff'] = local_second_diff
        local_peak_values.append(local_peak_ratio)
        local_second_diff_values.append(local_second_diff)

    adaptive_gap_ratio_threshold, adaptive_gap_ratio_median, adaptive_gap_ratio_scale = robust_upper_threshold(
        effective_gap_ratios,
        z=3.0,
        fallback_floor=1.5,
    )

    flow_costs_for_global = np.asarray([float(row['flow_cost']) for row in pair_rows], dtype=np.float64)
    global_ac = flow_cost_autocorrelation(flow_costs_for_global)
    global_cv = flow_cost_cv(flow_costs_for_global)
    global_deletion_detected = bool(global_ac < 0.4 and global_cv > 0.4)
    adaptive_local_peak_threshold, adaptive_local_peak_median, adaptive_local_peak_scale = robust_upper_threshold(
        local_peak_values,
        z=2.5,
        fallback_floor=0.0,
    )
    adaptive_local_second_diff_threshold, adaptive_local_second_diff_median, adaptive_local_second_diff_scale = robust_upper_threshold(
        local_second_diff_values,
        z=2.5,
        fallback_floor=0.0,
    )

    gap_score_values = []
    for row in pair_rows:
        z_gap_ratio = max(0.0, float((row['effective_gap_ratio'] - gap_ratio_median) / gap_ratio_scale))
        z_local_peak_ratio = max(
            0.0,
            float((row['local_peak_ratio'] - adaptive_local_peak_median) / (adaptive_local_peak_scale + 1e-6)),
        )
        z_local_second_diff = max(
            0.0,
            float((row['local_second_diff'] - adaptive_local_second_diff_median) / (adaptive_local_second_diff_scale + 1e-6)),
        )
        gap_score = float(
            1.00 * z_gap_ratio
            + 0.35 * z_local_peak_ratio
            + 0.45 * z_local_second_diff
            + 0.20 * row['direction_penalty']
        )
        row['z_gap_ratio'] = z_gap_ratio
        row['z_local_peak_ratio'] = z_local_peak_ratio
        row['z_local_second_diff'] = z_local_second_diff
        row['gap_score'] = gap_score
        gap_score_values.append(gap_score)

    adaptive_gap_score_threshold, adaptive_gap_score_median, adaptive_gap_score_scale = robust_upper_threshold(
        gap_score_values,
        z=2.5,
        fallback_floor=1.0,
    )

    soft_gap_ratio_floor = max(1.15, float(adaptive_gap_ratio_median))
    for row in pair_rows:
        if global_deletion_detected:
            predicted_gap = bool(row['effective_gap_ratio'] > 1.0)
            predicted_missing_count = max(0, int(round(row['effective_gap_ratio'])) - 1) if predicted_gap else 0
        else:
            predicted_gap = False
            predicted_missing_count = 0
        row['predicted_missing_count'] = int(predicted_missing_count)
        row['predicted_gap'] = predicted_gap
        row['gt_gap'] = bool(int(row['gt_missing_count']) > 0)
        for temp_key in [
            '_local_direction_cosines',
            '_local_direction_progresses',
            '_local_effective_progresses',
            '_local_progress_ratios',
            '_local_flow_cost_ratios',
            '_local_gap_ratios',
            '_local_direction_penalties',
            '_window_count',
        ]:
            row.pop(temp_key, None)

    return {
        'dominant_motion_axis': [float(global_axis[0]), float(global_axis[1])],
        'baseline_progress': float(baseline_progress),
        'baseline_progress_scale': float(baseline_progress_scale),
        'baseline_flow_cost': float(baseline_flow_cost),
        'baseline_flow_cost_scale': float(baseline_flow_cost_scale),
        'baseline_effective_gap_ratio': float(gap_ratio_median),
        'baseline_effective_gap_ratio_scale': float(gap_ratio_scale),
        'adaptive_gap_ratio_threshold': float(adaptive_gap_ratio_threshold),
        'adaptive_gap_ratio_median': float(adaptive_gap_ratio_median),
        'adaptive_gap_ratio_scale': float(adaptive_gap_ratio_scale),
        'adaptive_gap_score_threshold': float(adaptive_gap_score_threshold),
        'adaptive_gap_score_median': float(adaptive_gap_score_median),
        'adaptive_gap_score_scale': float(adaptive_gap_score_scale),
        'soft_gap_ratio_floor': float(soft_gap_ratio_floor),
        'global_deletion_detected': bool(global_deletion_detected),
        'global_ac': float(global_ac),
        'global_cv': float(global_cv),
        'global_ac_threshold': 0.4,
        'global_cv_threshold': 0.4,
        'adaptive_local_peak_threshold': float(adaptive_local_peak_threshold),
        'adaptive_local_peak_median': float(adaptive_local_peak_median),
        'adaptive_local_peak_scale': float(adaptive_local_peak_scale),
        'adaptive_local_second_diff_threshold': float(adaptive_local_second_diff_threshold),
        'adaptive_local_second_diff_median': float(adaptive_local_second_diff_median),
        'adaptive_local_second_diff_scale': float(adaptive_local_second_diff_scale),
        'static_progress_threshold': float(np.median(np.asarray(all_window_static_progress_thresholds, dtype=np.float32))) if all_window_static_progress_thresholds else 0.0,
        'static_flow_cost_threshold': float(np.median(np.asarray(all_window_static_flow_thresholds, dtype=np.float32))) if all_window_static_flow_thresholds else 0.0,
        'near_static_gap_count': int(near_static_count),
        'baseline_source_gap_count': int(baseline_source_gap_count),
        'window_count': int(len(windows)),
        'window_size_frames': int(window_size_frames),
        'subgroup_size_frames': int(subgroup_size_frames),
        'window_stride_frames': int(window_stride_frames),
    }


def evaluate_gap_predictions(pair_rows):
    total = len(pair_rows)
    positives = [row for row in pair_rows if row['gt_gap']]
    predicted = [row for row in pair_rows if row['predicted_gap']]
    true_positive = sum(row['gt_gap'] and row['predicted_gap'] for row in pair_rows)
    false_positive = sum((not row['gt_gap']) and row['predicted_gap'] for row in pair_rows)
    false_negative = sum(row['gt_gap'] and (not row['predicted_gap']) for row in pair_rows)
    true_negative = sum((not row['gt_gap']) and (not row['predicted_gap']) for row in pair_rows)
    precision = float(true_positive / max(true_positive + false_positive, 1))
    recall = float(true_positive / max(true_positive + false_negative, 1))
    f1 = float(0.0 if precision + recall <= 1e-8 else 2.0 * precision * recall / (precision + recall))
    accuracy = float((true_positive + true_negative) / max(total, 1))

    predicted_missing_total = int(sum(int(row['predicted_missing_count']) for row in pair_rows))
    gt_missing_total = int(sum(int(row['gt_missing_count']) for row in pair_rows))
    missing_count_mae = float(
        np.mean([
            abs(int(row['predicted_missing_count']) - int(row['gt_missing_count']))
            for row in pair_rows
        ])
    ) if pair_rows else 0.0

    return {
        'gap_count': int(total),
        'positive_gap_count': int(len(positives)),
        'predicted_gap_count': int(len(predicted)),
        'true_positive': int(true_positive),
        'false_positive': int(false_positive),
        'false_negative': int(false_negative),
        'true_negative': int(true_negative),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'predicted_missing_total': predicted_missing_total,
        'ground_truth_missing_total': gt_missing_total,
        'missing_total_error': int(predicted_missing_total - gt_missing_total),
        'missing_count_mae_per_gap': missing_count_mae,
        'predicted_gap_positions': [
            int(row['from_input_pos'])
            for row in pair_rows
            if row['predicted_gap']
        ],
        'ground_truth_gap_positions': [
            int(row['from_input_pos'])
            for row in pair_rows
            if row['gt_gap']
        ],
    }


def probability_from_predicted_missing_fraction(predicted_missing_fraction, expected_fraction_mid):
    if expected_fraction_mid <= 1e-6:
        return 1.0
    normalized = max(0.0, float(predicted_missing_fraction) / float(expected_fraction_mid))
    return float(math.exp(-normalized))


def save_plot(path, pair_rows, gap_ratio_reference=1.5):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    x = np.asarray([row['from_input_pos'] for row in pair_rows], dtype=np.int32)
    effective_gap_ratio = np.asarray([row['effective_gap_ratio'] for row in pair_rows], dtype=np.float32)
    gt_missing = np.asarray([row['gt_missing_count'] for row in pair_rows], dtype=np.float32)
    pred_missing = np.asarray([row['predicted_missing_count'] for row in pair_rows], dtype=np.float32)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(x, effective_gap_ratio, marker='o', color='tab:blue', label='effective_gap_ratio')
    axes[0].axhline(gap_ratio_reference, color='tab:red', linestyle='--', label='reference gap ratio')
    axes[0].set_ylabel('Gap ratio')
    axes[0].set_title('Observed Adjacent Gap Ratios')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='best')

    axes[1].step(x, gt_missing, where='mid', color='tab:orange', label='GT missing count')
    axes[1].step(x, pred_missing, where='mid', color='tab:green', label='Pred missing count')
    axes[1].set_xlabel('Observed left frame input_pos')
    axes[1].set_ylabel('Missing count')
    axes[1].set_title('Gap-Level Missing Count')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='best')

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def build_delete_args(shared_overrides=None, task_overrides=None):
    return build_runtime_args(
        task_defaults=TASK_DEFAULTS,
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )


def validate_delete_args(args):
    if not getattr(args, 'input_video', None):
        raise ValueError('--input_video must be provided.')
    if not (0.0 <= args.clean_probability_keep_threshold <= 1.0):
        raise ValueError('--clean_probability_keep_threshold must be in [0, 1].')
    if not (0.0 < args.missing_ratio < 1.0):
        raise ValueError('--missing_ratio must be in (0, 1).')
    if args.max_frames is not None and args.max_frames < 4:
        raise ValueError('--max_frames must be >= 4')
    if args.flow_size < 32:
        raise ValueError('--flow_size must be >= 32')
    if not (0.05 <= args.baseline_lower_fraction <= 1.0):
        raise ValueError('--baseline_lower_fraction must be in [0.05, 1.0]')
    if not (1.0 <= args.static_percentile <= 80.0):
        raise ValueError('--static_percentile must be in [1, 80]')
    if args.window_size_frames < 4:
        raise ValueError('--window_size_frames must be >= 4')
    if args.subgroup_size_frames < 2:
        raise ValueError('--subgroup_size_frames must be >= 2')
    if args.window_stride_frames < 1:
        raise ValueError('--window_stride_frames must be >= 1')
    if args.subgroup_size_frames > args.window_size_frames:
        raise ValueError('--subgroup_size_frames must be <= window_size_frames')


def build_strategy_config(args):
    return {
        'flow_strategy': 'gap_flow_delete_detection',
        'description': (
            'Assume frame order is preserved, detect deleted-frame gaps directly on adjacent frame pairs, '
            'estimate local baselines with 12-frame windows and 4-frame subgroups, then classify gap anomalies '
            'from local optical-flow ratios and robust statistics.'
        ),
        'frame_stride': 1,
        'segment_length': int(args.window_size_frames),
        'segment_anchor_backtrack': 0,
        'progress_metric': 'effective_gap_ratio_and_gap_score',
        'sorting_hint': (
            'This pipeline does not reorder frames. It scores each adjacent gap and estimates missing counts '
            'from local optical-flow magnification relative to a robust windowed baseline.'
        ),
        'window_size_frames': int(args.window_size_frames),
        'subgroup_size_frames': int(args.subgroup_size_frames),
        'window_stride_frames': int(args.window_stride_frames),
        'static_percentile': float(args.static_percentile),
        'baseline_lower_fraction': float(args.baseline_lower_fraction),
        'missing_ratio': float(args.missing_ratio),
        'clean_probability_keep_threshold': float(args.clean_probability_keep_threshold),
        'overwrite_policy': 'Existing outputs are preserved by writing a timestamped run directory when needed.',
    }


def save_summary(output_dir, payload, lines):
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    (output_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_delete_mode(args):
    validate_delete_args(args)
    started_at = time.perf_counter()

    video_path = Path(args.input_video)
    strategy_config = build_strategy_config(args)
    output_dir = prepare_output_dir(
        resolve_output_dir(args.output_dir, f'gap_flow_delete_{video_path.stem}'),
        strategy_config,
    )
    save_strategy_notes(output_dir, strategy_config)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    original_records = make_original_records(frames)
    if args.simulate_random_deletion:
        observed_records, deleted_indices = build_delete_attack_records(original_records, args.missing_ratio, args.seed)
    else:
        observed_records = [clone_record(record) for record in original_records]
        assign_input_positions(observed_records)
        deleted_indices = []

    pair_rows = compute_adjacent_pair_rows(observed_records, args.flow_size)
    baseline_stats = attach_gap_features(
        pair_rows,
        args.baseline_lower_fraction,
        args.static_percentile,
        args.window_size_frames,
        args.subgroup_size_frames,
        args.window_stride_frames,
    )
    evaluation = evaluate_gap_predictions(pair_rows) if args.simulate_random_deletion else None

    predicted_missing_total = int(sum(int(row['predicted_missing_count']) for row in pair_rows))
    estimated_original_total = int(len(observed_records) + predicted_missing_total)
    predicted_missing_fraction_original_est = float(
        predicted_missing_total / max(estimated_original_total, 1)
    )
    expected_missing_fraction_mid = 0.5 * (
        EXPECTED_MISSING_RATIO_RANGE[0] + EXPECTED_MISSING_RATIO_RANGE[1]
    )
    no_deletion_probability = probability_from_predicted_missing_fraction(
        predicted_missing_fraction_original_est,
        expected_missing_fraction_mid,
    )
    deletion_attack_probability = float(1.0 - no_deletion_probability)
    should_keep_input = bool(no_deletion_probability >= args.clean_probability_keep_threshold)

    payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'video': {
            'fps': fps,
            'width': width,
            'height': height,
            'original_frame_count': len(original_records),
            'observed_frame_count': len(observed_records),
        },
        'config': {
            'simulate_random_deletion': bool(args.simulate_random_deletion),
            'missing_ratio': float(args.missing_ratio),
            'seed': int(args.seed),
            'flow_size': int(args.flow_size),
            'baseline_lower_fraction': float(args.baseline_lower_fraction),
            'static_percentile': float(args.static_percentile),
            'window_size_frames': int(args.window_size_frames),
            'subgroup_size_frames': int(args.subgroup_size_frames),
            'window_stride_frames': int(args.window_stride_frames),
            'clean_probability_keep_threshold': float(args.clean_probability_keep_threshold),
            'expected_missing_ratio_range_original_basis': list(EXPECTED_MISSING_RATIO_RANGE),
            'expected_missing_ratio_mid_original_basis': float(expected_missing_fraction_mid),
        },
        'attack': {
            'deleted_original_indices': deleted_indices,
            'deleted_count': len(deleted_indices),
        },
        'baseline': baseline_stats,
        'prediction': {
            'predicted_missing_total': predicted_missing_total,
            'predicted_missing_fraction_original_est': predicted_missing_fraction_original_est,
            'no_deletion_probability': no_deletion_probability,
            'deletion_attack_probability': deletion_attack_probability,
            'should_keep_input': should_keep_input,
            'predicted_gap_positions': [
                int(row['from_input_pos'])
                for row in pair_rows
                if row['predicted_gap']
            ],
            'evaluation': evaluation,
        },
        'elapsed_sec': float(time.perf_counter() - started_at),
    }

    save_csv(output_dir / 'gap_report.csv', pair_rows)
    plot_saved = save_plot(output_dir / 'gap_detection_plot.png', pair_rows)
    write_video(observed_records, output_dir / 'observed_input.mp4', fps, width, height)

    lines = [
        f'Flow strategy: {strategy_config["flow_strategy"]}',
        f'Observed frames: {len(observed_records)}',
        f'Predicted missing total: {predicted_missing_total}',
        f'Predicted missing fraction (original est.): {predicted_missing_fraction_original_est:.4f}',
        f'No-deletion probability: {no_deletion_probability:.4f}',
        f'Deletion-attack probability: {deletion_attack_probability:.4f}',
        f'Keep threshold: {float(args.clean_probability_keep_threshold):.4f}',
        f'Recommended action: {"keep_input_order" if should_keep_input else "mark_deleted_gaps"}',
        f'Plot saved: {bool(plot_saved)}',
    ]
    if evaluation is not None:
        lines.extend([
            '',
            'Simulated random-deletion evaluation',
            f'Gap accuracy: {evaluation["accuracy"]:.4f}',
            f'Gap precision: {evaluation["precision"]:.4f}',
            f'Gap recall: {evaluation["recall"]:.4f}',
            f'Gap F1: {evaluation["f1"]:.4f}',
            f'Missing total error: {evaluation["missing_total_error"]}',
            f'Gap missing-count MAE: {evaluation["missing_count_mae_per_gap"]:.4f}',
        ])
    save_summary(output_dir, payload, lines)

    print(f'Gap-flow delete output: {output_dir}')
    print(f'No-deletion probability: {no_deletion_probability:.4f}')
    print(f'Deletion-attack probability: {deletion_attack_probability:.4f}')
    print(f'Recommended action: {"keep_input_order" if should_keep_input else "mark_deleted_gaps"}')
    if evaluation is not None:
        print(f'Gap accuracy: {evaluation["accuracy"]:.4f}')
        print(f'Gap precision: {evaluation["precision"]:.4f}')
        print(f'Gap recall: {evaluation["recall"]:.4f}')
        print(f'Gap F1: {evaluation["f1"]:.4f}')


def build_parser():
    parser = argparse.ArgumentParser()
    add_shared_runtime_arguments(parser)
    parser.add_argument('--clean_probability_keep_threshold', default=argparse.SUPPRESS, type=float)
    parser.add_argument('--simulate_random_deletion', action='store_true', default=argparse.SUPPRESS)
    parser.add_argument('--missing_ratio', default=argparse.SUPPRESS, type=float)
    parser.add_argument('--seed', default=argparse.SUPPRESS, type=int)
    parser.add_argument('--flow_size', default=argparse.SUPPRESS, type=int)
    parser.add_argument('--baseline_lower_fraction', default=argparse.SUPPRESS, type=float)
    parser.add_argument('--static_percentile', default=argparse.SUPPRESS, type=float)
    parser.add_argument('--window_size_frames', default=argparse.SUPPRESS, type=int)
    parser.add_argument('--subgroup_size_frames', default=argparse.SUPPRESS, type=int)
    parser.add_argument('--window_stride_frames', default=argparse.SUPPRESS, type=int)
    return parser


def parse_runtime_args(argv=None):
    parser = build_parser()
    cli_args = parser.parse_args(argv)
    args = build_delete_args(
        shared_overrides=namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
        task_overrides=namespace_to_overrides(cli_args, TASK_ARG_KEYS),
    )
    validate_delete_args(args)
    return args


def main(argv=None):
    args = parse_runtime_args(argv)
    run_delete_mode(args)


if __name__ == '__main__':
    main()
