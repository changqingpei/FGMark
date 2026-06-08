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
    summarize_flow,
    load_model,
    prepare_output_dir,
    resolve_output_dir,
    save_strategy_notes,
)

TASK_DEFAULTS = {
    'sort_mode': 'coarse_then_refine',
    'segment_length': 12,
    'segment_anchor_backtrack': 1,
    'segment_pool_lookahead': 6,
    'seed': 0,
}

TASK_ARG_KEYS = tuple(TASK_DEFAULTS.keys())


def add_task_arguments(parser):
    parser.add_argument(
        '--sort_mode',
        help='coarse_only runs only the first-anchor coarse sort; coarse_then_refine keeps the original full pipeline',
        choices=['coarse_only', 'coarse_then_refine'],
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument('--segment_length', help='frames per local segment', default=argparse.SUPPRESS, type=int)
    parser.add_argument(
        '--segment_anchor_backtrack',
        help='anchor backtrack inside the previous segment',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--segment_pool_lookahead',
        help='extra rough-order candidates inspected in each segment',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument('--seed', help='random seed used to shuffle non-anchor frames', default=argparse.SUPPRESS, type=int)


def build_segmented_reorder_args(shared_overrides=None, task_overrides=None):
    return build_runtime_args(
        task_defaults=TASK_DEFAULTS,
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )


def validate_args(args):
    if not getattr(args, 'input_video', None):
        raise ValueError('--input_video must be provided either in main.py or on the command line.')
    if args.segment_length <= 0:
        raise ValueError('--segment_length must be >= 1')
    if args.segment_anchor_backtrack < 0:
        raise ValueError('--segment_anchor_backtrack must be >= 0')
    if args.segment_pool_lookahead < 0:
        raise ValueError('--segment_pool_lookahead must be >= 0')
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
    args = build_segmented_reorder_args(
        shared_overrides=namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
        task_overrides=namespace_to_overrides(cli_args, TASK_ARG_KEYS),
    )
    validate_args(args)
    return args


def build_strategy_config(args):
    sorting_metric = 'coarse_progress' if args.sort_mode == 'coarse_only' else 'global_progress'
    description = (
        'Keep the first frame fixed, randomly shuffle the remaining frames, '
        'bootstrap a coarse order with first-anchor flow, then refine the order with segmented anchors.'
    )
    if args.sort_mode == 'coarse_only':
        description = (
            'Keep the first frame fixed, randomly shuffle the remaining frames, '
            'and evaluate only the first-anchor coarse sorting stage without segmented refinement.'
        )

    return {
        'flow_strategy': 'segmented_shuffle_sort',
        'description': description,
        'sort_mode': args.sort_mode,
        'frame_stride': 1,
        'segment_length': int(args.segment_length),
        'segment_anchor_backtrack': int(args.segment_anchor_backtrack),
        'progress_metric': sorting_metric,
        'sorting_metric': sorting_metric,
        'coarse_metric': 'coarse_progress',
        'local_metric': 'local_progress',
        'segment_pool_lookahead': int(args.segment_pool_lookahead),
        'seed': int(args.seed),
        'sorting_hint': (
            'Recovered order is obtained by ascending coarse_progress.'
            if args.sort_mode == 'coarse_only'
            else 'Recovered order is obtained by ascending global_progress.'
        ),
        'overwrite_policy': 'Existing outputs are preserved by writing a timestamped run directory when needed.',
    }


def load_video_frames(video_path, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video_path}')

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 1.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break

    cap.release()
    if not frames:
        raise RuntimeError('Video contains no readable frames.')

    return frames, fps, width, height


def make_records(frames):
    records = []
    for idx, frame_bgr in enumerate(frames):
        records.append({
            'original_idx': idx,
            'frame_bgr': frame_bgr,
        })
    return records


def shuffle_records(records, seed):
    rng = random.Random(seed)
    first = records[0]
    tail = records[1:].copy()
    rng.shuffle(tail)
    shuffled = [first] + tail
    for shuffled_pos, record in enumerate(shuffled):
        record['shuffled_pos'] = shuffled_pos
    return shuffled


def get_tensor_for_record(record, device, tensor_cache):
    key = record['original_idx']
    if key not in tensor_cache:
        tensor, _ = frame_to_tensor(record['frame_bgr'], device)
        tensor_cache[key] = tensor
    return tensor_cache[key]


def flow_metrics_between(args, model, device, tensor_cache, anchor_record, target_record, fps):
    anchor_tensor = get_tensor_for_record(anchor_record, device, tensor_cache)
    target_tensor = get_tensor_for_record(target_record, device, tensor_cache)
    flow, info = calc_flow(args, model, anchor_tensor, target_tensor)
    metrics, _, _ = summarize_flow(flow, info, args, target_record['original_idx'], fps)
    return metrics


def infer_progress_axis(metrics_list):
    axis_sum = np.zeros(2, dtype=np.float32)
    strongest_vector = None
    strongest_weight = -1.0

    for metrics in metrics_list:
        vector = np.array([metrics['weighted_mean_dx'], metrics['weighted_mean_dy']], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-6:
            continue
        weight = float(metrics['weighted_mean_magnitude'] / (metrics['mean_uncertainty'] + 1e-6))
        axis_sum += (vector / norm) * weight
        if weight > strongest_weight:
            strongest_weight = weight
            strongest_vector = vector / norm

    axis_norm = float(np.linalg.norm(axis_sum))
    if axis_norm > 1e-6:
        return axis_sum / axis_norm
    if strongest_vector is not None:
        return strongest_vector
    return np.array([1.0, 0.0], dtype=np.float32)


def compute_progress_score(metrics, progress_axis):
    vector = np.array([metrics['weighted_mean_dx'], metrics['weighted_mean_dy']], dtype=np.float32)
    return float(np.dot(vector, progress_axis))


def bootstrap_coarse_order(args, model, device, tensor_cache, shuffled_records, fps):
    anchor = shuffled_records[0]
    candidates = []

    for record in shuffled_records[1:]:
        metrics = flow_metrics_between(args, model, device, tensor_cache, anchor, record, fps)
        candidates.append({
            'record': record,
            'metrics': metrics,
        })

    progress_axis = infer_progress_axis([item['metrics'] for item in candidates])

    for item in candidates:
        item['coarse_progress'] = compute_progress_score(item['metrics'], progress_axis)

    candidates.sort(key=lambda item: (item['coarse_progress'], item['metrics']['mean_uncertainty']))
    rough_order = [item['record'] for item in candidates]
    coarse_metrics = {item['record']['original_idx']: item for item in candidates}
    return rough_order, coarse_metrics, progress_axis


def build_coarse_order(shuffled_records, rough_order):
    return [shuffled_records[0]] + rough_order


def build_coarse_meta(coarse_order, coarse_metrics):
    coarse_meta = {
        coarse_order[0]['original_idx']: {
            'recovered_rank': 0,
            'segment_idx': 0,
            'anchor_original_idx': 0,
            'anchor_recovered_rank': 0,
            'coarse_progress': 0.0,
            'local_progress': 0.0,
            'global_progress': 0.0,
            'mean_uncertainty': 0.0,
            'weighted_mean_magnitude': 0.0,
        }
    }

    for recovered_rank, record in enumerate(coarse_order[1:], start=1):
        original_idx = record['original_idx']
        item = coarse_metrics[original_idx]
        coarse_meta[original_idx] = {
            'recovered_rank': recovered_rank,
            'segment_idx': 0,
            'anchor_original_idx': 0,
            'anchor_recovered_rank': 0,
            'coarse_progress': item['coarse_progress'],
            'local_progress': item['coarse_progress'],
            'global_progress': item['coarse_progress'],
            'mean_uncertainty': item['metrics']['mean_uncertainty'],
            'weighted_mean_magnitude': item['metrics']['weighted_mean_magnitude'],
        }

    return coarse_meta


def get_segment_anchor_record(recovered_records, segment_idx, args):
    if segment_idx == 0:
        return recovered_records[0], 0

    segment_start_rank = 1 + segment_idx * args.segment_length
    anchor_rank = max(0, segment_start_rank - 1 - args.segment_anchor_backtrack)
    anchor_rank = min(anchor_rank, len(recovered_records) - 1)
    return recovered_records[anchor_rank], anchor_rank


def refine_with_segmented_flow(args, model, device, tensor_cache, recovered_records, rough_order, coarse_metrics, progress_axis, fps):
    remaining = rough_order.copy()
    recovered_meta = {
        recovered_records[0]['original_idx']: {
            'recovered_rank': 0,
            'segment_idx': 0,
            'anchor_original_idx': 0,
            'anchor_recovered_rank': 0,
            'coarse_progress': 0.0,
            'local_progress': 0.0,
            'global_progress': 0.0,
            'mean_uncertainty': 0.0,
            'weighted_mean_magnitude': 0.0,
        }
    }

    segment_idx = 0
    last_global_progress = 0.0

    while remaining:
        anchor_record, anchor_rank = get_segment_anchor_record(recovered_records, segment_idx, args)
        anchor_original_idx = anchor_record['original_idx']
        anchor_global_progress = recovered_meta[anchor_original_idx]['global_progress']

        take_count = min(args.segment_length, len(remaining))
        pool_size = min(len(remaining), take_count + args.segment_pool_lookahead)
        pool = remaining[:pool_size]
        scored_candidates = []

        for candidate in pool:
            metrics = flow_metrics_between(args, model, device, tensor_cache, anchor_record, candidate, fps)
            local_progress = compute_progress_score(metrics, progress_axis)
            scored_candidates.append({
                'record': candidate,
                'metrics': metrics,
                'local_progress': local_progress,
                'coarse_progress': coarse_metrics[candidate['original_idx']]['coarse_progress'],
            })

        scored_candidates.sort(
            key=lambda item: (
                item['local_progress'],
                item['metrics']['mean_uncertainty'],
                item['coarse_progress'],
            )
        )

        selected = scored_candidates[:take_count]
        selected_ids = {item['record']['original_idx'] for item in selected}
        remaining = [record for record in remaining if record['original_idx'] not in selected_ids]

        for item in selected:
            global_progress = anchor_global_progress + item['local_progress']
            if global_progress <= last_global_progress:
                global_progress = last_global_progress + 1e-4
            last_global_progress = global_progress

            recovered_records.append(item['record'])
            recovered_meta[item['record']['original_idx']] = {
                'recovered_rank': len(recovered_records) - 1,
                'segment_idx': segment_idx,
                'anchor_original_idx': anchor_original_idx,
                'anchor_recovered_rank': anchor_rank,
                'coarse_progress': item['coarse_progress'],
                'local_progress': item['local_progress'],
                'global_progress': global_progress,
                'mean_uncertainty': item['metrics']['mean_uncertainty'],
                'weighted_mean_magnitude': item['metrics']['weighted_mean_magnitude'],
            }

        print(
            f'Refined segment {segment_idx} '
            f'| anchor_original_idx={anchor_original_idx} '
            f'| selected={len(selected)} '
            f'| remaining={len(remaining)}',
            flush=True,
        )
        segment_idx += 1

    return recovered_records, recovered_meta


def write_video(records, output_path, fps, width, height):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open video writer: {output_path}')

    for record in records:
        writer.write(record['frame_bgr'])
    writer.release()


def save_order_report(output_dir, shuffled_records, recovered_records, recovered_meta, filename='frame_order_report.csv'):
    shuffled_pos_by_idx = {record['original_idx']: record['shuffled_pos'] for record in shuffled_records}
    recovered_pos_by_idx = {record['original_idx']: rank for rank, record in enumerate(recovered_records)}

    fieldnames = [
        'recovered_rank',
        'original_idx',
        'shuffled_pos',
        'rank_error',
        'abs_rank_error',
        'anchor_original_idx',
        'anchor_recovered_rank',
        'segment_idx',
        'coarse_progress',
        'local_progress',
        'global_progress',
        'mean_uncertainty',
        'weighted_mean_magnitude',
    ]

    rows = []
    for record in recovered_records:
        original_idx = record['original_idx']
        recovered_rank = recovered_pos_by_idx[original_idx]
        meta = recovered_meta[original_idx]
        row = {
            'recovered_rank': recovered_rank,
            'original_idx': original_idx,
            'shuffled_pos': shuffled_pos_by_idx[original_idx],
            'rank_error': recovered_rank - original_idx,
            'abs_rank_error': abs(recovered_rank - original_idx),
            'anchor_original_idx': meta['anchor_original_idx'],
            'anchor_recovered_rank': meta['anchor_recovered_rank'],
            'segment_idx': meta['segment_idx'],
            'coarse_progress': meta['coarse_progress'],
            'local_progress': meta['local_progress'],
            'global_progress': meta['global_progress'],
            'mean_uncertainty': meta['mean_uncertainty'],
            'weighted_mean_magnitude': meta['weighted_mean_magnitude'],
        }
        rows.append(row)

    with open(output_dir / filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def compute_pairwise_accuracy(recovered_records):
    original_indices = [record['original_idx'] for record in recovered_records]
    correct = 0
    total = 0
    for i in range(len(original_indices)):
        for j in range(i + 1, len(original_indices)):
            total += 1
            if original_indices[i] <= original_indices[j]:
                correct += 1
    if total == 0:
        return 1.0
    return correct / total


def summarize_reordering(shuffled_records, recovered_records):
    original_indices = [record['original_idx'] for record in recovered_records]
    shuffled_indices = [record['original_idx'] for record in shuffled_records]
    rank_errors = [rank - original_idx for rank, original_idx in enumerate(original_indices)]
    abs_rank_errors = [abs(value) for value in rank_errors]

    exact_match_count = sum(1 for rank, original_idx in enumerate(original_indices) if rank == original_idx)
    shuffled_exact_match_count = sum(1 for rank, original_idx in enumerate(shuffled_indices) if rank == original_idx)

    summary = {
        'num_frames': len(recovered_records),
        'exact_match_count': int(exact_match_count),
        'exact_match_ratio': float(exact_match_count / len(recovered_records)),
        'shuffled_exact_match_count': int(shuffled_exact_match_count),
        'shuffled_exact_match_ratio': float(shuffled_exact_match_count / len(shuffled_records)),
        'mean_absolute_rank_error': float(np.mean(abs_rank_errors)),
        'max_absolute_rank_error': int(max(abs_rank_errors)),
        'pairwise_order_accuracy': float(compute_pairwise_accuracy(recovered_records)),
        'recovered_original_indices': original_indices,
        'shuffled_original_indices': shuffled_indices,
    }
    return summary


def save_order_plot(output_path, ordered_records, title):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    recovered_rank = np.arange(len(ordered_records))
    original_idx = np.array([record['original_idx'] for record in ordered_records], dtype=np.int32)
    rank_error = recovered_rank - original_idx

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(recovered_rank, original_idx, marker='o', markersize=3, linewidth=1.2, label='sorted order')
    axes[0].plot(recovered_rank, recovered_rank, linestyle='--', linewidth=1.0, color='tab:gray', label='ideal y=x')
    axes[0].set_ylabel('Original frame index')
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='best')

    axes[1].bar(recovered_rank, rank_error, color='tab:orange')
    axes[1].axhline(0, color='tab:gray', linestyle='--', linewidth=1.0)
    axes[1].set_xlabel('Recovered rank')
    axes[1].set_ylabel('Rank error')
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def save_summary(output_dir, summary, strategy_config, video_path, filename_prefix='summary'):
    payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'strategy': strategy_config,
        'summary': summary,
    }
    with open(output_dir / f'{filename_prefix}.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    lines = [
        f"Flow strategy: {strategy_config['flow_strategy']}",
        f"Sort mode: {strategy_config['sort_mode']}",
        f"Sorting metric: {strategy_config['sorting_metric']}",
        f"Frames: {summary['num_frames']}",
        f"Exact match count: {summary['exact_match_count']}",
        f"Exact match ratio: {summary['exact_match_ratio']:.4f}",
        f"Shuffled exact match ratio: {summary['shuffled_exact_match_ratio']:.4f}",
        f"Mean absolute rank error: {summary['mean_absolute_rank_error']:.4f}",
        f"Max absolute rank error: {summary['max_absolute_rank_error']}",
        f"Pairwise order accuracy: {summary['pairwise_order_accuracy']:.4f}",
    ]
    (output_dir / f'{filename_prefix}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def save_permutation_files(output_dir, shuffled_records, recovered_records, recovered_filename='recovered_order.csv'):
    with open(output_dir / 'shuffled_order.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['shuffled_pos', 'original_idx'])
        for shuffled_pos, record in enumerate(shuffled_records):
            writer.writerow([shuffled_pos, record['original_idx']])

    with open(output_dir / recovered_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['recovered_rank', 'original_idx'])
        for recovered_rank, record in enumerate(recovered_records):
            writer.writerow([recovered_rank, record['original_idx']])


def build_video_output_dir(base_output_dir, video_path):
    return Path(base_output_dir) / video_path.stem


def run_reordering_test(args, model=None, device=None, output_dir_override=None):
    started_at = time.perf_counter()
    video_path = Path(args.input_video)
    strategy_config = build_strategy_config(args)
    if output_dir_override is not None:
        base_output_dir = Path(output_dir_override)
    else:
        base_output_dir = resolve_output_dir(args.output_dir, f'shuffle_sort_test_{video_path.stem}')
    output_dir = prepare_output_dir(base_output_dir, strategy_config)
    save_strategy_notes(output_dir, strategy_config)

    frames, fps, width, height = load_video_frames(video_path, max_frames=args.max_frames)
    original_records = make_records(frames)
    shuffled_records = shuffle_records(original_records, args.seed)

    if model is None or device is None:
        model, device = load_model(args)
    tensor_cache = {}

    rough_order, coarse_metrics, progress_axis = bootstrap_coarse_order(
        args,
        model,
        device,
        tensor_cache,
        shuffled_records,
        fps,
    )

    coarse_order = build_coarse_order(shuffled_records, rough_order)
    coarse_meta = build_coarse_meta(coarse_order, coarse_metrics)
    coarse_summary = summarize_reordering(shuffled_records, coarse_order)

    save_permutation_files(
        output_dir,
        shuffled_records,
        coarse_order,
        recovered_filename='coarse_order.csv',
    )
    save_order_report(
        output_dir,
        shuffled_records,
        coarse_order,
        coarse_meta,
        filename='coarse_frame_order_report.csv',
    )
    save_summary(
        output_dir,
        coarse_summary,
        strategy_config,
        video_path,
        filename_prefix='coarse_summary',
    )
    coarse_plot_saved = save_order_plot(
        output_dir / 'coarse_order_plot.png',
        coarse_order,
        title='Coarse Sorting Order',
    )

    if args.sort_mode == 'coarse_only':
        write_video(shuffled_records, output_dir / 'shuffled.mp4', fps, width, height)
        write_video(coarse_order, output_dir / 'recovered.mp4', fps, width, height)
        coarse_payload = {
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'video_path': str(video_path),
            'output_dir': str(output_dir),
            'strategy': strategy_config,
            'summary': {
                **coarse_summary,
                'elapsed_sec': float(time.perf_counter() - started_at),
            },
        }

        print(f'Shuffle-sort test output: {output_dir}')
        print(f'Coarse-only summary: {output_dir / "coarse_summary.json"}')
        print(f'Coarse pairwise order accuracy: {coarse_summary["pairwise_order_accuracy"]:.4f}')
        print(f'Coarse exact match ratio: {coarse_summary["exact_match_ratio"]:.4f}')
        if coarse_plot_saved:
            print(f'Coarse order plot: {output_dir / "coarse_order_plot.png"}')
        return {
            'output_dir': output_dir,
            'summary_payload': coarse_payload,
            'model': model,
            'device': device,
        }

    recovered_records = [shuffled_records[0]]
    recovered_records, recovered_meta = refine_with_segmented_flow(
        args,
        model,
        device,
        tensor_cache,
        recovered_records,
        rough_order,
        coarse_metrics,
        progress_axis,
        fps,
    )

    save_permutation_files(output_dir, shuffled_records, recovered_records)
    save_order_report(output_dir, shuffled_records, recovered_records, recovered_meta)

    write_video(shuffled_records, output_dir / 'shuffled.mp4', fps, width, height)
    write_video(recovered_records, output_dir / 'recovered.mp4', fps, width, height)

    summary = summarize_reordering(shuffled_records, recovered_records)
    save_summary(output_dir, summary, strategy_config, video_path)
    summary_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'video_path': str(video_path),
        'output_dir': str(output_dir),
        'strategy': strategy_config,
        'summary': {
            **summary,
            'elapsed_sec': float(time.perf_counter() - started_at),
        },
    }
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(f'Shuffle-sort test output: {output_dir}')
    print(f'Summary: {output_dir / "summary.json"}')
    print(f'Shuffled video: {output_dir / "shuffled.mp4"}')
    print(f'Recovered video: {output_dir / "recovered.mp4"}')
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
    run_reordering_test(args)


if __name__ == '__main__':
    main()
