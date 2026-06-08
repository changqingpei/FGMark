import argparse
import copy
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from .flow_consistency import prepare_output_dir, resolve_output_dir
from .runtime_config import (
    DEFAULT_SHARED_CONFIG,
    SHARED_ARG_KEYS,
    add_shared_runtime_arguments,
    namespace_to_overrides,
)

# Shared runtime config for all tasks. Edit these values here when you want a
# single place to control the model path, video path, device, and output root.
SHARED_RUNTIME_CONFIG = dict(DEFAULT_SHARED_CONFIG)
SHARED_RUNTIME_CONFIG.update({
    'cfg': './wanMark/temporal_recovery/config/eval/spring-M.json',
    'path': './wanMark/temporal_recovery/models/Tartan-C-T-TSKH-spring540x960-M.pth',
    'url': None,
    'device': 'cuda',
    'input_video': './videoset/i2v_output.mp4',
    'output_dir': None,
    'max_frames': None,
})

# Task-specific defaults. These are also centrally managed here so the task
# scripts can stay focused on their own algorithmic logic.
REORDER_RUNTIME_CONFIG = {
    'seed': 0,
    'pair_mode': 'visual_knn',
    'visual_knn_neighbors': 6,
    'visual_feature_size': 32,
    'adjacency_uncertainty_weight': 0.2,
    'two_opt_passes': 5,
}

ANCHOR_REORDER_RUNTIME_CONFIG = {
    'sort_mode': 'coarse_then_refine',
    'segment_length': 12,
    'segment_anchor_backtrack': 1,
    'segment_pool_lookahead': 6,
    'seed': 0,
}

INSERT_CHECK_RUNTIME_CONFIG = {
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

DELETE_CHECK_RUNTIME_CONFIG = {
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

SHUFFLE_CHECK_RUNTIME_CONFIG = {
    'clean_probability_keep_threshold': 0.75,
    'simulate_shuffle': False,
    'shuffle_ratio': 1.0,
    'feature_size': 32,
    'knn_neighbors': 6,
    'seed': 0,
}

BATCH_REORDER_RUNTIME_CONFIG = {
    'input_dir': '/root/autodl-tmp/720p_images/720p_images_to_videos',
    'recursive': False,
    'limit': None,
    'extensions': '.mp4,.avi,.mov,.mkv,.webm,.mpg,.mpeg',
}


def merge_config(base_config, cli_overrides):
    merged = dict(base_config)
    merged.update(cli_overrides)
    return merged


def print_effective_runtime(task_name, args, task_keys):
    print(f'[{task_name}] input_video={args.input_video}')
    print(f'[{task_name}] device={args.device} | cfg={args.cfg}')
    if getattr(args, 'path', None):
        print(f'[{task_name}] checkpoint={args.path}')
    elif getattr(args, 'url', None):
        print(f'[{task_name}] checkpoint_url={args.url}')
    print(
        f'[{task_name}] overrides='
        + ', '.join(f'{key}={getattr(args, key)}' for key in task_keys)
    )


def add_reorder_arguments(parser):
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


def add_anchor_reorder_arguments(parser):
    parser.add_argument(
        '--sort_mode',
        help='coarse_only runs only the first-anchor coarse sort; coarse_then_refine keeps the original full pipeline',
        choices=['coarse_only', 'coarse_then_refine'],
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--segment_length',
        help='frames per local segment for first-anchor refinement',
        default=argparse.SUPPRESS,
        type=int,
    )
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
    parser.add_argument(
        '--seed',
        help='random seed used to shuffle frames except the first anchor frame',
        default=argparse.SUPPRESS,
        type=int,
    )


def add_insert_check_arguments(parser):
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
        help='ratio of random inserted frames relative to original frame count; current experiments mainly use 0.5 to 0.7',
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


def add_batch_reorder_arguments(parser):
    parser.add_argument(
        '--input_dir',
        help='directory containing videos for batch full-shuffle reorder evaluation',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--recursive',
        help='recursively scan subdirectories for videos',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--limit',
        help='optionally limit how many videos are processed after sorting paths',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--extensions',
        help='comma-separated video extensions to include, for example .mp4,.mov,.mkv',
        default=argparse.SUPPRESS,
        type=str,
    )


def build_reorder_runtime_args(cli_args):
    from . import reorder_recovery as reorder_task

    shared_overrides = merge_config(
        SHARED_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
    )
    task_overrides = merge_config(
        REORDER_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, REORDER_RUNTIME_CONFIG.keys()),
    )
    args = reorder_task.build_reorder_args(
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )
    reorder_task.validate_args(args)
    return reorder_task, args


def build_anchor_reorder_runtime_args(cli_args):
    from . import anchored_reorder_recovery as anchor_reorder_task

    shared_overrides = merge_config(
        SHARED_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
    )
    task_overrides = merge_config(
        ANCHOR_REORDER_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, ANCHOR_REORDER_RUNTIME_CONFIG.keys()),
    )
    args = anchor_reorder_task.build_segmented_reorder_args(
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )
    anchor_reorder_task.validate_args(args)
    return anchor_reorder_task, args


def build_insert_runtime_args(cli_args):
    from . import insertion_detection as insertion_task

    shared_overrides = merge_config(
        SHARED_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
    )
    task_overrides = merge_config(
        INSERT_CHECK_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, INSERT_CHECK_RUNTIME_CONFIG.keys()),
    )
    args = insertion_task.build_insert_args(
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )
    insertion_task.validate_insert_args(args)
    return insertion_task, args


def add_delete_check_arguments(parser):
    parser.add_argument(
        '--clean_probability_keep_threshold',
        help='if the estimated no-deletion probability stays above this value, keep the input unchanged',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--simulate_random_deletion',
        help='simulate random frame deletion before detection for evaluation',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--missing_ratio',
        help='ratio of deleted frames relative to original frame count; current experiments mainly use 0.5 to 0.7',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--seed',
        help='random seed for deleted-frame generation',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--flow_size',
        help='max resized long side used by the Farneback gap-flow check',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--baseline_lower_fraction',
        help='fraction of lower-gap samples used when estimating robust local baselines',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--static_percentile',
        help='percentile used to mark near-static subgroups before baseline estimation',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--window_size_frames',
        help='local window length in frames for gap baseline estimation',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--subgroup_size_frames',
        help='subgroup length in frames inside each local window',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--window_stride_frames',
        help='stride in frames between local windows',
        default=argparse.SUPPRESS,
        type=int,
    )


def parse_extension_list(raw_extensions):
    extensions = []
    for item in (raw_extensions or '').split(','):
        item = item.strip().lower()
        if not item:
            continue
        if not item.startswith('.'):
            item = '.' + item
        extensions.append(item)
    return tuple(sorted(set(extensions)))


def add_shuffle_check_arguments(parser):
    parser.add_argument(
        '--clean_probability_keep_threshold',
        help='if the estimated no-shuffle probability stays above this value, classify as clean',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--simulate_shuffle',
        help='simulate frame shuffle before detection for evaluation',
        action='store_true',
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--shuffle_ratio',
        help='fraction of frames to shuffle during simulation; 1.0 means full shuffle',
        default=argparse.SUPPRESS,
        type=float,
    )
    parser.add_argument(
        '--feature_size',
        help='grayscale resize used for visual feature extraction',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--knn_neighbors',
        help='number of nearest neighbors for temporal coherence analysis',
        default=argparse.SUPPRESS,
        type=int,
    )
    parser.add_argument(
        '--seed',
        help='random seed for shuffle simulation',
        default=argparse.SUPPRESS,
        type=int,
    )


def discover_video_paths(input_dir, recursive, extensions, limit=None):
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f'Input video directory does not exist: {input_dir}')
    if not input_dir.is_dir():
        raise NotADirectoryError(f'Input video directory is not a directory: {input_dir}')

    pattern = '**/*' if recursive else '*'
    paths = [
        path for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in extensions
    ]
    paths = sorted(paths)
    if limit is not None:
        paths = paths[:limit]
    return paths


def make_batch_video_label(video_path, input_dir):
    relative = video_path.relative_to(input_dir)
    safe_parts = [part.replace(' ', '_') for part in relative.parts]
    filename = Path(safe_parts[-1])
    stem = filename.stem.replace('.', '_')
    suffix = filename.suffix.lower().lstrip('.')
    safe_parts[-1] = f'{stem}__{suffix}' if suffix else stem
    return '__'.join(safe_parts)


def build_batch_root(cli_args, strategy_config, default_name):
    raw_output_dir = getattr(cli_args, 'output_dir', None)
    base_output_dir = resolve_output_dir(raw_output_dir, default_name)
    return prepare_output_dir(base_output_dir, strategy_config)


def summarize_batch_rows(rows):
    completed = [row for row in rows if row['status'] == 'completed']
    failed = [row for row in rows if row['status'] != 'completed']

    def mean_of(key):
        if not completed:
            return None
        return float(sum(row[key] for row in completed) / len(completed))

    return {
        'num_videos_discovered': int(len(rows)),
        'num_completed': int(len(completed)),
        'num_failed': int(len(failed)),
        'heuristic_mean_exact_match_ratio': mean_of('heuristic_exact_match_ratio'),
        'heuristic_mean_pairwise_order_accuracy': mean_of('heuristic_pairwise_order_accuracy'),
        'oracle_mean_exact_match_ratio': mean_of('oracle_exact_match_ratio'),
        'oracle_mean_pairwise_order_accuracy': mean_of('oracle_pairwise_order_accuracy'),
        'heuristic_full_match_count': int(sum(1 for row in completed if row['heuristic_exact_match_ratio'] >= 0.999999)),
        'oracle_full_match_count': int(sum(1 for row in completed if row['oracle_exact_match_ratio'] >= 0.999999)),
        'oracle_reversal_only_count': int(
            sum(
                1 for row in completed
                if row['oracle_used_full_reversal'] and row['oracle_exact_match_ratio'] >= 0.999999
            )
        ),
        'mean_elapsed_sec': mean_of('elapsed_sec'),
    }


def save_batch_outputs(batch_root, batch_payload, batch_rows):
    summary_json_path = batch_root / 'batch_summary.json'
    summary_txt_path = batch_root / 'batch_summary.txt'
    summary_csv_path = batch_root / 'batch_video_metrics.csv'

    with open(summary_json_path, 'w', encoding='utf-8') as f:
        json.dump(batch_payload, f, indent=2, ensure_ascii=False)

    with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'video_index',
                'video_path',
                'video_label',
                'status',
                'num_frames',
                'num_pairs',
                'heuristic_exact_match_ratio',
                'heuristic_pairwise_order_accuracy',
                'oracle_exact_match_ratio',
                'oracle_pairwise_order_accuracy',
                'oracle_used_full_reversal',
                'elapsed_sec',
                'output_dir',
                'error',
            ],
        )
        writer.writeheader()
        writer.writerows(batch_rows)

    aggregate = batch_payload['aggregate']
    lines = [
        f"Input dir: {batch_payload['input_dir']}",
        f"Videos discovered: {aggregate['num_videos_discovered']}",
        f"Completed: {aggregate['num_completed']}",
        f"Failed: {aggregate['num_failed']}",
        f"Heuristic mean exact match ratio: {aggregate['heuristic_mean_exact_match_ratio']}",
        f"Heuristic mean pairwise order accuracy: {aggregate['heuristic_mean_pairwise_order_accuracy']}",
        f"Oracle mean exact match ratio: {aggregate['oracle_mean_exact_match_ratio']}",
        f"Oracle mean pairwise order accuracy: {aggregate['oracle_mean_pairwise_order_accuracy']}",
        f"Heuristic full match count: {aggregate['heuristic_full_match_count']}",
        f"Oracle full match count: {aggregate['oracle_full_match_count']}",
        f"Oracle reversal-only full match count: {aggregate['oracle_reversal_only_count']}",
        f"Mean elapsed sec: {aggregate['mean_elapsed_sec']}",
        f"Video metrics CSV: {summary_csv_path}",
    ]
    summary_txt_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def summarize_anchor_batch_rows(rows):
    completed = [row for row in rows if row['status'] == 'completed']
    failed = [row for row in rows if row['status'] != 'completed']

    def mean_of(key):
        if not completed:
            return None
        return float(sum(row[key] for row in completed) / len(completed))

    return {
        'num_videos_discovered': int(len(rows)),
        'num_completed': int(len(completed)),
        'num_failed': int(len(failed)),
        'mean_exact_match_ratio': mean_of('exact_match_ratio'),
        'mean_pairwise_order_accuracy': mean_of('pairwise_order_accuracy'),
        'full_match_count': int(sum(1 for row in completed if row['exact_match_ratio'] >= 0.999999)),
        'mean_elapsed_sec': mean_of('elapsed_sec'),
    }


def save_anchor_batch_outputs(batch_root, batch_payload, batch_rows):
    summary_json_path = batch_root / 'batch_summary.json'
    summary_txt_path = batch_root / 'batch_summary.txt'
    summary_csv_path = batch_root / 'batch_video_metrics.csv'

    with open(summary_json_path, 'w', encoding='utf-8') as f:
        json.dump(batch_payload, f, indent=2, ensure_ascii=False)

    with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'video_index',
                'video_path',
                'video_label',
                'status',
                'num_frames',
                'exact_match_ratio',
                'pairwise_order_accuracy',
                'mean_absolute_rank_error',
                'max_absolute_rank_error',
                'elapsed_sec',
                'output_dir',
                'error',
            ],
        )
        writer.writeheader()
        writer.writerows(batch_rows)

    aggregate = batch_payload['aggregate']
    lines = [
        f"Input dir: {batch_payload['input_dir']}",
        f"Videos discovered: {aggregate['num_videos_discovered']}",
        f"Completed: {aggregate['num_completed']}",
        f"Failed: {aggregate['num_failed']}",
        f"Mean exact match ratio: {aggregate['mean_exact_match_ratio']}",
        f"Mean pairwise order accuracy: {aggregate['mean_pairwise_order_accuracy']}",
        f"Full match count: {aggregate['full_match_count']}",
        f"Mean elapsed sec: {aggregate['mean_elapsed_sec']}",
        f"Video metrics CSV: {summary_csv_path}",
    ]
    summary_txt_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_reorder(cli_args):
    reorder_task, args = build_reorder_runtime_args(cli_args)
    print_effective_runtime('reorder', args, REORDER_RUNTIME_CONFIG.keys())
    reorder_task.run_test(args)


def run_anchor_reorder(cli_args):
    anchor_reorder_task, args = build_anchor_reorder_runtime_args(cli_args)
    print_effective_runtime('anchor-reorder', args, ANCHOR_REORDER_RUNTIME_CONFIG.keys())
    anchor_reorder_task.run_reordering_test(args)


def run_insert_check(cli_args):
    insertion_task, args = build_insert_runtime_args(cli_args)
    print_effective_runtime('insert-check', args, INSERT_CHECK_RUNTIME_CONFIG.keys())
    insertion_task.run_insert_mode(args)


def run_batch_reorder(cli_args):
    reorder_task, base_args = build_reorder_runtime_args(cli_args)
    batch_config = merge_config(
        BATCH_REORDER_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, BATCH_REORDER_RUNTIME_CONFIG.keys()),
    )
    extensions = parse_extension_list(batch_config['extensions'])
    video_paths = discover_video_paths(
        input_dir=batch_config['input_dir'],
        recursive=bool(batch_config['recursive']),
        extensions=extensions,
        limit=batch_config['limit'],
    )
    if not video_paths:
        raise FileNotFoundError(
            f'No videos found in {batch_config["input_dir"]} with extensions {extensions}.'
        )

    strategy_config = reorder_task.build_strategy_config(base_args)
    batch_root = build_batch_root(
        cli_args,
        strategy_config,
        f'batch_full_shuffle_no_anchor_{Path(batch_config["input_dir"]).name}',
    )
    videos_root = batch_root / 'videos'
    videos_root.mkdir(parents=True, exist_ok=True)

    print(f'[batch-reorder] input_dir={batch_config["input_dir"]}')
    print(f'[batch-reorder] discovered_videos={len(video_paths)} | device={base_args.device}')
    print(f'[batch-reorder] batch_output_root={batch_root}')

    model, device = reorder_task.load_model(base_args)
    batch_rows = []

    for video_index, video_path in enumerate(video_paths, start=1):
        per_video_args = copy.deepcopy(base_args)
        per_video_args.input_video = str(video_path)
        video_label = make_batch_video_label(video_path, Path(batch_config['input_dir']))
        per_video_output_dir = videos_root / video_label

        print(f'[batch-reorder] ({video_index}/{len(video_paths)}) {video_path}')
        row = {
            'video_index': int(video_index),
            'video_path': str(video_path),
            'video_label': video_label,
            'status': 'failed',
            'num_frames': None,
            'num_pairs': None,
            'heuristic_exact_match_ratio': None,
            'heuristic_pairwise_order_accuracy': None,
            'oracle_exact_match_ratio': None,
            'oracle_pairwise_order_accuracy': None,
            'oracle_used_full_reversal': None,
            'elapsed_sec': None,
            'output_dir': str(per_video_output_dir),
            'error': '',
        }
        try:
            result = reorder_task.run_test(
                per_video_args,
                model=model,
                device=device,
                output_dir_override=per_video_output_dir,
            )
            payload = result['summary_payload']['summary']
            row.update({
                'status': 'completed',
                'num_frames': int(payload['num_frames']),
                'num_pairs': int(payload['num_pairs']),
                'heuristic_exact_match_ratio': float(payload['heuristic_orientation']['exact_match_ratio']),
                'heuristic_pairwise_order_accuracy': float(payload['heuristic_orientation']['pairwise_order_accuracy']),
                'oracle_exact_match_ratio': float(payload['oracle_best_orientation']['exact_match_ratio']),
                'oracle_pairwise_order_accuracy': float(payload['oracle_best_orientation']['pairwise_order_accuracy']),
                'oracle_used_full_reversal': bool(payload['oracle_used_full_reversal']),
                'elapsed_sec': float(payload['elapsed_sec']),
                'output_dir': str(result['output_dir']),
            })
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            print(f'[batch-reorder] failed: {video_path} | {row["error"]}')
        batch_rows.append(row)

    batch_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'input_dir': str(batch_config['input_dir']),
        'batch_output_root': str(batch_root),
        'extensions': list(extensions),
        'recursive': bool(batch_config['recursive']),
        'limit': batch_config['limit'],
        'runtime': {
            'cfg': base_args.cfg,
            'path': getattr(base_args, 'path', None),
            'url': getattr(base_args, 'url', None),
            'device_requested': base_args.device,
            'device_used': str(device),
            'pair_mode': base_args.pair_mode,
            'visual_knn_neighbors': int(base_args.visual_knn_neighbors),
            'visual_feature_size': int(base_args.visual_feature_size),
            'adjacency_uncertainty_weight': float(base_args.adjacency_uncertainty_weight),
            'two_opt_passes': int(base_args.two_opt_passes),
            'max_frames': base_args.max_frames,
            'seed': int(base_args.seed),
        },
        'aggregate': summarize_batch_rows(batch_rows),
        'videos': batch_rows,
    }
    save_batch_outputs(batch_root, batch_payload, batch_rows)
    print(f'[batch-reorder] summary_json={batch_root / "batch_summary.json"}')
    print(f'[batch-reorder] summary_csv={batch_root / "batch_video_metrics.csv"}')


def run_batch_anchor_reorder(cli_args):
    anchor_reorder_task, base_args = build_anchor_reorder_runtime_args(cli_args)
    batch_config = merge_config(
        BATCH_REORDER_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, BATCH_REORDER_RUNTIME_CONFIG.keys()),
    )
    extensions = parse_extension_list(batch_config['extensions'])
    video_paths = discover_video_paths(
        input_dir=batch_config['input_dir'],
        recursive=bool(batch_config['recursive']),
        extensions=extensions,
        limit=batch_config['limit'],
    )
    if not video_paths:
        raise FileNotFoundError(
            f'No videos found in {batch_config["input_dir"]} with extensions {extensions}.'
        )

    strategy_config = anchor_reorder_task.build_strategy_config(base_args)
    batch_root = build_batch_root(
        cli_args,
        strategy_config,
        f'batch_first_anchor_reorder_{Path(batch_config["input_dir"]).name}',
    )
    videos_root = batch_root / 'videos'
    videos_root.mkdir(parents=True, exist_ok=True)

    print(f'[batch-anchor-reorder] input_dir={batch_config["input_dir"]}')
    print(f'[batch-anchor-reorder] discovered_videos={len(video_paths)} | device={base_args.device}')
    print(f'[batch-anchor-reorder] batch_output_root={batch_root}')

    model, device = anchor_reorder_task.load_model(base_args)
    batch_rows = []

    for video_index, video_path in enumerate(video_paths, start=1):
        per_video_args = copy.deepcopy(base_args)
        per_video_args.input_video = str(video_path)
        video_label = make_batch_video_label(video_path, Path(batch_config['input_dir']))
        per_video_output_dir = videos_root / video_label

        print(f'[batch-anchor-reorder] ({video_index}/{len(video_paths)}) {video_path}')
        row = {
            'video_index': int(video_index),
            'video_path': str(video_path),
            'video_label': video_label,
            'status': 'failed',
            'num_frames': None,
            'exact_match_ratio': None,
            'pairwise_order_accuracy': None,
            'mean_absolute_rank_error': None,
            'max_absolute_rank_error': None,
            'elapsed_sec': None,
            'output_dir': str(per_video_output_dir),
            'error': '',
        }
        try:
            result = anchor_reorder_task.run_reordering_test(
                per_video_args,
                model=model,
                device=device,
                output_dir_override=per_video_output_dir,
            )
            payload = result['summary_payload']['summary']
            row.update({
                'status': 'completed',
                'num_frames': int(payload['num_frames']),
                'exact_match_ratio': float(payload['exact_match_ratio']),
                'pairwise_order_accuracy': float(payload['pairwise_order_accuracy']),
                'mean_absolute_rank_error': float(payload['mean_absolute_rank_error']),
                'max_absolute_rank_error': int(payload['max_absolute_rank_error']),
                'elapsed_sec': float(payload['elapsed_sec']),
                'output_dir': str(result['output_dir']),
            })
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            print(f'[batch-anchor-reorder] failed: {video_path} | {row["error"]}')
        batch_rows.append(row)

    batch_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'input_dir': str(batch_config['input_dir']),
        'batch_output_root': str(batch_root),
        'extensions': list(extensions),
        'recursive': bool(batch_config['recursive']),
        'limit': batch_config['limit'],
        'runtime': {
            'cfg': base_args.cfg,
            'path': getattr(base_args, 'path', None),
            'url': getattr(base_args, 'url', None),
            'device_requested': base_args.device,
            'device_used': str(device),
            'sort_mode': base_args.sort_mode,
            'segment_length': int(base_args.segment_length),
            'segment_anchor_backtrack': int(base_args.segment_anchor_backtrack),
            'segment_pool_lookahead': int(base_args.segment_pool_lookahead),
            'max_frames': base_args.max_frames,
            'seed': int(base_args.seed),
        },
        'aggregate': summarize_anchor_batch_rows(batch_rows),
        'videos': batch_rows,
    }
    save_anchor_batch_outputs(batch_root, batch_payload, batch_rows)
    print(f'[batch-anchor-reorder] summary_json={batch_root / "batch_summary.json"}')
    print(f'[batch-anchor-reorder] summary_csv={batch_root / "batch_video_metrics.csv"}')


def run_shuffle_check(cli_args):
    from . import reorder_detection as shuffle_detection

    shared_overrides = merge_config(
        SHARED_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
    )
    task_overrides = merge_config(
        SHUFFLE_CHECK_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHUFFLE_CHECK_RUNTIME_CONFIG.keys()),
    )
    args = shuffle_detection.build_shuffle_check_args(
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )
    shuffle_detection.validate_shuffle_check_args(args)
    print_effective_runtime('shuffle-check', args, SHUFFLE_CHECK_RUNTIME_CONFIG.keys())
    shuffle_detection.run_shuffle_check(args)


def run_delete_check(cli_args):
    from . import deletion_detection as deletion_task

    shared_overrides = merge_config(
        SHARED_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, SHARED_ARG_KEYS),
    )
    task_overrides = merge_config(
        DELETE_CHECK_RUNTIME_CONFIG,
        namespace_to_overrides(cli_args, DELETE_CHECK_RUNTIME_CONFIG.keys()),
    )
    args = deletion_task.build_delete_args(
        shared_overrides=shared_overrides,
        task_overrides=task_overrides,
    )
    deletion_task.validate_delete_args(args)
    print_effective_runtime('delete-check', args, DELETE_CHECK_RUNTIME_CONFIG.keys())
    deletion_task.run_delete_mode(args)


def build_parser():
    parser = argparse.ArgumentParser(
        description='SEA-RAFT unified entrypoint for frame reordering, insertion check, and deletion check.',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    reorder_parser = subparsers.add_parser('reorder', help='fully shuffled frame reordering')
    add_shared_runtime_arguments(reorder_parser)
    add_reorder_arguments(reorder_parser)
    reorder_parser.set_defaults(handler=run_reorder)

    anchor_reorder_parser = subparsers.add_parser(
        'anchor-reorder',
        help='first-frame-anchor shuffled frame reordering',
    )
    add_shared_runtime_arguments(anchor_reorder_parser)
    add_anchor_reorder_arguments(anchor_reorder_parser)
    anchor_reorder_parser.set_defaults(handler=run_anchor_reorder)

    batch_reorder_parser = subparsers.add_parser(
        'batch-reorder',
        help='batch full-shuffle frame reordering over a directory of videos',
    )
    add_shared_runtime_arguments(batch_reorder_parser)
    add_reorder_arguments(batch_reorder_parser)
    add_batch_reorder_arguments(batch_reorder_parser)
    batch_reorder_parser.set_defaults(handler=run_batch_reorder)

    batch_anchor_reorder_parser = subparsers.add_parser(
        'batch-anchor-reorder',
        help='batch first-frame-anchor frame reordering over a directory of videos',
    )
    add_shared_runtime_arguments(batch_anchor_reorder_parser)
    add_anchor_reorder_arguments(batch_anchor_reorder_parser)
    add_batch_reorder_arguments(batch_anchor_reorder_parser)
    batch_anchor_reorder_parser.set_defaults(handler=run_batch_anchor_reorder)

    insert_parser = subparsers.add_parser('insert-check', help='random inserted-frame detection')
    add_shared_runtime_arguments(insert_parser)
    add_insert_check_arguments(insert_parser)
    insert_parser.set_defaults(handler=run_insert_check)

    delete_parser = subparsers.add_parser('delete-check', help='frame-deletion detection')
    add_shared_runtime_arguments(delete_parser)
    add_delete_check_arguments(delete_parser)
    delete_parser.set_defaults(handler=run_delete_check)

    shuffle_check_parser = subparsers.add_parser(
        'shuffle-check',
        help='detect whether a video has been subjected to frame shuffle attack',
    )
    add_shared_runtime_arguments(shuffle_check_parser)
    add_shuffle_check_arguments(shuffle_check_parser)
    shuffle_check_parser.set_defaults(handler=run_shuffle_check)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == '__main__':
    main()
