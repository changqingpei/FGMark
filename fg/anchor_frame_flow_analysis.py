import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent
CORE_DIR = ROOT_DIR / 'core'
if str(CORE_DIR) not in sys.path:
    sys.path.append(str(CORE_DIR))

from config.parser import parse_args
from raft import RAFT
from utils.flow_viz import flow_to_image
from utils.utils import load_ckpt

DEFAULT_TEST_OUTPUT_ROOT = Path('test_output_set')


def get_heatmap(info, args):
    raw_b = info[:, 2:]
    log_b = torch.zeros_like(raw_b)
    weight = info[:, :2].softmax(dim=1)
    log_b[:, 0] = torch.clamp(raw_b[:, 0], min=0, max=args.var_max)
    log_b[:, 1] = torch.clamp(raw_b[:, 1], min=args.var_min, max=0)
    heatmap = (log_b * weight).sum(dim=1, keepdim=True)
    return heatmap


def forward_flow(args, model, image1, image2):
    output = model(image1, image2, iters=args.iters, test_mode=True)
    return output['flow'][-1], output['info'][-1]


def calc_flow(args, model, image1, image2):
    img1 = F.interpolate(image1, scale_factor=2 ** args.scale, mode='bilinear', align_corners=False)
    img2 = F.interpolate(image2, scale_factor=2 ** args.scale, mode='bilinear', align_corners=False)
    flow, info = forward_flow(args, model, img1, img2)
    flow_down = F.interpolate(flow, scale_factor=0.5 ** args.scale, mode='bilinear', align_corners=False)
    flow_down = flow_down * (0.5 ** args.scale)
    info_down = F.interpolate(info, scale_factor=0.5 ** args.scale, mode='area')
    return flow_down, info_down


def get_segment_anchor_idx(frame_idx, args):
    if args.flow_strategy == 'first_anchor':
        return 0, 0

    segment_idx = (frame_idx - 1) // args.segment_length
    if segment_idx == 0:
        return 0, 0

    segment_start = segment_idx * args.segment_length + 1
    anchor_idx = max(0, segment_start - 1 - args.segment_anchor_backtrack)
    return anchor_idx, int(segment_idx)


def collect_anchor_indices(max_frame_idx, args):
    anchor_indices = {0}
    for frame_idx in range(1, max_frame_idx + 1):
        anchor_idx, _ = get_segment_anchor_idx(frame_idx, args)
        anchor_indices.add(anchor_idx)
    return anchor_indices


def build_strategy_config(args):
    if args.flow_strategy == 'first_anchor':
        description = (
            'Every analyzed frame is compared with the first video frame. '
            'This is simple and gives a global distance-to-start curve, but large frame gaps can make optical flow less reliable.'
        )
    else:
        description = (
            'Frames are split into short temporal segments. Each segment is compared with a nearby anchor frame, '
            'then local signed progress is accumulated into one global_progress score for ordering.'
        )

    return {
        'flow_strategy': args.flow_strategy,
        'description': description,
        'frame_stride': int(args.frame_stride),
        'segment_length': int(args.segment_length),
        'segment_anchor_backtrack': int(args.segment_anchor_backtrack),
        'progress_metric': 'global_progress',
        'local_progress_definition': (
            'Dot product between the confidence-weighted mean flow vector and the forward motion axis inferred from the first valid flow.'
        ),
        'sorting_hint': 'For frame ordering, prefer sorting by global_progress in ascending order.',
        'overwrite_policy': 'Existing result files are not overwritten; a timestamped run folder is created when the output directory is non-empty.',
    }


def resolve_output_dir(output_dir, default_name):
    if output_dir is None:
        return DEFAULT_TEST_OUTPUT_ROOT / default_name

    resolved = Path(output_dir)
    if resolved.is_absolute():
        return resolved

    root_name = DEFAULT_TEST_OUTPUT_ROOT.name
    if resolved.parts and resolved.parts[0] == root_name:
        return resolved

    return DEFAULT_TEST_OUTPUT_ROOT / resolved


def has_existing_outputs(output_dir):
    if not output_dir.exists():
        return False
    if any(output_dir.iterdir()):
        return True
    return False


def prepare_output_dir(base_output_dir, strategy_config):
    base_output_dir = Path(base_output_dir)
    if has_existing_outputs(base_output_dir):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = base_output_dir / 'runs' / f'{timestamp}_{strategy_config["flow_strategy"]}'
        run_dir.mkdir(parents=True, exist_ok=False)
        append_run_index(base_output_dir, run_dir, strategy_config)
        return run_dir

    base_output_dir.mkdir(parents=True, exist_ok=True)
    append_run_index(base_output_dir, base_output_dir, strategy_config)
    return base_output_dir


def append_run_index(base_output_dir, run_dir, strategy_config):
    base_output_dir.mkdir(parents=True, exist_ok=True)
    index_path = base_output_dir / 'run_index.csv'
    fieldnames = [
        'created_at',
        'run_dir',
        'flow_strategy',
        'segment_length',
        'segment_anchor_backtrack',
        'frame_stride',
    ]
    write_header = not index_path.exists()
    with open(index_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'run_dir': str(run_dir),
            'flow_strategy': strategy_config['flow_strategy'],
            'segment_length': strategy_config['segment_length'],
            'segment_anchor_backtrack': strategy_config['segment_anchor_backtrack'],
            'frame_stride': strategy_config['frame_stride'],
        })


def save_strategy_notes(output_dir, strategy_config):
    with open(output_dir / 'strategy.json', 'w', encoding='utf-8') as f:
        json.dump(strategy_config, f, indent=2, ensure_ascii=False)

    lines = [
        f"Flow strategy: {strategy_config['flow_strategy']}",
        f"Description: {strategy_config['description']}",
        f"Frame stride: {strategy_config['frame_stride']}",
        f"Segment length: {strategy_config['segment_length']}",
        f"Segment anchor backtrack: {strategy_config['segment_anchor_backtrack']}",
        f"Progress metric: {strategy_config['progress_metric']}",
        f"Sorting hint: {strategy_config['sorting_hint']}",
    ]
    (output_dir / 'strategy.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def frame_to_tensor(frame_bgr, device):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float()[None].to(device)
    return tensor, frame_rgb


def summarize_flow(flow, info, args, frame_idx, fps):
    flow_np = flow[0].detach().permute(1, 2, 0).cpu().numpy().astype(np.float32)
    dx = flow_np[:, :, 0]
    dy = flow_np[:, :, 1]
    magnitude = np.sqrt(np.square(dx) + np.square(dy))

    log_uncertainty = get_heatmap(info, args)[0, 0].detach().cpu().numpy().astype(np.float32)
    uncertainty = np.exp(log_uncertainty)
    confidence = np.exp(-log_uncertainty)
    confidence_sum = float(confidence.sum()) + 1e-8

    angles = np.degrees(np.arctan2(dy, dx))
    bins = np.linspace(-180.0, 180.0, 9)
    hist, _ = np.histogram(angles, bins=bins, weights=magnitude)
    weighted_hist, _ = np.histogram(angles, bins=bins, weights=magnitude * confidence)
    dominant_idx = int(hist.argmax())
    weighted_dominant_idx = int(weighted_hist.argmax())

    metrics = {
        'frame_idx': int(frame_idx),
        'timestamp_sec': float(frame_idx / fps),
        'mean_dx': float(dx.mean()),
        'mean_dy': float(dy.mean()),
        'mean_magnitude': float(magnitude.mean()),
        'median_magnitude': float(np.median(magnitude)),
        'p95_magnitude': float(np.percentile(magnitude, 95)),
        'max_magnitude': float(magnitude.max()),
        'weighted_mean_dx': float((dx * confidence).sum() / confidence_sum),
        'weighted_mean_dy': float((dy * confidence).sum() / confidence_sum),
        'weighted_mean_magnitude': float((magnitude * confidence).sum() / confidence_sum),
        'motion_ratio_gt_1px': float((magnitude > 1.0).mean()),
        'motion_ratio_gt_3px': float((magnitude > 3.0).mean()),
        'motion_ratio_gt_5px': float((magnitude > 5.0).mean()),
        'dominant_direction_deg': float((bins[dominant_idx] + bins[dominant_idx + 1]) / 2.0),
        'weighted_dominant_direction_deg': float((bins[weighted_dominant_idx] + bins[weighted_dominant_idx + 1]) / 2.0),
        'mean_log_uncertainty': float(log_uncertainty.mean()),
        'mean_uncertainty': float(uncertainty.mean()),
        'p95_uncertainty': float(np.percentile(uncertainty, 95)),
    }
    return metrics, flow_np, magnitude.astype(np.float32)


def ensure_progress_axis(row, progress_axis):
    if progress_axis is not None:
        return progress_axis

    vector = np.array([row['weighted_mean_dx'], row['weighted_mean_dy']], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return None
    return vector / norm


def attach_progress_fields(row, anchor_idx, segment_idx, anchor_global_progress, progress_axis):
    vector = np.array([row['weighted_mean_dx'], row['weighted_mean_dy']], dtype=np.float32)
    if progress_axis is None:
        local_signed_progress = float(np.linalg.norm(vector))
    else:
        local_signed_progress = float(np.dot(vector, progress_axis))

    row['anchor_frame_idx'] = int(anchor_idx)
    row['anchor_video_frame_num'] = int(anchor_idx + 1)
    row['segment_idx'] = int(segment_idx)
    row['local_signed_progress'] = local_signed_progress
    row['global_progress'] = float(anchor_global_progress + local_signed_progress)
    return row


def get_anchor_global_progress(anchor_idx, frame_global_progress):
    if anchor_idx == 0:
        return 0.0
    if anchor_idx in frame_global_progress:
        return frame_global_progress[anchor_idx]

    previous_frames = [idx for idx in frame_global_progress if idx < anchor_idx]
    if not previous_frames:
        return 0.0

    nearest_idx = max(previous_frames)
    return frame_global_progress[nearest_idx]


def empty_anchor_row(fps):
    return {
        'frame_idx': 0,
        'timestamp_sec': 0.0,
        'anchor_frame_idx': 0,
        'anchor_video_frame_num': 1,
        'segment_idx': 0,
        'local_signed_progress': 0.0,
        'global_progress': 0.0,
        'mean_dx': 0.0,
        'mean_dy': 0.0,
        'mean_magnitude': 0.0,
        'median_magnitude': 0.0,
        'p95_magnitude': 0.0,
        'max_magnitude': 0.0,
        'weighted_mean_dx': 0.0,
        'weighted_mean_dy': 0.0,
        'weighted_mean_magnitude': 0.0,
        'motion_ratio_gt_1px': 0.0,
        'motion_ratio_gt_3px': 0.0,
        'motion_ratio_gt_5px': 0.0,
        'dominant_direction_deg': 0.0,
        'weighted_dominant_direction_deg': 0.0,
        'mean_log_uncertainty': 0.0,
        'mean_uncertainty': 0.0,
        'p95_uncertainty': 0.0,
    }


def detect_periodicity(series):
    if len(series) < 8:
        return None

    centered = series - series.mean()
    if np.allclose(centered, 0):
        return None

    corr = np.correlate(centered, centered, mode='full')
    corr = corr[len(centered) - 1:]
    corr = corr / (corr[0] + 1e-8)
    if len(corr) <= 2:
        return None

    lag = int(np.argmax(corr[2:]) + 2)
    strength = float(corr[lag])
    if strength < 0.5:
        return None

    return {
        'lag_frames': lag,
        'strength': strength,
    }


def build_summary(rows):
    valid_rows = [row for row in rows if row['frame_idx'] > 0]
    if not valid_rows:
        return {
            'num_compared_frames': 0,
            'progress_metric': 'global_progress',
            'mean_global_progress': 0.0,
            'std_global_progress': 0.0,
            'max_global_progress': 0.0,
            'min_global_progress': 0.0,
            'mean_of_mean_magnitude': 0.0,
            'std_of_mean_magnitude': 0.0,
            'mean_of_weighted_mean_magnitude': 0.0,
            'mean_motion_ratio_gt_3px': 0.0,
            'max_mean_magnitude': 0.0,
            'min_mean_magnitude': 0.0,
            'peak_frame_idx': 0,
            'peak_timestamp_sec': 0.0,
            'lowest_frame_idx': 0,
            'lowest_timestamp_sec': 0.0,
            'trend_slope_per_frame': 0.0,
            'trend_corr_with_frame_idx': 0.0,
            'coefficient_of_variation': 0.0,
            'dominant_direction_consistency': 0.0,
            'pattern_label': 'not_enough_frames',
            'pattern_hint': 'No valid frame pair was analyzed.',
            'periodicity': None,
        }

    frame_idx = np.array([row['frame_idx'] for row in valid_rows], dtype=np.float32)
    mean_mag = np.array([row['mean_magnitude'] for row in valid_rows], dtype=np.float32)
    motion_ratio = np.array([row['motion_ratio_gt_3px'] for row in valid_rows], dtype=np.float32)
    weighted_mag = np.array([row['weighted_mean_magnitude'] for row in valid_rows], dtype=np.float32)
    directions = np.array([row['weighted_dominant_direction_deg'] for row in valid_rows], dtype=np.float32)
    progress_metric = 'global_progress' if all('global_progress' in row for row in valid_rows) else 'mean_magnitude'
    progress = np.array([row.get(progress_metric, row['mean_magnitude']) for row in valid_rows], dtype=np.float32)

    if len(valid_rows) > 1:
        slope = float(np.polyfit(frame_idx, progress, 1)[0])
        if np.allclose(progress, progress[0]):
            corr = 0.0
        else:
            corr = float(np.corrcoef(frame_idx, progress)[0, 1])
    else:
        slope = 0.0
        corr = 0.0

    coeff_var = float(progress.std() / (abs(progress.mean()) + 1e-8))
    periodicity = detect_periodicity(progress)

    if periodicity is not None:
        pattern_label = 'possible_periodic'
        pattern_hint = (
            f"{progress_metric} may repeat about every "
            f"{periodicity['lag_frames']} sampled frames."
        )
    elif corr >= 0.7 and slope > 0:
        pattern_label = 'increasing'
        pattern_hint = f'{progress_metric} grows roughly over time.'
    elif corr <= -0.7 and slope < 0:
        pattern_label = 'decreasing'
        pattern_hint = f'{progress_metric} shrinks roughly over time.'
    elif coeff_var <= 0.15:
        pattern_label = 'stable'
        pattern_hint = f'{progress_metric} stays relatively stable.'
    else:
        pattern_label = 'fluctuating'
        pattern_hint = f'{progress_metric} changes, but no simple monotonic pattern is dominant.'

    peak_row = max(valid_rows, key=lambda row: row.get(progress_metric, row['mean_magnitude']))
    low_row = min(valid_rows, key=lambda row: row.get(progress_metric, row['mean_magnitude']))
    direction_bins = np.linspace(-180.0, 180.0, 9)
    direction_hist, _ = np.histogram(directions, bins=direction_bins)

    summary = {
        'num_compared_frames': int(len(valid_rows)),
        'progress_metric': progress_metric,
        'mean_global_progress': float(progress.mean()),
        'std_global_progress': float(progress.std()),
        'max_global_progress': float(progress.max()),
        'min_global_progress': float(progress.min()),
        'mean_of_mean_magnitude': float(mean_mag.mean()),
        'std_of_mean_magnitude': float(mean_mag.std()),
        'mean_of_weighted_mean_magnitude': float(weighted_mag.mean()),
        'mean_motion_ratio_gt_3px': float(motion_ratio.mean()),
        'max_mean_magnitude': float(mean_mag.max()),
        'min_mean_magnitude': float(mean_mag.min()),
        'peak_frame_idx': int(peak_row['frame_idx']),
        'peak_timestamp_sec': float(peak_row['timestamp_sec']),
        'lowest_frame_idx': int(low_row['frame_idx']),
        'lowest_timestamp_sec': float(low_row['timestamp_sec']),
        'trend_slope_per_frame': slope,
        'trend_corr_with_frame_idx': corr,
        'coefficient_of_variation': coeff_var,
        'dominant_direction_consistency': float(direction_hist.max() / len(valid_rows)),
        'pattern_label': pattern_label,
        'pattern_hint': pattern_hint,
        'periodicity': periodicity,
    }
    return summary


def save_plot(rows, output_path):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    frame_idx = [row['frame_idx'] for row in rows]
    mean_mag = [row['mean_magnitude'] for row in rows]
    global_progress = [row.get('global_progress', row['mean_magnitude']) for row in rows]
    motion_ratio = [row['motion_ratio_gt_3px'] for row in rows]
    uncertainty = [row['mean_uncertainty'] for row in rows]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(frame_idx, mean_mag, color='tab:blue', label='local mean magnitude')
    axes[0].plot(frame_idx, global_progress, color='tab:orange', label='global progress')
    axes[0].set_ylabel('Flow / progress')
    axes[0].set_title('Local flow and accumulated global progress')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(frame_idx, motion_ratio, color='tab:red')
    axes[1].set_ylabel('Ratio > 3px')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(frame_idx, uncertainty, color='tab:green')
    axes[2].set_ylabel('Uncertainty')
    axes[2].set_xlabel('Frame index')
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def save_summary_text(summary, output_path, strategy_config=None):
    lines = [
        f"Flow strategy: {strategy_config['flow_strategy'] if strategy_config else 'unknown'}",
        f"Compared frames: {summary['num_compared_frames']}",
        f"Progress metric: {summary['progress_metric']}",
        f"Pattern label: {summary['pattern_label']}",
        f"Pattern hint: {summary['pattern_hint']}",
        f"Mean global progress: {summary['mean_global_progress']:.4f}",
        f"Std global progress: {summary['std_global_progress']:.4f}",
        f"Mean mean-magnitude: {summary['mean_of_mean_magnitude']:.4f}",
        f"Std mean-magnitude: {summary['std_of_mean_magnitude']:.4f}",
        f"Peak frame: {summary['peak_frame_idx']} at {summary['peak_timestamp_sec']:.4f}s",
        f"Lowest frame: {summary['lowest_frame_idx']} at {summary['lowest_timestamp_sec']:.4f}s",
        f"Trend slope per frame: {summary['trend_slope_per_frame']:.6f}",
        f"Trend correlation: {summary['trend_corr_with_frame_idx']:.6f}",
        f"Direction consistency: {summary['dominant_direction_consistency']:.4f}",
    ]

    periodicity = summary.get('periodicity')
    if periodicity is not None:
        lines.append(
            f"Possible periodicity: every {periodicity['lag_frames']} sampled frames "
            f"(strength={periodicity['strength']:.4f})"
        )

    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_model(args):
    if args.path is None and args.url is None:
        raise ValueError('Either --path or --url must be provided')

    if args.path is not None:
        model = RAFT(args)
        load_ckpt(model, args.path)
    else:
        model = RAFT.from_pretrained(args.url, args=args)

    requested_device = str(getattr(args, 'device', 'cpu'))
    if requested_device.startswith('cuda') and torch.cuda.is_available():
        device = torch.device(requested_device)
    else:
        device = torch.device('cpu')

    try:
        model = model.to(device)
    except RuntimeError as exc:
        if device.type != 'cuda':
            raise
        print(f'CUDA is not usable in this environment, falling back to CPU. Reason: {exc}')
        device = torch.device('cpu')
        model = model.to(device)

    model.eval()
    return model, device


def analyze_video(args, model, device):
    video_path = Path(args.input_video)
    base_output_dir = resolve_output_dir(args.output_dir, f'analysis_{video_path.stem}')
    strategy_config = build_strategy_config(args)
    output_dir = prepare_output_dir(base_output_dir, strategy_config)
    save_strategy_notes(output_dir, strategy_config)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video_path}')

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 1.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ret, anchor_frame_bgr = cap.read()
    if not ret:
        raise RuntimeError('Cannot read the first frame from the video.')

    cv2.imwrite(str(output_dir / 'anchor_frame.jpg'), anchor_frame_bgr)
    anchor_tensor, _ = frame_to_tensor(anchor_frame_bgr, device)
    anchor_tensors = {0: anchor_tensor}
    frame_global_progress = {0: 0.0}
    progress_axis = None

    max_frame_idx = args.max_frames if args.max_frames is not None else max(total_frames - 1, 0)
    anchor_indices = collect_anchor_indices(max_frame_idx, args)

    anchor_dir = output_dir / 'anchor_frames'
    anchor_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(anchor_dir / 'anchor_000000_video_frame_000001.jpg'), anchor_frame_bgr)

    vis_dir = output_dir / 'flow_vis'
    raw_dir = output_dir / 'raw_flow'
    if args.save_vis_stride > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_raw_flow_stride > 0:
        raw_dir.mkdir(parents=True, exist_ok=True)

    rows = [empty_anchor_row(fps)]
    fieldnames = list(rows[0].keys())

    with torch.no_grad():
        frame_idx = 1
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if args.max_frames is not None and frame_idx > args.max_frames:
                break

            current_tensor, _ = frame_to_tensor(frame_bgr, device)
            if frame_idx in anchor_indices and frame_idx not in anchor_tensors:
                anchor_tensors[frame_idx] = current_tensor
                cv2.imwrite(
                    str(anchor_dir / f'anchor_{frame_idx:06d}_video_frame_{frame_idx + 1:06d}.jpg'),
                    frame_bgr,
                )

            if frame_idx % args.frame_stride != 0:
                frame_idx += 1
                continue

            anchor_idx, segment_idx = get_segment_anchor_idx(frame_idx, args)
            if anchor_idx not in anchor_tensors:
                raise RuntimeError(
                    f'Anchor frame {anchor_idx} was not cached before analyzing frame {frame_idx}. '
                    f'Try --frame_stride 1 or reduce --segment_anchor_backtrack.'
                )

            flow, info = calc_flow(args, model, anchor_tensors[anchor_idx], current_tensor)
            row, flow_np, magnitude_np = summarize_flow(flow, info, args, frame_idx, fps)
            progress_axis = ensure_progress_axis(row, progress_axis)
            anchor_global_progress = get_anchor_global_progress(anchor_idx, frame_global_progress)
            row = attach_progress_fields(row, anchor_idx, segment_idx, anchor_global_progress, progress_axis)
            frame_global_progress[frame_idx] = row['global_progress']
            rows.append(row)

            if args.save_vis_stride > 0 and frame_idx % args.save_vis_stride == 0:
                flow_vis = flow_to_image(flow_np, convert_to_bgr=True)
                cv2.imwrite(str(vis_dir / f'flow_{frame_idx:06d}.jpg'), flow_vis)

            if args.save_raw_flow_stride > 0 and frame_idx % args.save_raw_flow_stride == 0:
                np.save(raw_dir / f'flow_{frame_idx:06d}.npy', flow_np)
                np.save(raw_dir / f'magnitude_{frame_idx:06d}.npy', magnitude_np)

            print(
                f'Processed frame {frame_idx}/{max(total_frames - 1, 1)} '
                f'| anchor={anchor_idx} '
                f'| mean_mag={row["mean_magnitude"]:.4f} '
                f'| global_progress={row["global_progress"]:.4f} '
                f'| ratio>3px={row["motion_ratio_gt_3px"]:.4f}',
                flush=True,
            )
            frame_idx += 1

    cap.release()

    summary = build_summary(rows)

    csv_path = output_dir / 'frame_metrics.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'video_path': str(video_path),
                'fps': fps,
                'total_frames': total_frames,
                'width': width,
                'height': height,
                'frame_stride': args.frame_stride,
                'strategy': strategy_config,
                'summary': summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    save_summary_text(summary, output_dir / 'summary.txt', strategy_config)
    plot_saved = save_plot(rows, output_dir / 'metric_curves.png')

    print(f'Anchor frame analysis saved to: {output_dir}')
    print(f'CSV metrics: {csv_path}')
    print(f'Summary: {output_dir / "summary.json"}')
    if plot_saved:
        print(f'Curve plot: {output_dir / "metric_curves.png"}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', help='experiment configure file name', default='./config/eval/spring-M.json', type=str)
    parser.add_argument('--path', help='checkpoint path', type=str, default='./models/Tartan-C-T-TSKH-spring540x960-M.pth')
    parser.add_argument('--url', help='checkpoint url', type=str, default=None)
    parser.add_argument('--device', help='inference device', type=str, default='cuda')
    parser.add_argument('--input_video', help='path to input video', required=True, type=str)
    parser.add_argument(
        '--output_dir',
        help='directory for analysis outputs; relative paths are stored under test_output_set/',
        default=None,
        type=str,
    )
    parser.add_argument(
        '--flow_strategy',
        help='optical-flow comparison strategy',
        choices=['first_anchor', 'segmented_anchor'],
        default='first_anchor',
        type=str,
    )
    parser.add_argument('--segment_length', help='frames per segment for segmented_anchor', default=12, type=int)
    parser.add_argument(
        '--segment_anchor_backtrack',
        help='use the frame this many frames before each segment start as the next anchor',
        default=1,
        type=int,
    )
    parser.add_argument('--frame_stride', help='sample every Nth frame', default=1, type=int)
    parser.add_argument('--max_frames', help='stop after this frame index', default=None, type=int)
    parser.add_argument('--save_vis_stride', help='save one flow visualization every N analyzed frames, 0 disables', default=0, type=int)
    parser.add_argument('--save_raw_flow_stride', help='save one raw flow array every N analyzed frames, 0 disables', default=0, type=int)
    args = parse_args(parser)

    if args.frame_stride <= 0:
        raise ValueError('--frame_stride must be >= 1')
    if args.save_vis_stride < 0:
        raise ValueError('--save_vis_stride must be >= 0')
    if args.save_raw_flow_stride < 0:
        raise ValueError('--save_raw_flow_stride must be >= 0')
    if args.segment_length <= 0:
        raise ValueError('--segment_length must be >= 1')
    if args.segment_anchor_backtrack < 0:
        raise ValueError('--segment_anchor_backtrack must be >= 0')

    model, device = load_model(args)
    analyze_video(args, model, device)


if __name__ == '__main__':
    main()
