import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .flow_consistency import calc_flow, frame_to_tensor, summarize_flow


def _resolve_solver_device(device):
    if device is None:
        return None
    try:
        resolved = torch.device(device)
    except Exception:
        return None
    if resolved.type == 'cuda' and torch.cuda.is_available():
        return resolved
    return None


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
    if len(records) <= 1:
        shuffled = records.copy()
        for shuffled_pos, record in enumerate(shuffled):
            record['shuffled_pos'] = shuffled_pos
        return shuffled

    rng = random.Random(seed)
    first = records[0]
    tail = records[1:].copy()
    rng.shuffle(tail)
    shuffled = [first] + tail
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
    frame_idx = record_b.get('original_idx')
    if frame_idx is None:
        frame_idx = record_b.get('input_pos', record_b.get('attack_idx', 0))
    metrics, _, _ = summarize_flow(flow, info, args, frame_idx, fps)
    return metrics


def build_visual_features(observed_records, feature_size, solver_device=None):
    if solver_device is not None:
        frames = np.stack([record['frame_bgr'] for record in observed_records], axis=0)
        frame_tensor = torch.from_numpy(frames).to(device=solver_device, dtype=torch.float32)
        gray = (
            frame_tensor[..., 0] * 0.114
            + frame_tensor[..., 1] * 0.587
            + frame_tensor[..., 2] * 0.299
        ).unsqueeze(1)
        small = F.interpolate(gray, size=(feature_size, feature_size), mode='area')
        vectors = small.flatten(1)
        vectors = (vectors - vectors.mean(dim=1, keepdim=True)) / (
            vectors.std(dim=1, keepdim=True, unbiased=False) + 1e-6
        )
        return vectors

    features = []
    for record in observed_records:
        gray = cv2.cvtColor(record['frame_bgr'], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (feature_size, feature_size), interpolation=cv2.INTER_AREA)
        vector = small.astype(np.float32).reshape(-1)
        vector = (vector - vector.mean()) / (vector.std() + 1e-6)
        features.append(vector)
    return np.stack(features, axis=0)


def compute_feature_distance_matrix(features):
    if torch.is_tensor(features):
        squared_norm = torch.sum(features * features, dim=1, keepdim=True)
        distance_matrix = squared_norm + squared_norm.transpose(0, 1) - 2.0 * torch.matmul(features, features.transpose(0, 1))
        distance_matrix = torch.clamp(distance_matrix, min=0.0)
        distance_matrix.fill_diagonal_(float('inf'))
        return distance_matrix.to(dtype=torch.float32)

    squared_norm = np.sum(features * features, axis=1, keepdims=True)
    distance_matrix = squared_norm + squared_norm.T - 2.0 * np.matmul(features, features.T)
    distance_matrix = np.maximum(distance_matrix, 0.0)
    np.fill_diagonal(distance_matrix, np.inf)
    return distance_matrix.astype(np.float32)


def build_knn_indices(distance_matrix, knn_neighbors):
    num_frames = distance_matrix.shape[0]
    k = min(max(int(knn_neighbors), 1), max(num_frames - 1, 1))
    knn_indices = []
    for i in range(num_frames):
        if torch.is_tensor(distance_matrix):
            nearest = torch.topk(distance_matrix[i], k, largest=False).indices.detach().cpu().tolist()
            knn_indices.append([int(j) for j in nearest if i != j])
        else:
            nearest = np.argsort(distance_matrix[i])[:k]
            knn_indices.append([int(j) for j in nearest.tolist() if i != j])
    return knn_indices, k


def build_mutual_knn_adjacency(knn_indices):
    adjacency = [set() for _ in range(len(knn_indices))]
    for i, neighbors in enumerate(knn_indices):
        for j in neighbors:
            if i in knn_indices[j]:
                adjacency[i].add(j)
                adjacency[j].add(i)
    return adjacency


def compute_connected_component_sizes(adjacency):
    num_nodes = len(adjacency)
    visited = [False] * num_nodes
    component_sizes = [0] * num_nodes

    for start in range(num_nodes):
        if visited[start]:
            continue
        stack = [start]
        component = []
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        size = len(component)
        for node in component:
            component_sizes[node] = size
    return component_sizes


def compute_graph_outlier_rows(observed_records, feature_size=32, knn_neighbors=3):
    features = build_visual_features(observed_records, feature_size)
    distance_matrix = compute_feature_distance_matrix(features)
    knn_indices, effective_k = build_knn_indices(distance_matrix, knn_neighbors)
    mutual_adjacency = build_mutual_knn_adjacency(knn_indices)
    component_sizes = compute_connected_component_sizes(mutual_adjacency)

    rows = []
    for i, record in enumerate(observed_records):
        neighbor_indices = knn_indices[i]
        neighbor_distances = [float(distance_matrix[i, j]) for j in neighbor_indices]
        input_pos = int(record.get('input_pos', i))
        temporal_spans = [
            abs(input_pos - int(observed_records[j].get('input_pos', j)))
            for j in neighbor_indices
        ]

        rows.append({
            'node_idx': int(i),
            'record_uid': record['record_uid'],
            'input_pos': input_pos,
            'nn1_distance': float(neighbor_distances[0]) if neighbor_distances else 0.0,
            'knn_mean_distance': float(np.mean(neighbor_distances)) if neighbor_distances else 0.0,
            'knn_median_distance': float(np.median(neighbor_distances)) if neighbor_distances else 0.0,
            'knn_max_distance': float(np.max(neighbor_distances)) if neighbor_distances else 0.0,
            'reciprocal_knn_count': int(len(mutual_adjacency[i])),
            'mutual_component_size': int(component_sizes[i]),
            'neighbor_temporal_span_mean': float(np.mean(temporal_spans)) if temporal_spans else 0.0,
            'neighbor_temporal_span_median': float(np.median(temporal_spans)) if temporal_spans else 0.0,
            'neighbor_temporal_span_max': float(np.max(temporal_spans)) if temporal_spans else 0.0,
        })

    return {
        'feature_size': int(feature_size),
        'knn_neighbors': int(effective_k),
        'distance_matrix': distance_matrix,
        'knn_indices': knn_indices,
        'mutual_adjacency': mutual_adjacency,
        'rows': rows,
    }


def build_mst_pairs(distance_matrix):
    if torch.is_tensor(distance_matrix):
        distance_matrix = distance_matrix.detach().cpu().numpy()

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


def select_pair_indices(observed_records, pair_mode, visual_knn_neighbors, visual_feature_size, solver_device=None):
    num_frames = len(observed_records)
    if pair_mode == 'all_pairs':
        return [(i, j) for i in range(num_frames) for j in range(i + 1, num_frames)]

    features = build_visual_features(observed_records, visual_feature_size, solver_device=solver_device)
    distance_matrix = compute_feature_distance_matrix(features)
    pairs = build_mst_pairs(distance_matrix)
    k = min(max(int(visual_knn_neighbors), 1), max(num_frames - 1, 1))

    for i in range(num_frames):
        if torch.is_tensor(distance_matrix):
            nearest = torch.topk(distance_matrix[i], k, largest=False).indices.detach().cpu().tolist()
        else:
            nearest = np.argsort(distance_matrix[i])[:k].tolist()
        for j in nearest:
            if i == j:
                continue
            pairs.add((min(i, j), max(i, j)))

    return sorted(pairs)


def compute_unordered_pair_rows(args, model, device, tensor_cache, observed_records, fps, pair_indices):
    pair_rows = []
    with torch.no_grad():
        for i, j in pair_indices:
            record_i = observed_records[i]
            record_j = observed_records[j]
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


def infer_pair_axis(pair_rows, solver_device=None):
    if solver_device is not None:
        vectors = torch.tensor(
            [[row['weighted_mean_dx'], row['weighted_mean_dy']] for row in pair_rows],
            dtype=torch.float32,
            device=solver_device,
        )
        if vectors.numel() == 0:
            return np.array([1.0, 0.0], dtype=np.float32)

        _, _, vh = torch.linalg.svd(vectors, full_matrices=False)
        axis = vh[0]
        norm = torch.linalg.vector_norm(axis)
        if float(norm.item()) <= 1e-8:
            return np.array([1.0, 0.0], dtype=np.float32)
        return (axis / norm).detach().cpu().numpy().astype(np.float32)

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


def attach_pair_scores(pair_rows, pair_axis, adjacency_uncertainty_weight, solver_device=None):
    if solver_device is not None and pair_rows:
        vectors = torch.tensor(
            [[row['weighted_mean_dx'], row['weighted_mean_dy']] for row in pair_rows],
            dtype=torch.float32,
            device=solver_device,
        )
        axis = torch.tensor(pair_axis, dtype=torch.float32, device=solver_device)
        magnitudes = torch.tensor(
            [max(float(row['weighted_mean_magnitude']), 0.0) for row in pair_rows],
            dtype=torch.float32,
            device=solver_device,
        )
        uncertainties = torch.tensor(
            [float(row['mean_uncertainty']) for row in pair_rows],
            dtype=torch.float32,
            device=solver_device,
        )
        progress = torch.matmul(vectors, axis)
        weights = torch.log1p(magnitudes) / (uncertainties + 1e-6)
        adjacency_costs = magnitudes + float(adjacency_uncertainty_weight) * uncertainties

        progress_list = progress.detach().cpu().tolist()
        weight_list = weights.detach().cpu().tolist()
        adjacency_list = adjacency_costs.detach().cpu().tolist()
        for idx, row in enumerate(pair_rows):
            row['pair_progress'] = float(progress_list[idx])
            row['pair_weight'] = float(weight_list[idx])
            row['adjacency_cost'] = float(adjacency_list[idx])
        return pair_rows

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


def solve_global_coordinates(pair_rows, num_frames, solver_device=None):
    if solver_device is not None:
        laplacian = torch.zeros((num_frames, num_frames), dtype=torch.float64, device=solver_device)
        rhs = torch.zeros(num_frames, dtype=torch.float64, device=solver_device)

        for row in pair_rows:
            i = int(row['i'])
            j = int(row['j'])
            weight = max(float(row['pair_weight']), 1e-6)
            progress = float(row['pair_progress'])

            laplacian[i, i] += weight
            laplacian[j, j] += weight
            laplacian[i, j] -= weight
            laplacian[j, i] -= weight

            rhs[i] -= weight * progress
            rhs[j] += weight * progress

        coordinates = torch.zeros(num_frames, dtype=torch.float64, device=solver_device)
        if num_frames > 1:
            reduced = laplacian[1:, 1:]
            reduced_rhs = rhs[1:].unsqueeze(1)
            try:
                solution = torch.linalg.lstsq(reduced, reduced_rhs).solution.squeeze(1)
            except RuntimeError:
                solution = torch.linalg.pinv(reduced) @ reduced_rhs
                solution = solution.squeeze(1)
            coordinates[1:] = solution

        coordinates = coordinates - coordinates.mean()
        return coordinates.to(dtype=torch.float32).detach().cpu().numpy()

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


def build_symmetric_cost_matrix(pair_rows, num_frames, solver_device=None):
    if solver_device is not None:
        matrix = torch.full((num_frames, num_frames), float('inf'), dtype=torch.float32, device=solver_device)
        matrix.fill_diagonal_(0.0)
        for row in pair_rows:
            i = int(row['i'])
            j = int(row['j'])
            cost = float(row['adjacency_cost'])
            matrix[i, j] = cost
            matrix[j, i] = cost
        return matrix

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
            'chosen_start_frame_input_pos': int(last),
            'chosen_start_mean_cost': last_score,
            'rejected_start_frame_input_pos': int(first),
            'rejected_start_mean_cost': first_score,
            'reversed': True,
        }

    return order, {
        'chosen_start_frame_input_pos': int(first),
        'chosen_start_mean_cost': first_score,
        'rejected_start_frame_input_pos': int(last),
        'rejected_start_mean_cost': last_score,
        'reversed': False,
    }


def records_from_order(observed_records, order):
    return [observed_records[idx] for idx in order]


def build_order_report_rows(observed_records, recovered_records, coordinate_map, input_position_field='input_pos'):
    input_positions = {}
    for idx, record in enumerate(observed_records):
        input_positions[record['record_uid']] = int(record.get(input_position_field, idx))

    rows = []
    for recovered_rank, record in enumerate(recovered_records):
        input_pos = input_positions[record['record_uid']]
        row = {
            'recovered_rank': int(recovered_rank),
            'original_idx': int(record['original_idx']),
            'input_pos': int(input_pos),
            'rank_error': int(recovered_rank - record['original_idx']),
            'abs_rank_error': int(abs(recovered_rank - record['original_idx'])),
            'global_coordinate': float(coordinate_map[record['record_uid']]),
        }
        rows.append(row)
    return rows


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


def recover_no_anchor_order(args, model, device, observed_records, fps, tensor_cache=None):
    if tensor_cache is None:
        tensor_cache = {}

    solver_device = _resolve_solver_device(device)
    num_frames = len(observed_records)
    pair_indices = select_pair_indices(
        observed_records,
        pair_mode=args.pair_mode,
        visual_knn_neighbors=args.visual_knn_neighbors,
        visual_feature_size=args.visual_feature_size,
        solver_device=solver_device,
    )
    pair_rows = compute_unordered_pair_rows(
        args,
        model,
        device,
        tensor_cache,
        observed_records,
        fps,
        pair_indices,
    )
    pair_axis = infer_pair_axis(pair_rows, solver_device=solver_device)
    pair_rows = attach_pair_scores(pair_rows, pair_axis, args.adjacency_uncertainty_weight, solver_device=solver_device)
    coordinates = solve_global_coordinates(pair_rows, num_frames, solver_device=solver_device)
    raw_order = list(np.argsort(coordinates))
    cost_matrix = build_symmetric_cost_matrix(pair_rows, num_frames, solver_device=solver_device)
    refined_order = two_opt_refine(raw_order, cost_matrix, max_passes=args.two_opt_passes)
    primary_order, orientation_meta = choose_orientation(refined_order, cost_matrix)
    primary_records = records_from_order(observed_records, primary_order)
    reverse_records = list(reversed(primary_records))
    coordinate_map = {
        observed_records[idx]['record_uid']: float(coordinates[idx])
        for idx in range(num_frames)
    }

    return {
        'pair_indices': pair_indices,
        'pair_rows': pair_rows,
        'pair_axis': pair_axis,
        'coordinates': coordinates,
        'coordinate_map': coordinate_map,
        'raw_order': raw_order,
        'refined_order': refined_order,
        'primary_order': primary_order,
        'primary_records': primary_records,
        'reverse_records': reverse_records,
        'orientation': orientation_meta,
        'cost_matrix': cost_matrix,
        'tensor_cache': tensor_cache,
        'solver_backend': 'gpu_torch' if solver_device is not None else 'cpu_numpy',
    }
