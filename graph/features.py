import torch

def compute_edge_features(edge_index, bboxes, velocities):
    """
    Computes initial edge features for the spatial graph.
    
    Args:
        edge_index: Tensor of shape (2, E) where edge_index[0] is source, edge_index[1] is target
        bboxes: Tensor of shape (N, 4) in xyxy format
        velocities: Tensor of shape (N, 2) in (vx, vy) format
    Returns:
        edge_attr: Tensor of shape (E, feature_dim)
    """
    if edge_index.shape[1] == 0:
        # Return empty feature tensor with correct dimension (e.g., 4: dx, dy, dvx, dvy)
        return torch.zeros((0, 4), dtype=torch.float32, device=bboxes.device)
        
    src, dst = edge_index[0], edge_index[1]
    
    # Calculate geometric centers
    cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
    cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
    
    # Relative distance features
    # How far is dst from src
    dx = cx[dst] - cx[src]
    dy = cy[dst] - cy[src]
    
    # Relative velocity features
    dvx = velocities[dst, 0] - velocities[src, 0]
    dvy = velocities[dst, 1] - velocities[src, 1]
    
    # We can also add euclidean distance / euclidean relative speed
    # dist = torch.sqrt(dx**2 + dy**2 + 1e-6)
    # rel_speed = torch.sqrt(dvx**2 + dvy**2 + 1e-6)
    
    # Combine into edge feature vector. 
    # Shape: [E, 4]
    edge_attr = torch.stack([dx, dy, dvx, dvy], dim=1)
    
    return edge_attr


# ============================================================================
# Classical CV Enhanced Features (modular additions)
# ============================================================================

def compute_enhanced_edge_features(edge_index, bboxes, velocities,
                                   trajectory_features=None,
                                   proximity_threshold=200.0):
    """
    Computes ADDITIONAL edge features derived from classical CV analysis.
    These are returned separately and can be concatenated to the original
    edge features by the caller if desired.

    New edge features per edge (src -> dst):
        [distance, relative_velocity, approach_indicator, risk_score, turning_angle_diff]

    Args:
        edge_index: Tensor of shape (2, E).
        bboxes: Tensor of shape (N, 4) in xyxy format.
        velocities: Tensor of shape (N, 2) in (vx, vy).
        trajectory_features: dict mapping track index -> trajectory feature dict
                             (from TrajectoryAnalyzer). Optional.
        proximity_threshold: float, distance threshold for risk scoring.

    Returns:
        enhanced_edge_attr: Tensor of shape (E, 5) with the new CV features.
    """
    try:
        from vision.proximity import euclidean_distance, interaction_risk, compute_relative_velocity
    except ImportError:
        pass

    E = edge_index.shape[1]
    device = bboxes.device

    if E == 0:
        return torch.zeros((0, 5), dtype=torch.float32, device=device)

    try:
        src, dst = edge_index[0], edge_index[1]

        # Centers
        cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
        cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0

        distances = []
        rel_velocities = []
        approach_indicators = []
        risk_scores = []
        turning_diffs = []

        for k in range(E):
            i = src[k].item()
            j = dst[k].item()

            try:
                # 1. Euclidean distance
                p1 = (cx[i].item(), cy[i].item())
                p2 = (cx[j].item(), cy[j].item())
                dist = euclidean_distance(p1, p2)
                distances.append(dist)

                # 2. Relative velocity magnitude
                v1 = (velocities[i, 0].item(), velocities[i, 1].item())
                v2 = (velocities[j, 0].item(), velocities[j, 1].item())
                rel_vel = compute_relative_velocity(v1, v2)
                rel_velocities.append(rel_vel)

                # 3. Approach indicator (dot product of relative position 
                #    and relative velocity — positive = closing in)
                dx_val = p2[0] - p1[0]
                dy_val = p2[1] - p1[1]
                dvx_val = v2[0] - v1[0]
                dvy_val = v2[1] - v1[1]
                # If relative velocity points toward relative position, they are separating
                # If it points away, they are approaching
                approach = -(dx_val * dvx_val + dy_val * dvy_val) / max(dist, 1e-6)
                approach_indicators.append(approach)

                # 4. Interaction risk
                risk_info = interaction_risk(p1, p2, threshold=proximity_threshold)
                risk_scores.append(risk_info["risk_score"])

                # 5. Turning angle difference (if trajectory features available)
                turn_diff = 0.0
                if trajectory_features is not None:
                    ti = trajectory_features.get(i, {})
                    tj = trajectory_features.get(j, {})
                    dir_i = ti.get("motion_direction", 0.0)
                    dir_j = tj.get("motion_direction", 0.0)
                    turn_diff = abs(dir_i - dir_j)
                turning_diffs.append(turn_diff)

            except Exception:
                distances.append(0.0)
                rel_velocities.append(0.0)
                approach_indicators.append(0.0)
                risk_scores.append(0.0)
                turning_diffs.append(0.0)

        enhanced_edge_attr = torch.tensor(
            list(zip(distances, rel_velocities, approach_indicators,
                     risk_scores, turning_diffs)),
            dtype=torch.float32, device=device
        )

        return enhanced_edge_attr

    except Exception:
        return torch.zeros((E, 5), dtype=torch.float32, device=device)


def compute_cv_node_features(track_indices, trajectory_features=None,
                             optical_flow_features=None):
    """
    Computes ADDITIONAL node features derived from classical CV analysis.
    These are returned separately and can be concatenated to the original
    node features by the caller if desired.

    New node features per person:
        [speed, acceleration_mag, motion_direction, optical_flow_magnitude, curvature]

    Args:
        track_indices: list of int, node indices (0..N-1) in the current frame.
        trajectory_features: dict mapping node index -> trajectory feature dict.
        optical_flow_features: list of dicts, one per node, from optical flow module.

    Returns:
        cv_node_feats: Tensor of shape (N, 5) with the new CV features.
    """
    N = len(track_indices)
    if N == 0:
        return torch.zeros((0, 5), dtype=torch.float32)

    try:
        feats = []
        for idx, node_idx in enumerate(track_indices):
            try:
                # Trajectory features
                speed = 0.0
                acc_mag = 0.0
                direction = 0.0
                curvature = 0.0
                if trajectory_features is not None:
                    tf = trajectory_features.get(node_idx, {})
                    speed = tf.get("speed", 0.0)
                    acc_mag = tf.get("acceleration_mag", 0.0)
                    direction = tf.get("motion_direction", 0.0)
                    curvature = tf.get("curvature", 0.0)

                # Optical flow features
                flow_mag = 0.0
                if optical_flow_features is not None and idx < len(optical_flow_features):
                    of = optical_flow_features[idx]
                    flow_mag = of.get("avg_magnitude", 0.0)

                feats.append([speed, acc_mag, direction, flow_mag, curvature])

            except Exception:
                feats.append([0.0, 0.0, 0.0, 0.0, 0.0])

        return torch.tensor(feats, dtype=torch.float32)

    except Exception:
        return torch.zeros((N, 5), dtype=torch.float32)
