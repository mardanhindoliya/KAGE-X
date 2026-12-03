import torch
import numpy as np

def compute_edge_weights(bboxes, edge_index, self_loop_weight=1.0):
    """
    Computes heuristic initial edge weights based on spatial proximity.
    People closer together have higher interaction strength.
    
    Args:
        bboxes: Tensor [N, 4] in xyxy format
        edge_index: Tensor [2, E] graph edges
        self_loop_weight: default weight for self-interactions
    Returns:
        edge_weight: Tensor [E] of weights bounded [0, 1]
    """
    E = edge_index.shape[1]
    
    if E == 0:
        return torch.zeros(0, dtype=torch.float32, device=bboxes.device)
        
    weights = []
    
    # Calculate centers
    gx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
    gy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
    
    centers = torch.stack([gx, gy], dim=1)
    
    for k in range(E):
        i = edge_index[0, k]
        j = edge_index[1, k]
        
        if i == j:
            # Self-loop
            weights.append(self_loop_weight)
        else:
            # Distance based interaction strength
            # distance = ||center_i - center_j||
            dist = torch.norm(centers[i] - centers[j])
            
            # Convert distance to a weight (closer = higher weight)
            # using an exponential decay function e^(-alpha * d)
            # scaling roughly by an assumed max distance (e.g., 500 pixels)
            # This can be learned later or tuned.
            decay_factor = 0.005 
            weight = torch.exp(-decay_factor * dist)
            weights.append(weight.item())
            
    return torch.tensor(weights, dtype=torch.float32, device=bboxes.device)
