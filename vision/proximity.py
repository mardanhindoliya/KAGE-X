"""
Proximity Risk Feature Module
==============================
Computes pairwise Euclidean distance and interaction risk between
person centers. Implements proximity-based risk scoring for edge
features in the spatio-temporal graph.

Part of the classical CV enhancement layer for Trishul.
"""

import numpy as np

# A synthetic homography matrix simulating a standard 45-degree CCTV
# looking down. This transforms perspective-distorted pixels into a
# "Bird's Eye View" ground plane to estimate true depth.
DEFAULT_CCTV_HOMOGRAPHY = np.array([
    [ 1.0,  0.0,    0.0],
    [ 0.0,  2.5,  -50.0],  # Stretch the Y-axis to simulate depth
    [ 0.0,  0.001,  1.0]
])

def project_to_ground_plane(pt, H_matrix=DEFAULT_CCTV_HOMOGRAPHY):
    """
    Projects a 2D pixel coordinate onto a simulated 3D ground plane.
    """
    if pt is None:
        return None
    try:
        x, y = pt
        vec = np.array([x, y, 1.0])
        mapped = np.dot(H_matrix, vec)
        if mapped[2] == 0:
            return pt
        return (mapped[0] / mapped[2], mapped[1] / mapped[2])
    except Exception:
        return pt


def euclidean_distance(p1, p2):
    """
    Computes the Euclidean distance between two 2D points from scratch.

    Args:
        p1: tuple/array (x1, y1).
        p2: tuple/array (x2, y2).

    Returns:
        float: Euclidean distance.
    """
    try:
        dx = float(p1[0]) - float(p2[0])
        dy = float(p1[1]) - float(p2[1])
        return float(np.sqrt(dx * dx + dy * dy))
    except Exception:
        return 0.0


def interaction_risk(person1_center, person2_center, threshold=100):
    """
    Computes an interaction risk score based on spatial proximity.

    The risk is defined as:
        risk = max(0, 1 - distance / threshold)

    When distance == 0, risk == 1.0 (maximum).
    When distance >= threshold, risk == 0.0 (no interaction).

    Args:
        person1_center: tuple (x, y) center of person 1.
        person2_center: tuple (x, y) center of person 2.
        threshold: float, distance beyond which risk is zero (pixels).

    Returns:
        dict with keys:
            "distance":  float, raw Euclidean distance.
            "risk_score": float, normalized risk in [0, 1].
    """
    default = {"distance": 0.0, "risk_score": 0.0}

    if person1_center is None or person2_center is None:
        return default
    try:
        proj_p1 = project_to_ground_plane(person1_center)
        proj_p2 = project_to_ground_plane(person2_center)

        dist = euclidean_distance(proj_p1, proj_p2)
        risk = max(0.0, 1.0 - dist / max(threshold, 1e-6))

        return {
            "distance": dist,
            "risk_score": risk
        }
    except Exception:
        return default


def compute_approach_rate(p1_prev, p1_curr, p2_prev, p2_curr):
    """
    Computes the approach rate between two persons — how fast the
    distance between them is decreasing. A negative value means they
    are moving apart, a positive value means they are getting closer.

    Args:
        p1_prev: tuple (x, y) person 1 previous center.
        p1_curr: tuple (x, y) person 1 current center.
        p2_prev: tuple (x, y) person 2 previous center.
        p2_curr: tuple (x, y) person 2 current center.

    Returns:
        float: approach rate (positive = closing in, negative = separating).
    """
    if any(p is None for p in (p1_prev, p1_curr, p2_prev, p2_curr)):
        return 0.0
    try:
        proj_p1_prev = project_to_ground_plane(p1_prev)
        proj_p1_curr = project_to_ground_plane(p1_curr)
        proj_p2_prev = project_to_ground_plane(p2_prev)
        proj_p2_curr = project_to_ground_plane(p2_curr)

        dist_prev = euclidean_distance(proj_p1_prev, proj_p2_prev)
        dist_curr = euclidean_distance(proj_p1_curr, proj_p2_curr)

        # Approach rate: positive when distance is shrinking
        return float(dist_prev - dist_curr)

    except Exception:
        return 0.0


def compute_pairwise_distances(centers):
    """
    Computes a full pairwise distance matrix for a set of person centers.

    Args:
        centers: list of (x, y) tuples, or np.ndarray of shape (N, 2).

    Returns:
        np.ndarray of shape (N, N), symmetric distance matrix.
    """
    try:
        pts = np.array(centers, dtype=np.float64)
        N = pts.shape[0]
        if N == 0:
            return np.zeros((0, 0), dtype=np.float64)

        # Compute pairwise distances = ||pi - pj||
        diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]  # (N, N, 2)
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))       # (N, N)
        return dist_matrix

    except Exception:
        N = len(centers) if centers is not None else 0
        return np.zeros((N, N), dtype=np.float64)


def compute_relative_velocity(v1, v2):
    """
    Computes the relative velocity magnitude between two persons.

    Args:
        v1: tuple/array (vx, vy) velocity of person 1.
        v2: tuple/array (vx, vy) velocity of person 2.

    Returns:
        float: magnitude of relative velocity.
    """
    if v1 is None or v2 is None:
        return 0.0
    try:
        dvx = float(v1[0]) - float(v2[0])
        dvy = float(v1[1]) - float(v2[1])
        return float(np.sqrt(dvx * dvx + dvy * dvy))
    except Exception:
        return 0.0
