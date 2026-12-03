"""
Trajectory Feature Extraction Module
=====================================
Computes kinematic trajectory features from sequences of person center
coordinates using pure NumPy. Features include displacement, velocity,
acceleration, turning angle, and curvature.

Part of the classical CV enhancement layer for Trishul.
"""

import numpy as np


def compute_displacement(prev_center, curr_center):
    """
    Computes the Euclidean displacement between two consecutive centers.

    Args:
        prev_center: tuple/array (x, y) of the previous position.
        curr_center: tuple/array (x, y) of the current position.

    Returns:
        float: Euclidean displacement in pixels.
    """
    if prev_center is None or curr_center is None:
        return 0.0
    try:
        dx = curr_center[0] - prev_center[0]
        dy = curr_center[1] - prev_center[1]
        return float(np.sqrt(dx ** 2 + dy ** 2))
    except Exception:
        return 0.0


def compute_velocity(prev_center, curr_center, dt=1):
    """
    Computes the velocity vector between two consecutive center positions.

    Args:
        prev_center: tuple/array (x, y) of the previous position.
        curr_center: tuple/array (x, y) of the current position.
        dt: float, time step between frames (default=1 frame).

    Returns:
        np.ndarray of shape (2,): velocity vector (vx, vy).
    """
    if prev_center is None or curr_center is None:
        return np.zeros(2, dtype=np.float64)
    try:
        prev = np.array(prev_center, dtype=np.float64)
        curr = np.array(curr_center, dtype=np.float64)
        velocity = (curr - prev) / max(dt, 1e-6)
        return velocity
    except Exception:
        return np.zeros(2, dtype=np.float64)


def compute_speed(velocity):
    """
    Computes the scalar speed from a velocity vector.

    Args:
        velocity: np.ndarray of shape (2,), velocity vector (vx, vy).

    Returns:
        float: scalar speed (magnitude of velocity).
    """
    try:
        return float(np.linalg.norm(velocity))
    except Exception:
        return 0.0


def compute_acceleration(v_prev, v_curr, dt=1):
    """
    Computes the acceleration vector from two consecutive velocity vectors.

    Args:
        v_prev: np.ndarray of shape (2,), previous velocity.
        v_curr: np.ndarray of shape (2,), current velocity.
        dt: float, time step between frames (default=1 frame).

    Returns:
        np.ndarray of shape (2,): acceleration vector (ax, ay).
    """
    if v_prev is None or v_curr is None:
        return np.zeros(2, dtype=np.float64)
    try:
        v_prev = np.array(v_prev, dtype=np.float64)
        v_curr = np.array(v_curr, dtype=np.float64)
        acc = (v_curr - v_prev) / max(dt, 1e-6)
        return acc
    except Exception:
        return np.zeros(2, dtype=np.float64)


def compute_turning_angle(v1, v2):
    """
    Computes the signed turning angle between two consecutive velocity vectors
    using the atan2-based method.

    Args:
        v1: np.ndarray of shape (2,), first velocity vector.
        v2: np.ndarray of shape (2,), second velocity vector.

    Returns:
        float: turning angle in radians, range [-pi, pi].
               Positive = counter-clockwise turn, Negative = clockwise turn.
    """
    if v1 is None or v2 is None:
        return 0.0
    try:
        v1 = np.array(v1, dtype=np.float64)
        v2 = np.array(v2, dtype=np.float64)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            return 0.0

        # Cross product (z-component in 2D) and dot product
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        dot = v1[0] * v2[0] + v1[1] * v2[1]

        angle = np.arctan2(cross, dot)
        return float(angle)

    except Exception:
        return 0.0


def compute_curvature(points):
    """
    Estimates the discrete curvature of a trajectory from a sequence of
    2D points using the Menger curvature formula.

    For three consecutive points P1, P2, P3, the Menger curvature is:
        kappa = 4 * area(P1, P2, P3) / (|P1-P2| * |P2-P3| * |P1-P3|)

    We return the average curvature over all consecutive triplets.

    Args:
        points: np.ndarray of shape (T, 2) or list of (x, y) tuples,
                representing a trajectory of T time steps.

    Returns:
        float: average curvature of the trajectory.
               Higher values indicate sharper turns.
    """
    try:
        pts = np.array(points, dtype=np.float64)

        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            return 0.0

        curvatures = []
        for i in range(len(pts) - 2):
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[i + 2]

            # Side lengths
            a = np.linalg.norm(p2 - p1)
            b = np.linalg.norm(p3 - p2)
            c = np.linalg.norm(p3 - p1)

            if a < 1e-6 or b < 1e-6 or c < 1e-6:
                curvatures.append(0.0)
                continue

            # Triangle area via cross product
            area = 0.5 * abs((p2[0] - p1[0]) * (p3[1] - p1[1]) -
                             (p3[0] - p1[0]) * (p2[1] - p1[1]))

            kappa = (4.0 * area) / (a * b * c)
            curvatures.append(kappa)

        return float(np.mean(curvatures)) if curvatures else 0.0

    except Exception:
        return 0.0


def compute_motion_direction(velocity):
    """
    Computes the direction angle of the motion from a velocity vector.

    Args:
        velocity: np.ndarray of shape (2,), velocity vector (vx, vy).

    Returns:
        float: direction angle in radians, range [-pi, pi].
    """
    try:
        v = np.array(velocity, dtype=np.float64)
        if np.linalg.norm(v) < 1e-6:
            return 0.0
        return float(np.arctan2(v[1], v[0]))
    except Exception:
        return 0.0


class TrajectoryAnalyzer:
    """
    Stateful trajectory analyzer that maintains per-person history
    and computes kinematic features over time.
    """

    def __init__(self, history_length=10):
        """
        Args:
            history_length: int, number of past positions to keep per track.
        """
        self.history_length = history_length
        # track_id -> list of (cx, cy) centers
        self.position_history = {}
        # track_id -> list of (vx, vy) velocities
        self.velocity_history = {}

    def reset(self):
        """Clears all tracked history."""
        self.position_history = {}
        self.velocity_history = {}

    def update(self, track_id, center):
        """
        Updates internal state with a new position for a tracked person.

        Args:
            track_id: int, the tracking ID.
            center: tuple (cx, cy), current bounding box center.
        """
        center = (float(center[0]), float(center[1]))

        if track_id not in self.position_history:
            self.position_history[track_id] = []
            self.velocity_history[track_id] = []

        self.position_history[track_id].append(center)
        # Trim history
        if len(self.position_history[track_id]) > self.history_length:
            self.position_history[track_id] = \
                self.position_history[track_id][-self.history_length:]

        # Compute velocity if we have at least 2 positions
        if len(self.position_history[track_id]) >= 2:
            prev = self.position_history[track_id][-2]
            curr = self.position_history[track_id][-1]
            vel = compute_velocity(prev, curr, dt=1)
            self.velocity_history[track_id].append(vel)
            if len(self.velocity_history[track_id]) > self.history_length:
                self.velocity_history[track_id] = \
                    self.velocity_history[track_id][-self.history_length:]

    def get_features(self, track_id):
        """
        Retrieves the current kinematic features for a tracked person.

        Args:
            track_id: int, the tracking ID.

        Returns:
            dict with keys:
                "speed":            float, current scalar speed.
                "acceleration_mag": float, magnitude of current acceleration.
                "motion_direction": float, direction angle in radians.
                "turning_angle":    float, recent turning angle in radians.
                "curvature":        float, trajectory curvature.
        """
        default = {
            "speed": 0.0,
            "acceleration_mag": 0.0,
            "motion_direction": 0.0,
            "turning_angle": 0.0,
            "curvature": 0.0
        }

        try:
            positions = self.position_history.get(track_id, [])
            velocities = self.velocity_history.get(track_id, [])

            if len(velocities) == 0:
                return default

            # Current velocity
            curr_vel = velocities[-1]
            speed = compute_speed(curr_vel)
            direction = compute_motion_direction(curr_vel)

            # Acceleration (need at least 2 velocities)
            acc_mag = 0.0
            if len(velocities) >= 2:
                acc = compute_acceleration(velocities[-2], velocities[-1])
                acc_mag = float(np.linalg.norm(acc))

            # Turning angle (need at least 2 velocities)
            turn_angle = 0.0
            if len(velocities) >= 2:
                turn_angle = compute_turning_angle(velocities[-2], velocities[-1])

            # Curvature (need at least 3 positions)
            curvature = 0.0
            if len(positions) >= 3:
                curvature = compute_curvature(positions)

            return {
                "speed": speed,
                "acceleration_mag": acc_mag,
                "motion_direction": direction,
                "turning_angle": turn_angle,
                "curvature": curvature
            }

        except Exception:
            return default
