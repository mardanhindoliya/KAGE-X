"""
Optical Flow Motion Module
==========================
Dense optical flow has been upgraded to Pyramidal Lucas-Kanade (Coarse-to-Fine)
for robust tracking of large motion vectors inside bounding boxes.
Computes per-person motion magnitude, direction, and average flow vectors
from bounding box regions between consecutive frames.

Part of the classical CV enhancement layer for Trishul.
"""

import numpy as np
import cv2


def compute_pyramid_lucas_kanade_flow(prev_gray, curr_gray, bbox):
    """
    Computes optical flow using Coarse-to-Fine Pyramidal Lucas-Kanade.
    Tracks Shi-Tomasi corners inside the specific bounding box.
    """
    try:
        h, w = prev_gray.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))

        if x2 - x1 < 5 or y2 - y1 < 5:
            return None

        # Create mask to detect features ONLY inside this bbox
        mask = np.zeros_like(prev_gray)
        mask[y1:y2, x1:x2] = 255

        # Detect Shi-Tomasi corners
        feature_params = dict(maxCorners=50, qualityLevel=0.01, minDistance=5, blockSize=5)
        p0 = cv2.goodFeaturesToTrack(prev_gray, mask=mask, **feature_params)

        if p0 is None or len(p0) == 0:
            return None

        # Coarse-to-Fine Pyramidal LK parameters (maxLevel=3 enables 3 pyramid levels)
        lk_params = dict(winSize=(15, 15), maxLevel=3,
                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **lk_params)

        # Select good tracked points
        good_new = p1[st == 1]
        good_old = p0[st == 1]

        if len(good_new) == 0:
            return None

        # Calculate mean displacement vector
        flow_vectors = good_new - good_old
        vx = np.mean(flow_vectors[:, 0])
        vy = np.mean(flow_vectors[:, 1])

        return float(vx), float(vy)
    except Exception:
        return None


def compute_person_flow(prev_frame, curr_frame, bbox):
    """
    Computes average optical flow statistics for a single tracked person
    within their bounding box region.

    Args:
        prev_frame: np.ndarray, previous video frame (H, W, 3) BGR.
        curr_frame: np.ndarray, current video frame (H, W, 3) BGR.
        bbox: tuple/list of (x1, y1, x2, y2) in pixel coordinates.

    Returns:
        dict with keys:
            "avg_magnitude": float  — mean motion magnitude in the bbox region.
            "avg_angle":     float  — mean motion direction angle (radians).
            "flow_vector":   (vx, vy) — average flow displacement vector.
    """
    default = {
        "avg_magnitude": 0.0,
        "avg_angle": 0.0,
        "flow_vector": (0.0, 0.0)
    }

    try:
        h, w = prev_frame.shape[:2]

        # Clamp bbox to image bounds
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))

        # Validate that the bbox has a non-trivial area
        if x2 - x1 < 2 or y2 - y1 < 2:
            return default

        # Convert to grayscale
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Compute sparse optical flow using LK Pyramid
        flow_res = compute_pyramid_lucas_kanade_flow(prev_gray, curr_gray, bbox)

        if flow_res is None:
            return default

        avg_vx, avg_vy = flow_res
        avg_mag = float(np.sqrt(avg_vx**2 + avg_vy**2))
        avg_ang = float(np.arctan2(avg_vy, avg_vx))

        return {
            "avg_magnitude": avg_mag,
            "avg_angle": avg_ang,
            "flow_vector": (avg_vx, avg_vy)
        }

    except Exception:
        return default


def compute_all_persons_flow(prev_frame, curr_frame, bboxes):
    """
    Batch-computes optical flow for all tracked persons in a frame.
    Shares a single dense flow computation across all bounding boxes
    for efficiency.

    Args:
        prev_frame: np.ndarray (H, W, 3) BGR.
        curr_frame: np.ndarray (H, W, 3) BGR.
        bboxes: list of (x1, y1, x2, y2) bounding boxes.

    Returns:
        list of dicts, one per person, with keys:
            "avg_magnitude", "avg_angle", "flow_vector"
    """
    default_entry = {
        "avg_magnitude": 0.0,
        "avg_angle": 0.0,
        "flow_vector": (0.0, 0.0)
    }

    if prev_frame is None or curr_frame is None or len(bboxes) == 0:
        return [dict(default_entry) for _ in bboxes]

    try:
        h, w = prev_frame.shape[:2]

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Iterating over each bbox to find features and track them efficiently
        results = []
        for bbox in bboxes:
            try:
                flow_res = compute_pyramid_lucas_kanade_flow(prev_gray, curr_gray, bbox)
                
                if flow_res is None:
                    results.append(dict(default_entry))
                    continue
                    
                avg_vx, avg_vy = flow_res
                avg_mag = float(np.sqrt(avg_vx**2 + avg_vy**2))
                avg_ang = float(np.arctan2(avg_vy, avg_vx))

                results.append({
                    "avg_magnitude": avg_mag,
                    "avg_angle": avg_ang,
                    "flow_vector": (avg_vx, avg_vy)
                })
            except Exception:
                results.append(dict(default_entry))

        return results

    except Exception:
        return [dict(default_entry) for _ in bboxes]
