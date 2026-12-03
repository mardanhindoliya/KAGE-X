"""
Camera Stabilization Module (SIFT + RANSAC)
===========================================
Calculates camera shake between frames by tracking background SIFT keypoints
and estimating the homography using RANSAC.
Allows mathematical stabilization of bounding boxes so that kinematics
are unaffected by camera movement.

Part of the classical CV enhancement layer for Trishul.
"""

import cv2
import numpy as np

def estimate_camera_motion(prev_frame, curr_frame, bboxes_to_mask=None):
    """
    Estimates the Homography matrix representing camera movement between frames.
    Uses SIFT keypoints and RANSAC, explicitly masking out human bounding boxes
    so only the static background is tracked.

    Args:
        prev_frame: np.ndarray (H, W, 3) previous BGR frame.
        curr_frame: np.ndarray (H, W, 3) current BGR frame.
        bboxes_to_mask: list of (x1, y1, x2, y2) to ignore during tracking.

    Returns:
        H: 3x3 Homography matrix (maps prev coordinates to curr).
        H_inv: 3x3 Inverse Homography (maps curr coordinates back to prev).
               If motion cannot be estimated, returns Identity matrices.
    """
    H_identity = np.eye(3, dtype=np.float32)
    
    if prev_frame is None or curr_frame is None:
        return H_identity, H_identity

    try:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Create a mask: white (255) for background, black (0) for humans
        mask = np.ones_like(prev_gray) * 255
        if bboxes_to_mask is not None:
            h, w = mask.shape
            for bbox in bboxes_to_mask:
                x1 = max(0, int(bbox[0]))
                y1 = max(0, int(bbox[1]))
                x2 = min(w, int(bbox[2]))
                y2 = min(h, int(bbox[3]))
                mask[y1:y2, x1:x2] = 0

        # 2. Initialize SIFT detector
        sift = cv2.SIFT_create(nfeatures=500)
        
        kp1, des1 = sift.detectAndCompute(prev_gray, mask)
        kp2, des2 = sift.detectAndCompute(curr_gray, None) # No mask needed for finding matches in frame 2
        
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return H_identity, H_identity

        # 3. Feature Matching using FLANN
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(des1, des2, k=2)
        
        # Lowe's ratio test to filter bad matches
        good_matches = []
        for match_group in matches:
            if len(match_group) == 2:
                m, n = match_group
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 4:
            return H_identity, H_identity

        # 4. Extract matched coordinates
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 5. RANSAC Homography
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if H is None:
            return H_identity, H_identity
            
        H_inv = np.linalg.inv(H)
        
        return H, H_inv
        
    except Exception as e:
        return H_identity, H_identity


def stabilize_point(pt, H_inv):
    """
    Applies the inverse homography matrix to stabilize a single (x, y) point.
    """
    if pt is None or H_inv is None:
        return pt
    try:
        x, y = pt
        vec = np.array([x, y, 1.0])
        mapped = np.dot(H_inv, vec)
        if mapped[2] == 0:
            return pt
        return (mapped[0] / mapped[2], mapped[1] / mapped[2])
    except Exception:
        return pt


def stabilize_bounding_box(bbox, H_inv):
    """
    Mathematically stabilizes a bounding box against camera shake by
    transforming its coordinates relative to the previous frame's background.
    """
    if bbox is None or H_inv is None:
        return bbox
    try:
        x1, y1, x2, y2 = bbox
        
        p1 = stabilize_point((x1, y1), H_inv)
        p2 = stabilize_point((x2, y2), H_inv)
        
        return (p1[0], p1[1], p2[0], p2[1])
    except Exception:
        return bbox
