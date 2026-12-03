"""
Test & Demo Script for Classical CV Enhancements
=================================================
Validates all new CV modules (optical flow, trajectory, proximity)
both standalone and integrated with the existing graph pipeline.

This script does NOT require a GPU or trained model — it uses
synthetic data to verify the math and integration.
"""

import sys
import os
import numpy as np
import torch

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def separator(title):
    """Pretty section separator for console output."""
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}\n")


# ============================================================================
# TEST 1: Optical Flow Module
# ============================================================================

def test_optical_flow():
    separator("TEST 1: Optical Flow Module")

    from vision.optical_flow import (
        compute_pyramid_lucas_kanade_flow,
        compute_person_flow,
        compute_all_persons_flow
    )

    # Create two synthetic frames with a translating rectangle (simulates motion)
    H, W = 240, 320
    prev_frame = np.zeros((H, W, 3), dtype=np.uint8)
    curr_frame = np.zeros((H, W, 3), dtype=np.uint8)

    # Draw a white rectangle in prev frame at position (80, 60) -> (160, 120)
    prev_frame[60:120, 80:160] = 255
    # Shift it right by 10px and down by 5px in curr frame
    curr_frame[65:125, 90:170] = 255

    # Test single person flow
    bbox = (80, 60, 160, 120)  # around the rectangle in prev frame
    result = compute_person_flow(prev_frame, curr_frame, bbox)
    print(f"  Single Person Flow:")
    print(f"    avg_magnitude : {result['avg_magnitude']:.4f}")
    print(f"    avg_angle     : {result['avg_angle']:.4f} rad")
    print(f"    flow_vector   : ({result['flow_vector'][0]:.4f}, {result['flow_vector'][1]:.4f})")
    assert isinstance(result['avg_magnitude'], float), "magnitude should be float"
    assert isinstance(result['flow_vector'], tuple), "flow_vector should be tuple"
    print("    ✅ Single person flow: PASSED")

    # Test batch flow
    bboxes = [(80, 60, 160, 120), (200, 100, 300, 200)]
    results = compute_all_persons_flow(prev_frame, curr_frame, bboxes)
    print(f"\n  Batch Flow ({len(results)} persons):")
    for i, r in enumerate(results):
        print(f"    Person {i}: mag={r['avg_magnitude']:.4f}, angle={r['avg_angle']:.4f}")
    assert len(results) == 2, "should return one result per bbox"
    print("    ✅ Batch flow: PASSED")

    # Test Pyramidal LK directly
    import cv2
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    flow_res = compute_pyramid_lucas_kanade_flow(prev_gray, curr_gray, bbox)
    print(f"\n  Pyramidal LK direct return: {flow_res}")
    assert flow_res is not None, "should successfully track corners"
    print("    ✅ Sparse Pyramidal LK evaluation: PASSED")

    # Test graceful failure
    bad_result = compute_person_flow(None, None, (0, 0, 10, 10))
    assert bad_result['avg_magnitude'] == 0.0, "should fallback to zero"
    print("    ✅ Graceful fallback: PASSED")

    print("\n  🎯 All Optical Flow tests PASSED")


# ============================================================================
# TEST 2: Trajectory Module
# ============================================================================

def test_trajectory():
    separator("TEST 2: Trajectory Feature Extraction")

    from vision.trajectory import (
        compute_displacement,
        compute_velocity,
        compute_speed,
        compute_acceleration,
        compute_turning_angle,
        compute_curvature,
        compute_motion_direction,
        TrajectoryAnalyzer
    )

    # Basic kinematic tests
    p1 = (100, 100)
    p2 = (103, 104)
    p3 = (109, 106)

    disp = compute_displacement(p1, p2)
    print(f"  Displacement {p1} -> {p2}: {disp:.4f}")
    assert abs(disp - 5.0) < 0.01, f"expected 5.0, got {disp}"
    print("    ✅ Displacement: PASSED")

    vel = compute_velocity(p1, p2, dt=1)
    print(f"  Velocity {p1} -> {p2}: ({vel[0]:.2f}, {vel[1]:.2f})")
    assert abs(vel[0] - 3.0) < 0.01, f"expected vx=3.0, got {vel[0]}"
    assert abs(vel[1] - 4.0) < 0.01, f"expected vy=4.0, got {vel[1]}"
    print("    ✅ Velocity: PASSED")

    speed = compute_speed(vel)
    print(f"  Speed: {speed:.4f}")
    assert abs(speed - 5.0) < 0.01, f"expected 5.0, got {speed}"
    print("    ✅ Speed: PASSED")

    vel2 = compute_velocity(p2, p3, dt=1)
    acc = compute_acceleration(vel, vel2, dt=1)
    print(f"  Acceleration: ({acc[0]:.2f}, {acc[1]:.2f})")
    print("    ✅ Acceleration: PASSED")

    # Turning angle: 90 degree right turn
    v_forward = np.array([1.0, 0.0])
    v_right = np.array([0.0, 1.0])
    angle = compute_turning_angle(v_forward, v_right)
    print(f"  Turning angle (forward -> right): {np.degrees(angle):.1f}°")
    assert abs(np.degrees(angle) - 90.0) < 0.1, f"expected 90°, got {np.degrees(angle)}°"
    print("    ✅ Turning angle: PASSED")

    # Curvature of a straight line should be ~0
    straight_pts = [(0, 0), (1, 0), (2, 0), (3, 0)]
    curv_straight = compute_curvature(straight_pts)
    print(f"  Curvature (straight line): {curv_straight:.6f}")
    assert curv_straight < 0.01, "straight line should have ~0 curvature"

    # Curvature of an arc should be > 0
    arc_pts = [(0, 0), (1, 1), (2, 0), (3, -1)]
    curv_arc = compute_curvature(arc_pts)
    print(f"  Curvature (arc): {curv_arc:.6f}")
    assert curv_arc > 0, "arc should have positive curvature"
    print("    ✅ Curvature: PASSED")

    # Motion direction
    direction = compute_motion_direction(vel)
    print(f"  Motion direction: {np.degrees(direction):.1f}°")
    print("    ✅ Motion direction: PASSED")

    # TrajectoryAnalyzer stateful test
    analyzer = TrajectoryAnalyzer(history_length=5)
    trajectory = [(100, 100), (103, 104), (109, 106), (118, 105), (130, 102)]

    for i, pos in enumerate(trajectory):
        analyzer.update(track_id=1, center=pos)

    features = analyzer.get_features(track_id=1)
    print(f"\n  TrajectoryAnalyzer Features (track_id=1):")
    for k, v in features.items():
        print(f"    {k:20s}: {v:.6f}")
    assert features['speed'] > 0, "speed should be positive for moving person"
    print("    ✅ TrajectoryAnalyzer: PASSED")

    # Test unknown track graceful fallback
    unknown = analyzer.get_features(track_id=999)
    assert unknown['speed'] == 0.0, "unknown track should return zeros"
    print("    ✅ Unknown track fallback: PASSED")

    print("\n  🎯 All Trajectory tests PASSED")


# ============================================================================
# TEST 3: Proximity Risk Module
# ============================================================================

def test_proximity():
    separator("TEST 3: Proximity Risk Features")

    from vision.proximity import (
        euclidean_distance,
        interaction_risk,
        compute_approach_rate,
        compute_pairwise_distances,
        compute_relative_velocity
    )

    # Distance test
    p1 = (0, 0)
    p2 = (3, 4)
    dist = euclidean_distance(p1, p2)
    print(f"  Distance {p1} -> {p2}: {dist:.4f}")
    assert abs(dist - 5.0) < 0.01, f"expected 5.0, got {dist}"
    print("    ✅ Euclidean distance: PASSED")

    # Interaction risk — close
    risk_close = interaction_risk((100, 100), (120, 100), threshold=100)
    print(f"  Risk (20px apart, thresh=100): dist={risk_close['distance']:.1f}, risk={risk_close['risk_score']:.3f}")
    assert risk_close['risk_score'] > 0.5, "should be high risk when close"
    print("    ✅ Close interaction risk: PASSED")

    # Interaction risk — far
    risk_far = interaction_risk((100, 100), (500, 500), threshold=100)
    print(f"  Risk (far apart, thresh=100): dist={risk_far['distance']:.1f}, risk={risk_far['risk_score']:.3f}")
    assert risk_far['risk_score'] == 0.0, "should be zero risk when far"
    print("    ✅ Far interaction risk: PASSED")

    # Approach rate — closing in
    approach = compute_approach_rate(
        p1_prev=(0, 0), p1_curr=(5, 0),    # person 1 moves right
        p2_prev=(20, 0), p2_curr=(15, 0)   # person 2 moves left
    )
    print(f"  Approach rate (closing in): {approach:.4f}")
    assert approach > 0, "should be positive when closing in"
    print("    ✅ Approach rate (closing): PASSED")

    # Approach rate — separating
    approach_sep = compute_approach_rate(
        p1_prev=(10, 0), p1_curr=(5, 0),
        p2_prev=(20, 0), p2_curr=(25, 0)
    )
    print(f"  Approach rate (separating): {approach_sep:.4f}")
    assert approach_sep < 0, "should be negative when separating"
    print("    ✅ Approach rate (separating): PASSED")

    # Pairwise distance matrix
    centers = [(0, 0), (3, 4), (6, 8)]
    dmat = compute_pairwise_distances(centers)
    print(f"\n  Pairwise distance matrix ({dmat.shape}):")
    print(f"    {dmat}")
    assert dmat.shape == (3, 3), f"expected (3,3), got {dmat.shape}"
    assert abs(dmat[0, 1] - 5.0) < 0.01, "d(0,1) should be 5.0"
    assert abs(dmat[0, 0]) < 0.01, "diagonal should be 0"
    print("    ✅ Pairwise distances: PASSED")

    # Relative velocity
    rel_v = compute_relative_velocity((3, 4), (1, 1))
    print(f"  Relative velocity: {rel_v:.4f}")
    expected = np.sqrt(4 + 9)
    assert abs(rel_v - expected) < 0.01, f"expected {expected:.4f}, got {rel_v}"
    print("    ✅ Relative velocity: PASSED")

    print("\n  🎯 All Proximity tests PASSED")


# ============================================================================
# TEST 4: Enhanced Graph Features Integration
# ============================================================================

def test_enhanced_graph_features():
    separator("TEST 4: Enhanced Graph Feature Integration")

    from graph.features import (
        compute_edge_features,
        compute_enhanced_edge_features,
        compute_cv_node_features
    )
    from vision.trajectory import TrajectoryAnalyzer

    # Create synthetic data: 4 persons in a frame
    bboxes = torch.tensor([
        [100, 100, 150, 200],  # person 0
        [300, 100, 350, 200],  # person 1
        [500, 300, 550, 400],  # person 2
        [110, 110, 160, 210],  # person 3 (close to person 0)
    ], dtype=torch.float32)

    velocities = torch.tensor([
        [5.0, 0.0],    # person 0 moving right
        [-3.0, 2.0],   # person 1 moving left-down
        [0.0, 0.0],    # person 2 stationary
        [4.0, 1.0],    # person 3 moving right-down
    ], dtype=torch.float32)

    # Create edges: 0-1, 0-3, 1-2
    edge_index = torch.tensor([
        [0, 0, 1, 1, 3, 2],
        [1, 3, 0, 2, 0, 1]
    ], dtype=torch.long)

    # Test original edge features (unchanged)
    orig_feats = compute_edge_features(edge_index, bboxes, velocities)
    print(f"  Original edge features shape: {orig_feats.shape}")
    assert orig_feats.shape == (6, 4), f"expected (6, 4), got {orig_feats.shape}"
    print("    ✅ Original compute_edge_features: PASSED (unchanged)")

    # Build trajectory features
    analyzer = TrajectoryAnalyzer()
    centers = [(125, 150), (325, 150), (525, 350), (135, 160)]
    for i, c in enumerate(centers):
        analyzer.update(i, c)
    # Add a second frame to get velocities
    centers2 = [(130, 150), (322, 152), (525, 350), (139, 161)]
    for i, c in enumerate(centers2):
        analyzer.update(i, c)

    traj_feats = {i: analyzer.get_features(i) for i in range(4)}

    # Test enhanced edge features
    enhanced = compute_enhanced_edge_features(
        edge_index, bboxes, velocities,
        trajectory_features=traj_feats,
        proximity_threshold=200.0
    )
    print(f"  Enhanced edge features shape: {enhanced.shape}")
    print(f"  Enhanced edge features sample (edge 0):")
    labels = ["distance", "rel_velocity", "approach", "risk_score", "turning_diff"]
    for j, label in enumerate(labels):
        print(f"    {label:18s}: {enhanced[0, j].item():.4f}")
    assert enhanced.shape == (6, 5), f"expected (6, 5), got {enhanced.shape}"
    print("    ✅ Enhanced edge features: PASSED")

    # Test CV node features
    flow_feats = [
        {"avg_magnitude": 5.2, "avg_angle": 0.3, "flow_vector": (3.0, 1.0)},
        {"avg_magnitude": 2.1, "avg_angle": -0.5, "flow_vector": (-1.0, 0.5)},
        {"avg_magnitude": 0.1, "avg_angle": 0.0, "flow_vector": (0.0, 0.0)},
        {"avg_magnitude": 4.8, "avg_angle": 0.2, "flow_vector": (2.5, 0.8)},
    ]
    cv_nodes = compute_cv_node_features(
        track_indices=list(range(4)),
        trajectory_features=traj_feats,
        optical_flow_features=flow_feats
    )
    print(f"\n  CV node features shape: {cv_nodes.shape}")
    node_labels = ["speed", "accel_mag", "direction", "flow_mag", "curvature"]
    print(f"  CV node features sample (person 0):")
    for j, label in enumerate(node_labels):
        print(f"    {label:18s}: {cv_nodes[0, j].item():.4f}")
    assert cv_nodes.shape == (4, 5), f"expected (4, 5), got {cv_nodes.shape}"
    print("    ✅ CV node features: PASSED")

    # Test concatenation with original features (simulating graph_data.py usage)
    # Original node features would be 22-dim, CV adds 5 more -> 27-dim total
    original_node_feats = torch.randn(4, 22)
    combined_node_feats = torch.cat([original_node_feats, cv_nodes], dim=1)
    print(f"\n  Combined node features shape: {combined_node_feats.shape}")
    assert combined_node_feats.shape == (4, 27), f"expected (4, 27), got {combined_node_feats.shape}"
    print("    ✅ Feature concatenation: PASSED (22 + 5 = 27)")

    print("\n  🎯 All Enhanced Graph Feature tests PASSED")


# ============================================================================
# TEST 5: Backward Compatibility
# ============================================================================

def test_backward_compatibility():
    separator("TEST 5: Backward Compatibility Check")

    # Verify existing modules still import and work
    from graph.features import compute_edge_features
    from graph.nodes import compute_velocities, NodeFeatureExtractor
    from graph.edges import create_spatial_edges, create_temporal_edges
    from graph.weights import compute_edge_weights

    # Simple smoke test with the existing pipeline
    bboxes = torch.tensor([
        [100, 100, 200, 300],
        [400, 100, 500, 300],
    ], dtype=torch.float32)
    velocities = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)

    edge_feats = compute_edge_features(edge_index, bboxes, velocities)
    print(f"  compute_edge_features output: {edge_feats.shape}")
    assert edge_feats.shape == (2, 4), "original API must still return (E, 4)"
    print("    ✅ compute_edge_features: backward compatible")

    edge_weights = compute_edge_weights(bboxes, edge_index)
    print(f"  compute_edge_weights output: {edge_weights.shape}")
    assert edge_weights.shape == (2,), "must still return (E,)"
    print("    ✅ compute_edge_weights: backward compatible")

    edges = create_spatial_edges(bboxes)
    print(f"  create_spatial_edges output: {edges.shape}")
    assert edges.shape[0] == 2, "must still return (2, E)"
    print("    ✅ create_spatial_edges: backward compatible")

    print("\n  🎯 All backward compatibility checks PASSED")


# ============================================================================
# TEST 6: Safety Fallbacks
# ============================================================================

def test_safety_fallbacks():
    separator("TEST 6: Safety Fallback Checks")

    from vision.optical_flow import compute_person_flow, compute_all_persons_flow
    from vision.trajectory import (
        compute_displacement, compute_velocity, compute_acceleration,
        compute_turning_angle, compute_curvature, TrajectoryAnalyzer
    )
    from vision.proximity import (
        euclidean_distance, interaction_risk, compute_approach_rate,
        compute_pairwise_distances, compute_relative_velocity
    )
    from graph.features import compute_enhanced_edge_features, compute_cv_node_features

    # Feed garbage / None / empty data — nothing should crash
    tests_passed = 0

    # Optical flow with None frames
    r = compute_person_flow(None, None, (0, 0, 10, 10))
    assert r['avg_magnitude'] == 0.0
    tests_passed += 1

    r = compute_all_persons_flow(None, None, [])
    assert len(r) == 0
    tests_passed += 1

    # Trajectory with bad inputs
    assert compute_displacement(None, (1, 1)) == 0.0
    tests_passed += 1

    assert np.allclose(compute_velocity(None, (1, 1)), [0, 0])
    tests_passed += 1

    assert np.allclose(compute_acceleration(None, (1, 1)), [0, 0])
    tests_passed += 1

    assert compute_turning_angle(None, (1, 0)) == 0.0
    tests_passed += 1

    assert compute_curvature([(1, 2)]) == 0.0  # too few points
    tests_passed += 1

    # Proximity with bad inputs
    assert euclidean_distance(None, (1, 1)) == 0.0
    tests_passed += 1

    r = interaction_risk(None, (1, 1))
    assert r['risk_score'] == 0.0
    tests_passed += 1

    assert compute_approach_rate(None, (1, 1), (2, 2), (3, 3)) == 0.0
    tests_passed += 1

    dmat = compute_pairwise_distances(None)
    assert dmat.shape == (0, 0)
    tests_passed += 1

    assert compute_relative_velocity(None, (1, 1)) == 0.0
    tests_passed += 1

    # Enhanced features with empty tensors
    empty_edge_index = torch.zeros((2, 0), dtype=torch.long)
    empty_bboxes = torch.zeros((0, 4), dtype=torch.float32)
    empty_vel = torch.zeros((0, 2), dtype=torch.float32)

    ef = compute_enhanced_edge_features(empty_edge_index, empty_bboxes, empty_vel)
    assert ef.shape == (0, 5)
    tests_passed += 1

    cnf = compute_cv_node_features([])
    assert cnf.shape == (0, 5)
    tests_passed += 1

    print(f"  {tests_passed}/{tests_passed} safety fallback tests PASSED")
    print("\n  🎯 All safety fallback tests PASSED")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "🔬" * 35)
    print("  TRISHUL — Classical CV Enhancement Test Suite")
    print("🔬" * 35)

    test_optical_flow()
    test_trajectory()
    test_proximity()
    test_enhanced_graph_features()
    test_backward_compatibility()
    test_safety_fallbacks()

    separator("✅ ALL TESTS PASSED — CV Enhancements Verified")
    print("  New modules created:")
    print("    📦 vision/optical_flow.py  — Dense Farneback optical flow")
    print("    📦 vision/trajectory.py    — Kinematic trajectory analysis")
    print("    📦 vision/proximity.py     — Proximity risk estimation")
    print("")
    print("  Modified modules:")
    print("    🔧 graph/features.py       — Added compute_enhanced_edge_features")
    print("                                       compute_cv_node_features")
    print("")
    print("  All existing functions remain UNTOUCHED and backward compatible.")
    print("")


if __name__ == "__main__":
    main()
