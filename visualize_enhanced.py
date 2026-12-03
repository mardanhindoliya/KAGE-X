"""
Enhanced Trishul Visualizer
===========================
Performs end-to-end inference on a single video file.
Features: 
- SIFT Background Stabilization
- Pyramidal LK Optical Flow
- GNN Risk Analysis (27-dim features)
Visualizes Green/Red boxes and alerts.
"""

import os
import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import yaml
from vision.pipeline import VisionPipeline
from vision.trajectory import TrajectoryAnalyzer
from graph.features import compute_cv_node_features
from utils.graph_data import GraphDataConverter
from models.baseline import BaselineSpatioTemporalModel

def visualize_inference(video_path, checkpoint_path, output_path="demo_output.mp4", threshold=0.6):
    print(f"--- Starting Enhanced Visualization for {video_path} ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load Model
    print("Loading Model...")
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    m_cfg = config['model']
    # Force 27 features for the enhanced model
    model = BaselineSpatioTemporalModel(
        node_in_features=27, 
        gcn_hidden=m_cfg['gcn_hidden'],
        gcn_out=m_cfg['gcn_out'],
        lstm_hidden=m_cfg['lstm_hidden'],
        num_classes=m_cfg['num_classes']
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 2. Extract Data using Enhanced Pipeline (Stabilization + Flow)
    print("Running Enhanced Vision Pipeline (SIFT + Flow)...")
    temp_json = "temp_inference.json"
    pipeline = VisionPipeline()
    # Process first 100 frames for the demo (approx 7-10 seconds)
    pipeline.process_video(video_path, temp_json, max_frames=100)

    # 3. Build Graph Sequence with 27-dim Features
    print("Building 27-dim Spatio-Temporal Graph...")
    converter = GraphDataConverter()
    with open(temp_json, 'r') as f:
        tracking_data = json.load(f)
    
    # Initial 22-dim graph
    graph_sequence = converter.build_sequence(tracking_data)
    
    # Add the 5 Classical CV features
    analyzer = TrajectoryAnalyzer(history_length=10)
    enhanced_graphs = []
    
    for graph, frame_data in zip(graph_sequence, tracking_data):
        N = graph.x.shape[0]
        if N == 0:
            enhanced_graphs.append(graph)
            continue
            
        track_ids = frame_data.get("track_ids", [])
        bboxes = frame_data.get("bboxes", [])
        opt_flow = frame_data.get("optical_flow", [])
        
        traj_feats = {}
        for i, tid in enumerate(track_ids):
            if tid != -1:
                bbox = bboxes[i]
                cx, cy = (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2
                analyzer.update(tid, (cx, cy))
                traj_feats[i] = analyzer.get_features(tid)
        
        cv_nodes = compute_cv_node_features(list(range(N)), traj_feats, opt_flow)
        # Normalize (dummy normalization for demo consistency)
        cv_nodes = cv_nodes / (cv_nodes.max() + 1e-6) 
        
        new_x = torch.cat([graph.x, cv_nodes], dim=1)
        graph.x = new_x
        enhanced_graphs.append(graph)

    # 4. Inference
    print("Performing GNN Inference...")
    with torch.no_grad():
        logits = model(enhanced_graphs)
        risk_scores = torch.sigmoid(logits)[0, :, 0].cpu().numpy()

    # 5. Rendering Video
    print(f"Rendering Output to {output_path}...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    frame_idx = 0
    while cap.isOpened() and frame_idx < len(risk_scores):
        ret, frame = cap.read()
        if not ret: break

        score = risk_scores[frame_idx]
        is_violent = score > threshold
        
        color = (0, 0, 255) if is_violent else (0, 255, 0) # Red if violent, Green if safe
        label = "VIOLENCE DETECTED" if is_violent else "NORMAL"

        # Draw Bounding Boxes from tracking data
        frame_data = tracking_data[frame_idx]
        for bbox in frame_data['bboxes']:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            # Add small risk label above box
            cv2.putText(frame, f"Risk: {score:.2f}", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw Global Alert Banner
        if is_violent:
            cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 255), -1)
            cv2.putText(frame, f"!!! {label} !!! Score: {score:.4f}", (50, 55), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
        else:
            cv2.rectangle(frame, (0, 0), (w, 60), (0, 255, 0), -1)
            cv2.putText(frame, f"Status: {label}", (50, 45), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Success! Demo Video saved at: {output_path}")

import json
if __name__ == "__main__":
    # targeting a known violence clip (Bad Boys fighting scene)
    sample = r"d:\CV project\Trishul\data\raw_videos\Bad.Boys.1995__#01-21-35_01-22-25_label_B1-0-0.mp4"
    ckpt = "checkpoints/best_model_enhanced.pth"
    
    if os.path.exists(sample) and os.path.exists(ckpt):
        visualize_inference(sample, ckpt, output_path="violence_demo.mp4")
    else:
        print("Required sample video or checkpoint missing. Please verify paths.")
