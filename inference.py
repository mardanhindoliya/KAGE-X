import os
import torch
import yaml
from vision.pipeline import VisionPipeline
from utils.graph_data import GraphDataConverter
from utils.checkpoints import load_checkpoint
from models.baseline import BaselineSpatioTemporalModel

def run_inference(video_path: str, output_dir: str = "data"):
    """
    Runs the full pipeline end-to-end:
    Video -> YOLO Tracking -> PyG Graphs -> Spatio-Temporal Model -> Risk Score
    """
    print(f"--- Starting Inference for {video_path} ---")
    
    video_name = os.path.basename(video_path).split('.')[0]
    json_path = os.path.join(output_dir, f"{video_name}_tracking.json")
    
    # 1. Vision Tracking
    # If the JSON already exists, we skip to save time during testing
    if not os.path.exists(json_path):
        print("[1/3] Running Computer Vision Tracking Tracker...")
        pipeline = VisionPipeline()
        # Only process a small number of frames for quick testing
        pipeline.process_video(video_path, json_path, max_frames=30)
    else:
        print(f"[1/3] Tracking data {json_path} already exists, loading...")
        
    # 2. Graph Sequence Building
    print("[2/3] Converting Tracking Data to Graph Sequence...")
    converter = GraphDataConverter()
    tracking_data = converter.load_tracking_data(json_path)
    graph_sequence = converter.build_sequence(tracking_data)
    
    print(f"      Generated {len(graph_sequence)} frame graphs.")
    
    if len(graph_sequence) == 0:
        print("No graphs generated. Exiting.")
        return
        
    # 3. Risk Prediction
    print("[3/3] Running Spatio-Temporal Risk Prediction...")
    
    # Setup Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Path to the best trained model
    checkpoint_path = os.path.join("checkpoints", "best_model.pth")
    
    if os.path.exists(checkpoint_path):
        print(f"Loading trained weights from: {checkpoint_path}")
        model, config, loss = load_checkpoint(checkpoint_path, BaselineSpatioTemporalModel, device=device)
    else:
        print(f"Warning: Trained checkpoint not found at {checkpoint_path}. Using random initialization for testing.")
        # Fallback to defaults from a local config load if no checkpoint exists
        with open('config.yaml', 'r') as f:
            cfg = yaml.safe_load(f)
            m_cfg = cfg['model']
            model = BaselineSpatioTemporalModel(
                node_in_features=m_cfg['node_in_features'],
                gcn_hidden=m_cfg['gcn_hidden'],
                gcn_out=m_cfg['gcn_out'],
                lstm_hidden=m_cfg['lstm_hidden'],
                num_classes=m_cfg['num_classes']
            ).to(device)
            
    model.eval()
    
    # Since we don't have trained weights yet, this will output random predictions.
    with torch.no_grad():
        # Ensure graph sequence is moved to correct device
        logits = model(graph_sequence)
        # Apply sigmoid to get probabilities (risk scores)
        # logits shape: [1, seq_len, 1]
        if logits is not None:
            risk_scores = torch.sigmoid(logits)[0, :, 0].cpu().numpy()
            
            print("\n--- RESULTS ---")
            for frame_idx, score in enumerate(risk_scores):
                status = "🚨 ALERT" if score > 0.7 else "SAFE"
                print(f"Frame {frame_idx:03d} | Risk Score: {score:.4f} | [{status}]")
        else:
            print("Model returned no predictions.")

if __name__ == "__main__":
    # Create sample video directory
    os.makedirs("data", exist_ok=True)
    
    # Normally you'd download a sample video, but let's assume one exists or will be provided
    sample_video = "data/sample.mp4"
    if not os.path.exists(sample_video):
        print(f"Please place a video file at {sample_video} to test inference.")
    else:
        run_inference(sample_video)
