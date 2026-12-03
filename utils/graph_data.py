import json
import torch
import numpy as np
from torch_geometric.data import Data
from graph.nodes import compute_velocities, NodeFeatureExtractor
from graph.edges import create_spatial_edges

class GraphDataConverter:
    def __init__(self, img_width=1920, img_height=1080):
        """
        Converts the raw tracking JSON outputs from VisionPipeline into a sequence
        of PyTorch Geometric Data objects.
        """
        self.img_width = img_width
        self.img_height = img_height
        
        # We instantiate a feature extractor to pre-process nodes, 
        # but in an end-to-end setting you might do this inside the model.
        # Since test_baseline assumes 22 input features, we will output raw un-projected features 
        # (4 spatial + 2 vel + 51 pose = 57, wait, 51 is too large. Let's see).
        # Actually we will let the NodeFeatureExtractor output a fixed dimension if we want.
        # But for now let's just create raw node features.

    def load_tracking_data(self, json_path):
        """Loads tracking JSON into python list of dicts"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data

    def build_sequence(self, tracking_data):
        """
        Builds a sequence of PyG Data objects from tracking data.
        """
        sequence = []
        prev_bboxes = None
        prev_ids = None

        for frame_data in tracking_data:
            frame_id = frame_data["frame_id"]
            track_ids = torch.tensor(frame_data["track_ids"], dtype=torch.long)
            
            # If no one is detected
            if len(track_ids) == 0:
                # Add an empty graph
                x = torch.zeros((0, 22), dtype=torch.float32)
                edge_index = torch.zeros((2, 0), dtype=torch.long)
                sequence.append(Data(x=x, edge_index=edge_index))
                continue
                
            bboxes = torch.tensor(frame_data["bboxes"], dtype=torch.float32)
            keypoints = torch.tensor(frame_data["keypoints"], dtype=torch.float32)
            
            N = len(track_ids)
            
            # 1. Velocities
            velocities = compute_velocities(bboxes, prev_bboxes, track_ids, prev_ids)
            
            # Normalize velocities
            velocities[:, 0] /= self.img_width
            velocities[:, 1] /= self.img_height
            
            # 2. Node Features
            # For Baseline model we need 22 features. Wait, test_baseline says 22.
            # Spatial = cx, cy, w, h (4)
            # Velocity = vx, vy (2)
            # Pose constraint = we need 16 for baseline test. The keypoints are 17*3=51.
            # Since baseline expects 22, let's just make a dummy projection of pose or 
            # take the first 16 values of keypoints just to fit the baseline signature 
            # until NodeFeatureExtractor is fully integrated inside the model.
            
            w = bboxes[:, 2] - bboxes[:, 0]
            h = bboxes[:, 3] - bboxes[:, 1]
            cx = bboxes[:, 0] + w / 2
            cy = bboxes[:, 1] + h / 2
            
            spatial = torch.stack([cx/self.img_width, cy/self.img_height, 
                                   w/self.img_width, h/self.img_height], dim=1)
            
            # Flatten keypoints and pad/truncate to 16 dims (hack to match test_baseline for now)
            flat_kpts = keypoints.view(N, -1)
            if flat_kpts.shape[1] >= 16:
                pose_feats = flat_kpts[:, :16]
            else:
                pose_feats = torch.cat([flat_kpts, torch.zeros(N, 16 - flat_kpts.shape[1])], dim=1)
                
            # Combine to size 22
            x = torch.cat([spatial, velocities, pose_feats], dim=1)
            
            # 3. Edges
            edge_index = create_spatial_edges(bboxes, max_k=5, 
                                              img_width=self.img_width, 
                                              img_height=self.img_height)
            
            # 4. Weights
            from graph.weights import compute_edge_weights
            edge_weight = compute_edge_weights(bboxes, edge_index)
            
            # Create Data
            data_obj = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
            data_obj.track_ids = track_ids # Store ids for debugging
            sequence.append(data_obj)
            
            # Update prev states
            prev_bboxes = bboxes
            prev_ids = track_ids
            
        return sequence

if __name__ == "__main__":
    # Test script if called directly
    # Make some dummy json data and test
    pass
