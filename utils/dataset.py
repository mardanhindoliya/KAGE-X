import os
import torch
from torch.utils.data import Dataset
from utils.graph_data import GraphDataConverter

class TrishulGraphDataset(Dataset):
    def __init__(self, dataset_root, split='train', window_size=30, limit_samples=None, img_width=1920, img_height=1080):
        """
        Loads tracking JSONs from a directory and prepares them for training.
        Assuming directory structure:
            dataset_root/
                train/
                    video1_tracking.json
                    video1_label.json (optional, or label from filename)
                val/
                    ...
        """
        self.split_dir = os.path.join(dataset_root, split)
        self.window_size = window_size
        self.converter = GraphDataConverter(img_width=img_width, img_height=img_height)
        
        # Collect all tracking JSON files
        self.json_files = [f for f in os.listdir(self.split_dir) if f.endswith('_tracking.json')]
        
        # Limit the number of samples if requested
        if limit_samples and limit_samples > 0:
            self.json_files = self.json_files[:limit_samples]
        
    def __len__(self):
        return len(self.json_files)
        
    def __getitem__(self, idx):
        json_path = os.path.join(self.split_dir, self.json_files[idx])
        
        # Load and convert to graph sequence
        tracking_data = self.converter.load_tracking_data(json_path)
        graph_sequence = self.converter.build_sequence(tracking_data)
        
        # XD-Violence Mapping:
        # label_A -> Normal (0.0)
        # label_B... -> Violent (1.0)
        is_suspicious = 0.0
        if "_label_B" in self.json_files[idx]:
            is_suspicious = 1.0
        
        # Targets for the whole sequence (Early Detection: 
        # labeling every frame in a suspicious clip as 1.0)
        targets = torch.full((len(graph_sequence), 1), is_suspicious, dtype=torch.float32)
        
        return graph_sequence, targets

def collate_graph_sequences(batch):
    """
    Custom collate function because each item is a list of PyG Data objects.
    """
    # Simply returning the list of (sequence, target) pairs.
    # Our BaselineSpatioTemporalModel processes one sequence at a time currently.
    return batch
