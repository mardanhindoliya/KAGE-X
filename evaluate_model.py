"""
Evaluation Script for Trishul Enhanced Model
============================================
Calculates Accuracy, Precision, Recall, and F1-score for the
trained model on the validation set.
"""

import torch
import yaml
from torch.utils.data import DataLoader
from train_enhanced import EnhancedTrishulDataset, collate_enhanced
from models.baseline import BaselineSpatioTemporalModel
import numpy as np
import os

def evaluate():
    # 1. Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    config['model']['node_in_features'] = 27 # Enhanced dimension
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 2. Load Model
    m_cfg = config['model']
    model = BaselineSpatioTemporalModel(
        node_in_features=m_cfg['node_in_features'],
        gcn_hidden=m_cfg['gcn_hidden'],
        gcn_out=m_cfg['gcn_out'],
        lstm_hidden=m_cfg['lstm_hidden'],
        num_classes=m_cfg['num_classes']
    ).to(device)
    
    checkpoint_path = 'checkpoints/best_model_enhanced.pth'
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint {checkpoint_path} not found.")
        return
        
    print(f"Loading best model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 3. Load Data
    val_dataset = EnhancedTrishulDataset(
        config['data']['dataset_root'], split='val',
        window_size=config['data']['window_size'],
        cache_dir=config['data'].get('cache_dir')
    )
    val_loader = DataLoader(val_dataset, batch_size=1, collate_fn=collate_enhanced)
    
    all_preds = []
    all_targets = []
    
    print(f"Evaluating on {len(val_dataset)} videos...")
    
    with torch.no_grad():
        for batch in val_loader:
            for sequence, targets in batch:
                if len(sequence) == 0: continue
                
                # We take the mean prediction across the whole sequence for video-level classification
                logits = model(sequence) # [1, seq_len, 1]
                probs = torch.sigmoid(logits)
                
                # Video level prediction (average probability)
                video_prob = probs.mean().item()
                video_target = targets[0].item() # All targets in sequence are the same
                
                all_preds.append(1 if video_prob > 0.5 else 0)
                all_targets.append(video_target)
    
    # 4. Metrics calculation from scratch
    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)
    
    tp = np.sum((all_targets == 1) & (all_preds == 1))
    tn = np.sum((all_targets == 0) & (all_preds == 0))
    fp = np.sum((all_targets == 0) & (all_preds == 1))
    fn = np.sum((all_targets == 1) & (all_preds == 0))
    
    total = len(all_targets)
    acc = (tp + tn) / total if total > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
    
    print("\n" + "="*40)
    print("       MODEL EVALUATION RESULTS")
    print("="*40)
    print(f" Total Videos: {total}")
    print(f" Accuracy:  {acc*100:.2f}%")
    print(f" Precision: {prec*100:.2f}%")
    print(f" Recall:    {rec*100:.2f}%")
    print(f" F1 Score:  {f1:.4f}")
    print("="*40)
    print(f" Confusion Matrix: [TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}]")
    print("="*40)

if __name__ == "__main__":
    evaluate()
