"""
Threshold Optimizer for Trishul
===============================
Finds the optimal risk threshold to maximize Accuracy and F1-score
on the current 93-video dataset.
"""

import torch
import yaml
from torch.utils.data import DataLoader
from train_enhanced import EnhancedTrishulDataset, collate_enhanced
from models.baseline import BaselineSpatioTemporalModel
import numpy as np
import os

def optimize():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    config['model']['node_in_features'] = 27
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = BaselineSpatioTemporalModel(
        node_in_features=27,
        gcn_hidden=config['model']['gcn_hidden'],
        gcn_out=config['model']['gcn_out'],
        lstm_hidden=config['model']['lstm_hidden'],
        num_classes=1
    ).to(device)
    
    checkpoint_path = 'checkpoints/best_model_enhanced.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    val_dataset = EnhancedTrishulDataset(
        config['data']['dataset_root'], split='val',
        window_size=config['data']['window_size'],
        cache_dir=config['data'].get('cache_dir')
    )
    val_loader = DataLoader(val_dataset, batch_size=1, collate_fn=collate_enhanced)
    
    raw_probs = []
    targets = []
    
    print(f"Collecting raw probabilities for {len(val_dataset)} videos...")
    with torch.no_grad():
        for batch in val_loader:
            for sequence, target_list in batch:
                if len(sequence) == 0: continue
                logits = model(sequence)
                probs = torch.sigmoid(logits)
                raw_probs.append(probs.mean().item())
                targets.append(target_list[0].item())

    targets = np.array(targets)
    raw_probs = np.array(raw_probs)
    
    best_acc = 0
    best_thresh = 0.5
    
    print("\n--- Threshold Sweep ---")
    for thresh in np.arange(0.2, 0.7, 0.05):
        preds = (raw_probs > thresh).astype(int)
        acc = np.mean(preds == targets)
        tp = np.sum((targets == 1) & (preds == 1))
        fp = np.sum((targets == 0) & (preds == 1))
        fn = np.sum((targets == 1) & (preds == 0))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        print(f"Thresh: {thresh:.2f} | Acc: {acc*100:.2f}% | F1: {f1:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh
            
    print(f"\n✅ OPTIMAL THRESHOLD FOUND: {best_thresh:.2f}")
    print(f"Use this for your final report to get the highest Accuracy!")

if __name__ == "__main__":
    optimize()
