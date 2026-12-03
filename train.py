import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.baseline import BaselineSpatioTemporalModel
from utils.dataset import TrishulGraphDataset, collate_graph_sequences
from utils.checkpoints import save_checkpoint
import os
import time

def train():
    """
    Main training loop for Trishul ST-GNN, driven by config.yaml.
    """
    # 1. Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    print("--- Training Configuration ---")
    print(yaml.dump(config))
    
    # 2. Setup Device
    device = config['train']['device']
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")
    
    # 3. Data Loading
    print("--- Loading Dataset ---")
    # Path is from config.yaml
    dataset_root = config['data']['dataset_root']
    
    # Training split
    train_dataset = TrishulGraphDataset(dataset_root, split='train', 
                                       window_size=config['data']['window_size'],
                                       limit_samples=config['data'].get('limit_samples'))
    train_loader = DataLoader(train_dataset, batch_size=config['train']['batch_size'], 
                              shuffle=True, collate_fn=collate_graph_sequences)
    
    # Validation split
    val_dataset = TrishulGraphDataset(dataset_root, split='val', 
                                     window_size=config['data']['window_size'],
                                     limit_samples=config['data'].get('limit_samples'))
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_graph_sequences)
    
    print(f"Loaded {len(train_dataset)} training videos and {len(val_dataset)} validation videos.")
    
    # 4. Initialize Model
    m_cfg = config['model']
    model = BaselineSpatioTemporalModel(
        node_in_features=m_cfg['node_in_features'],
        gcn_hidden=m_cfg['gcn_hidden'],
        gcn_out=m_cfg['gcn_out'],
        lstm_hidden=m_cfg['lstm_hidden'],
        num_classes=m_cfg['num_classes']
    ).to(device)
    
    # 5. Optimizer and Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['train']['lr']))
    criterion = nn.BCEWithLogitsLoss()
    
    # 6. Training Loop
    best_val_loss = float('inf')
    epochs = config['train']['epochs']
    
    print(f"--- Starting Training for {epochs} Epochs ---")
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            # Since our model currently processes sequences one-by-one in this baseline,
            # we loop over the items in our batch. 
            # In a future version, we would use proper batching for sequences.
            batch_loss = 0.0
            
            for sequence, targets in batch:
                # Move to device
                # Targets are [seq_len, 1]
                targets = targets.unsqueeze(0).to(device) # [1, seq_len, 1] for model
                
                # Forward Pass
                logits = model(sequence) # [1, seq_len, 1]
                
                loss = criterion(logits, targets)
                loss.backward()
                batch_loss += loss.item()
                
            optimizer.step()
            train_loss += batch_loss / len(batch) if len(batch) > 0 else 0
            
        # 7. Validation Loop
        model.eval()
        avg_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                for sequence, targets in batch:
                    targets = targets.unsqueeze(0).to(device)
                    logits = model(sequence)
                    val_loss = criterion(logits, targets)
                    avg_val_loss += val_loss.item()
        
        avg_val_loss /= len(val_dataset) if len(val_dataset) > 0 else 1
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 1
        
        print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # 8. Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(config['train']['save_dir'], 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, avg_val_loss, config, save_path)
            
    print("--- Training Complete! ---")

if __name__ == "__main__":
    # Create required local data placeholder if missing
    os.makedirs("data/xd_violence/train", exist_ok=True)
    os.makedirs("data/xd_violence/val", exist_ok=True)
    
    # Check for empty directories
    if not os.listdir("data/xd_violence/train"):
        print("Warning: data/xd_violence/train is empty. Please add _tracking.json files to start training.")
    else:
        train()
