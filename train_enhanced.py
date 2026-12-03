"""
Enhanced Training Script with Classical CV Features
====================================================
Trains the Trishul Spatio-Temporal GNN with enriched node features
from the classical CV enhancement modules (trajectory, proximity).

This script extends the graph construction to include 5 additional
node features per person: speed, acceleration, motion direction,
optical flow magnitude, and curvature.

Node feature dimension: 22 (original) + 5 (CV) = 27
"""

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from models.baseline import BaselineSpatioTemporalModel
from utils.checkpoints import save_checkpoint
from utils.graph_data import GraphDataConverter
from graph.features import compute_cv_node_features
from vision.trajectory import TrajectoryAnalyzer
import os
import time
import json
import numpy as np
from torch_geometric.data import Data


# ============================================================================
# Enhanced Dataset — integrates CV features into node representations
# ============================================================================

class EnhancedTrishulDataset(Dataset):
    """
    Loads tracking JSONs and builds graph sequences with CV-enhanced
    node features (27-dim instead of 22-dim).
    """

    def __init__(self, dataset_root, split='train', window_size=30,
                 limit_samples=None, img_width=1920, img_height=1080, cache_dir=None):
        self.split_dir = os.path.join(dataset_root, split)
        self.window_size = window_size
        self.converter = GraphDataConverter(img_width=img_width, img_height=img_height)
        self.img_width = img_width
        self.img_height = img_height
        self.cache_dir = cache_dir

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

        # Collect all tracking JSON files
        self.json_files = [f for f in os.listdir(self.split_dir)
                           if f.endswith('_tracking.json')]

        if limit_samples and limit_samples > 0:
            self.json_files = self.json_files[:limit_samples]

    def __len__(self):
        return len(self.json_files)

    def __getitem__(self, idx):
        json_filename = self.json_files[idx]
        json_path = os.path.join(self.split_dir, json_filename)

        # 1. Check for Pre-computed Graph Cache
        cache_path = None
        if self.cache_dir:
            cache_path = os.path.join(self.cache_dir, f"{json_filename.replace('.json', '.pt')}")
            if os.path.exists(cache_path):
                # TURBO LOAD: Skip all geometry, trajectory, and SIFT math calculations!
                graph_sequence = torch.load(cache_path, weights_only=False)
                
                is_suspicious = 1.0 if "_label_B" in json_filename else 0.0
                targets = torch.full((len(graph_sequence), 1),
                                     is_suspicious, dtype=torch.float32)
                return graph_sequence, targets

        # 2. Raw Computation (Slow Path)
        with open(json_path, 'r') as f:
            tracking_data = json.load(f)

        # Build the original 22-dim graph sequence
        graph_sequence = self.converter.build_sequence(tracking_data)

        # Now enrich with CV features using TrajectoryAnalyzer
        try:
            graph_sequence = self._enrich_with_cv_features(
                graph_sequence, tracking_data
            )
        except Exception:
            # Fallback: pad with zeros to reach 27-dim if enrichment fails
            graph_sequence = self._pad_to_27(graph_sequence)

        # 3. Save to Cache for future Epochs
        if cache_path:
            torch.save(graph_sequence, cache_path)

        # Label: XD-Violence naming convention
        is_suspicious = 1.0 if "_label_B" in json_filename else 0.0
        targets = torch.full((len(graph_sequence), 1),
                             is_suspicious, dtype=torch.float32)

        return graph_sequence, targets

    def _enrich_with_cv_features(self, graph_sequence, tracking_data):
        """
        Adds 5 trajectory-based CV features to each node in the sequence.
        """
        analyzer = TrajectoryAnalyzer(history_length=10)
        enriched = []

        for frame_idx, (graph, frame_data) in enumerate(
                zip(graph_sequence, tracking_data)):

            N = graph.x.shape[0]
            if N == 0:
                # Empty graph: ensure 27-dim
                new_x = torch.zeros((0, 27), dtype=torch.float32)
                enriched.append(Data(
                    x=new_x,
                    edge_index=graph.edge_index,
                    edge_weight=getattr(graph, 'edge_weight', None)
                ))
                continue

            track_ids = frame_data.get("track_ids", [])
            bboxes_raw = frame_data.get("bboxes", [])
            optical_flow_raw = frame_data.get("optical_flow", [])

            # Update trajectory analyzer with current centers
            traj_features = {}
            for i, tid in enumerate(track_ids):
                if i < len(bboxes_raw) and tid != -1:
                    bbox = bboxes_raw[i]
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    analyzer.update(tid, (cx, cy))
                    traj_features[i] = analyzer.get_features(tid)

            # Compute CV node features: [N, 5]
            cv_feats = compute_cv_node_features(
                track_indices=list(range(N)),
                trajectory_features=traj_features,
                optical_flow_features=optical_flow_raw if optical_flow_raw else None
            )

            # Normalize CV features for stable training
            cv_feats = self._normalize_cv_features(cv_feats)

            # Concatenate: [N, 22] + [N, 5] = [N, 27]
            new_x = torch.cat([graph.x, cv_feats], dim=1)

            enriched.append(Data(
                x=new_x,
                edge_index=graph.edge_index,
                edge_weight=getattr(graph, 'edge_weight', None)
            ))

        return enriched

    def _normalize_cv_features(self, cv_feats):
        """
        Simple normalization to prevent CV features from dominating.
        Divides speed/accel by typical pixel ranges, keeps angles in [-1,1].
        """
        try:
            # [speed, accel_mag, direction, flow_mag, curvature]
            # Speed & accel: divide by image diagonal (~2200px at 1920x1080)
            diag = np.sqrt(self.img_width**2 + self.img_height**2)
            cv_feats[:, 0] /= max(diag, 1.0)   # speed
            cv_feats[:, 1] /= max(diag, 1.0)   # acceleration
            cv_feats[:, 2] /= np.pi             # direction -> [-1, 1]
            cv_feats[:, 3] /= max(diag, 1.0)   # flow magnitude
            # curvature is already small, leave as-is
            return cv_feats
        except Exception:
            return cv_feats

    def _pad_to_27(self, graph_sequence):
        """Fallback: pad 22-dim node features to 27-dim with zeros."""
        padded = []
        for graph in graph_sequence:
            N = graph.x.shape[0]
            if graph.x.shape[1] < 27:
                pad = torch.zeros((N, 27 - graph.x.shape[1]),
                                  dtype=torch.float32)
                new_x = torch.cat([graph.x, pad], dim=1)
            else:
                new_x = graph.x
            padded.append(Data(
                x=new_x,
                edge_index=graph.edge_index,
                edge_weight=getattr(graph, 'edge_weight', None)
            ))
        return padded


def collate_enhanced(batch):
    """Custom collate: returns list of (sequence, targets) pairs."""
    return batch


# ============================================================================
# Training Loop
# ============================================================================

def train_enhanced():
    """
    Main training loop with CV-enhanced features.
    """
    # 1. Load base config and override node_in_features
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Override for enhanced features: 22 -> 27
    config['model']['node_in_features'] = 27

    print("=" * 70)
    print("  TRISHUL Enhanced Training — Classical CV Features Enabled")
    print("=" * 70)
    print(f"\n  Node features: 22 (original) + 5 (CV) = 27")
    print(f"  CV features: speed, acceleration, direction, flow_mag, curvature")
    print(f"\n--- Configuration ---")
    print(yaml.dump(config))

    # 2. Device setup
    device = config['train']['device']
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    # 3. Data Loading
    print("\n--- Loading Enhanced Dataset ---")
    dataset_root = config['data']['dataset_root']

    train_dataset = EnhancedTrishulDataset(
        dataset_root, split='train',
        window_size=config['data']['window_size'],
        limit_samples=config['data'].get('limit_samples'),
        img_width=config['data'].get('img_width', 1920),
        img_height=config['data'].get('img_height', 1080),
        cache_dir=config['data'].get('cache_dir')
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=True,
        collate_fn=collate_enhanced
    )

    val_dataset = EnhancedTrishulDataset(
        dataset_root, split='val',
        window_size=config['data']['window_size'],
        limit_samples=config['data'].get('limit_samples'),
        img_width=config['data'].get('img_width', 1920),
        img_height=config['data'].get('img_height', 1080),
        cache_dir=config['data'].get('cache_dir')
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_enhanced
    )

    print(f"  Train: {len(train_dataset)} videos")
    print(f"  Val:   {len(val_dataset)} videos")

    # 4. Initialize Model (now with 27 input features)
    m_cfg = config['model']
    model = BaselineSpatioTemporalModel(
        node_in_features=m_cfg['node_in_features'],  # 27
        gcn_hidden=m_cfg['gcn_hidden'],
        gcn_out=m_cfg['gcn_out'],
        lstm_hidden=m_cfg['lstm_hidden'],
        num_classes=m_cfg['num_classes']
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # 5. Optimizer and Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['train']['lr']))
    criterion = nn.BCEWithLogitsLoss()

    # 6. Check for existing checkpoint to resume
    checkpoint_path = os.path.join(config['train']['save_dir'], 'best_model_enhanced.pth')
    start_epoch = 1
    best_val_loss = float('inf')
    
    if os.path.exists(checkpoint_path):
        print(f"\n--- Resuming from checkpoint: {checkpoint_path} ---")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint['loss']
            print(f"    Successfully loaded. Resuming from Epoch {start_epoch}")
            print(f"    Previous best validation loss: {best_val_loss:.4f}")
        except Exception as e:
            print(f"    Warning: Could not load checkpoint ({e}). Starting from scratch.")

    # 7. Training Loop
    epochs = config['train']['epochs']
    patience = config['train'].get('early_stopping_patience', 10)
    patience_counter = 0

    print(f"\n{'=' * 70}")
    print(f"  Training for {epochs} Epochs (resuming from {start_epoch})")
    print(f"{'=' * 70}\n")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = 0
        epoch_start = time.time()

        for batch in train_loader:
            optimizer.zero_grad()
            batch_loss = 0.0
            valid_in_batch = 0

            for sequence, targets in batch:
                if len(sequence) == 0:
                    continue

                targets = targets.unsqueeze(0).to(device)  # [1, seq_len, 1]
                logits = model(sequence)  # [1, seq_len, 1]

                if logits is None:
                    continue

                loss = criterion(logits, targets)
                loss.backward()
                batch_loss += loss.item()
                valid_in_batch += 1

            if valid_in_batch > 0:
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += batch_loss / valid_in_batch
                train_batches += 1

        # 7. Validation
        model.eval()
        val_loss_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for batch in val_loader:
                for sequence, targets in batch:
                    if len(sequence) == 0:
                        continue
                    targets = targets.unsqueeze(0).to(device)
                    logits = model(sequence)
                    if logits is None:
                        continue
                    val_loss = criterion(logits, targets)
                    val_loss_sum += val_loss.item()
                    val_count += 1

        avg_val_loss = val_loss_sum / max(val_count, 1)
        avg_train_loss = train_loss / max(train_batches, 1)
        epoch_time = time.time() - epoch_start

        # Status indicator
        improved = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            improved = " [*BEST*]"

            save_path = os.path.join(config['train']['save_dir'],
                                     'best_model_enhanced.pth')
            save_checkpoint(model, optimizer, epoch, avg_val_loss,
                          config, save_path)
        else:
            patience_counter += 1

        print(f"  Epoch {epoch:03d}/{epochs} | "
              f"Train: {avg_train_loss:.4f} | "
              f"Val: {avg_val_loss:.4f} | "
              f"Time: {epoch_time:.1f}s{improved}")

        # Early stopping
        if patience_counter >= patience:
            print(f"\n  Early stopping triggered after {patience} epochs "
                  f"without improvement.")
            break

    total_time = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"  Training Complete!")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    os.makedirs("data/xd_violence/train", exist_ok=True)
    os.makedirs("data/xd_violence/val", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    if not os.listdir("data/xd_violence/train"):
        print("Error: data/xd_violence/train is empty. "
              "Please add _tracking.json files to start training.")
    else:
        train_enhanced()
