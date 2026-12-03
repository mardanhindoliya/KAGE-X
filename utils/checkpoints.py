import torch
import os
import yaml

def save_checkpoint(model, optimizer, epoch, loss, config, path):
    """
    Saves a comprehensive checkpoint including model state, optimizer state,
    and the EXACT configuration used to build that model.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config # Save the model config metadata
    }
    
    torch.save(checkpoint, path)
    print(f"--- Checkpoint saved to {path} (Epoch {epoch}) ---")

def load_checkpoint(path, model_class, device='cpu'):
    """
    Loads a checkpoint and RECONSTRUCTS the model brain based on the saved metadata.
    This prevents "weights mismatch" errors when the code architecture changes.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found at {path}")
        
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    # Reconstruct the model using the config saved WITHIN the checkpoint
    # This is the "secret sauce" to forward compatibility.
    m_cfg = config['model']
    model = model_class(
        node_in_features=m_cfg['node_in_features'],
        gcn_hidden=m_cfg['gcn_hidden'],
        gcn_out=m_cfg['gcn_out'],
        lstm_hidden=m_cfg['lstm_hidden'],
        num_classes=m_cfg['num_classes']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    print(f"--- Successfully loaded checkpoint from Epoch {checkpoint['epoch']} ---")
    return model, config, checkpoint['loss']
