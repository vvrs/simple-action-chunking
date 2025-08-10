"""
Training loop for action chunking models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from ..data_generation.expert import ActionChunkingDataset
from .losses import weighted_mse_loss, cvae_loss


def train_action_chunking_model(model: nn.Module, dataset: ActionChunkingDataset, 
                               num_epochs: int = 100, batch_size: int = 32,
                               learning_rate: float = 1e-3, use_cvae: bool = False,
                               device='cpu'):
    """Complete training loop for action chunking"""
    
    # Move model to device
    model = model.to(device)
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Mixed precision training for GPU
    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_obs, batch_actions in dataloader:
            optimizer.zero_grad()
            
            if device.type == 'cuda':
                with autocast('cuda'):
                    if use_cvae:
                        # CVAE training
                        output = model(batch_obs, batch_actions)
                        loss_dict = cvae_loss(output, batch_actions, beta=0.0001)
                        loss = loss_dict['total']
                    else:
                        # Standard supervised learning
                        pred_actions = model(batch_obs)
                        loss = weighted_mse_loss(pred_actions, batch_actions, decay_factor=0.9)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                if use_cvae:
                    output = model(batch_obs, batch_actions)
                    loss_dict = cvae_loss(output, batch_actions, beta=0.0001)
                    loss = loss_dict['total']
                else:
                    pred_actions = model(batch_obs)
                    loss = weighted_mse_loss(pred_actions, batch_actions, decay_factor=0.9)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
    
    return losses