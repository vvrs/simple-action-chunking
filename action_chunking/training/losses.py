"""
Loss functions for action chunking training.
"""

import torch
import torch.nn as nn


def mse_loss(pred_actions: torch.Tensor, target_actions: torch.Tensor) -> torch.Tensor:
    """Simple MSE loss for action sequences"""
    return nn.MSELoss()(pred_actions, target_actions)


def weighted_mse_loss(pred_actions: torch.Tensor, target_actions: torch.Tensor, 
                      decay_factor: float = 0.95) -> torch.Tensor:
    """
    Weighted MSE that gives more importance to near-term actions.
    This is useful because near-term predictions are more important.
    """
    batch_size, chunk_size, action_dim = pred_actions.shape
    device = pred_actions.device  # Get device from input tensor
    weights = torch.tensor([decay_factor ** i for i in range(chunk_size)], 
                          dtype=torch.float32, device=device).view(1, -1, 1)
    weights = weights.expand(batch_size, -1, action_dim)
    
    squared_errors = (pred_actions - target_actions) ** 2
    weighted_errors = squared_errors * weights
    return weighted_errors.mean()


def cvae_loss(output: dict, target_actions: torch.Tensor, beta: float = 0.001) -> dict:
    """
    CVAE loss = Reconstruction loss + β * KL divergence
    """
    # Reconstruction loss
    recon_loss = mse_loss(output['actions'], target_actions)
    
    # KL divergence loss
    mu, logvar = output['mu'], output['logvar']
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_loss / mu.shape[0]  # Average over batch
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return {
        'total': total_loss,
        'reconstruction': recon_loss,
        'kl': kl_loss
    }