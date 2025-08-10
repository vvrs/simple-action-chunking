"""
Conditional VAE model for action chunking.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class CVAEActionChunking(nn.Module):
    """
    Conditional VAE for action chunking.
    Handles multimodality in human demonstrations.
    """
    
    def __init__(self, obs_dim: int, action_dim: int, chunk_size: int, 
                 latent_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        
        # Encoder (for training only)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim + chunk_size * action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.enc_mean = nn.Linear(hidden_dim, latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder (policy)
        self.decoder = nn.Sequential(
            nn.Linear(obs_dim + latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, chunk_size * action_dim)
        )
        
    def encode(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observation and actions to latent distribution parameters"""
        actions_flat = actions.view(obs.shape[0], -1)
        h = self.encoder(torch.cat([obs, actions_flat], dim=1))
        return self.enc_mean(h), self.enc_logvar(h)
    
    def decode(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Decode observation and latent to action sequence"""
        h = self.decoder(torch.cat([obs, z], dim=1))
        return h.view(-1, self.chunk_size, self.action_dim)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """VAE reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, obs: torch.Tensor, actions: Optional[torch.Tensor] = None) -> dict:
        """
        Training: provide actions to compute ELBO
        Inference: sample from prior
        """
        if actions is not None:
            # Training mode
            mu, logvar = self.encode(obs, actions)
            z = self.reparameterize(mu, logvar)
            pred_actions = self.decode(obs, z)
            return {
                'actions': pred_actions,
                'mu': mu,
                'logvar': logvar,
                'z': z
            }
        else:
            # Inference mode - sample from prior
            device = obs.device  # Get device from input
            z = torch.randn(obs.shape[0], self.latent_dim, device=device)  # Create z on same device
            pred_actions = self.decode(obs, z)
            return {'actions': pred_actions, 'z': z}