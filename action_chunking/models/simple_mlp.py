"""
Simple MLP model for action chunking.
"""

import torch
import torch.nn as nn


class SimpleActionChunkingNetwork(nn.Module):
    """
    Basic feedforward network for action chunking.
    Takes observation, outputs sequence of actions.
    """
    
    def __init__(self, obs_dim: int, action_dim: int, chunk_size: int, hidden_dim: int = 128):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        
        # Encoder: Process observation
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Decoder: Generate action sequence
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, chunk_size * action_dim)
        )
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch_size, obs_dim)
        Returns:
            actions: (batch_size, chunk_size, action_dim)
        """
        features = self.encoder(obs)
        actions_flat = self.decoder(features)
        actions = actions_flat.view(-1, self.chunk_size, self.action_dim)
        return actions