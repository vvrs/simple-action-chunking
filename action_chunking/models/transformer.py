"""
Transformer-based model for action chunking.
"""

import torch
import torch.nn as nn


class ActionChunkingTransformer(nn.Module):
    """
    Transformer-based architecture for action chunking (simplified ACT).
    Uses self-attention to model temporal dependencies in action sequences.
    """
    
    def __init__(self, obs_dim: int, action_dim: int, chunk_size: int, 
                 hidden_dim: int = 128, n_heads: int = 4):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Positional encoding for temporal positions
        self.pos_encoding = nn.Parameter(torch.randn(1, chunk_size, hidden_dim) * 0.1)
        
        # Transformer decoder (generates actions autoregressively)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        
        # Action head
        self.action_head = nn.Linear(hidden_dim, action_dim)
        
        # Learned query embeddings for each timestep
        self.query_embeddings = nn.Parameter(torch.randn(1, chunk_size, hidden_dim) * 0.1)
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch_size, obs_dim)
        Returns:
            actions: (batch_size, chunk_size, action_dim)
        """
        batch_size = obs.shape[0]
        
        # Encode observation
        obs_features = self.obs_encoder(obs).unsqueeze(1)  # (batch, 1, hidden)
        
        # Prepare queries for each timestep in the chunk
        queries = self.query_embeddings.expand(batch_size, -1, -1)  # (batch, chunk_size, hidden)
        queries = queries + self.pos_encoding  # Add positional encoding
        
        # Generate action sequence using transformer
        decoded = self.transformer_decoder(
            tgt=queries,
            memory=obs_features
        )
        
        # Project to actions
        actions = self.action_head(decoded)  # (batch, chunk_size, action_dim)
        
        return actions