"""
Action Chunking Neural Network Training
========================================
A complete implementation showing how neural networks learn to predict action sequences
for a simple 2D navigation task.

Scenario: A 2D agent navigating to targets while avoiding obstacles.
The agent observes its current state and predicts a sequence of future actions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass
from typing import Tuple, List, Optional
import random
from torch.amp import autocast, GradScaler

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ============================================================================
# PART 1: DATA STRUCTURES AND ENVIRONMENT
# ============================================================================

@dataclass
class State:
    """Robot state in 2D space"""
    x: float
    y: float
    vx: float = 0.0  # velocity x
    vy: float = 0.0  # velocity y
    
    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.x, self.y, self.vx, self.vy], dtype=torch.float32)

@dataclass
class Observation:
    """What the robot observes"""
    robot_state: State
    target_pos: Tuple[float, float]
    obstacles: List[Tuple[float, float, float]]  # (x, y, radius)
    
    def to_tensor(self) -> torch.Tensor:
        """Convert observation to a fixed-size tensor"""
        # Robot state (4) + target (2) + obstacles (3*4=12) = 18 dimensions
        obs = []
        obs.extend([self.robot_state.x, self.robot_state.y, 
                   self.robot_state.vx, self.robot_state.vy])
        obs.extend(list(self.target_pos))
        
        # Fixed number of obstacles (pad with zeros if fewer)
        max_obstacles = 4
        for i in range(max_obstacles):
            if i < len(self.obstacles):
                obs.extend(list(self.obstacles[i]))
            else:
                obs.extend([0.0, 0.0, 0.0])
        
        return torch.tensor(obs, dtype=torch.float32)

class SimpleEnvironment:
    """Simple 2D environment for demonstration"""
    
    def __init__(self, bounds=(-5, 5)):
        self.bounds = bounds
        self.dt = 0.1  # Time step
        
    def step(self, state: State, action: np.ndarray) -> State:
        """Apply action to state (simple double integrator dynamics)"""
        # action = [ax, ay] (acceleration)
        new_vx = state.vx + action[0] * self.dt
        new_vy = state.vy + action[1] * self.dt
        
        # Velocity damping
        new_vx *= 0.95
        new_vy *= 0.95
        
        # Update position
        new_x = state.x + new_vx * self.dt
        new_y = state.y + new_vy * self.dt
        
        # Clip to bounds
        new_x = np.clip(new_x, self.bounds[0], self.bounds[1])
        new_y = np.clip(new_y, self.bounds[0], self.bounds[1])
        
        return State(new_x, new_y, new_vx, new_vy)

# ============================================================================
# PART 2: NEURAL NETWORK ARCHITECTURES
# ============================================================================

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

# ============================================================================
# PART 3: LOSS FUNCTIONS
# ============================================================================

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

# ============================================================================
# PART 4: DATA GENERATION
# ============================================================================

def generate_expert_trajectory(env: SimpleEnvironment, chunk_size: int = 10, 
                              num_trajectories: int = 100) -> List[Tuple[Observation, np.ndarray]]:
    """
    Generate expert demonstrations using an improved controller with better obstacle avoidance.
    This simulates collected human demonstrations.
    """
    data = []
    successful_demos = 0
    attempts = 0
    max_attempts = num_trajectories * 3  # Allow more attempts to get successful demos
    
    while len(data) < num_trajectories * 10 and attempts < max_attempts:  # Generate 10 chunks per trajectory
        attempts += 1
        
        # Random start and target
        start_state = State(
            x=np.random.uniform(-4, 4),
            y=np.random.uniform(-4, 4)
        )
        target = (np.random.uniform(-4, 4), np.random.uniform(-4, 4))
        
        # Random obstacles - ensure they don't overlap with start or target
        num_obstacles = np.random.randint(2, 5)
        obstacles = []
        for _ in range(num_obstacles):
            ox = np.random.uniform(-4, 4)
            oy = np.random.uniform(-4, 4)
            radius = np.random.uniform(0.4, 1.0)
            
            # Check obstacle doesn't overlap with start or target
            dist_to_start = np.sqrt((ox - start_state.x)**2 + (oy - start_state.y)**2)
            dist_to_target = np.sqrt((ox - target[0])**2 + (oy - target[1])**2)
            
            if dist_to_start > radius + 1.0 and dist_to_target > radius + 1.0:
                obstacles.append((ox, oy, radius))
        
        # Skip if no valid obstacles were placed
        if len(obstacles) == 0:
            continue
        
        # Generate trajectory using improved expert controller
        state = start_state
        trajectory_data = []
        reached_target = False
        
        for chunk_idx in range(15):  # More chunks to ensure reaching target
            obs = Observation(state, target, obstacles)
            
            # Generate chunk of actions using expert controller
            actions = []
            temp_state = state
            
            for step in range(chunk_size):
                # Calculate distance to target
                dx_target = target[0] - temp_state.x
                dy_target = target[1] - temp_state.y
                dist_to_target = np.sqrt(dx_target**2 + dy_target**2)
                
                # Check if reached target
                if dist_to_target < 0.5:
                    # Add small actions to stay near target
                    ax = -temp_state.vx * 0.5
                    ay = -temp_state.vy * 0.5
                    reached_target = True
                else:
                    # Normalize target direction
                    if dist_to_target > 0.1:
                        dx_target /= dist_to_target
                        dy_target /= dist_to_target
                    else:
                        dx_target, dy_target = 0, 0
                    
                    # Attractive force towards target (stronger when far)
                    attractive_scale = min(3.0, dist_to_target)
                    attractive_force_x = dx_target * attractive_scale
                    attractive_force_y = dy_target * attractive_scale
                    
                    # Repulsive forces from obstacles
                    repulsive_force_x = 0
                    repulsive_force_y = 0
                    
                    for ox, oy, radius in obstacles:
                        dx_obs = temp_state.x - ox
                        dy_obs = temp_state.y - oy
                        dist_to_obs = np.sqrt(dx_obs**2 + dy_obs**2)
                        
                        # Strong repulsion when close to obstacles
                        safety_margin = radius + 1.0  # Increased safety margin
                        
                        if dist_to_obs < safety_margin:
                            # Normalize repulsion direction
                            if dist_to_obs > 0.01:
                                dx_obs /= dist_to_obs
                                dy_obs /= dist_to_obs
                            else:
                                # If too close, push away strongly
                                dx_obs = np.random.uniform(-1, 1)
                                dy_obs = np.random.uniform(-1, 1)
                                norm = np.sqrt(dx_obs**2 + dy_obs**2)
                                dx_obs /= norm
                                dy_obs /= norm
                            
                            # Repulsion strength increases dramatically as we get closer
                            if dist_to_obs < radius:
                                # Inside obstacle - strong escape force
                                repulsion_strength = 10.0
                            else:
                                repulsion_strength = 5.0 * ((safety_margin - dist_to_obs) / safety_margin) ** 2
                            
                            repulsive_force_x += dx_obs * repulsion_strength
                            repulsive_force_y += dy_obs * repulsion_strength
                    
                    # Combine forces with priority on obstacle avoidance
                    if abs(repulsive_force_x) > 0.1 or abs(repulsive_force_y) > 0.1:
                        # Strong obstacle avoidance needed
                        total_force_x = attractive_force_x * 0.3 + repulsive_force_x
                        total_force_y = attractive_force_y * 0.3 + repulsive_force_y
                    else:
                        # No immediate obstacles, focus on target
                        total_force_x = attractive_force_x
                        total_force_y = attractive_force_y
                    
                    # Convert forces to accelerations with damping
                    ax = np.clip(total_force_x * 0.4 - temp_state.vx * 0.6, -2.0, 2.0)
                    ay = np.clip(total_force_y * 0.4 - temp_state.vy * 0.6, -2.0, 2.0)
                
                # Add very small noise to simulate human variability
                ax += np.random.normal(0, 0.01)
                ay += np.random.normal(0, 0.01)
                
                action = np.array([ax, ay])
                actions.append(action)
                temp_state = env.step(temp_state, action)
            
            actions_array = np.array(actions)
            trajectory_data.append((obs, actions_array))
            
            # Execute first few actions to get next state
            for i in range(min(3, chunk_size)):
                state = env.step(state, actions[i])
            
            # Check if reached target
            dist_to_target = np.sqrt((state.x - target[0])**2 + (state.y - target[1])**2)
            if dist_to_target < 0.5:
                reached_target = True
                # Add this trajectory's data
                data.extend(trajectory_data)
                successful_demos += 1
                break
        
        # Only add complete successful trajectories
        if reached_target:
            # If we haven't added the data yet, add it now
            if chunk_idx == 14:  # Last iteration
                data.extend(trajectory_data)
                successful_demos += 1
    
    print(f"   Generated {successful_demos} successful demonstrations out of {attempts} attempts")
    print(f"   Success rate: {successful_demos/attempts*100:.1f}%")
    
    # Ensure we have enough data
    if len(data) < num_trajectories:
        print(f"   Warning: Only generated {len(data)} chunks, requested {num_trajectories}")
    
    return data[:num_trajectories * 10]  # Return requested amount

class ActionChunkingDataset(torch.utils.data.Dataset):
    """PyTorch dataset for action chunking"""
    
    def __init__(self, data: List[Tuple[Observation, np.ndarray]], device='cpu'):
        self.device = device
        self.observations = [obs.to_tensor() for obs, _ in data]
        self.actions = [torch.tensor(actions, dtype=torch.float32) for _, actions in data]
        
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return self.observations[idx].to(self.device), self.actions[idx].to(self.device)

# ============================================================================
# PART 5: TRAINING LOOP
# ============================================================================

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

# ============================================================================
# PART 6: TEMPORAL ENSEMBLE
# ============================================================================

class TemporalEnsemble:
    """Implements temporal ensemble for smooth execution"""
    
    def __init__(self, decay_rate: float = 0.5):
        self.decay_rate = decay_rate
        self.active_chunks = []  # List of (chunk, start_time, query_time)
        
    def add_chunk(self, chunk: np.ndarray, current_time: int):
        """Add a new action chunk"""
        self.active_chunks.append((chunk, current_time, current_time))
    
    def get_action(self, current_time: int) -> np.ndarray:
        """Get ensembled action for current time"""
        weights = []
        actions = []
        
        # Collect all valid actions and their weights
        for chunk, start_time, query_time in self.active_chunks:
            time_in_chunk = current_time - start_time
            if 0 <= time_in_chunk < len(chunk):
                # Exponential weight based on age
                weight = np.exp(-self.decay_rate * (current_time - query_time))
                weights.append(weight)
                actions.append(chunk[time_in_chunk])
        
        if not actions:
            return np.zeros(2)  # Default action
        
        # Normalize weights and compute weighted average
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        ensembled_action = np.zeros_like(actions[0])
        for w, a in zip(weights, actions):
            ensembled_action += w * a
        
        return ensembled_action
    
    def cleanup(self, current_time: int):
        """Remove old chunks that are no longer relevant"""
        self.active_chunks = [
            (chunk, start_time, query_time) 
            for chunk, start_time, query_time in self.active_chunks
            if current_time - start_time < len(chunk)
        ]

# ============================================================================
# PART 7: VISUALIZATION AND EVALUATION
# ============================================================================

def visualize_action_chunking(model: nn.Module, env: SimpleEnvironment, 
                             use_ensemble: bool = True, test_case: str = "default",
                             device='cpu'):
    """Visualize the trained model's performance"""
    
    # Different test scenarios
    if test_case == "default":
        state = State(x=-3.0, y=-3.0)
        target = (3.0, 3.0)
        obstacles = [(0.0, 0.0, 0.8), (-1.5, 1.5, 0.6), (1.5, -1.5, 0.6)]
    elif test_case == "corridor":
        state = State(x=-3.0, y=0.0)
        target = (3.0, 0.0)
        obstacles = [(0.0, 1.5, 0.8), (0.0, -1.5, 0.8), (-1.5, 0.0, 0.6), (1.5, 0.0, 0.6)]
    else:  # random
        state = State(x=np.random.uniform(-3, 3), y=np.random.uniform(-3, 3))
        target = (np.random.uniform(-3, 3), np.random.uniform(-3, 3))
        obstacles = [(np.random.uniform(-2, 2), np.random.uniform(-2, 2), 0.7) for _ in range(3)]
    
    # Storage for visualization
    trajectory = [state]
    chunks_history = []
    ensemble = TemporalEnsemble(decay_rate=0.5)
    
    model.eval()
    max_steps = 100  # Increased max steps
    with torch.no_grad():
        for time_step in range(max_steps):
            # Query policy every 5 steps
            if time_step % 5 == 0:
                obs = Observation(state, target, obstacles)
                obs_tensor = obs.to_tensor().unsqueeze(0).to(device)
                
                if isinstance(model, CVAEActionChunking):
                    output = model(obs_tensor)
                    pred_chunk = output['actions'].squeeze(0).cpu().numpy()
                else:
                    pred_chunk = model(obs_tensor).squeeze(0).cpu().numpy()
                
                chunks_history.append((pred_chunk, time_step))
                if use_ensemble:
                    ensemble.add_chunk(pred_chunk, time_step)
            
            # Get action
            if use_ensemble:
                action = ensemble.get_action(time_step)
                ensemble.cleanup(time_step)
            else:
                # Use latest chunk
                if chunks_history:
                    latest_chunk, chunk_start = chunks_history[-1]
                    idx = time_step - chunk_start
                    if idx < len(latest_chunk):
                        action = latest_chunk[idx]
                    else:
                        action = np.zeros(2)
                else:
                    action = np.zeros(2)
            
            # Execute action
            state = env.step(state, action)
            trajectory.append(state)
            
            # Check if reached target
            dist_to_target = np.sqrt((state.x - target[0])**2 + (state.y - target[1])**2)
            if dist_to_target < 0.5:  # Slightly larger success radius
                print(f"      ✓ Reached target in {time_step} steps!")
                break
        else:
            print(f"      ✗ Did not reach target (final distance: {dist_to_target:.2f})")
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Trajectory
    ax1 = axes[0]
    ax1.set_title(f'{test_case.title()} - {"With" if use_ensemble else "Without"} Temporal Ensemble')
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(-5, 5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Draw obstacles with larger visual radius
    for ox, oy, radius in obstacles:
        # Draw actual obstacle
        circle = Circle((ox, oy), radius, color='red', alpha=0.4, label='Obstacle' if ox == obstacles[0][0] else "")
        ax1.add_patch(circle)
        # Draw safety margin
        circle_safety = Circle((ox, oy), radius + 0.3, color='red', alpha=0.1, linestyle='--', fill=False, linewidth=1)
        ax1.add_patch(circle_safety)
    
    # Draw trajectory with gradient color
    traj_x = [s.x for s in trajectory]
    traj_y = [s.y for s in trajectory]
    
    # Color gradient for trajectory
    for i in range(len(traj_x) - 1):
        color_intensity = i / max(len(traj_x) - 1, 1)
        ax1.plot(traj_x[i:i+2], traj_y[i:i+2], 'b-', 
                linewidth=2, alpha=0.3 + 0.7 * color_intensity)
    
    ax1.plot(traj_x[0], traj_y[0], 'go', markersize=10, label='Start', markeredgecolor='darkgreen', markeredgewidth=2)
    ax1.plot(target[0], target[1], 'r*', markersize=15, label='Target', markeredgecolor='darkred', markeredgewidth=1)
    
    # Draw success radius around target
    target_circle = Circle(target, 0.5, color='green', alpha=0.1, linestyle='--', fill=True)
    ax1.add_patch(target_circle)
    
    # Check for collisions
    collision_detected = False
    for i, s in enumerate(trajectory):
        for ox, oy, radius in obstacles:
            dist = np.sqrt((s.x - ox)**2 + (s.y - oy)**2)
            if dist < radius:
                ax1.plot(s.x, s.y, 'rx', markersize=10, markeredgewidth=3)
                collision_detected = True
                break
    
    if collision_detected:
        ax1.text(0.5, 0.95, '⚠ COLLISION DETECTED', transform=ax1.transAxes,
                ha='center', va='top', color='red', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # Add final distance if not reached
    final_dist = np.sqrt((traj_x[-1] - target[0])**2 + (traj_y[-1] - target[1])**2)
    if final_dist > 0.5:
        ax1.text(0.5, 0.05, f'Final distance: {final_dist:.2f}', transform=ax1.transAxes,
                ha='center', va='bottom', fontsize=10, style='italic')
    
    ax1.legend(loc='best')
    
    # Plot 2: Action chunks over time
    ax2 = axes[1]
    ax2.set_title('Action Chunks Visualization')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Action Magnitude')
    ax2.grid(True, alpha=0.3)
    
    # Plot each chunk
    colors = plt.cm.rainbow(np.linspace(0, 1, len(chunks_history)))
    for i, ((chunk, start_time), color) in enumerate(zip(chunks_history, colors)):
        time_points = np.arange(start_time, start_time + len(chunk))
        action_magnitudes = np.linalg.norm(chunk, axis=1)
        ax2.plot(time_points, action_magnitudes, '-', color=color, 
                alpha=0.7, linewidth=2, label=f'Chunk {i+1}')
    
    # Show overlap regions
    for i in range(len(chunks_history) - 1):
        chunk1_end = chunks_history[i][1] + len(chunks_history[i][0])
        chunk2_start = chunks_history[i + 1][1]
        if chunk2_start < chunk1_end:
            ax2.axvspan(chunk2_start, chunk1_end, alpha=0.2, color='gray')
    
    if len(chunks_history) <= 10:
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def create_expert_demonstration_animation(
    data: List[Tuple[Observation, np.ndarray]], 
    env: SimpleEnvironment,
    demo_idx: int = 0,
    save_path: Optional[str] = None):
    """
    Create an animated visualization of a single expert demonstration.
    
    Args:
        data: List of (observation, action_sequence) pairs from expert
        env: Environment instance for dynamics simulation
        demo_idx: Index of demonstration to animate
        save_path: Optional path to save animation (as .gif or .mp4)
    """
    
    obs, actions = data[demo_idx]
    
    # Simulate full trajectory
    state = obs.robot_state
    trajectory = [state]
    
    for action in actions:
        state = env.step(state, action)
        trajectory.append(state)
    
    # Setup figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left plot: trajectory
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(-5, 5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f'Expert Demo {demo_idx+1}: Trajectory Animation')
    
    # Draw static elements
    for ox, oy, radius in obs.obstacles:
        circle = Circle((ox, oy), radius, color='red', alpha=0.4)
        ax1.add_patch(circle)
    
    ax1.plot(obs.target_pos[0], obs.target_pos[1], 'r*', 
            markersize=15, markeredgecolor='darkred')
    
    # Initialize trajectory line
    line, = ax1.plot([], [], 'b-', linewidth=2)
    point, = ax1.plot([], [], 'go', markersize=10)
    
    # Right plot: action magnitudes
    ax2.set_xlim(0, len(actions))
    ax2.set_ylim(0, max(np.linalg.norm(a) for a in actions) * 1.2)
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Action Magnitude')
    ax2.set_title('Action Magnitude Over Time')
    ax2.grid(True, alpha=0.3)
    
    action_mags = [np.linalg.norm(a) for a in actions]
    ax2.plot(range(len(actions)), action_mags, 'gray', alpha=0.3, linewidth=1)
    current_line, = ax2.plot([], [], 'r-', linewidth=2)
    current_point, = ax2.plot([], [], 'ro', markersize=8)
    
    def animate(frame):
        # Update trajectory
        if frame < len(trajectory):
            traj_x = [s.x for s in trajectory[:frame+1]]
            traj_y = [s.y for s in trajectory[:frame+1]]
            line.set_data(traj_x, traj_y)
            point.set_data([traj_x[-1]], [traj_y[-1]])
            
            # Update action plot
            if frame < len(actions):
                current_line.set_data(range(frame+1), action_mags[:frame+1])
                current_point.set_data([frame], [action_mags[frame]])
        
        return line, point, current_line, current_point
    
    anim = animation.FuncAnimation(fig, animate, frames=len(trajectory), 
                                  interval=100, blit=True, repeat=True)
    
    if save_path:
        if save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=10)
        elif save_path.endswith('.mp4'):
            anim.save(save_path, writer='ffmpeg', fps=10)
        print(f"Animation saved to {save_path}")
    
    plt.show()
    return anim

def main(model_type='Simple MLP', num_trajectories=800, num_epochs=150, create_animation=True):
    data: List[Tuple[Observation, np.ndarray]], 
    env: SimpleEnvironment,
    num_demos: int = 6,
    show_actions: bool = True,
    show_full_trajectory: bool = True):
    """
    Visualize expert demonstrations used for training.
    
    Args:
        data: List of (observation, action_sequence) pairs from expert
        env: Environment instance for dynamics simulation
        num_demos: Number of demonstrations to visualize
        show_actions: Whether to show action vectors as arrows
        show_full_trajectory: Whether to show the complete trajectory
    """
    
    print(f"\nVisualizing {num_demos} expert demonstrations...")
    
    # Select demonstrations to visualize (evenly spaced through dataset)
    demo_indices = np.linspace(0, len(data)-1, min(num_demos, len(data)), dtype=int)
    
    # Calculate grid dimensions
    cols = min(3, num_demos)
    rows = (num_demos + cols - 1) // cols
    
    fig = plt.figure(figsize=(6*cols, 5*rows))
    fig.suptitle('Expert Demonstrations for Training', fontsize=16, fontweight='bold')
    
    for plot_idx, demo_idx in enumerate(demo_indices):
        ax = plt.subplot(rows, cols, plot_idx + 1)
        obs, actions = data[demo_idx]
        
        # Setup plot
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Demo {demo_idx+1}: {len(actions)} actions', fontsize=12)
        
        # Draw obstacles
        for ox, oy, radius in obs.obstacles:
            circle = Circle((ox, oy), radius, color='red', alpha=0.4)
            ax.add_patch(circle)
            # Safety margin
            circle_safety = Circle((ox, oy), radius + 0.3, color='red', 
                                 alpha=0.1, linestyle='--', fill=False)
            ax.add_patch(circle_safety)
        
        # Draw target
        ax.plot(obs.target_pos[0], obs.target_pos[1], 'r*', 
               markersize=15, label='Target', markeredgecolor='darkred')
        
        # Simulate and draw trajectory
        state = obs.robot_state
        trajectory = [state]
        
        for action in actions:
            state = env.step(state, action)
            trajectory.append(state)
        
        # Plot trajectory
        traj_x = [s.x for s in trajectory]
        traj_y = [s.y for s in trajectory]
        
        if show_full_trajectory:
            # Color gradient for trajectory
            for i in range(len(traj_x) - 1):
                color_intensity = i / max(len(traj_x) - 1, 1)
                ax.plot(traj_x[i:i+2], traj_y[i:i+2], 'b-', 
                       linewidth=2, alpha=0.3 + 0.7 * color_intensity)
        else:
            # Just show key points
            ax.plot(traj_x, traj_y, 'b--', alpha=0.3, linewidth=1)
        
        # Mark start and end
        ax.plot(traj_x[0], traj_y[0], 'go', markersize=8, 
               markeredgecolor='darkgreen', markeredgewidth=2)
        ax.plot(traj_x[-1], traj_y[-1], 'bs', markersize=8, 
               markeredgecolor='darkblue', markeredgewidth=2)
        
        # Show action vectors
        if show_actions:
            # Sample every few actions to avoid clutter
            sample_rate = max(1, len(actions) // 5)
            for i in range(0, len(actions), sample_rate):
                if i < len(trajectory) - 1:
                    x, y = trajectory[i].x, trajectory[i].y
                    ax_val, ay_val = actions[i]
                    # Scale for visibility
                    ax.arrow(x, y, ax_val*0.3, ay_val*0.3, 
                           head_width=0.1, head_length=0.05, 
                           fc='purple', ec='purple', alpha=0.6)
        
        # Add legend for first subplot only
        if plot_idx == 0:
            ax.legend(loc='best', fontsize=8)
    
    plt.tight_layout()
    plt.show()

def analyze_expert_demonstrations(
    data: List[Tuple[Observation, np.ndarray]], 
    env: SimpleEnvironment):
    """
    Analyze and visualize statistics of expert demonstrations.
    
    Args:
        data: List of (observation, action_sequence) pairs from expert
        env: Environment instance for dynamics simulation
    """
    
    print("\nAnalyzing expert demonstrations...")
    
    # Collect statistics
    all_actions = []
    all_trajectories = []
    distances_to_target = []
    trajectory_lengths = []
    collision_counts = 0
    success_counts = 0
    
    for obs, actions in data:
        all_actions.extend(actions)
        
        # Simulate trajectory
        state = obs.robot_state
        trajectory = [state]
        
        for action in actions:
            state = env.step(state, action)
            trajectory.append(state)
        
        all_trajectories.append(trajectory)
        
        # Calculate metrics
        final_dist = np.sqrt((state.x - obs.target_pos[0])**2 + 
                           (state.y - obs.target_pos[1])**2)
        distances_to_target.append(final_dist)
        
        traj_length = sum(np.sqrt((trajectory[i+1].x - trajectory[i].x)**2 + 
                                 (trajectory[i+1].y - trajectory[i].y)**2) 
                         for i in range(len(trajectory)-1))
        trajectory_lengths.append(traj_length)
        
        # Check success
        if final_dist < 0.5:
            success_counts += 1
        
        # Check collisions
        for s in trajectory:
            for ox, oy, radius in obs.obstacles:
                if np.sqrt((s.x - ox)**2 + (s.y - oy)**2) < radius:
                    collision_counts += 1
                    break
    
    all_actions = np.array(all_actions)
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Expert Demonstration Analysis', fontsize=16, fontweight='bold')
    
    # 1. Action distribution
    ax = axes[0, 0]
    ax.hist2d(all_actions[:, 0], all_actions[:, 1], bins=30, cmap='Blues')
    ax.set_xlabel('Action X')
    ax.set_ylabel('Action Y')
    ax.set_title('Action Distribution')
    ax.grid(True, alpha=0.3)
    
    # 2. Action magnitudes over time
    ax = axes[0, 1]
    chunk_size = len(data[0][1])  # Assuming consistent chunk size
    time_steps = np.arange(chunk_size)
    
    # Calculate mean and std for each time step
    action_mags_by_step = [[] for _ in range(chunk_size)]
    for obs, actions in data[:100]:  # Sample first 100 for clarity
        for t, action in enumerate(actions):
            action_mags_by_step[t].append(np.linalg.norm(action))
    
    means = [np.mean(mags) if mags else 0 for mags in action_mags_by_step]
    stds = [np.std(mags) if mags else 0 for mags in action_mags_by_step]
    
    ax.plot(time_steps, means, 'b-', linewidth=2, label='Mean')
    ax.fill_between(time_steps, 
                    np.array(means) - np.array(stds), 
                    np.array(means) + np.array(stds), 
                    alpha=0.3, color='blue', label='±1 STD')
    ax.set_xlabel('Time Step in Chunk')
    ax.set_ylabel('Action Magnitude')
    ax.set_title('Action Magnitude Profile')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Success metrics
    ax = axes[0, 2]
    metrics = ['Success Rate', 'Collision Rate']
    values = [success_counts/len(data) * 100, 
             collision_counts/len(data) * 100]
    colors = ['green', 'red']
    bars = ax.bar(metrics, values, color=colors, alpha=0.7)
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Performance Metrics')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
               f'{val:.1f}%', ha='center', fontweight='bold')
    
    # 4. Distance to target distribution
    ax = axes[1, 0]
    ax.hist(distances_to_target, bins=30, color='orange', alpha=0.7, edgecolor='black')
    ax.axvline(x=0.5, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    ax.set_xlabel('Final Distance to Target')
    ax.set_ylabel('Count')
    ax.set_title('Final Distance Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Trajectory length distribution
    ax = axes[1, 1]
    ax.hist(trajectory_lengths, bins=30, color='purple', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Trajectory Length')
    ax.set_ylabel('Count')
    ax.set_title('Path Length Distribution')
    ax.grid(True, alpha=0.3)
    
    # 6. State space coverage
    ax = axes[1, 2]
    # Sample trajectories for visualization
    sample_indices = np.random.choice(len(all_trajectories), 
                                    min(50, len(all_trajectories)), 
                                    replace=False)
    
    for idx in sample_indices:
        traj = all_trajectories[idx]
        traj_x = [s.x for s in traj]
        traj_y = [s.y for s in traj]
        ax.plot(traj_x, traj_y, 'b-', alpha=0.1, linewidth=0.5)
    
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('State Space Coverage (50 trajectories)')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print("\n" + "="*50)
    print("EXPERT DEMONSTRATION STATISTICS")
    print("="*50)

def create_expert_demonstration_animation(
    data: List[Tuple[Observation, np.ndarray]], 
    env: SimpleEnvironment,
    demo_idx: int = 0,
    save_path: Optional[str] = None):
    """
    Create an animated visualization of a single expert demonstration.
    
    Args:
        data: List of (observation, action_sequence) pairs from expert
        env: Environment instance for dynamics simulation
        demo_idx: Index of demonstration to animate
        save_path: Optional path to save animation (as .gif or .mp4)
    """
    
    obs, actions = data[demo_idx]
    
    # Simulate full trajectory
    state = obs.robot_state
    trajectory = [state]
    
    for action in actions:
        state = env.step(state, action)
        trajectory.append(state)
    
    # Setup figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left plot: trajectory
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(-5, 5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f'Expert Demo {demo_idx+1}: Trajectory Animation')
    
    # Draw static elements
    for ox, oy, radius in obs.obstacles:
        circle = Circle((ox, oy), radius, color='red', alpha=0.4)
        ax1.add_patch(circle)
    
    ax1.plot(obs.target_pos[0], obs.target_pos[1], 'r*', 
            markersize=15, markeredgecolor='darkred')
    
    # Initialize trajectory line
    line, = ax1.plot([], [], 'b-', linewidth=2)
    point, = ax1.plot([], [], 'go', markersize=10)
    
    # Right plot: action magnitudes
    ax2.set_xlim(0, len(actions))
    max_mag = max(np.linalg.norm(a) for a in actions) if actions else 1
    ax2.set_ylim(0, max_mag * 1.2)
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Action Magnitude')
    ax2.set_title('Action Magnitude Over Time')
    ax2.grid(True, alpha=0.3)
    
    action_mags = [np.linalg.norm(a) for a in actions]
    ax2.plot(range(len(actions)), action_mags, 'gray', alpha=0.3, linewidth=1)
    current_line, = ax2.plot([], [], 'r-', linewidth=2)
    current_point, = ax2.plot([], [], 'ro', markersize=8)
    
    def animate(frame):
        # Update trajectory
        if frame < len(trajectory):
            traj_x = [s.x for s in trajectory[:frame+1]]
            traj_y = [s.y for s in trajectory[:frame+1]]
            line.set_data(traj_x, traj_y)
            point.set_data([traj_x[-1]], [traj_y[-1]])
            
            # Update action plot
            if frame < len(actions):
                current_line.set_data(range(frame+1), action_mags[:frame+1])
                current_point.set_data([frame], [action_mags[frame]])
        
        return line, point, current_line, current_point
    
    anim = animation.FuncAnimation(fig, animate, frames=len(trajectory), 
                                  interval=100, blit=True, repeat=True)
    
    if save_path:
        if save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=10)
        elif save_path.endswith('.mp4'):
            anim.save(save_path, writer='ffmpeg', fps=10)
        print(f"Animation saved to {save_path}")
    
    plt.show()
    return anim
    print(f"Total demonstrations: {len(data)}")
    print(f"Total action samples: {len(all_actions)}")
    print(f"Chunk size: {chunk_size}")
    print(f"Success rate: {success_counts/len(data)*100:.1f}%")
    print(f"Collision rate: {collision_counts/len(data)*100:.1f}%")
    print(f"Mean final distance: {np.mean(distances_to_target):.3f}")
    print(f"Mean trajectory length: {np.mean(trajectory_lengths):.3f}")
    print(f"Action range X: [{all_actions[:, 0].min():.2f}, {all_actions[:, 0].max():.2f}]")
    print(f"Action range Y: [{all_actions[:, 1].min():.2f}, {all_actions[:, 1].max():.2f}]")
    print("="*50)

def create_expert_demonstration_animation(
    data: List[Tuple[Observation, np.ndarray]], 
    env: SimpleEnvironment,
    demo_idx: int = 0,
    save_path: Optional[str] = None):
    """
    Create an animated visualization of a single expert demonstration.
    
    Args:
        data: List of (observation, action_sequence) pairs from expert
        env: Environment instance for dynamics simulation
        demo_idx: Index of demonstration to animate
        save_path: Optional path to save animation (as .gif or .mp4)
    """
    
    obs, actions = data[demo_idx]
    
    # Simulate full trajectory
    state = obs.robot_state
    trajectory = [state]
    
    for action in actions:
        state = env.step(state, action)
        trajectory.append(state)
    
    # Setup figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left plot: trajectory
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(-5, 5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f'Expert Demo {demo_idx+1}: Trajectory Animation')
    
    # Draw static elements
    for ox, oy, radius in obs.obstacles:
        circle = Circle((ox, oy), radius, color='red', alpha=0.4)
        ax1.add_patch(circle)
    
    ax1.plot(obs.target_pos[0], obs.target_pos[1], 'r*', 
            markersize=15, markeredgecolor='darkred')
    
    # Initialize trajectory line
    line, = ax1.plot([], [], 'b-', linewidth=2)
    point, = ax1.plot([], [], 'go', markersize=10)
    
    # Right plot: action magnitudes
    ax2.set_xlim(0, len(actions))
    ax2.set_ylim(0, max(np.linalg.norm(a) for a in actions) * 1.2)
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Action Magnitude')
    ax2.set_title('Action Magnitude Over Time')
    ax2.grid(True, alpha=0.3)
    
    action_mags = [np.linalg.norm(a) for a in actions]
    ax2.plot(range(len(actions)), action_mags, 'gray', alpha=0.3, linewidth=1)
    current_line, = ax2.plot([], [], 'r-', linewidth=2)
    current_point, = ax2.plot([], [], 'ro', markersize=8)
    
    def animate(frame):
        # Update trajectory
        if frame < len(trajectory):
            traj_x = [s.x for s in trajectory[:frame+1]]
            traj_y = [s.y for s in trajectory[:frame+1]]
            line.set_data(traj_x, traj_y)
            point.set_data([traj_x[-1]], [traj_y[-1]])
            
            # Update action plot
            if frame < len(actions):
                current_line.set_data(range(frame+1), action_mags[:frame+1])
                current_point.set_data([frame], [action_mags[frame]])
        
        return line, point, current_line, current_point
    
    anim = animation.FuncAnimation(fig, animate, frames=len(trajectory), 
                                  interval=100, blit=True, repeat=True)
    
    if save_path:
        if save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=10)
        elif save_path.endswith('.mp4'):
            anim.save(save_path, writer='ffmpeg', fps=10)
        print(f"Animation saved to {save_path}")
    
    plt.show()
    return anim
    """
    Main training and evaluation function.
    
    Args:
        model_type: One of 'Simple MLP', 'Transformer', or 'CVAE'
        num_trajectories: Number of expert trajectories to generate
        num_epochs: Number of training epochs
    """
    print("=" * 70)
    print("ACTION CHUNKING NEURAL NETWORK TRAINING")
    print("=" * 70)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    print(f"\nSelected model: {model_type}")
    
    # Configuration
    obs_dim = 18  # 4 (robot) + 2 (target) + 12 (obstacles)
    action_dim = 2  # 2D acceleration
    chunk_size = 10  # Predict 10 future actions
    
    # Create environment
    env = SimpleEnvironment()
    
    # Generate training data
    print(f"\n1. Generating {num_trajectories} expert demonstrations...")
    data = generate_expert_trajectory(env, chunk_size=chunk_size, num_trajectories=num_trajectories)
    
    # Create datasets with device
    train_size = int(0.9 * len(data))
    train_data = data[:train_size]
    val_data = data[train_size:]
    
    train_dataset = ActionChunkingDataset(train_data, device=device)
    val_dataset = ActionChunkingDataset(val_data, device=device)
    
    print(f"   Generated {len(data)} total samples")
    print(f"   Training: {len(train_dataset)}, Validation: {len(val_dataset)}")
    
    # Create selected model with larger capacity
    if model_type == 'Simple MLP':
        model = SimpleActionChunkingNetwork(obs_dim, action_dim, chunk_size, hidden_dim=512)
    elif model_type == 'Transformer':
        model = ActionChunkingTransformer(obs_dim, action_dim, chunk_size, hidden_dim=256, n_heads=8)
    elif model_type == 'CVAE':
        model = CVAEActionChunking(obs_dim, action_dim, chunk_size, latent_dim=32, hidden_dim=512)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    print(f"\n2. Training {model_type}...")
    use_cvae = (model_type == 'CVAE')
    
    # Adjusted hyperparameters for better performance
    losses = train_action_chunking_model(
        model, train_dataset, 
        num_epochs=num_epochs,
        batch_size=128 if device.type == 'cuda' else 64,  # Larger batch for GPU
        learning_rate=3e-4,  # Slightly lower learning rate
        use_cvae=use_cvae,
        device=device
    )
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses, linewidth=2)
    plt.title(f'{model_type} Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Test on multiple scenarios
    print("\n3. Evaluating model performance...")
    test_scenarios = ['default', 'corridor', 'random']
    
    for scenario in test_scenarios:
        print(f"\n   Testing scenario: {scenario}")
        visualize_action_chunking(model, env, use_ensemble=True, test_case=scenario, device=device)
    
    # Compare with and without temporal ensemble
    print("\n4. Comparing with/without temporal ensemble...")
    
    print("\n   Without ensemble:")
    visualize_action_chunking(model, env, use_ensemble=False, test_case='default', device=device)
    
    print("\n   With ensemble:")
    visualize_action_chunking(model, env, use_ensemble=True, test_case='default', device=device)
    
    # Save model
    save_path = f'{model_type.replace(" ", "_").lower()}_model.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\n5. Model saved to {save_path}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    return model, losses

if __name__ == "__main__":
    # You can change these parameters:
    # model_type: 'Simple MLP', 'Transformer', or 'CVAE'
    # num_trajectories: more data = better performance (try 1000-2000 for best results)
    # num_epochs: more epochs = better training (try 200+ for best results)
    # create_animation: whether to show animated expert demo (set False for faster execution)
    
    model, losses = main(
        model_type='Simple MLP',  # Change this to select different model
        num_trajectories=800,     # Increased for better training
        num_epochs=150,           # Increased for better convergence
        create_animation=True     # Show animated expert demonstration
    )
