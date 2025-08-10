"""
Expert demonstration generation for action chunking training.
"""

import numpy as np
import torch
import random
from typing import List, Tuple
from ..environment.core import SimpleEnvironment, State, Observation


# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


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