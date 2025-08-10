"""
Environment and data structures for action chunking demonstration.
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import Tuple, List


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