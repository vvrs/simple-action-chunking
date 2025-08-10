"""
Temporal ensemble for smooth action execution.
"""

import numpy as np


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