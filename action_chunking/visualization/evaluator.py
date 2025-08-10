"""
Model evaluation and visualization.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
from typing import Optional
from ..environment.core import SimpleEnvironment, State, Observation
from ..models.cvae import CVAEActionChunking
from .temporal_ensemble import TemporalEnsemble


def visualize_action_chunking(model: torch.nn.Module, env: SimpleEnvironment, 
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