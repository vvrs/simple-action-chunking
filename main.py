"""
Main training and evaluation script for action chunking neural networks.

This script demonstrates how neural networks learn to predict action sequences
for a simple 2D navigation task with obstacles.

Usage:
    python main.py --model simple_mlp --epochs 150 --trajectories 800
    python main.py --model transformer --epochs 100 --trajectories 1000
    python main.py --model cvae --epochs 200 --trajectories 500
"""

import torch
import matplotlib.pyplot as plt
import argparse
from action_chunking.environment.core import SimpleEnvironment
from action_chunking.data_generation.expert import generate_expert_trajectory, ActionChunkingDataset
from action_chunking.models.simple_mlp import SimpleActionChunkingNetwork
from action_chunking.models.transformer import ActionChunkingTransformer
from action_chunking.models.cvae import CVAEActionChunking
from action_chunking.training.trainer import train_action_chunking_model
from action_chunking.visualization.evaluator import visualize_action_chunking


def main(model_type: str = 'simple_mlp', num_trajectories: int = 800, 
         num_epochs: int = 150, batch_size: int = None):
    """
    Main training and evaluation function.
    
    Args:
        model_type: One of 'simple_mlp', 'transformer', or 'cvae'
        num_trajectories: Number of expert trajectories to generate
        num_epochs: Number of training epochs
        batch_size: Batch size (auto-selected if None)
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
    
    # Auto-select batch size if not provided
    if batch_size is None:
        batch_size = 128 if device.type == 'cuda' else 64
    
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
    
    # Create selected model
    if model_type == 'simple_mlp':
        model = SimpleActionChunkingNetwork(obs_dim, action_dim, chunk_size, hidden_dim=512)
        use_cvae = False
    elif model_type == 'transformer':
        model = ActionChunkingTransformer(obs_dim, action_dim, chunk_size, hidden_dim=256, n_heads=8)
        use_cvae = False
    elif model_type == 'cvae':
        model = CVAEActionChunking(obs_dim, action_dim, chunk_size, latent_dim=32, hidden_dim=512)
        use_cvae = True
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Model parameters: {total_params:,} (trainable: {trainable_params:,})")
    
    # Train model
    print(f"\n2. Training {model_type}...")
    
    # Adjusted hyperparameters for better performance
    losses = train_action_chunking_model(
        model, train_dataset, 
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=3e-4,  # Slightly lower learning rate
        use_cvae=use_cvae,
        device=device
    )
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses, linewidth=2)
    plt.title(f'{model_type.title()} Training Loss')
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
    save_path = f'{model_type}_model.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\n5. Model saved to {save_path}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    return model, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train action chunking neural networks')
    parser.add_argument('--model', type=str, default='simple_mlp',
                        choices=['simple_mlp', 'transformer', 'cvae'],
                        help='Model architecture to use')
    parser.add_argument('--trajectories', type=int, default=800,
                        help='Number of expert trajectories to generate')
    parser.add_argument('--epochs', type=int, default=150,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (auto-selected if not provided)')
    
    args = parser.parse_args()
    
    # Run training
    model, losses = main(
        model_type=args.model,
        num_trajectories=args.trajectories,
        num_epochs=args.epochs,
        batch_size=args.batch_size
    )