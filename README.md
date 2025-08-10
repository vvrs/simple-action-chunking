# Action Chunking Neural Network

This project demonstrates how neural networks learn to predict action sequences for a simple 2D navigation task with obstacles. The code has been split into a modular structure for better organization and maintainability.

## Project Structure

```
simple_action_chunking/
├── action_chunking/                    # Main package
│   ├── __init__.py
│   ├── environment/                    # Environment and data structures
│   │   ├── __init__.py
│   │   └── core.py                    # State, Observation, SimpleEnvironment
│   ├── data_generation/               # Expert demonstration generation
│   │   ├── __init__.py
│   │   └── expert.py                  # Expert trajectory generation
│   ├── models/                        # Neural network architectures
│   │   ├── __init__.py
│   │   ├── simple_mlp.py             # Simple feedforward network
│   │   ├── transformer.py            # Transformer-based architecture
│   │   └── cvae.py                   # Conditional VAE
│   ├── training/                      # Training utilities
│   │   ├── __init__.py
│   │   ├── trainer.py                # Training loop
│   │   └── losses.py                 # Loss functions
│   └── visualization/                 # Evaluation and visualization
│       ├── __init__.py
│       ├── evaluator.py              # Model evaluation
│       └── temporal_ensemble.py      # Temporal ensemble for execution
├── action_chunking_env/               # Python virtual environment
├── main.py                           # Main training script
├── requirements.txt                  # Python dependencies
└── action_chuking_example.py         # Original single file (for reference)
```

## Setup Instructions

### 1. Virtual Environment Setup
The virtual environment has already been created:
```bash
# Activate the virtual environment
source action_chunking_env/bin/activate

# Dependencies are already installed, but if you need to reinstall:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib
```

### 2. Running the Code

#### Basic Usage
```bash
source action_chunking_env/bin/activate
python main.py --model simple_mlp --epochs 150 --trajectories 800
```

#### Available Options
```bash
python main.py --help
```

- `--model`: Choose from `simple_mlp`, `transformer`, or `cvae`
- `--trajectories`: Number of expert trajectories to generate (default: 800)
- `--epochs`: Number of training epochs (default: 150)
- `--batch_size`: Batch size (auto-selected if not provided)

#### Examples
```bash
# Train a simple MLP model
python main.py --model simple_mlp --epochs 150 --trajectories 800

# Train a transformer model
python main.py --model transformer --epochs 100 --trajectories 1000

# Train a CVAE model
python main.py --model cvae --epochs 200 --trajectories 500
```

## Model Architectures

### 1. Simple MLP (`simple_mlp`)
- Basic feedforward network
- Encoder-decoder architecture
- Fast training and inference
- Good for simple scenarios

### 2. Transformer (`transformer`)
- Uses self-attention mechanism
- Better at modeling temporal dependencies
- More parameters, slower training
- Better performance on complex scenarios

### 3. Conditional VAE (`cvae`)
- Handles multimodality in demonstrations
- Uses variational inference
- Good for diverse behavior modeling
- Requires more training data

## Features

### Expert Demonstration Generation
- Physics-based controller with obstacle avoidance
- Realistic human-like behavior with noise
- Configurable number of trajectories and chunk sizes

### Training Features
- Multiple loss functions (MSE, weighted MSE, VAE loss)
- Mixed precision training (CPU/GPU)
- Learning rate scheduling
- Gradient clipping for stability

### Evaluation and Visualization
- Multiple test scenarios (default, corridor, random)
- Temporal ensemble for smooth execution
- Real-time trajectory visualization
- Performance metrics and collision detection

## Output

The training script will:
1. Generate expert demonstrations
2. Train the selected model
3. Show training loss plots
4. Test on multiple scenarios
5. Compare with/without temporal ensemble
6. Save the trained model

## Model Files

Trained models are saved as:
- `simple_mlp_model.pth`
- `transformer_model.pth`
- `cvae_model.pth`

## Dependencies

- Python 3.12+
- PyTorch 2.0+ (CPU version)
- NumPy 1.24+
- Matplotlib 3.7+

## Notes

- The virtual environment is configured with CPU-only PyTorch for faster setup
- For GPU training, reinstall PyTorch with CUDA support
- Adjust hyperparameters in `main.py` for better performance
- The original single file is preserved as `action_chuking_example.py` for reference