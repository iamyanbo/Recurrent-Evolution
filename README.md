# Recurrent Evolutionary Neural Network for MNIST

A biologically-inspired recurrent neural network that evolves to classify MNIST digits (8x8 downsampled).

## Architecture

- **Input Layer**: 64 neurons (8×8 MNIST images, flattened)
  - No connections between input neurons
  
- **Recurrent Layer**: 128 neurons (2× input size)
  - Fully recurrent connections allowed
  - No self-loops (no neuron connects to itself)
  - Iteratively activates for a fixed number of steps (default: 10)
  
- **Output Layer**: 10 neurons (MNIST classes 0-9)
  - No connections between output neurons

## Connectivity Rules

✅ Allowed:
- Input → Recurrent
- Recurrent ↔ Recurrent (bidirectional)
- Recurrent → Output

❌ Not Allowed:
- Input → Input
- Input → Output (must go through recurrent layer)
- Output → Output
- Self-loops (neuron → same neuron)

## Evolution Strategy

- **Population Size**: 100 networks (default)
- **Elite Selection**: Top 10% (default, configurable) survive unchanged
- **Tournament Selection**: Best performers more likely to reproduce
- **Crossover**: Offspring inherit connections from both parents
- **Mutation**: 
  - Structural: Add/remove connections (10% probability)
  - Weights: Gaussian noise to existing weights (30% probability)

## Recurrent Processing

The recurrent layer processes inputs over a fixed number of iterations (default: 10 steps). During each iteration:
1. Hidden states receive input from both the input layer and recurrent connections
2. States are updated using a leaky integration scheme with leak rate 0.2
3. After all iterations complete, the final hidden state is used to compute the output

The network uses either sigmoid or skew tent map activation functions, configurable via the `activation_mode` parameter.

## Activation Functions & Results

### Sigmoid (Original Implementation)
The original implementation uses the standard sigmoid activation function.

![Sigmoid Evolution Progress](evolution_progress_sigmoid.png)

### Skew Tent (Spiking-Inspired)
To better mimic biological spiking behavior, a skew tent map activation function was introduced. While the skew tent function can initially appear to perform better, these improvements can also be attributed to the random nature of mutation in the evolutionary process.

![Skew Tent Evolution Progress](evolution_progress_skew_tent.png)

## Usage

```bash
python evolve_recurrent.py
```

This will:
1. Load the 8×8 MNIST dataset (sklearn digits)
2. Evolve 100 networks for up to 5000 generations (with early stopping)
3. Save evolution progress to `evolution_progress.png`
4. Print final train/test accuracy

## Files

- `recurrent_network.py`: Core recurrent network implementation
- `evolution.py`: Evolutionary algorithm with multiprocessing support
- `mnist_task.py`: MNIST 8×8 dataset loading and evaluation
- `evolve_recurrent.py`: Main training script
- `README.md`: This file

## Dependencies

```bash
pip install numpy matplotlib scikit-learn
```
