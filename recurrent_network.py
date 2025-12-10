"""
Simple Recurrent Neural Network for MNIST Evolution
- Input neurons: 64 (8x8 MNIST)
- Recurrent neurons: 128
- Output neurons: 10 (Softmax)
"""

import numpy as np
import random
from typing import Tuple, List

class RecurrentNetwork:
    """
    A simple recurrent neural network evolved using genetic algorithms.
    """
    
    def __init__(self, input_size: int = 64, recurrent_size: int = 128, output_size: int = 10, activation_mode: str = 'skew_tent'):
        self.input_size = input_size
        self.recurrent_size = recurrent_size
        self.output_size = output_size
        self.activation_mode = activation_mode
        
        # Fixed parameters
        self.leak_rate = 0.2  # Fixed time constant
        
        # Initialize weights
        # Input -> Recurrent
        self.w_in = np.random.normal(0, 0.5, (input_size, recurrent_size))
        self.mask_in = np.random.random((input_size, recurrent_size)) < 0.2
        self.w_in[~self.mask_in] = 0
        
        # Recurrent -> Recurrent
        self.w_rec = np.random.normal(0, 0.5, (recurrent_size, recurrent_size))
        self.mask_rec = np.random.random((recurrent_size, recurrent_size)) < 0.1
        np.fill_diagonal(self.mask_rec, False) # No self-loops
        self.w_rec[~self.mask_rec] = 0
        
        # Spectral radius scaling for stability
        try:
            eigenvalues = np.linalg.eigvals(self.w_rec)
            max_eig = np.max(np.abs(eigenvalues))
            if max_eig > 0:
                self.w_rec *= (0.95 / max_eig)
        except:
            pass

        # Recurrent -> Output
        self.w_out = np.random.normal(0, 0.5, (recurrent_size, output_size))
        self.mask_out = np.random.random((recurrent_size, output_size)) < 0.3
        self.w_out[~self.mask_out] = 0

    def forward(self, inputs: np.ndarray, steps: int = 10) -> np.ndarray:
        """
        Forward pass through the network.
        Returns the final output probabilities.
        """
        is_batch = inputs.ndim > 1
        batch_size = inputs.shape[0] if is_batch else 1
        
        # Initialize hidden state
        h = np.zeros((batch_size, self.recurrent_size)) if is_batch else np.zeros(self.recurrent_size)
        
        # Run for fixed steps
        for _ in range(steps):
            # Calculate total input to hidden units
            # Input contribution
            in_act = np.dot(inputs, self.w_in)
            # Recurrent contribution
            rec_act = np.dot(h, self.w_rec)
            
            total_in = in_act + rec_act
            
            # Activation Function Selection
            if self.activation_mode == 'sigmoid':
                # Standard Sigmoid
                act = 1.0 / (1.0 + np.exp(-np.clip(total_in, -20, 20)))
            else:
                # Skew Tent Map with Sigmoid Squashing (Default)
                act = self._skew_tent(total_in)
            
            # Leaky update
            h = (1 - self.leak_rate) * h + self.leak_rate * act
            
        # Output layer
        out_logits = np.dot(h, self.w_out)
        
        # Softmax
        if is_batch:
            exp_x = np.exp(out_logits - np.max(out_logits, axis=1, keepdims=True))
            return exp_x / np.sum(exp_x, axis=1, keepdims=True)
        else:
            exp_x = np.exp(out_logits - np.max(out_logits))
            return exp_x / np.sum(exp_x)

    def _skew_tent(self, x: np.ndarray, a: float = 0.7) -> np.ndarray:
        """
        Skew Tent Map activation function with Sigmoid squashing.
        """
        # Squash input to (0, 1) - Biologically plausible saturation
        x_squashed = 1.0 / (1.0 + np.exp(-x))
        
        # Vectorized implementation of Tent Map
        return np.where(x_squashed < a, 
                       x_squashed / a, 
                       (1 - x_squashed) / (1 - a))

    def get_num_connections(self):
        return self.mask_in.sum() + self.mask_rec.sum() + self.mask_out.sum()

    def mutate(self, mutation_rate=0.05, mutation_power=0.1):
        """Simple mutation of weights and structure."""
        # Mutate Input weights
        self._mutate_matrix(self.w_in, self.mask_in, mutation_rate, mutation_power)
        # Mutate Recurrent weights
        self._mutate_matrix(self.w_rec, self.mask_rec, mutation_rate, mutation_power, no_diag=True)
        # Mutate Output weights
        self._mutate_matrix(self.w_out, self.mask_out, mutation_rate, mutation_power)

    def _mutate_matrix(self, w, mask, rate, power, no_diag=False):
        rows, cols = w.shape
        
        # 1. Weight perturbation
        # Mutate existing connections
        perturb_mask = mask & (np.random.random((rows, cols)) < rate)
        w[perturb_mask] += np.random.normal(0, power, perturb_mask.sum())
        
        # 2. Structural mutation (Add/Remove)
        # Add connection
        add_mask = ~mask & (np.random.random((rows, cols)) < (rate * 0.1))
        if no_diag: np.fill_diagonal(add_mask, False)
        mask[add_mask] = True
        w[add_mask] = np.random.normal(0, 0.5, add_mask.sum())
        
        # Remove connection
        rem_mask = mask & (np.random.random((rows, cols)) < (rate * 0.1))
        mask[rem_mask] = False
        w[rem_mask] = 0
        
        # Clean up weights
        w[~mask] = 0
        np.clip(w, -10, 10, out=w)

    def crossover(self, other):
        """Simple uniform crossover."""
        # Inherit activation mode from self (parent 1)
        child = RecurrentNetwork(self.input_size, self.recurrent_size, self.output_size, activation_mode=self.activation_mode)
        
        # Helper to mix matrices
        def mix(w1, m1, w2, m2):
            # 50/50 mix
            mask = np.random.random(w1.shape) < 0.5
            new_w = np.where(mask, w1, w2)
            new_m = np.where(mask, m1, m2)
            # Ensure consistency
            new_w[~new_m] = 0
            return new_w, new_m

        child.w_in, child.mask_in = mix(self.w_in, self.mask_in, other.w_in, other.mask_in)
        child.w_rec, child.mask_rec = mix(self.w_rec, self.mask_rec, other.w_rec, other.mask_rec)
        child.w_out, child.mask_out = mix(self.w_out, self.mask_out, other.w_out, other.mask_out)
        
        # Clean up diagonal for recurrent
        np.fill_diagonal(child.mask_rec, False)
        child.w_rec[~child.mask_rec] = 0
        
        return child

    def copy(self):
        new_net = RecurrentNetwork(self.input_size, self.recurrent_size, self.output_size, activation_mode=self.activation_mode)
        new_net.w_in = self.w_in.copy()
        new_net.mask_in = self.mask_in.copy()
        new_net.w_rec = self.w_rec.copy()
        new_net.mask_rec = self.mask_rec.copy()
        new_net.w_out = self.w_out.copy()
        new_net.mask_out = self.mask_out.copy()
        return new_net
