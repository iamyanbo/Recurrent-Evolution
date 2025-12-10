"""
MNIST classification task with 8x8 downsampled images.
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from recurrent_network import RecurrentNetwork

class MNIST8x8Task:
    def __init__(self):
        # Load sklearn digits (8x8 MNIST-like dataset)
        digits = load_digits()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            digits.data, digits.target, test_size=0.2, random_state=42
        )
        
        # Normalize to [0, 1]
        self.X_train = X_train / 16.0
        self.X_test = X_test / 16.0
        self.y_train = y_train
        self.y_test = y_test
        
        print(f"Train samples: {len(self.X_train)}, Test samples: {len(self.X_test)}")
        print(f"Input shape: {self.X_train.shape[1]} (8x8 flattened)")
    
    def evaluate_network(self, network: RecurrentNetwork, use_test: bool = False, num_samples: int = None) -> float:
        X = self.X_test if use_test else self.X_train
        y = self.y_test if use_test else self.y_train
        
        if num_samples is not None:
            indices = np.random.choice(len(X), min(num_samples, len(X)), replace=False)
            X = X[indices]
            y = y[indices]
        
        # Run network
        outputs = network.forward(X)
        predictions = np.argmax(outputs, axis=1)
        return np.mean(predictions == y)
    
    def evaluate_network_fitness(self, network: RecurrentNetwork, num_samples: int = 100) -> float:
        # Sample batch
        X = self.X_train
        y = self.y_train
        
        if num_samples is not None and len(X) > num_samples:
            indices = np.random.choice(len(X), num_samples, replace=False)
            X = X[indices]
            y = y[indices]
        
        # Run network
        outputs = network.forward(X)
        predictions = np.argmax(outputs, axis=1)
        return np.mean(predictions == y)

class FitnessFunction:
    """Picklable fitness function for multiprocessing."""
    def __init__(self, task: MNIST8x8Task, num_samples: int = 100):
        self.task = task
        self.num_samples = num_samples
    
    def __call__(self, network: RecurrentNetwork) -> float:
        return self.task.evaluate_network_fitness(network, num_samples=self.num_samples)

def create_fitness_function(task: MNIST8x8Task, num_samples: int = 100):
    return FitnessFunction(task, num_samples)
