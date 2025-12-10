"""
Main script to evolve recurrent networks on MNIST 8x8.
Simplified version.
"""

import numpy as np
import matplotlib.pyplot as plt
from recurrent_network import RecurrentNetwork
from evolution import RecurrentEvolution
from mnist_task import MNIST8x8Task, create_fitness_function

def plot_progress(evolution, activation_mode='unknown', save_path='evolution_progress.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(evolution.history['best'], label='Best Fitness')
    plt.plot(evolution.history['avg'], label='Avg Fitness', alpha=0.7)
    plt.xlabel('Generation')
    plt.ylabel('Accuracy')
    plt.title(f'Evolution Progress (Activation: {activation_mode})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    print(f"Saved plot to {save_path}")

def main():
    print("=" * 60)
    print("Simple Recurrent Evolution for MNIST 8x8")
    print("=" * 60)
    
    # Load Data
    task = MNIST8x8Task()
    
    # Setup Evolution
    evolution = RecurrentEvolution(
        population_size=100,
        input_size=64,
        recurrent_size=128,
        output_size=10,
        elite_ratio=0.3,
        activation_mode='skew_tent',
        num_workers=4
    )
    # Fitness Function
    fitness_fn = create_fitness_function(task, num_samples=200)
    
    # Run
    print("\nStarting evolution...")
    evolution.evolve(fitness_fn, num_generations=5000, verbose=True, patience=10000)
    
    # Results
    print("\nEvolution complete!")
    best_net = evolution.get_best_network(fitness_fn)
    
    train_acc = task.evaluate_network(best_net, use_test=False)
    test_acc = task.evaluate_network(best_net, use_test=True)
    
    print(f"\nFinal Results:")
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy:  {test_acc:.4f}")
    print(f"  Connections:    {best_net.get_num_connections()}")
    
    plot_progress(evolution, activation_mode='skew_tent')

if __name__ == "__main__":
    main()
