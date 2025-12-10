"""
Simple Evolution Algorithm for Recurrent Networks.
"""

import numpy as np
import random
from typing import List, Callable
from recurrent_network import RecurrentNetwork
from multiprocessing import Pool, cpu_count

class RecurrentEvolution:
    def __init__(self, population_size=100, input_size=64, recurrent_size=128, output_size=10, elite_ratio=0.1, activation_mode='skew_tent', num_workers=None):
        self.population_size = population_size
        self.elite_size = max(1, int(population_size * elite_ratio))
        self.activation_mode = activation_mode
        
        # Determine number of worker processes
        if num_workers is None:
            self.num_workers = max(1, cpu_count() - 1)  # Leave 1 core free
        else:
            self.num_workers = num_workers
        
        # Initialize population
        self.population = [
            RecurrentNetwork(input_size, recurrent_size, output_size, activation_mode=activation_mode)
            for _ in range(population_size)
        ]
        
        self.generation = 0
        self.history = {'best': [], 'avg': []}

    def evolve(self, fitness_function, num_generations=100, verbose=True, patience=100, min_delta=0.001):
        """Run evolution loop with early stopping and parallel fitness evaluation."""
        best_overall_fitness = -float('inf')
        generations_without_improvement = 0
        
        if verbose:
            print(f"Using {self.num_workers} worker processes for parallel evaluation")
        
        for gen in range(num_generations):
            self.generation = gen
            
            # 1. Evaluate Fitness (Parallelized)
            if self.num_workers > 1:
                with Pool(processes=self.num_workers) as pool:
                    fitnesses = pool.map(fitness_function, self.population)
            else:
                fitnesses = [fitness_function(net) for net in self.population]
            
            # Stats
            best_fit = max(fitnesses)
            avg_fit = sum(fitnesses) / len(fitnesses)
            self.history['best'].append(best_fit)
            self.history['avg'].append(avg_fit)
            
            if verbose and gen % 10 == 0:
                print(f"Gen {gen}: Best={best_fit:.4f}, Avg={avg_fit:.4f}")
            
            # Early Stopping Check
            if best_fit > (best_overall_fitness + min_delta):
                best_overall_fitness = best_fit
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
                
            if generations_without_improvement >= patience:
                if verbose:
                    print(f"\nEarly stopping triggered at generation {gen}!")
                    print(f"No improvement for {patience} generations.")
                    print(f"Best fitness: {best_overall_fitness:.4f}")
                break
            
            # 2. Selection (Elitism + Tournament)
            sorted_idx = np.argsort(fitnesses)[::-1]
            
            new_pop = []
            
            # Elitism
            for i in range(self.elite_size):
                new_pop.append(self.population[sorted_idx[i]].copy())
                
            # Fill rest
            while len(new_pop) < self.population_size:
                # Tournament Selection
                p1 = self._tournament(fitnesses)
                p2 = self._tournament(fitnesses)
                
                # Crossover
                child = p1.crossover(p2)
                
                # Mutation
                child.mutate(mutation_rate=0.02, mutation_power=0.1)
                
                new_pop.append(child)
                
            self.population = new_pop

    def _tournament(self, fitnesses, size=5):
        candidates = random.sample(range(self.population_size), size)
        winner_idx = max(candidates, key=lambda i: fitnesses[i])
        return self.population[winner_idx]

    def get_best_network(self, fitness_function):
        fitnesses = [fitness_function(net) for net in self.population]
        best_idx = np.argmax(fitnesses)
        return self.population[best_idx]
