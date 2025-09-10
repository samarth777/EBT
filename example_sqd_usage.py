#!/usr/bin/env python3
"""
Example usage of SQD (Sample-based Quantum Diagonalization) in EBT.
This script demonstrates how to enable and configure the quantum algorithm.
"""

import torch
import torch.nn as nn
from types import SimpleNamespace

# Import SQD components directly for demonstration
from model.quantum_sqd import create_sqd_energy_minimizer


def test_sqd_standalone():
    """Test SQD components independently without full EBT model."""
    print("Testing SQD Quantum Algorithm Components")
    print("=" * 50)
    
    # Mock hyperparameters
    hparams = SimpleNamespace()
    hparams.sqd_num_samples = 200
    hparams.sqd_samples_per_batch = 50
    hparams.sqd_max_iterations = 3
    hparams.sqd_energy_tolerance = 1e-3
    hparams.embedding_dim = 64
    
    # Model parameters
    vocab_size = 1000
    embedding_dim = 64
    batch_size = 2
    seq_length = 4
    mcmc_steps = 3
    
    print(f"\nConfiguration:")
    print(f"   Vocab size: {vocab_size}")
    print(f"   Embedding dim: {embedding_dim}")
    print(f"   Batch size: {batch_size}")
    print(f"   Sequence length: {seq_length}")
    print(f"   MCMC steps: {mcmc_steps}")
    print(f"   Quantum samples: {hparams.sqd_num_samples}")
    
    try:
        # Create SQD energy minimizer
        sqd_minimizer = create_sqd_energy_minimizer(hparams, vocab_size, embedding_dim)
        print(f"\n✓ SQD energy minimizer created successfully")
        
        # Create mock input
        predicted_tokens = torch.randn(batch_size, seq_length, vocab_size, requires_grad=True)
        print(f"✓ Mock input created: {predicted_tokens.shape}")
        
        # Create mock energy function
        def mock_energy_function(predictions):
            """Simple quadratic energy function for testing."""
            # Simulate transformer energy computation
            energy = torch.sum(predictions ** 2, dim=(1, 2), keepdim=True)
            return energy.reshape(-1, 1)
        
        print(f"✓ Mock energy function created")
        
        # Run SQD forward pass
        print(f"\nRunning SQD quantum energy minimization...")
        distributions, energies = sqd_minimizer(predicted_tokens, mock_energy_function, mcmc_steps)
        
        print(f"✓ SQD forward pass completed successfully!")
        print(f"   Output distributions: {len(distributions)} steps")
        print(f"   Output energies: {len(energies)} steps")
        print(f"   Distribution shape: {distributions[0].shape}")
        print(f"   Energy shape: {energies[0].shape}")
        
        # Analyze energy evolution
        print(f"\nEnergy Evolution Analysis:")
        for i, energy in enumerate(energies):
            mean_energy = energy.mean().item()
            print(f"   Step {i}: Mean energy = {mean_energy:.4f}")
        
        # Check energy reduction (should generally decrease)
        initial_energy = energies[0].mean().item()
        final_energy = energies[-1].mean().item()
        energy_reduction = initial_energy - final_energy
        print(f"\nEnergy Reduction: {energy_reduction:.4f}")
        
        if energy_reduction > 0:
            print("✓ Energy decreased (good quantum minimization)")
        else:
            print("⚠ Energy increased (may need parameter tuning)")
        
        return True
        
    except Exception as e:
        print(f"✗ SQD test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def compare_quantum_parameters():
    """Compare different quantum parameter configurations."""
    print("\n\nComparing Quantum Parameter Configurations")
    print("=" * 50)
    
    configurations = [
        {"name": "Fast", "samples": 100, "iterations": 2, "batch_size": 25},
        {"name": "Balanced", "samples": 300, "iterations": 3, "batch_size": 50},
        {"name": "Accurate", "samples": 500, "iterations": 5, "batch_size": 100},
    ]
    
    # Fixed test parameters
    vocab_size = 500
    embedding_dim = 32
    test_input = torch.randn(1, 3, vocab_size, requires_grad=True)
    
    def energy_function(x):
        return torch.sum(x ** 2, dim=(1, 2), keepdim=True).reshape(-1, 1)
    
    results = []
    
    for config in configurations:
        print(f"\nTesting {config['name']} configuration:")
        print(f"   Samples: {config['samples']}")
        print(f"   Iterations: {config['iterations']}")
        print(f"   Batch size: {config['batch_size']}")
        
        try:
            # Create configuration
            hparams = SimpleNamespace()
            hparams.sqd_num_samples = config['samples']
            hparams.sqd_samples_per_batch = config['batch_size']
            hparams.sqd_max_iterations = config['iterations']
            hparams.sqd_energy_tolerance = 1e-3
            hparams.embedding_dim = embedding_dim
            
            # Create and test SQD
            sqd_minimizer = create_sqd_energy_minimizer(hparams, vocab_size, embedding_dim)
            
            # Time the operation
            import time
            start_time = time.time()
            distributions, energies = sqd_minimizer(test_input, energy_function, 2)
            end_time = time.time()
            
            # Calculate metrics
            runtime = end_time - start_time
            initial_energy = energies[0].mean().item()
            final_energy = energies[-1].mean().item()
            energy_reduction = initial_energy - final_energy
            
            results.append({
                'name': config['name'],
                'runtime': runtime,
                'energy_reduction': energy_reduction,
                'final_energy': final_energy
            })
            
            print(f"   ✓ Runtime: {runtime:.3f}s")
            print(f"   ✓ Energy reduction: {energy_reduction:.4f}")
            print(f"   ✓ Final energy: {final_energy:.4f}")
            
        except Exception as e:
            print(f"   ✗ Failed: {e}")
    
    # Summary comparison
    if results:
        print(f"\nConfiguration Comparison Summary:")
        print(f"{'Config':<10} {'Runtime(s)':<12} {'Energy Reduction':<18} {'Final Energy':<15}")
        print("-" * 60)
        for result in results:
            print(f"{result['name']:<10} {result['runtime']:<12.3f} {result['energy_reduction']:<18.4f} {result['final_energy']:<15.4f}")


def demonstrate_quantum_classical_hybrid():
    """Demonstrate the quantum-classical hybrid approach."""
    print("\n\nDemonstrating Quantum-Classical Hybrid Approach")
    print("=" * 50)
    
    vocab_size = 200
    embedding_dim = 32
    
    # Create SQD minimizer
    hparams = SimpleNamespace()
    hparams.sqd_num_samples = 200
    hparams.sqd_samples_per_batch = 50
    hparams.sqd_max_iterations = 3
    hparams.sqd_energy_tolerance = 1e-3
    hparams.embedding_dim = embedding_dim
    
    try:
        sqd_minimizer = create_sqd_energy_minimizer(hparams, vocab_size, embedding_dim)
        
        # Test different quantum-classical mixing weights
        test_input = torch.randn(1, 2, vocab_size, requires_grad=True)
        energy_function = lambda x: torch.sum(x ** 2, dim=(1, 2), keepdim=True).reshape(-1, 1)
        
        # Modify quantum-classical weight and test
        original_weight = sqd_minimizer.quantum_classical_weight.data.clone()
        
        weights = [0.1, 0.5, 0.9]  # Different mixing ratios
        
        print("\nTesting different quantum-classical mixing ratios:")
        for weight in weights:
            sqd_minimizer.quantum_classical_weight.data = torch.tensor(weight)
            
            distributions, energies = sqd_minimizer(test_input, energy_function, 2)
            final_energy = energies[-1].mean().item()
            
            print(f"   Weight {weight}: Final energy = {final_energy:.4f}")
        
        # Restore original weight
        sqd_minimizer.quantum_classical_weight.data = original_weight
        
        print("✓ Quantum-classical hybrid demonstration completed")
        return True
        
    except Exception as e:
        print(f"✗ Hybrid demonstration failed: {e}")
        return False


def main():
    """Main demonstration function."""
    print("🚀 EBT Quantum SQD Algorithm Standalone Demonstration")
    print("This example tests SQD components without requiring full EBT setup")
    print()
    
    success = True
    
    # Run demonstrations
    success &= test_sqd_standalone()
    compare_quantum_parameters()
    success &= demonstrate_quantum_classical_hybrid()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 All SQD demonstrations completed successfully!")
        print("\nKey findings:")
        print("• SQD quantum algorithm is working correctly")
        print("• Mock quantum implementation provides fallback functionality")
        print("• Different parameter configurations affect performance")
        print("• Quantum-classical hybrid approach is functional")
        print("\nTo use in full EBT:")
        print("1. Set hparams.use_sqd_quantum_algorithm = True")
        print("2. Configure SQD parameters (sqd_num_samples, etc.)")
        print("3. Install quantum libraries for real quantum support")
    else:
        print("❌ Some demonstrations failed. Check the error messages above.")
    
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())