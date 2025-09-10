#!/usr/bin/env python3
"""
Test script for SQD (Sample-based Quantum Diagonalization) implementation in EBT.
"""

import torch
import sys
import os

# Add the current directory to the Python path
sys.path.append('/home/runner/work/EBT/EBT')

def test_sqd_import():
    """Test that SQD module can be imported."""
    try:
        from model.quantum_sqd import create_sqd_energy_minimizer
        print("✓ SQD module imported successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to import SQD module: {e}")
        return False

def test_sqd_creation():
    """Test creating SQD energy minimizer."""
    try:
        from model.quantum_sqd import create_sqd_energy_minimizer
        
        # Mock hyperparameters
        class MockHparams:
            def __init__(self):
                self.sqd_num_samples = 100
                self.sqd_samples_per_batch = 50
                self.sqd_max_iterations = 3
                self.sqd_energy_tolerance = 1e-3
                self.embedding_dim = 64
        
        hparams = MockHparams()
        vocab_size = 1000
        embedding_dim = 64
        
        sqd_minimizer = create_sqd_energy_minimizer(hparams, vocab_size, embedding_dim)
        print("✓ SQD energy minimizer created successfully")
        print(f"  - Vocab size: {vocab_size}")
        print(f"  - Embedding dim: {embedding_dim}")
        print(f"  - Quantum samples: {sqd_minimizer.num_quantum_samples}")
        return True
    except Exception as e:
        print(f"✗ Failed to create SQD energy minimizer: {e}")
        return False

def test_sqd_forward():
    """Test SQD forward pass."""
    try:
        from model.quantum_sqd import create_sqd_energy_minimizer
        
        # Mock hyperparameters
        class MockHparams:
            def __init__(self):
                self.sqd_num_samples = 50
                self.sqd_samples_per_batch = 25
                self.sqd_max_iterations = 2
                self.sqd_energy_tolerance = 1e-3
                self.embedding_dim = 32
        
        hparams = MockHparams()
        vocab_size = 100
        embedding_dim = 32
        batch_size = 2
        seq_len = 4
        mcmc_steps = 2
        
        sqd_minimizer = create_sqd_energy_minimizer(hparams, vocab_size, embedding_dim)
        
        # Create mock inputs
        predicted_tokens = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)
        
        # Create mock energy function
        def mock_energy_function(predictions):
            # Simple quadratic energy function
            return torch.sum(predictions ** 2, dim=(1, 2), keepdim=True)
        
        # Test forward pass
        distributions, energies = sqd_minimizer(predicted_tokens, mock_energy_function, mcmc_steps)
        
        print("✓ SQD forward pass completed successfully")
        print(f"  - Input shape: {predicted_tokens.shape}")
        print(f"  - Output distributions: {len(distributions)} steps")
        print(f"  - Output energies: {len(energies)} steps")
        print(f"  - Distribution shape: {distributions[0].shape}")
        print(f"  - Energy shape: {energies[0].shape}")
        return True
    except Exception as e:
        print(f"✗ Failed SQD forward pass: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_quantum_components():
    """Test individual quantum components."""
    try:
        from model.quantum_sqd import (
            MockQuantumSampler, QuantumHamiltonianProjector, 
            SelfConsistentConfigurationRecovery
        )
        
        vocab_size = 50
        device = torch.device('cpu')
        
        # Test quantum sampler
        sampler = MockQuantumSampler(vocab_size, shots=100)
        samples = sampler.sample()
        print(f"✓ Quantum sampler: generated {samples.shape} samples")
        
        # Test Hamiltonian projector
        projector = QuantumHamiltonianProjector(vocab_size, 32, device)
        basis_states = torch.randint(0, 2, (10, vocab_size), dtype=torch.float32)
        ham_matrix, eigenvals = projector.project_hamiltonian(basis_states)
        print(f"✓ Hamiltonian projector: {ham_matrix.shape} matrix, {len(eigenvals)} eigenvalues")
        
        # Test configuration recovery
        recovery = SelfConsistentConfigurationRecovery(vocab_size, max_iterations=3)
        raw_samples = torch.randint(0, 2, (20, vocab_size), dtype=torch.float32)
        recovered, occupancies = recovery.recover_configurations(raw_samples)
        print(f"✓ Configuration recovery: {recovered.shape} recovered, {occupancies.shape} occupancies")
        
        return True
    except Exception as e:
        print(f"✗ Failed quantum components test: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Testing SQD (Sample-based Quantum Diagonalization) Implementation")
    print("=" * 60)
    
    tests = [
        test_sqd_import,
        test_sqd_creation,
        test_quantum_components,
        test_sqd_forward,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        print(f"\nRunning {test.__name__}...")
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! SQD implementation is working.")
        return 0
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return 1

if __name__ == "__main__":
    exit(main())