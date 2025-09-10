# Quantum Sample-based Diagonalization (SQD) Integration

This document describes the integration of Sample-based Quantum Diagonalization (SQD) algorithm into the Energy-Based Transformers (EBT) framework, replacing the classical energy minimization approach with quantum algorithms.

## Overview

The SQD algorithm replaces the classical MCMC (Markov Chain Monte Carlo) energy minimization in EBT with a quantum approach inspired by quantum chemistry applications. This implementation is based on the [Qiskit SQD tutorial](https://docs.quantum.ibm.com/guides/sample-based-quantum-diagonalization) for chemistry applications, adapted for EBT's energy landscapes.

## Key Components

### 1. Quantum Sampling
- Uses quantum circuits to generate samples from the current prediction state
- Implements LUCJ (Local Unitary Cluster Jastrow) ansatz for hardware-efficient quantum circuits
- Falls back to classical sampling when quantum libraries are not available

### 2. Self-Consistent Configuration Recovery
- Post-processes noisy quantum samples to extract meaningful information
- Iteratively refines samples based on occupancy estimates
- Enforces symmetries and constraints (e.g., particle number conservation)

### 3. Hamiltonian Projection and Diagonalization
- Projects the EBT energy function into quantum subspaces
- Performs classical diagonalization in the projected space
- Finds ground state approximations for energy minimization

### 4. Quantum-Classical Hybrid Refinement
- Combines quantum results with classical neural network components
- Learnable parameters for optimal quantum-classical mixing
- Maintains compatibility with existing EBT architecture

## Usage

### Enabling SQD

To use the SQD quantum algorithm instead of classical MCMC, set the following hyperparameter:

```python
hparams.use_sqd_quantum_algorithm = True
```

### Configuration Parameters

The following parameters control the SQD algorithm behavior:

```python
# Number of quantum samples to generate
hparams.sqd_num_samples = 1000

# Samples per batch for processing
hparams.sqd_samples_per_batch = 300

# Maximum iterations for self-consistent recovery
hparams.sqd_max_iterations = 5

# Energy convergence tolerance
hparams.sqd_energy_tolerance = 1e-3
```

### Example Usage

```python
from model.nlp.ebt import EBT_NLP

# Configure hyperparameters
hparams.use_sqd_quantum_algorithm = True
hparams.sqd_num_samples = 500
hparams.sqd_max_iterations = 3

# Create model with SQD
model = EBT_NLP(hparams)

# The model will automatically use quantum energy minimization
# when use_sqd_quantum_algorithm is True
```

## Dependencies

### Required for Full Quantum Implementation

```bash
pip install qiskit qiskit-addon-sqd ffsim pyscf qiskit-ibm-runtime
```

### Graceful Fallback

The implementation includes mock quantum components that work without quantum libraries installed. This allows:
- Development and testing without quantum dependencies
- Gradual migration from classical to quantum algorithms
- Compatibility with existing EBT workflows

## Architecture Details

### Classical vs Quantum Energy Minimization

**Classical MCMC (Original):**
```python
# Gradient-based energy minimization
predicted_tokens_grad = torch.autograd.grad([energy_preds.sum()], [predicted_tokens])[0]
predicted_tokens = predicted_tokens - alpha * predicted_tokens_grad
```

**Quantum SQD (New):**
```python
# Quantum sampling and diagonalization
quantum_samples = self._quantum_sampling(predicted_tokens)
recovered_samples, occupancies = self.config_recovery.recover_configurations(quantum_samples)
ground_state = self._quantum_diagonalization(recovered_samples, energy_function)
```

### Integration Points

1. **Model Initialization**: SQD components are created alongside classical components
2. **Forward Pass**: Energy minimization method is selected based on `use_sqd_quantum_algorithm` flag
3. **Energy Function**: Shared between classical and quantum approaches
4. **Output Processing**: Maintains compatibility with existing loss calculations

## Performance Considerations

### Memory Usage
- Quantum Hamiltonian matrices scale as O(N²) where N is the number of samples
- Implementation includes memory optimizations for large vocabularies
- Reduced-size approximations for two-body interaction terms

### Computational Complexity
- Quantum sampling: O(shots × num_qubits)
- Configuration recovery: O(iterations × samples × vocab_size)
- Hamiltonian diagonalization: O(samples³)

### Hardware Requirements
- Works on classical computers with mock quantum implementation
- Can utilize real quantum hardware when libraries are available
- CUDA support for accelerated tensor operations

## Testing

Run the comprehensive test suite:

```bash
python test_sqd.py
```

This verifies:
- Import functionality
- Component creation
- Individual quantum components
- End-to-end forward pass

## Theoretical Background

### Sample-based Quantum Diagonalization

SQD is particularly effective for systems where the target eigenstate is sparse - the wave function is supported in a set of basis states whose size doesn't increase exponentially with problem size. This matches well with EBT's energy landscapes where optimal token predictions often have sparse, structured patterns.

### Quantum Advantage

The quantum approach potentially offers advantages through:
1. **Natural sampling**: Quantum circuits naturally generate samples from complex probability distributions
2. **Quantum superposition**: Explores multiple prediction states simultaneously
3. **Entanglement**: Captures correlations between tokens more effectively than classical sampling
4. **Hamiltonian structure**: Maps well to EBT's energy-based formulation

## Future Extensions

### Real Quantum Hardware
- Integration with IBM Quantum backends
- Circuit optimization for NISQ devices
- Error mitigation strategies

### Advanced Quantum Algorithms
- Variational Quantum Eigensolver (VQE) integration
- Quantum Approximate Optimization Algorithm (QAOA)
- Adiabatic quantum computing approaches

### Multi-Modal Support
- Extension to image and video EBT models
- Quantum convolutional operations
- Cross-modal quantum entanglement

## References

1. [Sample-based quantum diagonalization of a chemistry Hamiltonian](https://docs.quantum.ibm.com/guides/sample-based-quantum-diagonalization)
2. [Energy-Based Transformers are Scalable Learners and Thinkers](https://arxiv.org/abs/2507.02092)
3. [Qiskit SQD Addon Documentation](https://qiskit-addon-sqd.readthedocs.io/)
4. [FFSIM: Faster simulation of fermionic quantum circuits](https://github.com/qiskit-community/ffsim)