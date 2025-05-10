import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers.aer import AerSimulator
from qiskit_aer.primitives import Sampler
from qiskit.algorithms import AmplitudeEstimation
from qiskit.optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit.optimization.applications.ising import portfolio
import pandas as pd

# Step 1: Define the portfolio problem (returns, covariance, and risk aversion)
n_assets = 5  # Number of assets

# Example returns and covariance for 5 assets
mu = np.array([0.12, 0.08, 0.15, 0.07, 0.10])  # Expected returns for 5 assets
cov = np.array([
    [0.005, -0.010,  0.004, -0.002,  0.003],
    [-0.010, 0.040, -0.002,  0.004, -0.005],
    [0.004, -0.002,  0.023,  0.002,  0.003],
    [-0.002, 0.004,  0.002,  0.010, 0.001],
    [0.003, -0.005,  0.003,  0.001, 0.015]
])  # Covariance matrix for 5 assets
lambda_ = 0.5  # Risk aversion parameter

# Step 2: Set up the portfolio optimization problem using Qiskit Optimization
qp = QuadraticProgram()
qp.from_dict({
    "variables": ["x" + str(i) for i in range(n_assets)],
    "objective": {
        "linear": {f"x{i}": mu[i] for i in range(n_assets)},
        "quadratic": {(i, j): cov[i, j] for i in range(n_assets) for j in range(i, n_assets)}
    },
    "constraints": {
        "weight_sum": {"linear": {f"x{i}": 1 for i in range(n_assets)}, "sense": "==", "constant": 1},
        "binary": {"type": "integer", "lower": 0, "upper": 1}
    }
})

# Step 3: Define the quantum circuit (representing the portfolio problem)
quantum_circuit = QuantumCircuit(n_assets)

# Apply Hadamard gates to create a superposition of all possible portfolios (bitstrings)
quantum_circuit.h(range(n_assets))

# Step 4: Set up the simulator (Backend for quantum computation)
simulator = AerSimulator()

# Step 5: Create a sampler
sampler = Sampler()

# Step 6: Define the Amplitude Estimation algorithm with the sampler and num_eval_qubits
ae = AmplitudeEstimation(num_eval_qubits=3, sampler=sampler)

# Step 7: Perform the estimation using the quantum circuit
result = ae.estimate(quantum_circuit)

# Step 8: Print the estimated amplitude for the optimal portfolio
print("Estimated amplitude for optimal portfolio:", result.estimation)

# Step 9: Process results and extract the best portfolio
best_portfolio_index = np.argmax(result.estimation)  # Find index of highest amplitude
print("Best portfolio index:", best_portfolio_index)

# Step 10: Calculate and print expected portfolio weights based on probabilities
portfolios = np.array([list(bin(i)[2:].zfill(n_assets)) for i in range(2**n_assets)])  # All possible portfolios
probabilities = result.estimation

# Normalize the weights
weighted_portfolios = portfolios * probabilities[:, None]  # Element-wise multiplication with probabilities
expected_weights = weighted_portfolios.sum(axis=0)
expected_weights /= expected_weights.sum()

print("Expected portfolio weights:", expected_weights)
