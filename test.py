from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_algorithms.utils import algorithm_globals
from qiskit_aer.primitives import Sampler
from qiskit_algorithms import SamplingVQE
from qiskit_algorithms.optimizers import SPSA
from qiskit.circuit.library import RealAmplitudes

algorithm_globals.random_seed = 42

# 1. QuadraticProgram definieren
qp = QuadraticProgram()
qp.binary_var('x')
qp.binary_var('y')
qp.minimize(linear={'x': -1, 'y': -1}, quadratic={('x', 'y'): 1})

# 2. In QUBO und dann in Ising-Hamiltonian umwandeln
qubo = QuadraticProgramToQubo().convert(qp)
operator, offset = qubo.to_ising()

# 3. SamplingVQE Setup
ansatz = RealAmplitudes(num_qubits=operator.num_qubits, reps=1)
optimizer = SPSA(maxiter=50)
svqe = SamplingVQE(sampler=Sampler(), ansatz=ansatz, optimizer=optimizer)

# 4. Solve
result = svqe.compute_minimum_eigenvalue(operator)
print("Energy (incl. offset):", result.eigenvalue.real + offset)

