import json
import numpy as np
from qiskit_finance.circuit.library import NormalDistribution
from qiskit import QuantumCircuit
from qiskit.circuit.library import LinearAmplitudeFunction
from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem
from qiskit.primitives import Sampler

# --- 1. JSON laden & Tagesrenditen extrahieren ---
with open("./data/input.json") as f:
    data = json.load(f)["data"]["assets"]

# z. B. für Aktie AAL
prices = list(data["AAL"]["history"].values())
prices = np.array(prices, dtype=np.float64)

returns = np.diff(prices) / prices[:-1] * 100   # Prozentwerte
returns = returns[np.isfinite(returns)]
# --- 2. Verteilung der Returns als Normalmodell ---
mu = np.mean(returns)
sigma = np.std(returns)

num_qubits = 3
low, high = -0.1, 0.1  # Begrenzter Rückgabebereich für die Distribution

distribution = NormalDistribution(
    num_qubits=num_qubits,
    mu=mu,
    sigma=sigma,
    bounds=(low, high)
)

from qiskit import QuantumCircuit

# ---------------------------------------------------------------
# 3. Ziel: Wahrscheinlichkeit (Rendite > 0) – unverändert
# ---------------------------------------------------------------
breakpoints = np.linspace(low, high, 2 ** num_qubits + 1)[:-1]    # 8 Werte
slopes  = [0 if x <= 0 else 1 for x in breakpoints]
offsets = [0] * len(slopes)

objective = LinearAmplitudeFunction(
    num_state_qubits=num_qubits,
    slope=slopes,
    offset=offsets,
    breakpoints=breakpoints.tolist(),     # Länge = 8  →  passt zu slope/offset
    domain=(low, high),
    image=(0, 1),
    rescaling_factor=1
)

# ---------------------------------------------------------------
# 4. State‑Preparation‑Circuit korrekt zusammensetzen
# ---------------------------------------------------------------
n_total = objective.num_qubits           # = num_qubits + 1 = 4
state_preparation = QuantumCircuit(n_total)

# 4.1  Verteilung auf die ersten 3 Qubits
state_preparation.compose(distribution, list(range(num_qubits)), inplace=True)

# 4.2  Lineare Amplituden­funktion auf alle 4 Qubits
state_preparation.compose(objective, list(range(n_total)), inplace=True)

# ---------------------------------------------------------------
# 5. ML‑QAE‑Setup
# ---------------------------------------------------------------
sampler = Sampler()
problem = EstimationProblem(
    state_preparation=state_preparation,
    objective_qubits=[num_qubits],   # Index 3  (letztes Qubit)
)

iae = IterativeAmplitudeEstimation(
    epsilon_target=0.01,
    alpha=0.05,
    sampler=sampler
)

result = iae.estimate(problem)
print(f"MLQAE: Wahrscheinlichkeit für positive Tagesrendite ≈ {result.estimation:.4f}")

