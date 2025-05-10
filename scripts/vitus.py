from qiskit.circuit.library import TwoLocal
from qiskit.result import QuasiDistribution
from qiskit.primitives import Sampler
from qiskit_algorithms import NumPyMinimumEigensolver, QAOA, SamplingVQE
from qiskit_algorithms.optimizers import COBYLA
from qiskit_finance.applications.optimization import PortfolioOptimization
from qiskit_finance.data_providers import RandomDataProvider
from qiskit_optimization.algorithms import MinimumEigenOptimizer
import numpy as np
import matplotlib.pyplot as plt
import datetime


def quantum_optimizer(mu, sigma):

    num_assets = len(mu)

    q = 0.5
    budget = 5

    portfolio = PortfolioOptimization(
        expected_returns=mu, covariances=sigma, risk_factor=q, budget=budget
    )
    qp = portfolio.to_quadratic_program()

    from qiskit_algorithms.utils import algorithm_globals

    algorithm_globals.random_seed = 1234

    cobyla = COBYLA()
    cobyla.set_options(maxiter=500)
    ry = TwoLocal(num_assets, "ry", "cz", reps=3, entanglement="full")
    svqe_mes = SamplingVQE(sampler=Sampler(), ansatz=ry, optimizer=cobyla)
    svqe = MinimumEigenOptimizer(svqe_mes)
    result = svqe.solve(qp)

    portfolios = np.array([sample.x for sample in result.samples])
    probabilities = np.array([sample.probability for sample in result.samples])
    values = np.array([sample.fval for sample in result.samples])

    sorted_indices = np.argsort(values)

    sorted_portfolios = portfolios[sorted_indices]
    sorted_probabilities = probabilities[sorted_indices]
    sorted_values = values[sorted_indices]

    bound = int(len(sorted_probabilities)/4)
    weighted_portfolios_low = sorted_portfolios * sorted_probabilities[:, None]
    best_results = sum(weighted_portfolios_low[0:bound])
    accumulated_probabilities = sum(sorted_probabilities[0:bound])

    return best_results/sum(best_results)