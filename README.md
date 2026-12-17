# Project README

## Overview

This project implements a comprehensive financial portfolio optimization pipeline designed to select and weight a diversified set of stocks based on historical financial data. It employs classical financial metrics, advanced machine learning techniques (XGBoost regression), and quantum computing methodologies (Quantum Optimization via Variational Quantum Eigensolver - VQE) to create robust and optimized portfolios.

---

## Project Structure

* `model_training.py`: Preprocesses financial data, computes financial metrics, trains an XGBoost model, and saves the trained model for later use.
* `portfolio.py`: Loads financial data, selects and evaluates stocks based on trained models and diversification strategies, and optionally employs quantum optimization to finalize the portfolio.

---

## Pipeline Description

### 1. Data Preparation (`model_training.py`)

* **Loading Data**: Historical price data is loaded from `input.json`.

* **Feature Engineering**: For each stock, the following financial metrics are calculated:

  * **Sharpe Ratio**: Measures risk-adjusted return.
  * **Conditional Value at Risk (CVaR)**: Quantifies potential extreme losses.
  * **Downside Volatility**: Standard deviation of negative returns.
  * **Momentum**: Recent performance indicator (20-day returns).
  * **Maximum Drawdown**: Worst peak-to-trough decline.
  * **Trend R²**: Strength of linear price trends.

* **Model Training**:

  * An XGBoost regression model is trained using these features to predict future stock returns.
  * The trained model is saved (`trained_model.joblib`) for reuse in portfolio optimization.

### 2. Portfolio Construction (`portfolio.py`)

* **Model Accuracy**:

  * The trained XGBoost regression model achieves a **Mean Absolute Error (MAE)** of **0.0664**, indicating high predictive accuracy for return estimation.

* **Data Loading & Preprocessing**:

  * Loads asset data from a structured JSON input.
  * Constructs price and return matrices, ensuring temporal alignment and handling missing data.

* **Stock Pre-selection**:

  * Uses the trained XGBoost model to rank stocks based on predicted returns.
  * Selects top-performing stocks within each industry for diversity.

* **Diversification Strategy**:

  * Limits correlation between selected assets (threshold: 0.8).
  * Ensures balanced industry representation.

* **Quantum Optimization**:

  * Implements Quantum Portfolio Optimization using VQE, optimizing weights under constraints of risk-aversion and maximum portfolio size.
  * Uses discrete binary representations for asset weights (controlled by bit precision).
  * Provides final normalized asset weights based on quantum-optimized results.

---

## Financial Considerations

* **Risk Management**: Integrates risk metrics like CVaR and downside volatility to manage exposure effectively.
* **Performance Metrics**: Prioritizes stocks with strong Sharpe ratios and positive momentum to enhance returns.
* **Diversification**: Explicitly reduces inter-stock correlation to build a robust and resilient portfolio.

---

## Quantum Selector (VQE-based)

This module integrates a quantum algorithm using the Variational Quantum Eigensolver (VQE) to perform **portfolio selection**. Rather than optimizing weights directly, the algorithm performs **binary selection** of assets (include/exclude), subject to a budget constraint. It is particularly well-suited for problems where a discrete set of decisions must be made under risk-return trade-offs.

### Introduction

*The text in this section is adapted from the [Qiskit Finance portfolio optimization tutorial](https://qiskit-community.github.io/qiskit-finance/tutorials/01_portfolio_optimization.html) (Copyright 2017 IBM and its contributors, Apache-2.0).*

This tutorial shows how to solve the following mean-variance portfolio optimization problem for $n$ assets:

$x^* = \underset{x \in \{0,1\}^n}{\text{argmin}}\left( x^T \Sigma x - q \mu^T x \right) \quad \text{s.t.} \quad \sum_i x_i = B$

where we use the following notation:

* $x$ denotes the vector of binary decision variables, which indicate which assets to pick ($x_i = 1$) and which not to pick ($x_i = 0$),
* $\mu$ defines the expected returns for the assets,
* $\Sigma$ specifies the covariances between the assets,
* $q$ controls the risk appetite of the decision maker,
* $B$ denotes the budget, i.e. the number of assets to be selected out of $n$.

We assume the following simplifications:

* All assets have the same price (normalized to 1),
* The full budget $B$ has to be spent, i.e. one has to select exactly $B$ assets.

The equality constraint $\sum_i x_i = B$ is mapped to a penalty term $P(\sum_i x_i - B)^2$, which is scaled by a parameter and subtracted from the objective function. The resulting problem can be mapped to a Hamiltonian whose ground state corresponds to the optimal solution. This notebook shows how to use the Sampling Variational Quantum Eigensolver (SamplingVQE) or the Quantum Approximate Optimization Algorithm (QAOA) from Qiskit Algorithms to find the optimal solution for a given set of parameters.

### How the Selector Works

1. **Input**: The selector receives expected returns $\mu$, covariances $\Sigma$, and a maximum budget (number of assets to include).
2. **Problem Formulation**: The selection problem is cast as a Quadratic Program (QP) with binary decision variables (0 or 1 for each asset) and a constraint that the total number of selected assets must equal the budget.
3. **Quantum Encoding**: The QP is translated into an Ising Hamiltonian, which is then solved using VQE. The circuit used is a `TwoLocal` ansatz with Ry rotations and CZ entanglement.
4. **Optimization**: The optimizer (COBYLA) runs in the classical loop, adjusting parameters of the quantum circuit to minimize the expected energy.
5. **Measurement Interpretation**: The best solution `result.x` is a binary vector indicating which assets are selected (1) or not (0).

### Why This Works

Traditional optimization algorithms often struggle with combinatorial constraints, particularly when the solution space is exponentially large. VQE, by operating in Hilbert space, can represent and explore complex superpositions of solutions and may reach good approximations of global optima using fewer iterations and parameters.

### Quantum Advantage

The potential quantum advantage arises from:

* **Efficient exploration** of high-dimensional solution spaces.
* **Compact representation** of correlated decision structures via entangled quantum states.
* **Heuristic performance** on discrete, constrained optimization problems such as the 0/1 Knapsack (which the portfolio selection reduces to).

While current hardware remains limited (noisy and shallow circuits), the hybrid quantum-classical nature of VQE allows for testing and validation on simulators today, with scalability to quantum hardware in the future.

### Output Usage

The quantum selector returns the binary vector `result.x` as `{ticker: 0 or 1}`. These are then passed into the classical pipeline, which applies additional weighting logic (e.g. via predicted returns or risk-adjusted metrics). This separation of selection and weighting plays to the strengths of both quantum and classical optimization:

* Quantum: Good at combinatorial selection under global constraints.
* Classical: Robust at proportional allocation based on continuous metrics.

Together, they yield a hybrid method that is both expressive and computationally feasible.

---

## Algorithmic Summary

1. **Load & preprocess financial data** from JSON sources.
2. **Calculate financial metrics** for each stock.
3. **Train an XGBoost model** to predict future returns based on historical metrics.
4. **Pre-select stocks** using predicted returns within each industry.
5. **Diversify** by reducing correlation between selected assets.
6. **Optimize portfolio weights**:

   * Classical normalization based on predicted returns, OR
   * Quantum optimization (optional) using Variational Quantum Eigensolver.
7. **Output optimized portfolio** for practical investment usage.

---

## Usage Instructions

* The financial data (`input.json`) and the trained model (`trained_model.joblib`) are not included in this repository, because the data comes from Yahoo Finance and can't be redistributed. To run the code, build your own `input.json` with [yfinance](https://github.com/ranaroussi/yfinance) in the format `{"data": {"from": ..., "to": ..., "num_assets": ..., "assets": {TICKER: {"industry": ..., "history": {DATE: CLOSE_PRICE, ...}, ...}}}}` and place it in the project root.
* Run `model_training.py` first to generate the predictive model (`trained_model.joblib`).
* Execute `portfolio.py` to generate the optimized asset portfolio.
* Enable or disable quantum optimization by adjusting the `use_quantum` flag in the input data.

---

## Dependencies

```bash
beautifulsoup4==4.13.4
certifi==2025.4.26
cffi==1.17.1
charset-normalizer==3.4.2
contourpy==1.3.2
curl_cffi==0.10.0
cycler==0.12.1
dill==0.4.0
docplex==2.29.245
fastdtw==0.3.4
fonttools==4.58.0
frozendict==2.4.6
idna==3.10
inflection==0.5.1
joblib==1.5.0
kiwisolver==1.4.8
matplotlib==3.10.3
more-itertools==10.7.0
mpmath==1.3.0
multitasking==0.0.11
Nasdaq-Data-Link==1.0.4
networkx==3.4.2
numpy==1.26.4
packaging==25.0
pandas==2.2.3
pbr==6.1.1
peewee==3.18.1
pillow==11.2.1
platformdirs==4.3.8
protobuf==5.29.4
psutil==7.0.0
pycparser==2.22
pyparsing==3.2.3
python-dateutil==2.9.0.post0
pytz==2025.2
qiskit==1.1.0
qiskit-aer==0.17.0
qiskit-algorithms==0.3.1
qiskit-finance==0.4.1
qiskit-optimization==0.6.1
requests==2.32.3
rustworkx==0.16.0
scikit-learn==1.6.1
scipy==1.15.3
seaborn==0.13.2
setuptools==78.1.1
six==1.17.0
soupsieve==2.7
stevedore==5.4.1
symengine==0.13.0
sympy==1.14.0
threadpoolctl==3.6.0
typing_extensions==4.13.2
tzdata==2025.2
urllib3==2.4.0
websockets==15.0.1
wheel==0.45.1
xgboost==3.0.0
yfinance==0.2.59
```

---

## License

This project is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions. The financial data (`input.json`) and the model trained on it (`trained_model.joblib`) are not distributed with this repository and are not covered by this licence.

---

## Conclusion

This sophisticated pipeline integrates classical finance, machine learning predictions, and quantum computing optimization to systematically construct portfolios that aim for enhanced risk-adjusted returns and strategic diversification.
