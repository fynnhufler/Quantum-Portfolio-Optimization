# Project README

## Overview

This project implements a comprehensive financial portfolio optimization pipeline designed to select and weight a diversified set of stocks based on historical financial data. It employs classical financial metrics, advanced machine learning techniques (XGBoost regression), and quantum computing methodologies (Quantum Optimization via Variational Quantum Eigensolver - VQE) to create robust and optimized portfolios.

---

## Project Structure

* `create_model.py`: Preprocesses financial data, computes financial metrics, trains an XGBoost model, and saves the trained model for later use.
* `portfolio.py`: Loads financial data, selects and evaluates stocks based on trained models and diversification strategies, and optionally employs quantum optimization to finalize the portfolio.

---

## Pipeline Description

### 1. Data Preparation (`create_model.py`)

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

* **Data Loading & Preprocessing**:

  * Loads asset data from a structured JSON input.
  * Constructs price and return matrices, ensuring temporal alignment and handling missing data.

* **Stock Pre-selection**:

  * Uses the trained XGBoost model to rank stocks based on predicted returns.
  * Selects top-performing stocks within each industry for diversity.

* **Diversification Strategy**:

  * Limits correlation between selected assets (threshold: 0.8).
  * Ensures balanced industry representation.

* **Quantum Optimization (Optional)**:

  * Implements Quantum Portfolio Optimization using VQE, optimizing weights under constraints of risk-aversion and maximum portfolio size.
  * Uses discrete binary representations for asset weights (controlled by bit precision).
  * Provides final normalized asset weights based on quantum-optimized results.

---

## Financial Considerations

* **Risk Management**: Integrates risk metrics like CVaR and downside volatility to manage exposure effectively.
* **Performance Metrics**: Prioritizes stocks with strong Sharpe ratios and positive momentum to enhance returns.
* **Diversification**: Explicitly reduces inter-stock correlation to build a robust and resilient portfolio.

---

## Quantum Optimization Explained

Quantum optimization leverages Quantum Computing to solve the portfolio allocation problem efficiently, particularly suitable for combinatorial optimization tasks. The Variational Quantum Eigensolver (VQE) is used to find an optimal portfolio configuration balancing risk and expected returns:

* **Quantum Formulation**: Portfolio optimization is modeled as a Quadratic Program.
* **Variational Approach**: A quantum circuit (`RealAmplitudes`) iteratively adjusts parameters to minimize a cost function (combination of portfolio variance and return).
* **Outcome**: Provides discrete optimized portfolio weights, normalized to form the final portfolio.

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

* Ensure input data (`input.json`) is formatted correctly.
* Run `create_model.py` first to generate the predictive model.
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

## Conclusion

This sophisticated pipeline integrates classical finance, machine learning predictions, and quantum computing optimization to systematically construct portfolios that aim for enhanced risk-adjusted returns and strategic diversification.
