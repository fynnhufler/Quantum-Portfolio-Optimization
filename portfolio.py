from __future__ import annotations  # For forward compatibility with type hints
from typing import Dict, Any, List
from collections import defaultdict
import copy
import warnings
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

from qiskit_aer import AerSimulator
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_aer.primitives import SamplerV2

from qiskit import Aer
from qiskit.algorithms.amplitude_estimators import IterativeAmplitudeEstimation
from qiskit_optimization.converters import QuadraticProgramToQubo

WINDOW_DAYS = 120               # ≈ two calendar months
CVAR_LEVEL = 0.95              # 95 % one‑sided VaR (historic)
PER_INDUSTRY = 5               # top N per industry in preselection
FINAL_MAX = 30                 # cap on final portfolio size
CORR_THRESHOLD = 0.8           # max |ρ| between selected assets

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def load_input_data(filepath: str) -> Dict[str, Any]:
    """Load input data from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["data"]

def _build_price_df(assets: Dict[str, dict]) -> pd.DataFrame:
    """Convert nested price dicts → DataFrame (index=date, columns=ticker)."""
    series: List[pd.Series] = [pd.Series(info["history"], name=tkr) for tkr, info in assets.items()]
    df = pd.concat(series, axis=1).sort_index().astype(float)
    
    # Ensure the index is in datetime format
    df.index = pd.to_datetime(df.index)
    
    return df

def _latest_window(df: pd.DataFrame, evaluation_date: str | pd.Timestamp, n_days: int) -> pd.DataFrame:
    """Slice the DataFrame to last *n_days* prior to `evaluation_date`."""
    # Ensure index is datetime and evaluation_date is a Timestamp
    df.index = pd.to_datetime(df.index)

    # Convert evaluation_date to Timestamp if it is a string
    if isinstance(evaluation_date, str):
        eval_ts = pd.to_datetime(evaluation_date)
    else:
        eval_ts = evaluation_date  # Already a Timestamp

    # Ensure eval_ts is a Timestamp
    if not isinstance(eval_ts, pd.Timestamp):
        raise ValueError(f"Expected evaluation_date to be a Timestamp or a string that can be converted to Timestamp, but got {type(eval_ts)}.")

    # Filter data before evaluation date
    df_before = df[df.index < eval_ts]
    
    if df_before.empty:
        warnings.warn(f"No price data before evaluation_date {evaluation_date}.")
        return pd.DataFrame()  # Return empty DataFrame instead of raising exception
        
    # Calculate start date for the window
    start_ts = eval_ts - pd.Timedelta(days=n_days)
    
    # Get data in the window
    window_df = df_before[df_before.index >= start_ts]
    
    # If window is empty, take whatever data we have before evaluation date
    if window_df.empty:
        warnings.warn(f"Insufficient data for {n_days} day window before {evaluation_date}, using all available data.")
        return df_before
        
    return window_df

def _daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """bfill to handle gaps then pct_change."""
    return prices.bfill().pct_change(fill_method=None).dropna(how="all")

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def _sharpe(r: pd.Series) -> float:
    if r.std(ddof=0) == 0:
        return -float("inf")
    return r.mean() / r.std(ddof=0)

def _hist_cvar(r: pd.Series, level: float = CVAR_LEVEL) -> float:
    """Historic Conditional VaR (Expected Shortfall) at given level (positive number)."""
    if r.empty:
        return float("inf")
    var_threshold = r.quantile(1 - level)
    tail_losses = r[r <= var_threshold]
    if tail_losses.empty:
        return float("inf")
    return -tail_losses.mean()

def _downside_volatility(r: pd.Series) -> float:
    negative_returns = r[r < 0]
    if negative_returns.empty:
        return 0.0
    return negative_returns.std(ddof=0)

def _momentum(prices: pd.Series, window: int = 10) -> float:
    if len(prices) < window:
        return float("-inf")
    return prices.iloc[-1] / prices.iloc[-window] - 1

def _max_drawdown(prices: pd.Series) -> float:
    if prices.empty:
        return float("inf")
    cumulative = prices / prices.iloc[0]
    roll_max = cumulative.cummax()
    drawdown = cumulative / roll_max - 1.0
    return drawdown.min()  # negative number

def _trend_r2(prices: pd.Series) -> float:
    if len(prices) < 10:
        return 0.0
    X = np.arange(len(prices)).reshape(-1, 1)
    y = prices.values.reshape(-1, 1)
    model = LinearRegression().fit(X, y)
    return model.score(X, y)  # R²

# -----------------------------------------------------------------------------
# Pre‑selection: top N per industry
# -----------------------------------------------------------------------------

def _preselect(returns: pd.DataFrame, assets_meta: Dict[str, dict], prices: pd.DataFrame) -> Dict[str, float]:
    raw_scores = {}  # Dictionary to store raw scores for each asset
    scores = []  # List to store selected assets for preselection

    # Ensure we have at least some data
    if returns.empty or prices.empty:
        warnings.warn("Empty returns or prices DataFrame in _preselect")
        return {}, []

    for tkr in returns.columns:
        r = returns[tkr].dropna()
        
        # Check if ticker exists in prices
        if tkr not in prices.columns:
            continue
            
        # Match time periods between returns and prices
        p = prices[tkr]
        common_idx = r.index.intersection(p.index)
        r = r.loc[common_idx]
        p = p.loc[common_idx]
        
        if r.empty or len(p) < 20:
            continue

        try:
            sharpe = _sharpe(r)
            cvar = _hist_cvar(r)
            momentum = _momentum(p)
            max_dd = _max_drawdown(p)
            trend_r2 = _trend_r2(p)
            downside_vol = _downside_volatility(r)

            # Combined score: higher = better
            raw_score = (
                + 0.30 * sharpe
                - 0.20 * cvar
                + 0.15 * momentum
                - 0.10 * abs(max_dd)
                + 0.15 * trend_r2
                - 0.10 * downside_vol
            )

            industry = assets_meta.get(tkr, {}).get("industry", "Unknown")
            raw_scores[tkr] = raw_score
            scores.append((tkr, industry, -raw_score, sharpe, cvar))  # -Score, since sorting is based on "lower is better"
        except Exception as e:
            warnings.warn(f"Error calculating scores for {tkr}: {e}")
            continue

    # If no scores calculated, return empty list
    if not scores:
        return raw_scores, []

    # Collect best PER_INDUSTRY per industry
    per_industry: dict[str, List[tuple]] = defaultdict(list)
    for row in scores:
        per_industry[row[1]].append(row)

    selected: List[str] = []
    for industry, rows in per_industry.items():
        rows_sorted = sorted(rows, key=lambda x: x[2])  # lower GOODNESS → better
        top = [tkr for tkr, *_ in rows_sorted[:PER_INDUSTRY]]
        selected.extend(top)

    return raw_scores, selected

# -----------------------------------------------------------------------------
# Final selection: maximise diversification + return
# -----------------------------------------------------------------------------

def _diversified_pick(returns: pd.DataFrame, candidates: List[str], max_assets: int) -> List[str]:
    if not candidates:
        return []
    
    # Make sure all candidates exist in returns
    valid_candidates = [tkr for tkr in candidates if tkr in returns.columns]
    
    if not valid_candidates:
        warnings.warn("No valid candidates for diversification")
        return []
        
    # Calculate mean returns and sort
    try:
        r_bar = returns[valid_candidates].mean()
        ordered = r_bar.sort_values(ascending=False).index.tolist()
    except Exception as e:
        warnings.warn(f"Error calculating mean returns: {e}")
        # Fallback to original order if calculation fails
        ordered = valid_candidates

    try:
        # Calculate correlation matrix
        corr = returns[valid_candidates].corr().abs()
    except Exception as e:
        warnings.warn(f"Error calculating correlation matrix: {e}")
        # If correlation fails, just return top assets by return
        return ordered[:min(max_assets, len(ordered))]

    chosen: List[str] = []
    for tkr in ordered:
        if len(chosen) >= max_assets:
            break
        if not chosen:
            chosen.append(tkr)
            continue
            
        try:
            # Max abs correlation with current basket
            max_corr = corr.loc[tkr, chosen].max()
            if pd.isna(max_corr) or max_corr <= CORR_THRESHOLD:
                chosen.append(tkr)
        except Exception as e:
            warnings.warn(f"Error checking correlation for {tkr}: {e}")
            # Add anyway if there's an error
            if len(chosen) < max_assets:
                chosen.append(tkr)
                
    # If still < max_assets, fill by highest return regardless of corr
    for tkr in ordered:
        if len(chosen) >= max_assets:
            break
        if tkr not in chosen:
            chosen.append(tkr)
            
    return chosen

# -----------------------------------------------------------------------------
# Quantum Weight Model
# -----------------------------------------------------------------------------
#TO BE REPLACED
"""
def quantum_optimise(num_sectors: int = 11) -> Dict[str, float]:
    #A simple placeholder for a quantum optimizer that returns equal weights for each sector.
    weight = 1 / num_sectors
    sectors = [f"Sector {i+1}" for i in range(num_sectors)]  # Example sector names
    return {sector: weight for sector in sectors}

#minimises covariance
def quantum_optimise(prices: pd.DataFrame, returns: pd.DataFrame, candidates: List[str], max_assets: int) -> Dict[str, float]:
    """Quantum optimization using proper QAE for portfolio weights based on quantum amplitudes."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, Aer
    from qiskit.algorithms import AmplificationProblem, IterativeAmplitudeEstimation
    from qiskit.circuit.library import GroverOperator
    from qiskit_optimization.converters import QuadraticProgramToQubo
    from qiskit.quantum_info import Statevector

    # Step 1: Construct the QUBO matrix as before
    n_assets = len(candidates)
    qp = QuadraticProgram()
    for i in range(n_assets):
        qp.binary_var(name=candidates[i])

    # Linear coefficients (mean returns)
    linear = {tkr: -np.mean(returns[tkr]) for tkr in candidates}

    # Quadratic coefficients (correlations)
    quadratic = {
        (candidates[i], candidates[j]): 0.1 * np.corrcoef(returns[candidates[i]], returns[candidates[j]])[0, 1]
        for i in range(n_assets) for j in range(i + 1, n_assets)
    }

    # Add constraint: maximum number of assets
    qp.linear_constraint(linear={tkr: 1 for tkr in candidates},
                       sense='LE', rhs=max_assets, name='max_assets')

    qp.minimize(linear=linear, quadratic=quadratic)

    try:
        # Convert to QUBO form
        qubo_converter = QuadraticProgramToQubo()
        qubo = qubo_converter.convert(qp)

        # Create a quantum circuit that encodes our problem
        # We'll use QAOA (Quantum Approximate Optimization Algorithm) for encoding
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_algorithms.minimum_eigensolvers import QAOA
        from qiskit.primitives import Sampler

        # Initialize the QAOA solver without measurements
        qaoa = QAOA(sampler=Sampler(), optimizer=COBYLA(), reps=2)

        # Use the QAOA with statevector simulator for accessing quantum amplitudes directly
        backend = Aer.get_backend('statevector_simulator')
        qaoa.sampler = Sampler(backend_options={"method": "statevector"})

        # Solve the problem to get the quantum state
        result = qaoa.compute_minimum_eigenvalue(qubo.to_ising()[0])

        # Extract the statevector (quantum amplitudes) from the result
        statevector = result.eigenstate

        # Step 3: Extract amplitudes for each asset without measurement
        asset_amplitudes = {}

        # Loop through all basis states
        for i in range(2**n_assets):
            # Convert to binary representation
            bitstring = format(i, f'0{n_assets}b')
            # Get probability amplitude (absolute square of the amplitude)
            probability = abs(statevector[i])**2

            # For each set bit in the bitstring, contribute to that asset's amplitude
            for j, bit in enumerate(reversed(bitstring)):
                if j < len(candidates) and bit == '1':
                    tkr = candidates[j]
                    asset_amplitudes[tkr] = asset_amplitudes.get(tkr, 0) + probability

        # Step 4: Filter out assets with amplitudes below threshold
        threshold = 0.1
        filtered_assets = {tkr: amplitude for tkr, amplitude in asset_amplitudes.items()
                         if amplitude > threshold}

        if not filtered_assets:
            # Fallback if no assets meet threshold
            top_assets = sorted(asset_amplitudes.items(), key=lambda x: x[1], reverse=True)[:max_assets]
            filtered_assets = dict(top_assets)

        # Step 5: Normalize amplitudes to get weights
        total_amplitude = sum(filtered_assets.values())
        if total_amplitude > 0:
            weights = {tkr: amplitude/total_amplitude for tkr, amplitude in filtered_assets.items()}
        else:
            # Equal weighting fallback
            weight = 1.0 / len(filtered_assets)
            weights = {tkr: weight for tkr in filtered_assets}

        return weights

    except Exception as e:
        print(f"Quantum calculation error: {e}")
        print("Falling back to classical portfolio selection")

        # Fallback: classical Markowitz-inspired selection
        # Calculate expected returns and covariance
        mean_returns = returns[candidates].mean()
        top_returns = mean_returns.sort_values(ascending=False)[:max_assets].index.tolist()

        # Generate weights proportional to expected returns
        return_values = [mean_returns[tkr] for tkr in top_returns]
        # Shift returns to be positive for weighting
        min_return = min(return_values) if return_values else 0
        adjusted_returns = [r - min_return + 0.01 for r in return_values]
        total = sum(adjusted_returns)

        # Create weights
        weights = {top_returns[i]: adjusted_returns[i]/total for i in range(len(top_returns))}

        return weights
"""

#minimises variance and covariance
def quantum_optimise(prices: pd.DataFrame, returns: pd.DataFrame, candidates: List[str], max_assets: int) -> Dict[str, float]:
    """Quantum optimization using QAE for portfolio weights with variance penalties."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, Aer
    from qiskit.algorithms import AmplificationProblem, IterativeAmplitudeEstimation
    from qiskit.circuit.library import GroverOperator
    from qiskit_optimization.converters import QuadraticProgramToQubo
    from qiskit.quantum_info import Statevector

    # Step 1: Construct the QUBO matrix with variance penalties
    n_assets = len(candidates)
    qp = QuadraticProgram()
    for i in range(n_assets):
        qp.binary_var(name=candidates[i])

    # Calculate individual variances
    variances = {tkr: returns[tkr].var() for tkr in candidates}

    # Define weights for the objective components
    return_weight = 1.0      # Weight for expected returns
    variance_weight = 0.5    # Weight for individual stock variance
    covariance_weight = 0.1  # Weight for asset correlations

    # Linear coefficients (mean returns minus variance penalty)
    linear = {tkr: -return_weight * np.mean(returns[tkr]) +
                  variance_weight * variances[tkr]
             for tkr in candidates}

    # Quadratic coefficients (correlations)
    quadratic = {
        (candidates[i], candidates[j]): covariance_weight * np.corrcoef(returns[candidates[i]], returns[candidates[j]])[0, 1]
        for i in range(n_assets) for j in range(i + 1, n_assets)
    }

    # Add constraint: maximum number of assets
    qp.linear_constraint(linear={tkr: 1 for tkr in candidates},
                       sense='LE', rhs=max_assets, name='max_assets')

    qp.minimize(linear=linear, quadratic=quadratic)

    try:
        # Convert to QUBO form
        qubo_converter = QuadraticProgramToQubo()
        qubo = qubo_converter.convert(qp)

        # Create a quantum circuit that encodes our problem
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_algorithms.minimum_eigensolvers import QAOA
        from qiskit.primitives import Sampler

        # Initialize the QAOA solver without measurements
        qaoa = QAOA(sampler=Sampler(), optimizer=COBYLA(), reps=2)

        # Use the QAOA with statevector simulator for accessing quantum amplitudes directly
        backend = Aer.get_backend('statevector_simulator')
        qaoa.sampler = Sampler(backend_options={"method": "statevector"})

        # Solve the problem to get the quantum state
        result = qaoa.compute_minimum_eigenvalue(qubo.to_ising()[0])

        # Extract the statevector (quantum amplitudes) from the result
        statevector = result.eigenstate

        # Extract amplitudes for each asset without measurement
        asset_amplitudes = {}

        # Loop through all basis states
        for i in range(2**n_assets):
            # Convert to binary representation
            bitstring = format(i, f'0{n_assets}b')
            # Get probability amplitude (absolute square of the amplitude)
            probability = abs(statevector[i])**2

            # For each set bit in the bitstring, contribute to that asset's amplitude
            for j, bit in enumerate(reversed(bitstring)):
                if j < len(candidates) and bit == '1':
                    tkr = candidates[j]
                    asset_amplitudes[tkr] = asset_amplitudes.get(tkr, 0) + probability

        # Filter out assets with amplitudes below threshold and high variance
        threshold = 0.1
        filtered_assets = {tkr: amplitude for tkr, amplitude in asset_amplitudes.items()
                         if amplitude > threshold}

        if not filtered_assets:
            # Fallback if no assets meet threshold
            top_assets = sorted(asset_amplitudes.items(), key=lambda x: x[1], reverse=True)[:max_assets]
            filtered_assets = dict(top_assets)

        # Normalize amplitudes to get weights
        total_amplitude = sum(filtered_assets.values())
        if total_amplitude > 0:
            weights = {tkr: amplitude/total_amplitude for tkr, amplitude in filtered_assets.items()}
        else:
            # Equal weighting fallback
            weight = 1.0 / len(filtered_assets)
            weights = {tkr: weight for tkr in filtered_assets}

        return weights

    except Exception as e:
        print(f"Quantum calculation error: {e}")
        print("Falling back to classical portfolio selection with variance consideration")

        # Fallback: classical Markowitz-inspired selection with variance penalty
        mean_returns = returns[candidates].mean()
        variances = returns[candidates].var()

        # Score that balances return and variance
        scores = mean_returns - 0.5 * variances
        top_assets = scores.sort_values(ascending=False)[:max_assets].index.tolist()

        # Generate weights inversely proportional to variance
        inverse_var = 1.0 / (variances[top_assets] + 0.0001)  # Add small constant to avoid division by zero
        total = sum(inverse_var)

        # Create weights
        weights = {asset: weight/total for asset, weight in zip(top_assets, inverse_var)}

        return weights

# -----------------------------------------------------------------------------
# Main optimization function, now calling quantum optimizer if needed
# -----------------------------------------------------------------------------
#                                                                                                  SET TRUE IF IMPLEMENTED
def _optimise(assets: Dict[str, dict], evaluation_date: str | pd.Timestamp, num_assets_cap: int, use_quantum: bool = True) -> Dict[str, float]:
    try:
        prices = _build_price_df(assets)
        
        # Ensure we have enough price data before evaluation_date
        if prices.empty or prices.index.max() < pd.Timestamp(evaluation_date) - pd.Timedelta(days=WINDOW_DAYS):
            warnings.warn(f"Insufficient price data before {evaluation_date}; returning empty portfolio.")
            return {}
            
        window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
        returns = _daily_returns(window_prices)
        
        if returns.empty or returns.shape[0] < 10:  
            warnings.warn(f"Insufficient return data before {evaluation_date}; returning empty portfolio.")
            return {}

        # Step 1: Industry preselection with raw scores
        raw_scores, candidates = _preselect(returns, assets, window_prices)
        if not candidates:
            warnings.warn("No candidates after preselection; returning empty portfolio.")
            return {}

        # Step 2: Diversified pick
        max_final = min(num_assets_cap, FINAL_MAX)
        chosen = _diversified_pick(returns, candidates, max_final)
        
        if not chosen:
            warnings.warn("No assets chosen after diversification; returning empty portfolio.")
            return {}

        # Step 3: Filter the raw_scores to only include the chosen assets
        chosen_raw_scores = {tkr: raw_scores[tkr] for tkr in chosen if tkr in raw_scores}

        # If no chosen assets have valid raw scores, return empty
        if not chosen_raw_scores:
            warnings.warn("No valid raw scores for chosen assets; returning empty portfolio.")
            return {}

        # Step 4: Normalize the raw scores to use as weights (classical method)
        if not use_quantum:
            min_score = min(chosen_raw_scores.values())
            score_range = max(chosen_raw_scores.values()) - min_score

            if score_range == 0:  # If all scores are the same, use equal weights
                weight = 1 / len(chosen)
                weights = {tkr: weight for tkr in chosen}
            else:
                normalized_scores = {tkr: (score - min_score) / score_range for tkr, score in chosen_raw_scores.items()}
                total_score = sum(normalized_scores.values())
                weights = {tkr: score / total_score for tkr, score in normalized_scores.items()}

        else:
            # Step 5: Use quantum optimization if enabled
            weights = quantum_optimise(prices, returns, chosen, max_final)

        # Output the calculated weights
        print("Calculated Portfolio Weights:")
        for tkr, weight in weights.items():
            print(f"{tkr}: {weight:.4f}")

        return weights
        
    except Exception as e:
        warnings.warn(f"Error in optimization process: {e}; returning empty portfolio.")
        return {}
"""
def _optimise(assets: Dict[str, dict], evaluation_date: str | pd.Timestamp, num_assets_cap: int, use_quantum: bool = False) -> Dict[str, float]:
    try:
        prices = _build_price_df(assets)
        
        # Ensure we have enough price data before evaluation_date
        if prices.empty or prices.index.max() < pd.Timestamp(evaluation_date) - pd.Timedelta(days=WINDOW_DAYS):
            warnings.warn(f"Insufficient price data before {evaluation_date}; returning empty portfolio.")
            return {}
            
        window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
        returns = _daily_returns(window_prices)
        
        if returns.empty or returns.shape[0] < 10:  
            warnings.warn(f"Insufficient return data before {evaluation_date}; returning empty portfolio.")
            return {}

        # Step 1: Industry preselection with raw scores
        raw_scores, candidates = _preselect(returns, assets, window_prices)
        if not candidates:
            warnings.warn("No candidates after preselection; returning empty portfolio.")
            return {}

        # Step 2: Diversified pick
        max_final = min(num_assets_cap, FINAL_MAX)
        chosen = _diversified_pick(returns, candidates, max_final)
        
        if not chosen:
            warnings.warn("No assets chosen after diversification; returning empty portfolio.")
            return {}

        # Step 3: Filter the raw_scores to only include the chosen assets
        chosen_raw_scores = {tkr: raw_scores[tkr] for tkr in chosen if tkr in raw_scores}

        # If no chosen assets have valid raw scores, return empty
        if not chosen_raw_scores:
            warnings.warn("No valid raw scores for chosen assets; returning empty portfolio.")
            return {}

        # Normalize the raw scores to use as weights
        min_score = min(chosen_raw_scores.values())
        score_range = max(chosen_raw_scores.values()) - min_score

        if score_range == 0:  # If all scores are the same, use equal weights
            weight = 1 / len(chosen)
            weights = {tkr: weight for tkr in chosen}
        else:
            normalized_scores = {tkr: (score - min_score) / score_range for tkr, score in chosen_raw_scores.items()}
            total_score = sum(normalized_scores.values())
            weights = {tkr: score / total_score for tkr, score in normalized_scores.items()}

        print("Calculated Portfolio Weights:")
        for tkr, weight in weights.items():
            print(f"{tkr}: {weight:.4f}")

        return weights
        
    except Exception as e:
        warnings.warn(f"Error in optimization process: {e}; returning empty portfolio.")
        return {}
"""

# ---- Public API – entry point ----
def run(input_data: Dict[str, Any], solver_params: Dict[str, Any] | None = None, extra_arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Portfolio construction based on user specs."""
    # Check if evaluation_date is provided
    if 'evaluation_date' not in input_data:
        # For standalone testing - log warning instead of raising error
        if __name__ == "__main__":
            print("Warning: No evaluation_date provided, using today's date")
            import datetime
            input_data["evaluation_date"] = datetime.datetime.now().strftime("%Y-%m-%d")
        else:
            # When called from main.py, evaluation_date should be present
            raise KeyError("evaluation_date is missing from input_data. Ensure that evaluation_date is provided.")
    
    num_assets_cap = input_data["num_assets"]
    assets = input_data["assets"]  # Assets directly from input
    evaluation_date = input_data["evaluation_date"]
    
    # Ensure evaluation_date is a string
    if not isinstance(evaluation_date, str):
        evaluation_date = pd.to_datetime(evaluation_date).strftime("%Y-%m-%d")
        input_data["evaluation_date"] = evaluation_date
    
    print(f"Evaluating for date: {evaluation_date}")
    
    # Check if the quantum optimizer should be used
    use_quantum = input_data.get("use_quantum", False)  # Default to False if not specified
    
    try:
        # Calculate weights using the optimization function
        weights = _optimise(assets, evaluation_date, num_assets_cap, use_quantum)

        # Prepare data for plotting
        prices = _build_price_df(assets)
        returns = _daily_returns(prices)
        
        #selected_assets = list(weights.keys())
        #if len(selected_assets) > 0:
            #plot_selected_assets(prices, returns, selected_assets)


        return {
            "selected_assets_weights": weights,
            "num_selected_assets": len(weights),
        }
    except Exception as e:
        import traceback
        print(f"Error in run(): {e}")
        traceback.print_exc()
        # Return empty portfolio on error
        return {
            "selected_assets_weights": {},
            "num_selected_assets": 0,
        }

import seaborn as sns

def plot_selected_assets(prices: pd.DataFrame, returns: pd.DataFrame, selected_assets: List[str]):
    """Plot various visualizations for selected assets."""
    
    # 1. Price History of Selected Stocks
    plt.figure(figsize=(10, 6))
    for tkr in selected_assets:
        if tkr in prices.columns:
            plt.plot(prices[tkr], label=tkr)
    plt.title("Price History of Selected Stocks")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 2. Daily Returns Distribution for Selected Assets
    plt.figure(figsize=(10, 6))
    for tkr in selected_assets:
        if tkr in returns.columns:
            sns.histplot(returns[tkr], kde=True, label=tkr, element="step", stat="density")
    plt.title("Daily Returns Distribution for Selected Stocks")
    plt.xlabel("Daily Return")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 3. Correlation Heatmap of Selected Assets
    corr = returns[selected_assets].corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap of Selected Stocks")
    plt.show()

    # 4. Cumulative Return Comparison of Selected Assets
    plt.figure(figsize=(10, 6))
    for tkr in selected_assets:
        if tkr in prices.columns:
            cumulative_return = (prices[tkr] / prices[tkr].iloc[0]) - 1
            plt.plot(cumulative_return, label=tkr)
    plt.title("Cumulative Return Comparison")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.legend()
    plt.grid(True)
    plt.show()

    # 5. Momentum vs Sharpe Ratio Plot
    momentum_values = []
    sharpe_ratios = []
    for tkr in selected_assets:
        if tkr in prices.columns:
            momentum_values.append(_momentum(prices[tkr]))
            sharpe_ratios.append(_sharpe(returns[tkr]))
    
    plt.figure(figsize=(10, 6))
    plt.scatter(momentum_values, sharpe_ratios, label="Stocks", c="blue")
    plt.title("Momentum vs Sharpe Ratio for Selected Stocks")
    plt.xlabel("Momentum (20-day)")
    plt.ylabel("Sharpe Ratio")
    plt.grid(True)
    plt.show()



if __name__ == "__main__":
    try:
        # Load input data (from your input file or any other source)
        with open("input.json", "r") as f:
            data = json.load(f)
            input_data = data["data"]
            
            # Set evaluation_date for testing purposes (if not already set)
            if "from" in input_data:
                input_data["evaluation_date"] = input_data["from"]
                print(f"Setting evaluation_date to {input_data['evaluation_date']} for testing")
            
            # Call the run function to get the result
            result = run(input_data)
            
            # Use the result now that it is properly defined
            print(f"Selected {len(result['selected_assets_weights'])} assets")
            
            # Extract the selected assets and their weights
            for asset, weight in result["selected_assets_weights"].items():
                print(f"{asset}: {weight:.4f}")
            
            # If needed, visualize the results
            selected_assets = list(result['selected_assets_weights'].keys())
            #if len(selected_assets) > 0:
            #    prices = _build_price_df(input_data["assets"])
            #    returns = _daily_returns(prices)
            #    plot_selected_assets(prices, returns, selected_assets)
                
    except Exception as e:
        print(f"Error during execution: {e}")
