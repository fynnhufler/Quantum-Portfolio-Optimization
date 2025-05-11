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
#from qiskit_aer.primitives import SamplerV2

from qiskit_finance.applications.optimization import PortfolioOptimization
from qiskit_algorithms import VQE
from qiskit.circuit.library import RealAmplitudes
from qiskit_algorithms.optimizers import SPSA
from qiskit.primitives import Estimator
from qiskit_aer.primitives import SamplerV2  # AER‑Simulator (CPU/GPU)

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
"""
"""
def quantum_optimise(prices: pd.DataFrame, returns: pd.DataFrame, candidates: List[str], max_assets: int) -> Dict[str, float]:
    #Quantum optimization for portfolio weights using VQE 
    #(statt QAOA, da es Kompatibilitätsprobleme gibt).
    
    # Step 1: Construct the QUBO matrix
    n_assets = len(candidates)
    qp = QuadraticProgram()
    for i in range(n_assets):
        qp.binary_var(name=candidates[i])
    
    # Define linear coefficients (mean returns for each asset)
    linear = {tkr: -np.mean(returns[tkr]) for tkr in candidates}  # Negative because we want to maximize returns
    
    # Define quadratic coefficients (correlation between pairs of assets)
    quadratic = {
        (candidates[i], candidates[j]): 0.1 * np.corrcoef(returns[candidates[i]], returns[candidates[j]])[0, 1]
        for i in range(n_assets) for j in range(i + 1, n_assets)
    }
    
    # Add constraint: maximum number of assets
    qp.linear_constraint(linear={tkr: 1 for tkr in candidates}, 
                        sense='LE', 
                        rhs=max_assets, 
                        name='max_assets')
    
    qp.minimize(linear=linear, quadratic=quadratic)
    
    # Step 2: Solve the problem using a classical solver from qiskit_optimization
    try:
        # Versuchen Sie zuerst einen exakten Solver
        from qiskit_optimization.algorithms import CplexOptimizer
        solver = CplexOptimizer()
        result = solver.solve(qp)
    except:
        try:
            # Versuchen Sie dann einen Näherungssolver
            from qiskit_optimization.algorithms import GroverOptimizer
            backend = AerSimulator()
            solver = GroverOptimizer(num_iterations=3, quantum_instance=backend)
            result = solver.solve(qp)
        except:
            # Als letzten Ausweg: Generieren Sie eine zufällige Lösung
            print("Fallback auf zufällige Portfolioauswahl")
            x = np.zeros(n_assets)
            np.random.seed(42)
            # Wählen Sie zufällig max_assets aus
            selected_indices = np.random.choice(n_assets, size=min(max_assets, n_assets), replace=False)
            for idx in selected_indices:
                x[idx] = 1
            
            # Erstellen Sie ein "Ergebnis"-Objekt
            from dataclasses import dataclass
            @dataclass
            class DummyResult:
                x: np.ndarray
            
            result = DummyResult(x=x)
    
    # Step 3: Convert the results back to portfolio weights
    x = result.x
    selected_assets = [tkr for i, tkr in enumerate(candidates) if x[i] > 0.5]
    num_selected = len(selected_assets)
    
    if num_selected == 0:
        return {}
    
    # Equal weighting for selected assets
    weights = {tkr: 1/num_selected for tkr in selected_assets}
    return weights
"""

def quantum_optimise_vqe(returns: pd.DataFrame,
                         candidates: list[str],
                         max_assets: int,
                         risk_aversion: float = 0.5,
                         bit_precision: int = 4):
    μ = returns[candidates].mean().values
    Σ = returns[candidates].cov().values

    # 1) Problem in Qiskit‑Finance gießen
    app = PortfolioOptimization(expected_returns=μ,
                                covariances=Σ,
                                risk_factor=risk_aversion,
                                budget=max_assets,
                                bounds=[(0, 2**bit_precision-1)]*len(candidates))  # diskrete Gewichte
    qp = app.to_quadratic_program()

    # 2) Variational Solver (Simulator)
    ansatz = RealAmplitudes(num_qubits=qp.get_num_binary_vars(), reps=2)
    vqe = VQE(ansatz=ansatz,
              optimizer=SPSA(maxiter=250),
              estimator=Estimator())          # oder Sampler() für SamplingVQE
    meo = MinimumEigenOptimizer(vqe)

    result = meo.solve(qp)
    raw_weights = app.interpret(result)       # Diskrete Einheiten (0…2^k‑1)
    weights = raw_weights / raw_weights.sum() # Normieren auf 1

    return dict(zip(candidates, weights))
# -----------------------------------------------------------------------------
# Main optimization function, now calling quantum optimizer if needed
# -----------------------------------------------------------------------------
#                                                                                                  SET TRUE IF IMPLEMENTED
def _normalize_from_raw(raw: dict[str, float]) -> dict[str, float]:
    """
    Normiert Raw‑Scores auf Summe 1.
    Falls alle Scores ≤ 0 oder Summe==0, werden gleiche Gewichte vergeben.
    """
    if not raw:
        return {}
    # negative Werte nach oben verschieben, damit alle ≥ 0
    min_s = min(raw.values())
    if min_s < 0:
        raw = {k: v - min_s for k, v in raw.items()}
    total = sum(raw.values())
    if total == 0:
        w = 1 / len(raw)
        return {k: w for k in raw}
    return {k: v / total for k, v in raw.items()}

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