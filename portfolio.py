from __future__ import annotations
from typing import Dict, Any, List
from collections import defaultdict
import copy
import warnings
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
import json
import random

WINDOW_DAYS = 60               # ≈ two calendar months
CVAR_LEVEL = 0.95              # 95 % one‑sided VaR (historic)
PER_INDUSTRY = 5               # top N per industry in preselection
FINAL_MAX = 30                 # cap on final portfolio size
CORR_THRESHOLD = 0.7           # max |ρ| between selected assets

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
    return prices.bfill().pct_change().dropna(how="all")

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

def _momentum(prices: pd.Series, window: int = 20) -> float:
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

def _preselect(returns: pd.DataFrame, assets_meta: Dict[str, dict], prices: pd.DataFrame) -> List[str]:
    scores = []  # list[tuple(ticker, industry, GOODNESS_score)]

    # Ensure we have at least some data
    if returns.empty or prices.empty:
        warnings.warn("Empty returns or prices DataFrame in _preselect")
        return []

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
            # Can be found using XGBoost or similar in a more sophisticated version
            raw_score = (
                + 0.30 * sharpe
                - 0.20 * cvar
                + 0.15 * momentum
                - 0.10 * abs(max_dd)
                + 0.15 * trend_r2
                - 0.10 * downside_vol
            )

            industry = assets_meta.get(tkr, {}).get("industry", "Unknown")
            scores.append((tkr, industry, -raw_score, sharpe, cvar))  # -Score, da Sortierung auf "niedrig ist besser"
        except Exception as e:
            warnings.warn(f"Error calculating scores for {tkr}: {e}")
            continue

    # If no scores calculated, return empty list
    if not scores:
        return []

    # Collect best PER_INDUSTRY per industry
    per_industry: dict[str, List[tuple]] = defaultdict(list)
    for row in scores:
        per_industry[row[1]].append(row)

    selected: List[str] = []
    for industry, rows in per_industry.items():
        rows_sorted = sorted(rows, key=lambda x: x[2])  # lower GOODNESS → better
        top = [tkr for tkr, *_ in rows_sorted[:PER_INDUSTRY]]
        selected.extend(top)

    return selected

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
def quantum_optimise(num_sectors: int = 11) -> Dict[str, float]:
    """A simple placeholder for a quantum optimizer that returns equal weights for each sector."""
    weight = 1 / num_sectors
    sectors = [f"Sector {i+1}" for i in range(num_sectors)]  # Example sector names
    return {sector: weight for sector in sectors}

# -----------------------------------------------------------------------------
# Main optimization function, now calling quantum optimizer if needed
# -----------------------------------------------------------------------------
#                                                                                                  SET TRUE IF IMPLEMENTED
def _optimise(assets: Dict[str, dict], evaluation_date: str | pd.Timestamp, num_assets_cap: int, use_quantum: bool = False) -> Dict[str, float]:
    try:
        prices = _build_price_df(assets)
        
        # Ensure we have enough price data before evaluation_date
        if prices.empty or prices.index.max() < pd.Timestamp(evaluation_date) - pd.Timedelta(days=WINDOW_DAYS):
            warnings.warn(f"Insufficient price data before {evaluation_date}; returning empty portfolio.")
            return {}
            
        window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
        returns = _daily_returns(window_prices)
        
        # Ensure we have enough return data to work with
        if returns.empty or returns.shape[0] < 10:  # Need minimum data points
            warnings.warn(f"Insufficient return data before {evaluation_date}; returning empty portfolio.")
            return {}

        # Step 1: Industry preselection
        candidates = _preselect(returns, assets, window_prices)
        if not candidates:
            warnings.warn("No candidates after preselection; returning empty portfolio.")
            return {}

        # Step 2: Diversified pick
        max_final = min(num_assets_cap, FINAL_MAX)
        chosen = _diversified_pick(returns, candidates, max_final)
        
        if not chosen:
            warnings.warn("No assets chosen after diversification; returning empty portfolio.")
            return {}

        if use_quantum:
            # Step 3: Use quantum optimizer to allocate weights across sectors (placeholder)
            # For now, we'll just do equal weights since quantum_optimise is just a placeholder
            weight = 1 / len(chosen)
            weights = {tkr: weight for tkr in chosen}
        else:
            # Step 3: Compute weights for the final selection using classical method
            weight = 1 / len(chosen) if chosen else 0
            weights = {tkr: weight for tkr in chosen}

        return weights
        
    except Exception as e:
        warnings.warn(f"Error in optimization process: {e}; returning empty portfolio.")
        return {}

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

# Only run when script is executed directly, not when imported as a module
if __name__ == "__main__":
    # Example usage for testing purposes
    try:
        with open("input.json", "r") as f:
            data = json.load(f)
            input_data = data["data"]
            
            # For direct testing, we need to manually set evaluation_date
            # since it's normally added by main.py
            if "from" in input_data:
                input_data["evaluation_date"] = input_data["from"]
                print(f"Setting evaluation_date to {input_data['evaluation_date']} for testing")
            
            result = run(input_data)
            print(f"Selected {len(result['selected_assets_weights'])} assets")
            
            # Display results
            for asset, weight in result["selected_assets_weights"].items():
                print(f"{asset}: {weight:.4f}")
    except Exception as e:
        print(f"Error during execution: {e}")