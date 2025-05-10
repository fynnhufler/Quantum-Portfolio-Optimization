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
CVAR_LEVEL = 0.95              # 95 % one‑sided VaR (historic)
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
    return df

def _latest_window(df: pd.DataFrame, evaluation_date: str | pd.Timestamp, n_days: int) -> pd.DataFrame:
    """Slice the DataFrame to last *n_days* prior to `evaluation_date`."""
    eval_ts = pd.Timestamp(evaluation_date)
    df = df[df.index < eval_ts]
    if df.empty:
        raise ValueError("No price data before evaluation_date.")
    start_ts = eval_ts - pd.Timedelta(days=n_days)
    return df[df.index >= start_ts]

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

    for tkr in returns.columns:
        r = returns[tkr].dropna()
        p = prices[tkr].loc[r.index]  # sicherstellen, dass price & return-Zeiträume matchen
        if r.empty or len(p) < 20:
            continue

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
    #NEEDS TO BE REWORKED
    if not candidates:
        return []

    r_bar = returns[candidates].mean()
    ordered = r_bar.sort_values(ascending=False).index.tolist()

    corr = returns[candidates].corr().abs()
    chosen: List[str] = []
    #Only compare outside own industry
    for tkr in ordered:
        if len(chosen) >= max_assets:
            break
        if not chosen:
            chosen.append(tkr)
            continue
        # Max abs correlation with current basket
        max_corr = corr.loc[tkr, chosen].max()
        if pd.isna(max_corr) or max_corr <= CORR_THRESHOLD:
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
    prices = _build_price_df(assets)
    window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
    returns = _daily_returns(window_prices)

    # Step 1: Industry preselection
    candidates = _preselect(returns, assets, window_prices)
    if not candidates:
        warnings.warn("No candidates after preselection; returning empty portfolio.")
        return {}

    # Step 2: Diversified pick
    max_final = min(num_assets_cap, FINAL_MAX)
    chosen = _diversified_pick(returns, candidates, max_final)

    if use_quantum:
        # Step 3: Use quantum optimizer to allocate weights across sectors (placeholder)
        weights = quantum_optimise()  # Call the quantum optimizer here
    else:
        # Step 3: Compute weights for the final selection using classical method
        weight = 1 / len(chosen) if chosen else 0
        weights = {tkr: weight for tkr in chosen}

    return weights

# ---- Public API – entry point ----
def run(input_data: Dict[str, Any], solver_params: Dict[str, Any] | None = None, extra_arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Portfolio construction based on user specs."""
    num_assets_cap = input_data["num_assets"]
    assets = input_data["assets"]  # Assets directly from input
    evaluation_date = input_data["evaluation_date"]

    # Check if the quantum optimizer should be used
    use_quantum = input_data.get("use_quantum", False)  # Default to False if not specified

    # Step 1: Preselection and Diversification
    prices = _build_price_df(assets)
    window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
    returns = _daily_returns(window_prices)
    candidates = _preselect(returns, assets, window_prices)
    if not candidates:
        warnings.warn("No candidates after preselection.")
        return {}

    # Step 2: Diversified pick
    max_final = min(num_assets_cap, FINAL_MAX)
    chosen = _diversified_pick(returns, candidates, max_final)

    # Step 3: Compute weights for the final selection (or quantum if enabled)
    weights = _optimise(assets, evaluation_date, num_assets_cap, use_quantum)

    # Plotting the results
    plot_results(weights, returns, evaluation_date)
    display_metrics(weights, returns)

    return {
        "selected_assets_weights": weights,
        "num_selected_assets": len(weights),
    }

def plot_results(selected_assets_weights, returns, evaluation_date):
    """Plots the selected assets and their weights."""
    tickers = list(selected_assets_weights.keys())
    weights = list(selected_assets_weights.values())
    plt.figure(figsize=(10, 6))
    plt.bar(tickers, weights)
    plt.xlabel("Asset")
    plt.ylabel("Weight")
    plt.title(f"Selected Assets Weights as of {evaluation_date}")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def display_metrics(selected_assets_weights, returns):
    """Print relevant metrics for the selected assets."""
    print("\nSelected assets and their weights:")
    for asset, weight in selected_assets_weights.items():
        print(f"{asset}: {weight:.4f}")

    # Display metrics: Sharpe ratio and VaR for selected assets
    for asset in selected_assets_weights:
        r = returns[asset].dropna()
        sharpe = _sharpe(r)
        var = _hist_cvar(r)
        print(f"\nAsset: {asset}")
        print(f"Sharpe Ratio: {sharpe:.4f}")
        print(f"Value at Risk (95%): {var:.4f}")

assets_data = pd.read_json('input.json')

input_data = {
    "num_assets": 10,
    "assets": assets_data,  # Your assets data here
    "from": "2023-01-01",
    "to": "2023-12-31",
    "use_quantum": True  # Set this to True to enable quantum optimization 
}
result = run(input_data, solver_params=None, extra_arguments=None)
print(result)