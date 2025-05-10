"""
Portfolio optimisation template – industry preselection + diversification
===========================================================================
Implements the user‑specified logic:
1. For each industry, pick the **best 5 stocks** evaluated on the last 60 calendar‑days
   window (≈ 2 months) prior to `evaluation_date`, ranked jointly by
   *Sharpe ratio* (higher = better) and *Value at Risk* 95 %(lower = better).
2. From that candidate set choose up to **30 stocks** with a greedy
   low‑correlation (|ρ| ≤ 0.8) filter, favouring higher mean returns.
3. Return equal weights for the final selection (can be adapted).

The public `run()` function keeps the contract required by the back‑tester.
"""
from __future__ import annotations
from typing import Dict, Any, List
from collections import defaultdict
import copy
import warnings
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

WINDOW_DAYS = 60               # ≈ two calendar months
CVAR_LEVEL = 0.95              # 95 % one‑sided VaR (historic)
PER_INDUSTRY = 5               # top N per industry in preselection
FINAL_MAX = 30                 # cap on final portfolio size
CORR_THRESHOLD = 0.7           # max |ρ| between selected assets

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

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

#Computes the Sharpe-Ratio
def _sharpe(r: pd.Series) -> float:
    if r.std(ddof=0) == 0:
        return -float("inf")
    return r.mean() / r.std(ddof=0)

#Computes the Conditional Variance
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

        # Kombinierter Score: höhere Werte = besser
        #Can be found using XGBoost or similar in a more sophisticated version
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
def _quantum_weight_model(
    tickers: List[str],
    returns: pd.DataFrame,
    quantum_params: Dict[str, Any] | None = None,
) -> Dict[str, float]:
    """
    Placeholder for quantum optimizer.
    Input:
        - tickers: list of selected tickers
        - returns: historical returns DataFrame (columns = tickers)
        - quantum_params: dict with parameters for your quantum backend/model

    Output:
        - dict: {ticker: weight} with weights summing to 1
    """
    raise NotImplementedError("Quantum weight model not implemented yet.")
    return 

# -----------------------------------------------------------------------------
# Main optimiser wrapper
# -----------------------------------------------------------------------------

def _optimise(
    assets: Dict[str, dict],
    evaluation_date: str | pd.Timestamp,
    num_assets_cap: int,
    use_quantum_weights: bool = False,
    quantum_params: Dict[str, Any] | None = None,
) -> Dict[str, float]:
    prices = _build_price_df(assets)
    window_prices = _latest_window(prices, evaluation_date, WINDOW_DAYS)
    returns = _daily_returns(window_prices)

    # Step 1: industry preselection
    candidates = _preselect(returns, assets, window_prices)
    if not candidates:
        warnings.warn("No candidates after preselection; returning empty portfolio.")
        return {}

    # Step 2: diversified pick
    max_final = min(num_assets_cap, FINAL_MAX)
    chosen = _diversified_pick(returns, candidates, max_final)
    if not chosen:
        warnings.warn("Diversification filter removed all assets; returning empty portfolio.")
        return {}

    # Step 3: compute weights
    if use_quantum_weights:
        try:
            weights = _quantum_weight_model(chosen, returns[chosen], quantum_params)
        except Exception as e:
            warnings.warn(f"Quantum optimizer failed, falling back to equal weights. Error: {e}")
            weights = {tkr: 1 / len(chosen) for tkr in chosen}
    else:
        weights = {tkr: 1 / len(chosen) for tkr in chosen}

    return weights

# -----------------------------------------------------------------------------
# Public API – entry point
# -----------------------------------------------------------------------------

def run(
    input_data: Dict[str, Any],
    solver_params: Dict[str, Any] | None = None,
    extra_arguments: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Portfolio construction as per user specs."""
    num_assets_cap = input_data["num_assets"]
    assets = copy.deepcopy(input_data["assets"])  # stay side‑effect‑free
    evaluation_date = input_data["evaluation_date"]

    weights = _optimise(assets, evaluation_date, num_assets_cap)

    return {
        "selected_assets_weights": weights,
        "num_selected_assets": len(weights),
    }

# -----------------------------------------------------------------------------
# Self‑test (can be removed in production)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import random, json

    random.seed(0)
    # Dummy data generation
    tickers = [f"T{i:02d}" for i in range(50)]
    industries = ["Tech", "Banks", "Utilities", "Airlines", "Retail"]
    today = pd.Timestamp("2025-05-10")
    history_len = 120

    dummy_assets = {}
    for t in tickers:
        start_price = 100 + random.random() * 20
        # Geometric random walk
        prices = [start_price]
        for _ in range(history_len - 1):
            prices.append(prices[-1] * (1 + random.gauss(0.0005, 0.02)))
        dates = [str(today - pd.Timedelta(days=history_len - 1 - i)) for i in range(history_len)]
        dummy_assets[t] = {
            "history": dict(zip(dates, prices)),
            "industry": random.choice(industries),
        }

    inp = {
        "num_assets": 30,
        "assets": dummy_assets,
        "evaluation_date": str(today),
    }

    out = run(inp)
    print(json.dumps(out, indent=2))
