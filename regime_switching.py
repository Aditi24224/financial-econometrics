"""
Markov regime-switching model for financial returns.

Detects shifts between market regimes (e.g., low-vol bull vs high-vol bear).
Uses Hamilton's (1989) regime-switching framework via statsmodels.

Useful for:
  - Dynamic risk management (adjust VaR by regime)
  - Understanding structural breaks
  - Conditional asset allocation
"""

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def fit_regime_switching(
    returns: pd.Series,
    n_regimes: int = 2,
    switching_variance: bool = True,
) -> dict:
    """
    Fit a Markov-switching model to return series.

    Two-regime model:
      Regime 0: typically low-vol / positive drift ('bull')
      Regime 1: typically high-vol / negative drift ('bear')

    switching_variance=True means each regime has its own volatility.
    """
    y = returns.dropna() * 100  # scale for numerical stability

    model = sm.tsa.MarkovAutoregression(
        y,
        k_regimes=n_regimes,
        order=1,  # AR(1) within each regime
        switching_ar=False,
        switching_variance=switching_variance,
    )

    result = model.fit(search_reps=20, em_iter=100)

    # extract regime parameters
    regimes = {}
    params = result.params

    for i in range(n_regimes):
        # mean (constant term in each regime)
        mean_key = f"const[{i}]"
        mean = params.get(mean_key, 0) / 100  # back to decimal

        # variance
        var_key = f"sigma2[{i}]"
        var = params.get(var_key, 0) / (100**2)  # back to decimal
        vol = np.sqrt(var) if var > 0 else 0

        regimes[i] = {
            "mean_daily": mean,
            "mean_annual": mean * 252,
            "vol_daily": vol,
            "vol_annual": vol * np.sqrt(252),
        }

    # smoothed probabilities
    smoothed_probs = result.smoothed_marginal_probabilities

    # transition matrix
    transition_matrix = result.regime_transition

    # identify which regime is 'high vol' (bear)
    vols = [regimes[i]["vol_daily"] for i in range(n_regimes)]
    bear_regime = np.argmax(vols)
    bull_regime = np.argmin(vols)

    # label regimes
    regime_labels = {}
    for i in range(n_regimes):
        if i == bear_regime:
            regime_labels[i] = "High Volatility"
        elif i == bull_regime:
            regime_labels[i] = "Low Volatility"
        else:
            regime_labels[i] = f"Regime {i}"

    # current regime probability
    # might want to expose filtered probs too for online use
    current_probs = smoothed_probs.iloc[-1]

    return {
        "regimes": regimes,
        "regime_labels": regime_labels,
        "transition_matrix": transition_matrix,
        "smoothed_probs": smoothed_probs,
        "current_probs": current_probs.to_dict(),
        "log_likelihood": result.llf,
        "aic": result.aic,
        "bic": result.bic,
        "n_regimes": n_regimes,
        "bear_regime": bear_regime,
        "bull_regime": bull_regime,
    }


def regime_statistics(
    returns: pd.Series,
    smoothed_probs: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Compute return statistics conditional on regime.
    Assigns each day to the most probable regime.
    """
    regime_assignments = smoothed_probs.values.argmax(axis=1)

    # align lengths
    min_len = min(len(returns), len(regime_assignments))
    rets = returns.iloc[-min_len:].values
    regimes = regime_assignments[-min_len:]

    rows = []
    for regime in sorted(set(regimes)):
        mask = regimes == regime
        regime_rets = rets[mask]

        rows.append({
            "Regime": regime,
            "Days": int(mask.sum()),
            "% of Time": f"{mask.mean():.1%}",
            "Mean (daily)": f"{regime_rets.mean():.4%}",
            "Vol (daily)": f"{regime_rets.std():.4%}",
            "Mean (annual)": f"{regime_rets.mean() * 252:.2%}",
            "Vol (annual)": f"{regime_rets.std() * np.sqrt(252):.2%}",
            "Sharpe": f"{regime_rets.mean() / regime_rets.std() * np.sqrt(252):.2f}"
                if regime_rets.std() > 0 else "N/A",
            "Min": f"{regime_rets.min():.2%}",
            "Max": f"{regime_rets.max():.2%}",
        })

    return pd.DataFrame(rows)


def expected_regime_duration(transition_matrix: np.ndarray) -> dict:
    """
    Expected duration of each regime in days.
    Duration = 1 / (1 - p_ii) where p_ii is the self-transition prob.
    """
    durations = {}
    for i in range(transition_matrix.shape[0]):
        p_stay = transition_matrix[i, i]
        duration = 1 / (1 - p_stay) if p_stay < 1 else float("inf")
        durations[i] = duration
    return durations
