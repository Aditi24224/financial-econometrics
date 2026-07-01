"""
Volatility forecasting and evaluation.

Compares GARCH-based forecasts against realized volatility,
using standard forecast evaluation metrics.
"""

import numpy as np
import pandas as pd
from scipy import stats


def realized_volatility(
    returns: pd.Series,
    window: int = 22,
) -> pd.Series:
    """Rolling realized vol — the benchmark we're trying to forecast."""
    rv = returns.rolling(window).std() * np.sqrt(252)
    rv.name = "realized_vol"
    return rv.dropna()


def mincer_zarnowitz(
    forecast: np.ndarray,
    realized: np.ndarray,
) -> dict:
    """
    Mincer-Zarnowitz regression: realized = alpha + beta * forecast + eps

    A good forecast has:
      alpha ≈ 0 (no bias)
      beta ≈ 1 (correct scaling)
      High R²

    Joint test: H0: (alpha=0, beta=1)
    """
    import statsmodels.api as sm

    X = sm.add_constant(forecast)
    model = sm.OLS(realized, X).fit()

    alpha, beta = model.params
    r_sq = model.rsquared

    # F-test for (alpha=0, beta=1) jointly
    hypotheses = "(const = 0), (x1 = 1)"
    try:
        f_test = model.f_test(hypotheses)
        f_stat = float(f_test.fvalue)
        f_pval = float(f_test.pvalue)
    except Exception:
        f_stat = float("nan")
        f_pval = float("nan")

    return {
        "alpha": alpha,
        "beta": beta,
        "r_squared": r_sq,
        "f_statistic": f_stat,
        "f_pvalue": f_pval,
        "is_efficient": f_pval > 0.05 if not np.isnan(f_pval) else False,
    }


def forecast_error_metrics(
    forecast: np.ndarray,
    realized: np.ndarray,
) -> dict:
    """Standard forecast accuracy metrics."""
    err = forecast - realized
    abs_errors = np.abs(err)
    sq_errors = err ** 2
    pct_errors = abs_errors / np.maximum(realized, 1e-8) * 100

    return {
        "MAE": abs_errors.mean(),
        "RMSE": np.sqrt(sq_errors.mean()),
        "MAPE": pct_errors.mean(),
        "bias": err.mean(),
        "correlation": np.corrcoef(forecast, realized)[0, 1],
    }


def diebold_mariano(
    errors1: np.ndarray,
    errors2: np.ndarray,
    loss: str = "SE",
) -> dict:
    """
    Diebold-Mariano test for comparing two forecasts.
    H0: both forecasts have equal accuracy
    H1: forecast 1 is different from forecast 2

    loss: 'SE' for squared errors, 'AE' for absolute errors
    """
    if loss == "SE":
        d = errors1**2 - errors2**2
    else:
        d = np.abs(errors1) - np.abs(errors2)

    n = len(d)
    d_bar = d.mean()
    # HAC variance estimate (Newey-West with 1 lag)
    # TODO: auto-select lag order based on sample size
    gamma0 = np.var(d)
    if n > 1:
        gamma1 = np.cov(d[:-1], d[1:])[0, 1]
    else:
        gamma1 = 0

    var_d = (gamma0 + 2 * gamma1) / n
    var_d = max(var_d, 1e-15)

    dm_stat = d_bar / np.sqrt(var_d)
    pval = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_statistic": dm_stat,
        "p_value": pval,
        "forecast1_better": d_bar < 0,
        "significant": pval < 0.05,
    }
