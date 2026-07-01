"""
Cointegration analysis for pairs trading and relative value strategies.
Engle-Granger, Johansen, plus spread half-life estimation.
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

logger = logging.getLogger(__name__)


def adf_test(series: pd.Series, name: str = "") -> dict:
    """
    Augmented Dickey-Fuller test for stationarity.
    H0: unit root exists (non-stationary)
    """
    result = adfuller(series.dropna(), autolag="AIC")
    stat, pval, lags, nobs, critical, _ = result

    return {
        "series": name,
        "adf_stat": stat,
        "p_value": pval,
        "lags_used": lags,
        "n_obs": nobs,
        "critical_1pct": critical["1%"],
        "critical_5pct": critical["5%"],
        "is_stationary": pval < 0.05,
    }


def engle_granger_test(
    y1: pd.Series,
    y2: pd.Series,
    name1: str = "Y1",
    name2: str = "Y2",
) -> dict:
    """
    Engle-Granger two-step cointegration test.

    Step 1: Regress y1 on y2, get residuals
    Step 2: Test residuals for stationarity (ADF)

    If residuals are stationary => cointegrated.
    """
    # step 1: OLS regression
    # TODO: add Phillips-Ouliaris as alternative to EG
    Y = y1.values
    X = sm.add_constant(y2.values)
    ols_result = sm.OLS(Y, X).fit()

    hedge_ratio = ols_result.params[1]
    intercept = ols_result.params[0]
    residuals = ols_result.resid

    # step 2: ADF on residuals
    # use the coint function from statsmodels (handles critical values correctly)
    coint_stat, coint_pval, crit_values = coint(y1, y2)

    # also run ADF directly on residuals
    adf_resid = adf_test(pd.Series(residuals), "spread")

    # spread statistics
    spread = y1 - hedge_ratio * y2 - intercept
    spread_mean = spread.mean()
    spread_std = spread.std()

    return {
        "name1": name1,
        "name2": name2,
        "coint_stat": coint_stat,
        "coint_pval": coint_pval,
        "is_cointegrated": coint_pval < 0.05,
        "hedge_ratio": hedge_ratio,
        "intercept": intercept,
        "r_squared": ols_result.rsquared,
        "spread": spread,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "adf_on_spread": adf_resid,
        "critical_values": {
            "1%": crit_values[0],
            "5%": crit_values[1],
            "10%": crit_values[2],
        },
    }


def johansen_test(
    prices: pd.DataFrame,
    det_order: int = 0,  # 0 = no constant in cointegration, 1 = constant
    k_ar_diff: int = 1,
) -> dict:
    """
    Johansen cointegration test — handles multiple series simultaneously.
    Tests the number of cointegrating relationships.
    """
    result = coint_johansen(prices.dropna(), det_order, k_ar_diff)

    # trace statistics
    trace_stats = result.lr1
    trace_critical = result.cvt  # critical values at 90%, 95%, 99%

    # max eigenvalue statistics
    eigen_stats = result.lr2
    eigen_critical = result.cvm

    n_coint = 0
    for i in range(len(trace_stats)):
        if trace_stats[i] > trace_critical[i, 1]:  # 95% critical value
            n_coint = i + 1

    return {
        "n_cointegrating": n_coint,
        "trace_statistics": trace_stats,
        "trace_critical_95": trace_critical[:, 1],
        "eigen_statistics": eigen_stats,
        "eigen_critical_95": eigen_critical[:, 1],
        "eigenvectors": result.evec,
    }


def half_life(spread: pd.Series) -> float:
    """
    Estimate mean-reversion half-life of the spread.
    Fits an AR(1) to the spread: spread_t = phi * spread_{t-1} + eps
    Half-life = -ln(2) / ln(phi)

    Shorter half-life = faster mean reversion = more tradeable.
    """
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()

    # align
    min_len = min(len(spread_lag), len(spread_diff))
    y = spread_diff.iloc[-min_len:].values
    x = spread_lag.iloc[-min_len:].values.reshape(-1, 1)

    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()
    phi = 1 + model.params[1]  # AR(1) coefficient

    if phi <= 0 or phi >= 1:
        return float("inf")

    hl = -np.log(2) / np.log(phi)
    return hl


def spread_z_score(spread: pd.Series, window: int = 63) -> pd.Series:
    """
    Rolling z-score of the spread — signals for mean reversion.
    z > 2: short the spread, z < -2: long the spread
    """
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    z = (spread - mean) / std
    return z.dropna()


def pairs_analysis_summary(
    prices: pd.DataFrame,
    name1: str,
    name2: str,
) -> dict:
    """Full pairs analysis pipeline."""
    y1 = prices[name1]
    y2 = prices[name2]

    # stationarity of individual series
    adf1 = adf_test(y1, name1)
    adf2 = adf_test(y2, name2)

    # stationarity of returns (should be stationary)
    ret1 = np.log(y1 / y1.shift(1)).dropna()
    ret2 = np.log(y2 / y2.shift(1)).dropna()
    adf_ret1 = adf_test(ret1, f"{name1} returns")
    adf_ret2 = adf_test(ret2, f"{name2} returns")

    # cointegration
    eg = engle_granger_test(y1, y2, name1, name2)
    hl = half_life(eg["spread"])

    return {
        "adf_price1": adf1,
        "adf_price2": adf2,
        "adf_return1": adf_ret1,
        "adf_return2": adf_ret2,
        "engle_granger": eg,
        "half_life_days": hl,
        "z_score": spread_z_score(eg["spread"]),
    }
