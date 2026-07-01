"""
GARCH family volatility models — GARCH(1,1), EGARCH, and GJR-GARCH.
Uses the `arch` library for estimation.
"""

import logging

import numpy as np
import pandas as pd
from arch import arch_model

logger = logging.getLogger(__name__)


def fit_garch(
    returns: pd.Series,
    p: int = 1,
    q: int = 1,
    vol: str = "Garch",
    dist: str = "t",
) -> dict:
    """
    Fit a GARCH-family model.

    vol: 'Garch', 'EGARCH', or 'GJR-GARCH'  (mapped to arch library names)
    dist: 't' for Student-t (better for fat tails), 'normal' for Gaussian
    """
    # arch library uses slightly different names
    vol_map = {
        "Garch": "Garch",
        "EGARCH": "EGARCH",
        "GJR-GARCH": "GARCH",  # with o=1 for GJR
    }

    # scale returns to percentage (arch library convention)
    y = returns * 100

    if vol == "GJR-GARCH":
        model = arch_model(y, mean="Constant", vol="Garch", p=p, o=1, q=q, dist=dist)
    elif vol == "EGARCH":
        model = arch_model(y, mean="Constant", vol="EGARCH", p=p, o=1, q=q, dist=dist)
    else:
        model = arch_model(y, mean="Constant", vol=vol_map[vol], p=p, q=q, dist=dist)

    result = model.fit(disp="off")

    # conditional volatility (convert back from pct)
    cond_vol = result.conditional_volatility / 100
    ann_vol = cond_vol * np.sqrt(252)

    # standardized residuals
    std_resid = result.std_resid

    # persistence = sum of GARCH coefficients
    params = result.params
    # for standard GARCH: alpha + beta
    # parse params generically
    alpha_keys = [k for k in params.index if k.startswith("alpha")]
    beta_keys = [k for k in params.index if k.startswith("beta")]
    gamma_keys = [k for k in params.index if k.startswith("gamma")]

    alpha_sum = sum(params[k] for k in alpha_keys)
    beta_sum = sum(params[k] for k in beta_keys)
    persistence = alpha_sum + beta_sum

    return {
        "model_type": vol,
        "distribution": dist,
        "params": params.to_dict(),
        "log_likelihood": result.loglikelihood,
        "aic": result.aic,
        "bic": result.bic,
        "persistence": persistence,
        "half_life": np.log(2) / (-np.log(persistence)) if persistence < 1 else float("inf"),
        "conditional_vol": cond_vol,
        "annualized_vol": ann_vol,
        "std_residuals": std_resid,
        "summary_text": str(result.summary()),
    }


def compare_garch_models(
    returns: pd.Series,
) -> pd.DataFrame:
    """
    Fit GARCH, EGARCH, and GJR-GARCH, compare via AIC/BIC.
    """
    models = ["Garch", "EGARCH", "GJR-GARCH"]
    results = []

    for vol_type in models:
        try:
            fit = fit_garch(returns, vol=vol_type, dist="t")
            results.append({
                "Model": vol_type,
                "Log-Lik": f"{fit['log_likelihood']:.2f}",
                "AIC": f"{fit['aic']:.2f}",
                "BIC": f"{fit['bic']:.2f}",
                "Persistence": f"{fit['persistence']:.4f}",
                "Half-life (days)": f"{fit['half_life']:.1f}" if fit['half_life'] < 1000 else ">1000",
            })
        except Exception as e:
            logger.warning(f"Failed to fit {vol_type}: {e}")

    return pd.DataFrame(results)


def forecast_volatility(
    returns: pd.Series,
    vol: str = "Garch",
    horizon: int = 22,  # 1 month
) -> pd.DataFrame:
    """
    Forecast conditional volatility forward.
    """
    y = returns * 100

    if vol == "GJR-GARCH":
        model = arch_model(y, mean="Constant", vol="Garch", p=1, o=1, q=1, dist="t")
    elif vol == "EGARCH":
        model = arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="t")
    else:
        model = arch_model(y, mean="Constant", vol="Garch", p=1, q=1, dist="t")

    result = model.fit(disp="off")

    # EGARCH doesn't support analytic multi-step forecasts — use simulation
    if vol == "EGARCH" and horizon > 1:
        forecasts = result.forecast(horizon=horizon, method="simulation", simulations=1000)
    else:
        forecasts = result.forecast(horizon=horizon)

    # variance forecasts (in pct^2)
    var_fcast = forecasts.variance.iloc[-1].values
    vol_fcast = np.sqrt(var_fcast) / 100  # back to decimal daily vol
    ann_vol_fcast = vol_fcast * np.sqrt(252)

    df = pd.DataFrame({
        "Day": range(1, horizon + 1),
        "Daily Vol": vol_fcast,
        "Annualized Vol": ann_vol_fcast,
    })
    return df
