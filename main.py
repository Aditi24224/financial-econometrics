"""
Financial Econometrics & Regime Detection — main runner.

Fits GARCH volatility models, detects market regimes via Markov-switching,
tests cointegration for pairs, and evaluates volatility forecasts.

Usage:
    python main.py
"""

import logging

import numpy as np
import pandas as pd

from config import OUTPUT_DIR, EQUITY_TICKERS, FX_TICKERS, PAIRS, DATA_START
from data_loader import fetch_prices, compute_returns, fetch_pair_prices
from garch_models import fit_garch, compare_garch_models, forecast_volatility
from regime_switching import (
    fit_regime_switching, regime_statistics, expected_regime_duration,
)
from cointegration import pairs_analysis_summary, adf_test
from vol_forecasting import (
    realized_volatility, mincer_zarnowitz,
    forecast_error_metrics, diebold_mariano,
)
from visualizations import (
    plot_garch_volatility, plot_regime_probabilities,
    plot_spread_analysis, plot_vol_forecast_eval,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def run():
    logger.info("=" * 60)
    logger.info("FINANCIAL ECONOMETRICS & REGIME DETECTION")
    logger.info("=" * 60)

    # --- fetch data ---
    eq_prices = fetch_prices(EQUITY_TICKERS)
    eq_returns = compute_returns(eq_prices)

    # use SPY as primary series for GARCH and regime analysis
    spy_ret = eq_returns[EQUITY_TICKERS[0]]
    print(f"\nPrimary series: {EQUITY_TICKERS[0]}")
    print(f"Data: {spy_ret.index[0].date()} to {spy_ret.index[-1].date()}")
    print(f"Observations: {len(spy_ret)}")

    # ================================================================
    # PART 1: GARCH Volatility Modeling
    # ================================================================
    print("\n" + "=" * 60)
    print("PART 1: GARCH VOLATILITY MODELS")
    print("=" * 60)

    # compare models
    comparison = compare_garch_models(spy_ret)
    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    # fit best model (EGARCH typically wins for equities)
    best_model = "EGARCH"
    garch_fit = fit_garch(spy_ret, vol=best_model, dist="t")

    print(f"\n{best_model} Parameters:")
    for param, val in garch_fit["params"].items():
        print(f"  {param:>12s}: {val:.6f}")
    print(f"  Persistence:   {garch_fit['persistence']:.4f}")
    print(f"  Half-life:     {garch_fit['half_life']:.1f} days")

    # current vol estimate
    current_vol = garch_fit["annualized_vol"].iloc[-1]
    print(f"\n  Current annualized vol estimate: {current_vol:.2%}")

    # forecast
    fcast = forecast_volatility(spy_ret, vol=best_model, horizon=22)
    print(f"\n  22-day Vol Forecast (annualized):")
    for _, row in fcast.iloc[::5].iterrows():  # every 5th day
        print(f"    Day {int(row['Day']):>2d}: {row['Annualized Vol']:.2%}")

    plot_garch_volatility(
        spy_ret, garch_fit["conditional_vol"], best_model,
        save_path=OUTPUT_DIR / "garch_volatility.png"
    )

    # ================================================================
    # PART 2: Regime Switching
    # ================================================================
    print("\n" + "=" * 60)
    print("PART 2: MARKOV REGIME-SWITCHING MODEL")
    print("=" * 60)

    regime_result = fit_regime_switching(spy_ret, n_regimes=2)

    print("\nRegime Parameters:")
    for i, params in regime_result["regimes"].items():
        label = regime_result["regime_labels"][i]
        print(f"  {label}:")
        print(f"    Mean (annual):  {params['mean_annual']:.2%}")
        print(f"    Vol (annual):   {params['vol_annual']:.2%}")

    durations = expected_regime_duration(regime_result["transition_matrix"])
    print("\n  Expected Regime Duration:")
    for i, d in durations.items():
        label = regime_result["regime_labels"][i]
        print(f"    {label}: {float(d):.1f} days")

    print("\n  Current Regime Probabilities:")
    for i, prob in regime_result["current_probs"].items():
        label = regime_result["regime_labels"].get(i, f"Regime {i}")
        print(f"    {label}: {prob:.2%}")

    # conditional statistics
    regime_stats = regime_statistics(
        spy_ret, regime_result["smoothed_probs"]
    )
    print("\n  Regime-Conditional Statistics:")
    print(regime_stats.to_string(index=False))

    plot_regime_probabilities(
        spy_ret, regime_result["smoothed_probs"],
        regime_result["regime_labels"],
        save_path=OUTPUT_DIR / "regime_probabilities.png"
    )

    # ================================================================
    # PART 3: Cointegration Analysis
    # ================================================================
    print("\n" + "=" * 60)
    print("PART 3: COINTEGRATION & PAIRS ANALYSIS")
    print("=" * 60)

    for t1, t2 in PAIRS:
        try:
            pair_prices = fetch_pair_prices(t1, t2)
            if len(pair_prices) < 100:
                continue

            analysis = pairs_analysis_summary(pair_prices, t1, t2)
            eg = analysis["engle_granger"]

            coint_str = "YES" if eg["is_cointegrated"] else "NO"
            print(f"\n  {t1} / {t2}:")
            print(f"    Cointegrated: {coint_str} (p={eg['coint_pval']:.4f})")
            print(f"    Hedge ratio:  {eg['hedge_ratio']:.4f}")
            print(f"    R-squared:    {eg['r_squared']:.4f}")
            print(f"    Half-life:    {analysis['half_life_days']:.1f} days")

            # current z-score
            z = analysis["z_score"]
            if len(z) > 0:
                print(f"    Current z:    {z.iloc[-1]:.2f}")

                # plot the best pair (most cointegrated)
                if eg["is_cointegrated"]:
                    plot_spread_analysis(
                        pair_prices, eg["spread"], z, t1, t2,
                        save_path=OUTPUT_DIR / f"spread_{t1}_{t2}.png"
                    )
        except Exception as e:
            logger.warning(f"Failed pair {t1}/{t2}: {e}")

    # ================================================================
    # PART 4: Volatility Forecast Evaluation
    # ================================================================
    print("\n" + "=" * 60)
    print("PART 4: VOLATILITY FORECAST EVALUATION")
    print("=" * 60)

    rv = realized_volatility(spy_ret, window=22)

    # get GARCH conditional vol as forecast (1-step-ahead)
    garch_vol = garch_fit["annualized_vol"]

    # align series
    common_idx = rv.index.intersection(garch_vol.index)
    rv_aligned = rv.loc[common_idx].values
    fc_aligned = garch_vol.loc[common_idx].values

    # Mincer-Zarnowitz
    mz = mincer_zarnowitz(fc_aligned, rv_aligned)
    print(f"\nMincer-Zarnowitz Regression ({best_model}):")
    print(f"  alpha:    {mz['alpha']:.4f} (want ~0)")
    print(f"  beta:     {mz['beta']:.4f} (want ~1)")
    print(f"  R²:       {mz['r_squared']:.4f}")
    print(f"  Efficient: {'YES' if mz['is_efficient'] else 'NO'} (p={mz['f_pvalue']:.4f})")

    # error metrics
    errors = forecast_error_metrics(fc_aligned, rv_aligned)
    print(f"\n  MAE:  {errors['MAE']:.4f}")
    print(f"  RMSE: {errors['RMSE']:.4f}")
    print(f"  MAPE: {errors['MAPE']:.1f}%")
    print(f"  Bias: {errors['bias']:.4f}")
    print(f"  Corr: {errors['correlation']:.4f}")

    # compare GARCH vs simple rolling vol forecast
    simple_vol = spy_ret.rolling(22).std() * np.sqrt(252)
    simple_aligned = simple_vol.loc[common_idx].values

    dm = diebold_mariano(
        fc_aligned - rv_aligned,
        simple_aligned - rv_aligned,
        loss="SE"
    )
    print(f"\n  Diebold-Mariano ({best_model} vs Rolling):")
    print(f"    DM stat:     {dm['dm_statistic']:.4f}")
    print(f"    p-value:     {dm['p_value']:.4f}")
    print(f"    Better model: {best_model if dm['forecast1_better'] else 'Rolling'}")

    plot_vol_forecast_eval(
        fc_aligned, rv_aligned, best_model,
        save_path=OUTPUT_DIR / "vol_forecast_eval.png"
    )

    logger.info(f"Plots saved to {OUTPUT_DIR}/")
    print(f"\nDone. Outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    run()
