"""Plotting for financial econometrics."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_garch_volatility(
    returns, cond_vol, model_name, save_path=None,
):
    """Conditional volatility from GARCH with return overlay."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.plot(returns.index, returns.values * 100, color="#7f8c8d", alpha=0.5, linewidth=0.5)
    ax1.set_ylabel("Return (%)")
    ax1.set_title(f"{model_name} — Returns and Conditional Volatility")
    ax1.grid(True, alpha=0.2)

    # align conditional vol to returns index
    vol_index = returns.index[-len(cond_vol):]
    ax2.plot(vol_index, cond_vol.values * np.sqrt(252) * 100, color="#c0392b", linewidth=1)
    ax2.set_ylabel("Annualized Vol (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_regime_probabilities(
    returns, smoothed_probs, regime_labels, save_path=None,
):
    """Returns colored by regime + regime probability panel."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})

    # align lengths
    min_len = min(len(returns), len(smoothed_probs))
    ret_plot = returns.iloc[-min_len:]
    probs = smoothed_probs.iloc[-min_len:]

    # identify bear regime (higher vol)
    bear_col = probs.columns[-1]  # typically the last regime is high-vol

    # color returns by regime
    regime = probs.values.argmax(axis=1)
    colors = np.where(regime == bear_col, "#e74c3c", "#27ae60")

    ax1.bar(ret_plot.index, ret_plot.values * 100, color=colors, width=1, alpha=0.6)
    ax1.set_ylabel("Return (%)")
    ax1.set_title("Returns Colored by Regime")
    ax1.grid(True, alpha=0.2)

    # regime probabilities
    for col in probs.columns:
        label = regime_labels.get(col, f"Regime {col}")
        ax2.plot(probs.index, probs[col], linewidth=1, label=label)

    ax2.set_ylabel("Probability")
    ax2.set_xlabel("Date")
    ax2.legend(frameon=False, loc="upper right")
    ax2.set_ylim([0, 1])
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_spread_analysis(
    prices, spread, z_score, name1, name2, save_path=None,
):
    """Three-panel: price series, spread, z-score with trading signals."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # normalized prices
    norm1 = prices[name1] / prices[name1].iloc[0] * 100
    norm2 = prices[name2] / prices[name2].iloc[0] * 100
    ax1.plot(norm1.index, norm1.values, label=name1, color="#2c3e50")
    ax1.plot(norm2.index, norm2.values, label=name2, color="#e07b39")
    ax1.set_ylabel("Normalized Price")
    ax1.set_title(f"Cointegration Analysis: {name1} vs {name2}")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.2)

    # spread
    ax2.plot(spread.index, spread.values, color="#3498db", linewidth=0.8)
    ax2.axhline(spread.mean(), color="#c0392b", linestyle="--", alpha=0.5, label="Mean")
    ax2.fill_between(spread.index,
                     spread.mean() - 2*spread.std(),
                     spread.mean() + 2*spread.std(),
                     alpha=0.1, color="#3498db")
    ax2.set_ylabel("Spread")
    ax2.legend(frameon=False)
    ax2.grid(True, alpha=0.2)

    # z-score with trading bands
    ax3.plot(z_score.index, z_score.values, color="#2c3e50", linewidth=0.8)
    ax3.axhline(2, color="#c0392b", linestyle="--", alpha=0.5)
    ax3.axhline(-2, color="#27ae60", linestyle="--", alpha=0.5)
    ax3.axhline(0, color="gray", linewidth=0.5)
    ax3.fill_between(z_score.index, -2, 2, alpha=0.05, color="gray")
    ax3.set_ylabel("Z-Score")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_vol_forecast_eval(
    forecast, realized, model_name, save_path=None,
):
    """Forecast vs realized scatter + time series."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # scatter
    ax1.scatter(forecast, realized, color="#3498db", alpha=0.3, s=5)
    lims = [min(forecast.min(), realized.min()), max(forecast.max(), realized.max())]
    ax1.plot(lims, lims, "r--", linewidth=1, label="Perfect forecast")
    ax1.set_xlabel("Forecast Vol")
    ax1.set_ylabel("Realized Vol")
    ax1.set_title(f"{model_name} — Forecast vs Realized")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.2)

    # time series overlay
    ax2.plot(range(len(forecast)), forecast, color="#e07b39", alpha=0.7, linewidth=0.8, label="Forecast")
    ax2.plot(range(len(realized)), realized, color="#2c3e50", alpha=0.7, linewidth=0.8, label="Realized")
    ax2.set_xlabel("Observation")
    ax2.set_ylabel("Volatility")
    ax2.set_title("Forecast Tracking")
    ax2.legend(frameon=False)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
