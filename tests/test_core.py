"""
Tests for financial-econometrics core calculations.
All self-contained -- no network calls, no external data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cointegration import adf_test, half_life, spread_z_score
from vol_forecasting import forecast_error_metrics, diebold_mariano


# ---------------------------------------------------------------------------
# Stationarity (ADF)
# ---------------------------------------------------------------------------

class TestADFTest:

    def test_random_walk_is_non_stationary(self):
        """Cumulative sum (random walk) should not reject the unit-root null."""
        rng = np.random.default_rng(42)
        random_walk = pd.Series(np.cumsum(rng.normal(size=500)))
        result = adf_test(random_walk, name="rw")
        assert result["is_stationary"] == False

    def test_white_noise_is_stationary(self):
        """i.i.d. draws should reject the unit-root null."""
        rng = np.random.default_rng(42)
        white_noise = pd.Series(rng.normal(size=500))
        result = adf_test(white_noise, name="wn")
        assert result["is_stationary"] == True


# ---------------------------------------------------------------------------
# Half-life
# ---------------------------------------------------------------------------

class TestHalfLife:

    def test_known_ar1_half_life(self):
        """AR(1) with phi=0.95 => half-life = -ln2/ln(0.95) ~ 13.5."""
        rng = np.random.default_rng(42)
        phi = 0.95
        n = 2000
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal(0, 0.1)
        spread = pd.Series(x)

        hl = half_life(spread)
        expected_hl = -np.log(2) / np.log(phi)
        assert np.isclose(hl, expected_hl, rtol=0.30)


# ---------------------------------------------------------------------------
# Spread z-score
# ---------------------------------------------------------------------------

class TestSpreadZScore:

    def test_constant_spread_gives_zero_zscore(self):
        """Constant spread => z-score is 0 (or NaN from zero std)."""
        spread = pd.Series(np.full(200, 5.0))
        z = spread_z_score(spread, window=63)
        # std is zero so z is NaN; after dropna the series is empty
        # or if any numeric values exist they should be ~0
        finite = z[np.isfinite(z)]
        if len(finite) > 0:
            assert np.allclose(finite, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Forecast error metrics
# ---------------------------------------------------------------------------

class TestForecastErrorMetrics:

    def test_perfect_forecast_gives_zero_errors(self):
        actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predicted = actual.copy()
        metrics = forecast_error_metrics(predicted, actual)

        assert np.isclose(metrics["MAE"], 0.0, atol=1e-12)
        assert np.isclose(metrics["RMSE"], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Diebold-Mariano
# ---------------------------------------------------------------------------

class TestDieboldMariano:

    def test_identical_errors_not_significant(self):
        """Two identical error series => no difference, DM not significant."""
        errors = np.array([0.1, -0.2, 0.3, -0.1, 0.05, -0.15, 0.2, -0.05,
                           0.1, -0.2, 0.3, -0.1, 0.05, -0.15, 0.2, -0.05])
        result = diebold_mariano(errors, errors)
        # dm_stat should be ~0 and p_value should be large (not significant)
        assert result["p_value"] > 0.05
