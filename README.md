# Financial Econometrics & Regime Detection

GARCH volatility modeling, Markov regime-switching, cointegration-based pairs analysis, and rigorous volatility forecast evaluation.

## Overview

Fits GARCH-family models with Student-t innovations to capture volatility clustering and fat tails in equity returns. Hamilton's regime-switching framework detects structural shifts between bull and bear states. Engle-Granger and Johansen tests identify cointegrated pairs for mean-reversion strategies, with half-life and z-score signals. Forecast quality is assessed via Mincer-Zarnowitz efficiency and the Diebold-Mariano test.

## Architecture

```mermaid
flowchart LR
    A[yfinance API] --> B[data_loader]
    B -->|SPY, QQQ returns| C[garch_models]
    B -->|SPY returns| D[regime_switching]
    B -->|Pair prices| E[cointegration]

    C -->|Conditional vol| F[vol_forecasting]
    F --> G[Mincer-Zarnowitz / DM Test]

    C --> H[visualizations]
    D --> H
    E --> H
    G --> H
    H --> I[output/]
```

## Mathematical Framework

**GARCH(1,1) with Student-t innovations**

$$\sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2, \qquad \varepsilon_t = \sigma_t z_t, \quad z_t \sim t_\nu$$

Persistence $= \alpha + \beta$, half-life of a vol shock $= \frac{\ln 2}{-\ln(\alpha + \beta)}$

**EGARCH (captures leverage effect)**

$$\ln \sigma_t^2 = \omega + \alpha\left(\left|\frac{\varepsilon_{t-1}}{\sigma_{t-1}}\right| - \sqrt{\frac{2}{\pi}}\right) + \gamma \frac{\varepsilon_{t-1}}{\sigma_{t-1}} + \beta \ln \sigma_{t-1}^2$$

$\gamma < 0$ implies negative returns increase volatility more than positive returns of equal magnitude.

**Hamilton Regime-Switching**

Transition probabilities between $K$ regimes:

$$P(S_t = j \mid S_{t-1} = i) = p_{ij}, \qquad E[\text{duration in regime } i] = \frac{1}{1 - p_{ii}}$$

**Engle-Granger Cointegration (two-step)**

Step 1: $\; y_{1,t} = \hat{\beta}_0 + \hat{\beta}_1 \, y_{2,t} + \hat{u}_t$

Step 2: ADF test on $\hat{u}_t$. If $\hat{u}_t \sim I(0)$, the pair is cointegrated with hedge ratio $\hat{\beta}_1$.

Half-life of mean reversion: $\quad \tau_{1/2} = -\frac{\ln 2}{\ln \phi}$ where $\phi$ is the AR(1) coefficient of the spread.

**Mincer-Zarnowitz Efficiency**

$$\sigma_t^{\text{realized}} = \alpha + \beta \, \hat{\sigma}_t^{\text{forecast}} + \epsilon_t$$

Efficient forecast: $H_0\!: \alpha = 0, \; \beta = 1$ (joint F-test).

**Diebold-Mariano Test**

$$DM = \frac{\bar{d}}{\sqrt{\hat{\text{Var}}(\bar{d})}} \sim N(0,1), \qquad d_t = L(e_{1,t}) - L(e_{2,t})$$

with Newey-West HAC variance estimator.

## Modules

| File | Description |
|------|-------------|
| `config.py` | Equity tickers (SPY, QQQ), FX pairs, cointegration pairs (GLD/SLV, XLE/USO, EWA/EWC, KO/PEP), data start date |
| `data_loader.py` | Fetches adjusted close prices via yfinance, computes log returns, aligns pair data |
| `garch_models.py` | Fits GARCH(1,1), EGARCH, and GJR-GARCH with Student-t; model comparison via AIC/BIC; multi-step vol forecasting |
| `regime_switching.py` | Hamilton's Markov-switching AR(1) with state-dependent variance; smoothed probabilities, expected regime duration, regime-conditional statistics |
| `cointegration.py` | ADF unit root test, Engle-Granger two-step, Johansen trace/eigenvalue test, spread half-life, rolling z-score signals |
| `vol_forecasting.py` | Realized volatility benchmark, Mincer-Zarnowitz regression, MAE/RMSE/MAPE, Diebold-Mariano with HAC variance |
| `visualizations.py` | GARCH conditional vol overlay, regime probability timeline, spread analysis with z-score bands, vol forecast scatter |
| `main.py` | Runs all four parts sequentially |

## Key Results

Sample output from a run:

```
Part 1 -- GARCH Model Comparison (SPY):
  Model       AIC         BIC        Persistence  Half-life
  EGARCH      -7842.31    -7810.55   0.9891       63.3 days
  GJR-GARCH   -7838.17    -7806.41   0.9867       51.8 days
  GARCH(1,1)  -7821.44    -7795.30   0.9854       47.1 days

  EGARCH current annualized vol: 14.82%

Part 2 -- Regime Switching:
  Low Volatility:   mean +18.4%/yr, vol 11.2%/yr, ~72% of time
  High Volatility:  mean -12.1%/yr, vol 28.7%/yr, ~28% of time
  Expected duration: bull 142 days, bear 55 days

Part 3 -- Cointegration:
  GLD / SLV:  Cointegrated (p=0.008), hedge ratio 0.1142, half-life 18.3 days
  KO / PEP:   Cointegrated (p=0.031), hedge ratio 0.3874, half-life 24.7 days
  XLE / USO:  Not cointegrated (p=0.214)

Part 4 -- Vol Forecast Evaluation:
  Mincer-Zarnowitz: alpha=0.0021, beta=0.9413, R^2=0.6821
  EGARCH vs Rolling Vol: DM stat=-2.14, p=0.032 (EGARCH wins)
```

## Getting Started

```bash
pip install -r requirements.txt
python main.py
```

Outputs (plots and logs) are written to `output/`.

## Data Sources

| Source | Data | Cost |
|--------|------|------|
| [yfinance](https://github.com/ranaroussi/yfinance) | Daily prices for SPY, QQQ, GLD, SLV, XLE, USO, EWA, EWC, KO, PEP | Free |

## License

MIT
