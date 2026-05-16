# Market Data Explorer

**A Command-Line Framework for Multi-Asset Quantitative Parameter Extraction**

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Methodology](#3-methodology)
   - 3.1 [Data Acquisition](#31-data-acquisition)
   - 3.2 [Return Series Construction](#32-return-series-construction)
   - 3.3 [Risk and Return Metrics](#33-risk-and-return-metrics)
   - 3.4 [Trend and Momentum Indicators](#34-trend-and-momentum-indicators)
   - 3.5 [Factor and Correlation Analysis](#35-factor-and-correlation-analysis)
   - 3.6 [Volatility Estimators](#36-volatility-estimators)
   - 3.7 [Volume-Based Indicators](#37-volume-based-indicators)
4. [Installation](#4-installation)
5. [Usage](#5-usage)
   - 5.1 [Basic Usage](#51-basic-usage)
   - 5.2 [Options](#52-options)
   - 5.3 [Supported Asset Classes](#53-supported-asset-classes)
6. [Output Reference](#6-output-reference)
   - 6.1 [Section 1 — Signal Snapshot](#61-section-1--signal-snapshot)
   - 6.2 [Section 2 — Risk and Factor Summary](#62-section-2--risk-and-factor-summary)
7. [Mathematical Reference](#7-mathematical-reference)
8. [Downstream Applications](#8-downstream-applications)
9. [Dependencies](#9-dependencies)
10. [License](#10-license)

---

## 1. Abstract

Market Data Explorer is an open-source command-line tool designed for quantitative practitioners who require rapid, reproducible extraction of financial parameters across heterogeneous asset classes. Given one or more ticker symbols, the tool fetches daily OHLCV (Open, High, Low, Close, Volume) time-series data from Yahoo Finance and computes thirty analytically distinct metrics spanning five domains: risk-adjusted return, trend and momentum, systematic factor exposure, realized volatility, and market microstructure. All computations are implemented in pure NumPy/pandas with no dependency on proprietary or black-box technical-analysis libraries, ensuring full transparency and auditability of every formula. The resulting parameter set is formatted as two structured tables optimized for both human inspection and downstream pipeline consumption, including portfolio optimization, factor model calibration, and backtesting signal generation.

---

## 2. Introduction

The proliferation of freely accessible market data APIs has substantially lowered the barrier to quantitative research. However, translating raw price series into a coherent set of analytically useful parameters remains a friction point: practitioners must reconcile heterogeneous formula conventions, handle multivariate alignment across assets with differing trading calendars, and manage the computational overhead of computing volatility estimators and factor betas within a single reproducible workflow.

Market Data Explorer addresses this gap by providing a single-command interface that:

- Retrieves adjusted OHLCV data for any yfinance-supported instrument — equities, ETFs, commodities, foreign exchange pairs, and cryptocurrencies;
- Automatically aligns all series to a common date index and injects SPY as the market proxy for beta and alpha estimation;
- Computes a standardized parameter matrix suitable for direct ingestion by Mean-Variance Optimization (MVO), Risk Parity allocation, and factor attribution frameworks;
- Produces deterministic, reproducible output with no state, no caching, and no hidden transformations.

The tool is intentionally scoped to a single Python file to facilitate auditability, modification, and integration into larger research pipelines.

---

## 3. Methodology

### 3.1 Data Acquisition

Data is sourced via the `yfinance` library, which interfaces with the Yahoo Finance public API. Price series are retrieved with `auto_adjust=True`, meaning all historical closes are adjusted for dividends and stock splits using the standard backward-adjustment methodology. The risk-free benchmark (SPY — SPDR S&P 500 ETF Trust) is automatically appended to the download batch if not already specified by the user.

For each requested symbol, the tool validates that the returned DataFrame contains at least 30 non-null observations. Symbols failing this threshold are emitted as warnings to `stderr` and excluded from the output.

### 3.2 Return Series Construction

All metrics are derived from the logarithmic return series, defined as:

```
r_t = ln(C_t / C_{t-1})
```

where `C_t` is the adjusted closing price at time `t`. Logarithmic returns are preferred over simple returns because they are time-additive, approximately normally distributed over short intervals, and numerically stable across large price ranges such as those exhibited by cryptocurrency instruments.

### 3.3 Risk and Return Metrics

Annualization assumes 252 trading days per calendar year throughout.

| Parameter | Formula |
|-----------|---------|
| Annualized Return | `μ = mean(r) × 252` |
| Annualized Volatility | `σ = std(r) × √252` |
| Sharpe Ratio | `(μ − r_f) / σ`, where `r_f = 0.04` |
| Sortino Ratio | `(μ − r_f) / σ_d`, where `σ_d = std(r | r < 0) × √252` |
| Maximum Drawdown | `min((CumRet_t − max(CumRet_{0..t})) / max(CumRet_{0..t}))` |
| Calmar Ratio | `μ / |MaxDrawdown|` |

The Sortino ratio isolates downside deviation, penalizing only negative-return periods. The Calmar ratio provides a drawdown-normalized return measure commonly employed in hedge fund evaluation.

### 3.4 Trend and Momentum Indicators

| Parameter | Definition |
|-----------|-----------|
| MA(20), MA(50), MA(200) | Simple rolling mean of closing price over *n* periods |
| EMA(12), EMA(26) | Exponentially weighted mean with span *n* |
| MACD | EMA(12) − EMA(26) |
| RSI(14) | Wilder-smoothed relative strength index over 14 periods |
| ROC(21d) | `C_t / C_{t-21} − 1` |
| 52-Week High % | `(C_t − max(C_{t-252..t})) / max(C_{t-252..t})` |

RSI is computed using the Wilder exponential smoothing convention:

```
RS = EWM(gains, α=1/14) / EWM(losses, α=1/14)
RSI = 100 − 100 / (1 + RS)
```

This formulation avoids the look-ahead bias introduced by simple rolling averages of gains and losses.

### 3.5 Factor and Correlation Analysis

All factor metrics use SPY as the market portfolio proxy. Return series are aligned to the intersection of trading dates before computation.

| Parameter | Formula |
|-----------|---------|
| Beta | `Cov(r_i, r_m) / Var(r_m)` |
| Jensen's Alpha | `μ_i − β × μ_m` (annualized) |
| Pearson Correlation | `Corr(r_i, r_m)` |
| Rolling Beta (30d) | Beta computed on the trailing 30 observations |
| Rolling Correlation (30d) | Pearson correlation on the trailing 30 observations |

Rolling beta and correlation capture structural breaks and regime changes in systematic exposure that full-period estimates would otherwise obscure.

### 3.6 Volatility Estimators

Three distinct realized volatility estimators are provided, each with different efficiency properties under varying market microstructure conditions.

**Close-to-Close (Realized Volatility)**

The standard estimator using log returns:

```
σ_CC = std(r_{t-n..t}) × √252
```

Computed over trailing 30-day and 60-day windows.

**Parkinson Estimator**

Uses intraday High-Low range, offering approximately five times the statistical efficiency of the close-to-close estimator when the price follows geometric Brownian motion with no drift:

```
σ_P = √( 1/(4 ln 2) × mean(ln(H_t / L_t)²) ) × √252
```

**Garman-Klass Estimator**

The most efficient OHLC-based estimator under GBM assumptions, incorporating the opening price to capture overnight gaps:

```
σ_GK = √( 252 × mean( 0.5 × ln(H/L)² − (2ln2 − 1) × ln(C/O)² ) )
```

**Volatility of Volatility**

Computed as the standard deviation of the 21-day rolling realized volatility series over the trailing 252 days, providing a second-order measure of volatility regime stability.

### 3.7 Volume-Based Indicators

| Parameter | Formula |
|-----------|---------|
| VWAP | `Σ(C_t × V_t) / Σ(V_t)` over the full period |
| OBV | `Σ V_t × sign(C_t − C_{t-1})` cumulative; latest value reported |
| Volume Z-Score | `(V_T − mean(V)) / std(V)` |

VWAP over the full historical period serves as a cost-basis benchmark rather than an intraday execution benchmark. OBV direction corroborates or contradicts price trends. The volume Z-score identifies statistically anomalous activity in the most recent session.

---

## 4. Installation

**Requirements:** Python 3.10 or later.

```bash
# Clone the repository
git clone https://github.com/<your-username>/market-data-explorer.git
cd market-data-explorer

# Install dependencies
pip install -r requirements.txt
```

**Dependencies** (see [`requirements.txt`](requirements.txt)):

```
numpy==2.1.3
pandas==2.2.3
tabulate==0.10.0
yfinance==1.2.0
```

No API keys are required. All data is sourced from the Yahoo Finance public endpoint via `yfinance`.

---

## 5. Usage

### 5.1 Basic Usage

```bash
python market_explorer.py <TICKER> [<TICKER> ...] [OPTIONS]
```

**Example — equities and commodities:**

```bash
python market_explorer.py AAPL GLD BTC-USD CL=F
```

**Example — with custom period and CSV export:**

```bash
python market_explorer.py AAPL MSFT SPY QQQ --period 2y --export results.csv
```

### 5.2 Options

| Option | Default | Description |
|--------|---------|-------------|
| `--period` | `1y` | Historical data window. Accepts yfinance period strings: `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`, `10y`, `ytd`, `max` |
| `--export FILE` | — | Write the combined parameter matrix to a CSV file at the specified path |

SPY is always fetched automatically as the market benchmark regardless of input. If SPY is included in the user-supplied ticker list it is deduplicated.

### 5.3 Supported Asset Classes

Any instrument supported by Yahoo Finance is valid input:

| Asset Class | Example Tickers |
|-------------|----------------|
| US Equities | `AAPL`, `MSFT`, `TSLA`, `NVDA` |
| ETFs | `SPY`, `QQQ`, `GLD`, `TLT`, `VNQ` |
| Commodities (Futures) | `CL=F` (WTI Crude), `GC=F` (Gold), `SI=F` (Silver) |
| Cryptocurrencies | `BTC-USD`, `ETH-USD`, `SOL-USD` |
| Foreign Exchange | `EURUSD=X`, `USDJPY=X` |
| Indices | `^GSPC`, `^VIX`, `^DJI` |

---

## 6. Output Reference

The tool produces two tables to `stdout`. All floating-point values are formatted to four decimal places.

### 6.1 Section 1 — Signal Snapshot

Captures the current state of trend and momentum indicators.

| Column | Unit | Description |
|--------|------|-------------|
| `Close` | Price | Latest adjusted closing price |
| `MA20` | Price | 20-day simple moving average |
| `MA50` | Price | 50-day simple moving average |
| `MA200` | Price | 200-day simple moving average |
| `EMA12` | Price | 12-day exponential moving average |
| `EMA26` | Price | 26-day exponential moving average |
| `MACD` | Price Δ | EMA12 − EMA26 |
| `RSI` | 0–100 | 14-day Wilder RSI |
| `ROC21d` | Ratio | 21-day rate of change (fractional) |
| `52wk_High%` | Ratio | Distance from 52-week high (negative = below high); `NaN` if < 252d of data |

### 6.2 Section 2 — Risk and Factor Summary

Captures risk-adjusted performance, factor exposure, and volatility structure.

| Column | Unit | Description |
|--------|------|-------------|
| `Ann_Return` | Fractional | Annualized log return |
| `Ann_Vol` | Fractional | Annualized close-to-close volatility |
| `Sharpe` | Ratio | Sharpe ratio (`r_f = 4%`) |
| `Sortino` | Ratio | Sortino ratio (downside deviation) |
| `Calmar` | Ratio | Calmar ratio |
| `MaxDD%` | Fractional | Maximum drawdown (negative) |
| `Beta` | Ratio | Full-period beta vs. SPY |
| `Alpha` | Fractional | Jensen's alpha (annualized) |
| `Corr_SPY` | −1 to 1 | Pearson correlation vs. SPY |
| `RollBeta30d` | Ratio | Trailing 30-day beta vs. SPY |
| `RollCorr30d` | −1 to 1 | Trailing 30-day correlation vs. SPY |
| `RealVol30d` | Fractional | 30-day realized volatility (annualized) |
| `ParkVol` | Fractional | Parkinson volatility (annualized) |
| `GKVol` | Fractional | Garman-Klass volatility (annualized) |
| `RollVol60d` | Fractional | 60-day rolling realized volatility (annualized) |
| `VolOfVol` | Fractional | Volatility of volatility (std of 21d rolling vol) |
| `VWAP` | Price | Volume-weighted average price (full period) |
| `OBV` | Volume | On-Balance Volume (latest cumulative value) |
| `Vol_Zscore` | Std. devs | Volume Z-score of most recent session |

---

## 7. Mathematical Reference

| Symbol | Definition |
|--------|-----------|
| `C_t` | Adjusted closing price at time *t* |
| `H_t`, `L_t`, `O_t` | Adjusted High, Low, Open at time *t* |
| `V_t` | Volume at time *t* |
| `r_t` | Log return: `ln(C_t / C_{t-1})` |
| `μ` | Annualized mean return: `mean(r) × 252` |
| `σ` | Annualized volatility: `std(r) × √252` |
| `σ_d` | Annualized downside volatility: `std(r | r < 0) × √252` |
| `r_f` | Risk-free rate: `0.04` (4% per annum) |
| `r_m` | Market (SPY) log return series |
| `β` | Systematic beta: `Cov(r_i, r_m) / Var(r_m)` |

---

## 8. Downstream Applications

The parameter matrix produced by Market Data Explorer is designed as a first-stage computation layer for the following quantitative workflows:

**Portfolio Construction**
- The covariance matrix implied by `Ann_Vol` and `Corr_SPY` feeds directly into Mean-Variance Optimization (Markowitz, 1952).
- `Ann_Return` and `Ann_Vol` per asset are the canonical inputs to Risk Parity weight allocation.
- `Sharpe`, `Sortino`, and `Calmar` ratios support asset screening and ranking prior to optimization.

**Factor Models**
- `Beta` and `Alpha` serve as the market-factor loadings in a single-factor CAPM attribution.
- `RollBeta30d` enables detection of beta drift, which is relevant to dynamic hedging and factor timing strategies.

**Signal Generation and Backtesting**
- MA crossover signals (`MA20` vs. `MA50`, `MA50` vs. `MA200`) are standard trend-following entry/exit rules.
- `MACD` zero-crossings and signal-line crossovers constitute a momentum signal family.
- `RSI` thresholds (e.g., < 30 oversold, > 70 overbought) feed mean-reversion strategies.
- `Vol_Zscore` identifies volume anomalies that precede or confirm breakout conditions.

**Risk Management**
- `MaxDD%` and `Calmar` inform position-sizing under drawdown constraints.
- `GKVol` and `ParkVol` provide higher-efficiency volatility estimates for VaR and CVaR calculations relative to close-to-close estimators.
- `VolOfVol` measures second-order risk, relevant to options volatility trading and regime filtering.

---

## 9. Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `yfinance` | 1.2.0 | OHLCV data retrieval from Yahoo Finance |
| `pandas` | 2.2.3 | Time-series alignment, rolling computations |
| `numpy` | 2.1.3 | Vectorized numerical computation |
| `tabulate` | 0.10.0 | Formatted table rendering |

All packages are available on PyPI. No API keys, subscriptions, or proprietary data feeds are required.

---

## 10. License

This project is released under the [MIT License](LICENSE).

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software, subject to the following conditions: the above copyright notice and this permission notice shall be included in all copies or substantial portions of the software.

**The software is provided "as is", without warranty of any kind. Past performance of any financial instrument or metric is not indicative of future results. This tool is intended for research and educational purposes only and does not constitute financial advice.**
