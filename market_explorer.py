import argparse
import sys
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from tabulate import tabulate

warnings.filterwarnings("ignore")

RF = 0.04
TRADING_DAYS = 252


def parse_args():
    parser = argparse.ArgumentParser(description="Market Data Explorer")
    parser.add_argument("tickers", nargs="+", help="Ticker symbols (e.g. AAPL GLD BTC-USD)")
    parser.add_argument("--period", default="1y", help="Data period (default: 1y)")
    parser.add_argument("--export", metavar="FILE", help="Export results to CSV")
    return parser.parse_args()


def fetch_data(tickers, period):
    all_tickers = list(dict.fromkeys([t.upper() for t in tickers] + ["SPY"]))
    print(f"Fetching data for: {', '.join(all_tickers)} | period={period}\n")

    raw = yf.download(all_tickers, period=period, auto_adjust=True, group_by="ticker", progress=False)

    data = {}
    for ticker in all_tickers:
        try:
            if len(all_tickers) == 1:
                df = raw.copy()
            else:
                df = raw[ticker].copy()
            df = df.dropna(how="all")
            if df.empty or len(df) < 30:
                print(f"  WARNING: {ticker} returned insufficient data — skipping.", file=sys.stderr)
                continue
            df.columns = [c.strip() for c in df.columns]
            data[ticker] = df
        except Exception as e:
            print(f"  WARNING: {ticker} fetch failed ({e}) — skipping.", file=sys.stderr)

    return data, all_tickers


def log_returns(close):
    return np.log(close / close.shift(1)).dropna()


def compute_rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    return (100 - 100 / (1 + rs)).iloc[-1]


def max_drawdown(cum_returns):
    peak = cum_returns.cummax()
    dd = (cum_returns - peak) / peak
    return dd.min()


def parkinson_vol(high, low):
    ln_hl = np.log(high / low)
    return np.sqrt((1 / (4 * np.log(2))) * (ln_hl ** 2).mean() * TRADING_DAYS)


def garman_klass_vol(high, low, close, open_):
    ln_hl = np.log(high / low)
    ln_co = np.log(close / open_)
    gk = 0.5 * ln_hl ** 2 - (2 * np.log(2) - 1) * ln_co ** 2
    return np.sqrt(TRADING_DAYS * gk.mean())


def compute_metrics(ticker, df, spy_returns):
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    v = df["Volume"]

    ret = log_returns(c)
    n = len(ret)

    ann_ret = ret.mean() * TRADING_DAYS
    ann_vol = ret.std() * np.sqrt(TRADING_DAYS)

    sharpe = (ann_ret - RF) / ann_vol if ann_vol > 0 else np.nan

    downside = ret[ret < 0]
    sortino_vol = downside.std() * np.sqrt(TRADING_DAYS) if len(downside) > 1 else np.nan
    sortino = (ann_ret - RF) / sortino_vol if sortino_vol and sortino_vol > 0 else np.nan

    cum = (1 + ret).cumprod()
    mdd = max_drawdown(cum)
    calmar = ann_ret / abs(mdd) if mdd != 0 else np.nan

    ma20 = c.rolling(20).mean().iloc[-1]
    ma50 = c.rolling(50).mean().iloc[-1]
    ma200 = c.rolling(200).mean().iloc[-1]
    ema12 = c.ewm(span=12, adjust=False).mean().iloc[-1]
    ema26 = c.ewm(span=26, adjust=False).mean().iloc[-1]
    macd = ema12 - ema26
    rsi = compute_rsi(c)
    roc21 = (c.iloc[-1] / c.iloc[-22] - 1) if len(c) >= 22 else np.nan
    high52 = c.rolling(min(252, len(c))).max().iloc[-1]
    high52_pct = (c.iloc[-1] - high52) / high52 if len(c) >= 252 else np.nan

    common = ret.index.intersection(spy_returns.index)
    if len(common) >= 30:
        a_ret = ret.loc[common]
        s_ret = spy_returns.loc[common]
        cov_mat = np.cov(a_ret, s_ret)
        beta = cov_mat[0, 1] / cov_mat[1, 1] if cov_mat[1, 1] > 0 else np.nan
        spy_ann = s_ret.mean() * TRADING_DAYS
        alpha = ann_ret - beta * spy_ann if not np.isnan(beta) else np.nan
        corr_spy = float(np.corrcoef(a_ret, s_ret)[0, 1])

        roll30 = common[-30:]
        if len(roll30) >= 10:
            a30 = ret.loc[roll30]
            s30 = spy_returns.loc[roll30]
            cov30 = np.cov(a30, s30)
            beta30 = cov30[0, 1] / cov30[1, 1] if cov30[1, 1] > 0 else np.nan
            corr30 = float(np.corrcoef(a30, s30)[0, 1])
        else:
            beta30 = corr30 = np.nan
    else:
        beta = alpha = corr_spy = beta30 = corr30 = np.nan

    real_vol30 = ret.iloc[-30:].std() * np.sqrt(TRADING_DAYS) if n >= 30 else np.nan
    park_vol = parkinson_vol(h, l)
    gk_vol = garman_klass_vol(h, l, c, o)
    roll_vol60 = ret.iloc[-60:].std() * np.sqrt(TRADING_DAYS) if n >= 60 else np.nan

    rv_series = ret.rolling(21).std() * np.sqrt(TRADING_DAYS)
    vol_of_vol = rv_series.iloc[-252:].std() if n >= 42 else np.nan

    vwap = (c * v).sum() / v.sum() if v.sum() > 0 else np.nan
    obv = (v * np.sign(c.diff())).fillna(0).cumsum().iloc[-1]
    vol_zscore = (v.iloc[-1] - v.mean()) / v.std() if v.std() > 0 else np.nan

    return {
        "Ticker": ticker,
        "Close": c.iloc[-1],
        "MA20": ma20,
        "MA50": ma50,
        "MA200": ma200,
        "EMA12": ema12,
        "EMA26": ema26,
        "MACD": macd,
        "RSI": rsi,
        "ROC21d": roc21,
        "52wk_High%": high52_pct,
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "MaxDD%": mdd,
        "Beta": beta,
        "Alpha": alpha,
        "Corr_SPY": corr_spy,
        "RollBeta30d": beta30,
        "RollCorr30d": corr30,
        "RealVol30d": real_vol30,
        "ParkVol": park_vol,
        "GKVol": gk_vol,
        "RollVol60d": roll_vol60,
        "VolOfVol": vol_of_vol,
        "VWAP": vwap,
        "OBV": obv,
        "Vol_Zscore": vol_zscore,
    }


def print_tables(rows):
    snap_cols = ["Ticker", "Close", "MA20", "MA50", "MA200", "EMA12", "EMA26", "MACD", "RSI", "ROC21d", "52wk_High%"]
    risk_cols = [
        "Ticker", "Ann_Return", "Ann_Vol", "Sharpe", "Sortino", "Calmar", "MaxDD%",
        "Beta", "Alpha", "Corr_SPY", "RollBeta30d", "RollCorr30d",
        "RealVol30d", "ParkVol", "GKVol", "RollVol60d", "VolOfVol",
        "VWAP", "OBV", "Vol_Zscore",
    ]

    df = pd.DataFrame(rows)

    print("─" * 60)
    print("  SECTION 1 — Latest Signal Snapshot")
    print("─" * 60)
    print(tabulate(df[snap_cols], headers="keys", tablefmt="rounded_outline",
                   floatfmt=".4f", showindex=False))

    print()
    print("─" * 60)
    print("  SECTION 2 — Risk & Factor Summary")
    print("─" * 60)
    print(tabulate(df[risk_cols], headers="keys", tablefmt="rounded_outline",
                   floatfmt=".4f", showindex=False))

    return df


def main():
    args = parse_args()
    data, all_tickers = fetch_data(args.tickers, args.period)

    if "SPY" not in data:
        print("ERROR: Could not fetch SPY data needed for Beta/Alpha calculations.", file=sys.stderr)
        sys.exit(1)

    spy_returns = log_returns(data["SPY"]["Close"])

    rows = []
    for ticker in all_tickers:
        if ticker not in data:
            continue
        try:
            metrics = compute_metrics(ticker, data[ticker], spy_returns)
            rows.append(metrics)
        except Exception as e:
            print(f"  WARNING: Failed to compute metrics for {ticker} ({e}) — skipping.", file=sys.stderr)

    if not rows:
        print("No data to display.", file=sys.stderr)
        sys.exit(1)

    df = print_tables(rows)

    if args.export:
        df.to_csv(args.export, index=False)
        print(f"\n✅ Results exported to {args.export}")


if __name__ == "__main__":
    main()
