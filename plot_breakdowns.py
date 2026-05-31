"""
Plot candlestick + volume charts for 20 randomly selected breakdown setups
(negative rocp5) from breakouts.csv. Charts show a window of 10 days before
through 15 days after the setup date.
"""

import random
import pandas as pd
import mplfinance as mpf
from pathlib import Path

OHLCV_DIR = Path("e:/dev/stock-data/ohlcv")
BREAKOUTS_CSV = Path("data/breakouts.csv")
OUTPUT_DIR = Path("data/review/breakdowns")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAYS_BEFORE = 10
DAYS_AFTER = 15

random.seed(42)

df = pd.read_csv(BREAKOUTS_CSV, parse_dates=["Datum"])
breakdowns = df[df["rocp5"] < 0].dropna(subset=["Datum", "Ticker"]).copy()
print(f"Total breakdowns: {len(breakdowns)}")

sample = breakdowns.sample(n=min(20, len(breakdowns)), random_state=42)

plotted = 0
for _, row in sample.iterrows():
    datum = row["Datum"]
    ticker = row["Ticker"].strip()
    rocp5 = row["rocp5"]
    rocp10 = row.get("rocp10", float("nan"))

    pq = OHLCV_DIR / f"{ticker}.parquet"
    if not pq.exists():
        print(f"  SKIP {ticker}: no parquet")
        continue

    ohlcv = pd.read_parquet(pq)
    ohlcv.index = pd.to_datetime(ohlcv.index)
    ohlcv = ohlcv.sort_index()
    ohlcv.index.name = "Date"

    # Find setup day position
    future = ohlcv.index[ohlcv.index >= datum]
    if len(future) == 0:
        print(f"  SKIP {ticker} {datum.date()}: date out of range")
        continue
    t0 = future[0]
    t0_pos = ohlcv.index.get_loc(t0)

    start_pos = max(0, t0_pos - DAYS_BEFORE)
    end_pos = min(len(ohlcv) - 1, t0_pos + DAYS_AFTER)
    window = ohlcv.iloc[start_pos : end_pos + 1].copy()

    if len(window) < 5:
        print(f"  SKIP {ticker} {datum.date()}: insufficient window data")
        continue

    # Mark setup date as a vertical line
    vline_pos = window.index.get_loc(t0) if t0 in window.index else None

    rocp10_str = f"{rocp10:+.2f}%" if pd.notna(rocp10) else "n/a"
    title = (
        f"{ticker}  |  Setup: {t0.date()}"
        f"  |  rocp5: {rocp5:+.2f}%  |  rocp10: {rocp10_str}"
    )

    # Build addplot for vertical line at setup date
    vline_data = pd.Series(float("nan"), index=window.index)
    if vline_pos is not None:
        vline_data.iloc[vline_pos] = window["High"].iloc[vline_pos] * 1.02

    ap = [
        mpf.make_addplot(
            vline_data,
            type="scatter",
            marker="v",
            markersize=120,
            color="orange",
        )
    ]

    fname = OUTPUT_DIR / f"{datum.date()}_{ticker}_breakdown.png"
    mpf.plot(
        window,
        type="candle",
        volume=True,
        title=title,
        style="yahoo",
        figsize=(14, 7),
        addplot=ap,
        vlines=dict(vlines=[t0], linewidths=1.5, linestyle="--", colors="orange", alpha=0.8),
        savefig=dict(fname=str(fname), dpi=120, bbox_inches="tight"),
        show_nontrading=False,
    )
    print(f"  Saved: {fname.name}  (rocp5={rocp5:+.2f}%)")
    plotted += 1

print(f"\nDone — {plotted} charts saved to {OUTPUT_DIR}")
