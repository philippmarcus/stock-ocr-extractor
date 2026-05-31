"""
Verify breakouts by checking forward-5-day and forward-6-day ROCP from OHLCV parquet files.
"""

import pandas as pd
from pathlib import Path

OHLCV_DIR = Path("e:/dev/stock-data/ohlcv")
BREAKOUTS_CSV = Path("data/breakouts.csv")
OUTPUT_CSV = Path("data/breakouts_verified.csv")

STRONG_THRESHOLD = 5.0
POSITIVE_THRESHOLD = 2.0

breakouts = pd.read_csv(BREAKOUTS_CSV)
breakouts["Datum"] = pd.to_datetime(breakouts["Datum"])

results = []

for _, row in breakouts.iterrows():
    datum = row["Datum"]
    ticker = row["Ticker"]

    if pd.isna(datum) or not isinstance(ticker, str) or ticker.strip() == "":
        results.append({**row, "close_t0": None, "close_t3": None, "close_t5": None, "close_t10": None,
                        "rocp3": None, "rocp5": None, "rocp10": None,
                        "verdict3": "missing_data", "verdict5": "missing_data", "verdict10": "missing_data"})
        continue

    parquet_path = OHLCV_DIR / f"{ticker}.parquet"
    if not parquet_path.exists():
        results.append({**row, "close_t0": None, "close_t3": None, "close_t5": None, "close_t10": None,
                        "rocp3": None, "rocp5": None, "rocp10": None,
                        "verdict3": "no_parquet", "verdict5": "no_parquet", "verdict10": "no_parquet"})
        continue

    try:
        df = pd.read_parquet(parquet_path, columns=["Close"])
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        future_dates = df.index[df.index >= datum]
        if len(future_dates) == 0:
            results.append({**row, "close_t0": None, "close_t3": None, "close_t5": None, "close_t10": None,
                            "rocp3": None, "rocp5": None, "rocp10": None,
                            "verdict3": "date_out_of_range", "verdict5": "date_out_of_range", "verdict10": "date_out_of_range"})
            continue

        t0_date = future_dates[0]
        if (t0_date - datum).days > 5:
            results.append({**row, "close_t0": None, "close_t3": None, "close_t5": None, "close_t10": None,
                            "rocp3": None, "rocp5": None, "rocp10": None,
                            "verdict3": "date_mismatch", "verdict5": "date_mismatch", "verdict10": "date_mismatch"})
            continue
        t0_pos = df.index.get_loc(t0_date)
        close_t0 = df["Close"].iloc[t0_pos]

        # Use previous day's close as reference so spike-day setups are measured
        # from before the breakout move, not from the already-elevated t0 close.
        if t0_pos > 0:
            close_ref = df["Close"].iloc[t0_pos - 1]
        else:
            close_ref = close_t0

        def calc_rocp(offset):
            tN_pos = t0_pos + offset
            if tN_pos >= len(df):
                return None, None, None, "insufficient_future_data"
            closeN = df["Close"].iloc[tN_pos]
            tN_date = df.index[tN_pos]
            if (tN_date - t0_date).days > offset * 3:
                return closeN, tN_date, None, "data_gap"
            if close_ref == 0:
                return closeN, tN_date, None, "zero_price"
            rocp = (closeN / close_ref - 1) * 100
            if rocp >= STRONG_THRESHOLD:
                v = "STRONG"
            elif rocp >= POSITIVE_THRESHOLD:
                v = "positive"
            elif rocp >= 0:
                v = "flat"
            else:
                v = "negative"
            return closeN, tN_date, rocp, v

        c3, t3_date, rocp3, v3 = calc_rocp(3)
        c5, t5_date, rocp5, v5 = calc_rocp(5)
        c10, t10_date, rocp10, v10 = calc_rocp(10)

        results.append({
            "Datum": datum.date(),
            "Ticker": ticker,
            "t0_date": t0_date.date(),
            "t3_date": t3_date.date() if t3_date is not None else None,
            "t5_date": t5_date.date() if t5_date is not None else None,
            "t10_date": t10_date.date() if t10_date is not None else None,
            "close_ref": round(close_ref, 4),
            "close_t0": round(close_t0, 4),
            "close_t3": round(c3, 4) if c3 is not None else None,
            "close_t5": round(c5, 4) if c5 is not None else None,
            "close_t10": round(c10, 4) if c10 is not None else None,
            "rocp3": round(rocp3, 2) if rocp3 is not None else None,
            "rocp5": round(rocp5, 2) if rocp5 is not None else None,
            "rocp10": round(rocp10, 2) if rocp10 is not None else None,
            "verdict3": v3,
            "verdict5": v5,
            "verdict10": v10,
        })

    except Exception as e:
        results.append({**row, "close_t0": None, "close_t3": None, "close_t5": None, "close_t10": None,
                        "rocp3": None, "rocp5": None, "rocp10": None,
                        "verdict3": f"error: {e}", "verdict5": f"error: {e}", "verdict10": f"error: {e}"})

out = pd.DataFrame(results)
out.to_csv(OUTPUT_CSV, index=False)
print(f"Results saved to {OUTPUT_CSV}")
print(f"\nTotal breakouts: {len(out)}")

# ── Verdict comparison table ─────────────────────────────────────────────────
VERDICTS = ["STRONG", "positive", "flat", "negative", "no_parquet",
            "date_mismatch", "data_gap", "missing_data", "insufficient_future_data"]

v3_counts = out["verdict3"].value_counts()
v5_counts = out["verdict5"].value_counts()
v10_counts = out["verdict10"].value_counts()

print(f"\n{'Verdict':<30} {'fwd-3d':>8} {'fwd-5d':>8} {'fwd-10d':>8}")
print("-" * 58)
for v in VERDICTS:
    c3 = v3_counts.get(v, 0)
    c5 = v5_counts.get(v, 0)
    c10 = v10_counts.get(v, 0)
    if c3 > 0 or c5 > 0 or c10 > 0:
        print(f"  {v:<28} {c3:>8} {c5:>8} {c10:>8}")

# ── ROCP stats side-by-side ──────────────────────────────────────────────────
valid3 = out[out["rocp3"].notna()]
valid5 = out[out["rocp5"].notna()]
valid10 = out[out["rocp10"].notna()]

def verdictN(col, v):
    return (out[col] == v).sum()

n3, n5, n10 = len(valid3), len(valid5), len(valid10)
print(f"\n{'Statistic':<30} {'fwd-3d':>10} {'fwd-5d':>10} {'fwd-10d':>10}")
print("-" * 64)
print(f"  {'n (valid)':<28} {n3:>10} {n5:>10} {n10:>10}")
print(f"  {'Mean':<28} {valid3['rocp3'].mean():>9.2f}% {valid5['rocp5'].mean():>9.2f}% {valid10['rocp10'].mean():>9.2f}%")
print(f"  {'Median':<28} {valid3['rocp3'].median():>9.2f}% {valid5['rocp5'].median():>9.2f}% {valid10['rocp10'].median():>9.2f}%")
print(f"  {'Std':<28} {valid3['rocp3'].std():>9.2f}% {valid5['rocp5'].std():>9.2f}% {valid10['rocp10'].std():>9.2f}%")
print(f"  {'Min':<28} {valid3['rocp3'].min():>9.2f}% {valid5['rocp5'].min():>9.2f}% {valid10['rocp10'].min():>9.2f}%")
print(f"  {'Max':<28} {valid3['rocp3'].max():>9.2f}% {valid5['rocp5'].max():>9.2f}% {valid10['rocp10'].max():>9.2f}%")
s3 = verdictN('verdict3','STRONG') / n3 * 100 if n3 else 0
s5 = verdictN('verdict5','STRONG') / n5 * 100 if n5 else 0
s10 = verdictN('verdict10','STRONG') / n10 * 100 if n10 else 0
p3 = out['verdict3'].isin(['STRONG','positive']).sum() / n3 * 100 if n3 else 0
p5 = out['verdict5'].isin(['STRONG','positive']).sum() / n5 * 100 if n5 else 0
p10 = out['verdict10'].isin(['STRONG','positive']).sum() / n10 * 100 if n10 else 0
print(f"  {f'>= {STRONG_THRESHOLD}% (STRONG)':<28} {verdictN('verdict3','STRONG'):>5} ({s3:.1f}%) {verdictN('verdict5','STRONG'):>5} ({s5:.1f}%) {verdictN('verdict10','STRONG'):>5} ({s10:.1f}%)")
print(f"  {f'>= {POSITIVE_THRESHOLD}% (pos or better)':<28} {out['verdict3'].isin(['STRONG','positive']).sum():>5} ({p3:.1f}%) {out['verdict5'].isin(['STRONG','positive']).sum():>5} ({p5:.1f}%) {out['verdict10'].isin(['STRONG','positive']).sum():>5} ({p10:.1f}%)")

# ── Top 20 / Worst 10 ────────────────────────────────────────────────────────
print(f"\nTop 20 strongest (fwd-5d):")
print(valid5.nlargest(20, "rocp5")[["Datum","Ticker","t0_date","t5_date","close_t0","close_t5","rocp5","verdict5"]].to_string(index=False))

print(f"\nWorst 10 (fwd-5d):")
print(valid5.nsmallest(10, "rocp5")[["Datum","Ticker","t0_date","t5_date","close_t0","close_t5","rocp5","verdict5"]].to_string(index=False))

