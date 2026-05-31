"""
Calculate rocp3, rocp5, rocp10 for breakdowns.csv from OHLCV parquet files
and write results directly back into breakdowns.csv.

Logic mirrors verify_breakouts.py but uses prev-day close as reference.
"""

import pandas as pd
from pathlib import Path

OHLCV_DIR = Path("e:/dev/stock-data/ohlcv")
BREAKDOWNS_CSV = Path("data/breakdowns.csv")

breakdowns = pd.read_csv(BREAKDOWNS_CSV)
breakdowns["Datum"] = pd.to_datetime(breakdowns["Datum"])

results = []

for _, row in breakdowns.iterrows():
    datum = row["Datum"]
    ticker = row["Ticker"]

    if pd.isna(datum) or not isinstance(ticker, str) or ticker.strip() == "":
        results.append({"rocp3": None, "rocp5": None, "rocp10": None})
        continue

    parquet_path = OHLCV_DIR / f"{ticker}.parquet"
    if not parquet_path.exists():
        results.append({"rocp3": None, "rocp5": None, "rocp10": None})
        continue

    try:
        df = pd.read_parquet(parquet_path, columns=["Close"])
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        future_dates = df.index[df.index >= datum]
        if len(future_dates) == 0:
            results.append({"rocp3": None, "rocp5": None, "rocp10": None})
            continue

        t0_date = future_dates[0]
        if (t0_date - datum).days > 5:
            results.append({"rocp3": None, "rocp5": None, "rocp10": None})
            continue

        t0_pos = df.index.get_loc(t0_date)
        close_t0 = df["Close"].iloc[t0_pos]

        # Use previous day's close as reference (same as breakouts)
        if t0_pos > 0:
            close_ref = df["Close"].iloc[t0_pos - 1]
        else:
            close_ref = close_t0

        def calc_rocp(offset):
            tN_pos = t0_pos + offset
            if tN_pos >= len(df):
                return None
            closeN = df["Close"].iloc[tN_pos]
            tN_date = df.index[tN_pos]
            if (tN_date - t0_date).days > offset * 3:
                return None
            if close_ref == 0:
                return None
            return round((closeN / close_ref - 1) * 100, 2)

        results.append({
            "rocp3": calc_rocp(3),
            "rocp5": calc_rocp(5),
            "rocp10": calc_rocp(10),
        })

    except Exception as e:
        print(f"  ERROR {ticker} {datum.date()}: {e}")
        results.append({"rocp3": None, "rocp5": None, "rocp10": None})

rocp_df = pd.DataFrame(results)
breakdowns["Datum"] = breakdowns["Datum"].dt.date
breakdowns["rocp3"] = rocp_df["rocp3"].values
breakdowns["rocp5"] = rocp_df["rocp5"].values
breakdowns["rocp10"] = rocp_df["rocp10"].values

cols = ["Datum", "Ticker", "source_file", "pdf_page", "rocp3", "rocp5", "rocp10"]
breakdowns[cols].to_csv(BREAKDOWNS_CSV, index=False)
print(f"breakdowns.csv updated with rocp values.")
print(f"Total rows: {len(breakdowns)}")
print(f"rocp3 non-null: {breakdowns['rocp3'].notna().sum()}")
print(f"rocp5 non-null: {breakdowns['rocp5'].notna().sum()}")
print(f"rocp10 non-null: {breakdowns['rocp10'].notna().sum()}")

print("\nSample (first 10):")
print(breakdowns[cols].head(10).to_string(index=False))
