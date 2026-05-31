#!/usr/bin/env python3
"""
Calibrate episodic pivot data extracted by extract_episodic_pivots.py.

Council-of-Models approach — each entry passes through 5 independent validators:
  Vote 1 (Ticker Validity):   Ticker exists in OHLCV database.
  Vote 2 (Date Reachability): OHLCV data exists at/near the extracted date.
  Vote 3 (EP Catalyst):       Stock moved strongly upward (>3%) on/around the date.
  Vote 4 (Volume Anomaly):    Volume spike ≥ 150% of 20-day average on/around the date.
  Vote 5 (DD/MM Sanity):      Date is the better fit when compared to MM/DD swap.

Calibration rules:
  - The OCR date is AUTHORITATIVE.  We only correct it for:
      a) weekend/holiday snap → next trading day
      b) DD/MM vs MM/DD ambiguity (when swapped date passes votes 3+4 and original fails)
  - Entries with 0 valid votes are REJECTED from the clean output.
  - Entries with ≥ 3 votes are ACCEPTED.
  - Entries with 1-2 votes are MARGINAL (kept with a warning flag).

Outputs:
  episodic_pivots_clean.csv   — calibrated dataset with audit columns
  (statistics printed to stdout and saved to episodic_pivots_stats.txt)
"""

import os
import sys
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR       = Path(r"D:\dev\stock-ocr-extractor\data")
OHLCV_DIR      = Path(r"D:\dev\stock-data\ohlcv")
INPUT_CSV      = DATA_DIR / "episodic_pivots.csv"
OUTPUT_CLEAN   = DATA_DIR / "episodic_pivots_clean.csv"
STATS_FILE     = DATA_DIR / "episodic_pivots_stats.txt"

EP_MOVE_THRESHOLD   = 3.0   # % single-day move required (Vote 3)
VOLUME_RATIO_MIN    = 1.5   # volume vs 20-day avg (Vote 4)
SNAP_WINDOW_DAYS    = 5     # max calendar days to snap to nearest trading day
SEARCH_WINDOW_DAYS  = 5     # calendar days to search near extracted date for EP signal

STRONG_THRESHOLD  = 5.0
POSITIVE_THRESHOLD = 2.0


# ── OHLCV helpers ─────────────────────────────────────────────────────────────

def load_ohlcv(ticker: str) -> pd.DataFrame | None:
    p = OHLCV_DIR / f"{ticker}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["Open", "High", "Low", "Close", "Volume"])
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df


def snap_to_trading_day(df: pd.DataFrame, target: pd.Timestamp,
                        window: int = SNAP_WINDOW_DAYS) -> pd.Timestamp | None:
    """Return the nearest trading day on or after `target` within `window` calendar days."""
    end_search = target + timedelta(days=window)
    candidates = df.index[(df.index >= target) & (df.index <= end_search)]
    return candidates[0] if len(candidates) > 0 else None


def calc_rocp(df: pd.DataFrame, t0_pos: int, offset: int, close_ref: float) -> tuple:
    """Return (close_tN, date_tN, rocp, verdict)."""
    tN_pos = t0_pos + offset
    if tN_pos >= len(df):
        return None, None, None, "insufficient_future_data"
    closeN  = df["Close"].iloc[tN_pos]
    tN_date = df.index[tN_pos]
    if (tN_date - df.index[t0_pos]).days > offset * 2 + 4:
        return closeN, tN_date, None, "data_gap"
    if close_ref == 0:
        return closeN, tN_date, None, "zero_price"
    rocp = (closeN / close_ref - 1) * 100
    if rocp >= STRONG_THRESHOLD:
        verdict = "STRONG"
    elif rocp >= POSITIVE_THRESHOLD:
        verdict = "positive"
    elif rocp >= 0:
        verdict = "flat"
    else:
        verdict = "negative"
    return closeN, tN_date, rocp, verdict


# ── Council votes ─────────────────────────────────────────────────────────────

def vote_ticker_validity(ticker: str) -> tuple[int, str]:
    """Vote 1: Does a parquet file exist for this ticker?"""
    p = OHLCV_DIR / f"{ticker}.parquet"
    if p.exists():
        return 1, "ticker_ok"
    return 0, f"no_parquet:{ticker}"


def vote_date_reachability(df: pd.DataFrame, datum: pd.Timestamp) -> tuple[int, str, pd.Timestamp | None]:
    """Vote 2: Is the date (or a close trading-day snap) reachable in the OHLCV data?"""
    t0 = snap_to_trading_day(df, datum)
    if t0 is None:
        if (df.index.max() < datum):
            return 0, "date_after_data_end", None
        if (df.index.min() > datum + timedelta(days=SNAP_WINDOW_DAYS)):
            return 0, "date_before_data_start", None
        return 0, "date_not_reachable", None
    gap = (t0 - datum).days
    if gap > SNAP_WINDOW_DAYS:
        return 0, f"snap_gap_too_large:{gap}d", None
    return 1, f"snap_ok:{gap}d", t0


def _ep_signal_at(df: pd.DataFrame, t0: pd.Timestamp, window: int = SEARCH_WINDOW_DAYS
                  ) -> tuple[float, float, int, int]:
    """
    Search up to `window` trading days from t0 for the best EP-like characteristics.

    Returns:
        (best_daily_pct, best_vol_ratio, best_pct_offset, best_vol_offset)

    EP daily_pct is computed as max(Open/prev_close, Close/prev_close) - 1  to
    capture gap-and-fade days where the open is large but the close is weaker.
    best_pct and best_vol_ratio are tracked independently.
    """
    t0_pos = df.index.get_loc(t0)

    # 20-day average volume prior to t0
    vol_start = max(0, t0_pos - 20)
    avg_vol = df["Volume"].iloc[vol_start:t0_pos].mean()
    if avg_vol == 0 or np.isnan(avg_vol):
        avg_vol = 1.0

    best_pct: float = -np.inf
    best_vol_ratio: float = 0.0
    best_pct_offset: int = 0
    best_vol_offset: int = 0

    for offset in range(min(window + 1, len(df) - t0_pos)):
        idx  = t0_pos + offset
        row  = df.iloc[idx]
        # Use Open as reference when there's a large data gap (halt/missing data)
        # to avoid a stale close inflating the computed daily move.
        if idx > 0:
            gap_days = (df.index[idx] - df.index[idx - 1]).days
            prev = df["Close"].iloc[idx - 1] if gap_days <= 10 else row["Open"]
        else:
            prev = row["Open"]
        if prev == 0:
            continue
        # Use max of open-gap and close-return to handle gap-and-fade
        open_pct  = (row["Open"] / prev - 1) * 100
        close_pct = (row["Close"] / prev - 1) * 100
        daily_pct = max(open_pct, close_pct)
        vol_ratio = row["Volume"] / avg_vol

        if daily_pct > best_pct:
            best_pct = daily_pct
            best_pct_offset = offset
        if vol_ratio > best_vol_ratio:
            best_vol_ratio = vol_ratio
            best_vol_offset = offset

    return best_pct, best_vol_ratio, best_pct_offset, best_vol_offset


def vote_ep_catalyst(df: pd.DataFrame, t0: pd.Timestamp,
                     window: int = SEARCH_WINDOW_DAYS) -> tuple[int, str]:
    """Vote 3: Does the stock show a strong upward move on/around the date?"""
    best_pct, _, best_offset, _ = _ep_signal_at(df, t0, window)
    if best_pct >= EP_MOVE_THRESHOLD:
        return 1, f"ep_move_ok:{best_pct:.1f}%@+{best_offset}d"
    return 0, f"ep_move_weak:{best_pct:.1f}%"


def vote_volume_anomaly(df: pd.DataFrame, t0: pd.Timestamp,
                        window: int = SEARCH_WINDOW_DAYS) -> tuple[int, str]:
    """Vote 4: Is there an abnormal volume spike on/around the date?"""
    _, best_vol_ratio, _, best_offset = _ep_signal_at(df, t0, window)
    if best_vol_ratio >= VOLUME_RATIO_MIN:
        return 1, f"vol_ok:{best_vol_ratio:.1f}x@+{best_offset}d"
    return 0, f"vol_weak:{best_vol_ratio:.1f}x"


def _swap_ddmm_mmdd(datum: pd.Timestamp) -> pd.Timestamp | None:
    """
    Attempt MM/DD interpretation: swap day and month.
    Returns None if the result is invalid (e.g., month > 12 or day > 31).
    """
    try:
        swapped = pd.Timestamp(year=datum.year, month=datum.day, day=datum.month)
        if swapped == datum:
            return None  # ambiguous (e.g., 5/5/22)
        return swapped
    except ValueError:
        return None


def vote_ddmm_sanity(df: pd.DataFrame, datum: pd.Timestamp) -> tuple[int, str, pd.Timestamp]:
    """
    Vote 5: Is the DD/MM interpretation better supported than MM/DD?

    If the swapped date passes EP+Volume votes but the original does not,
    flag for date correction.  Returns (vote, reason, authoritative_datum).
    """
    swapped = _swap_ddmm_mmdd(datum)
    if swapped is None:
        return 1, "no_swap_possible", datum  # Day == Month, no ambiguity

    t0_orig = snap_to_trading_day(df, datum)
    t0_swap = snap_to_trading_day(df, swapped)

    def _ep_votes(t0):
        if t0 is None:
            return 0
        pct, vol, _, _ = _ep_signal_at(df, t0)
        return (1 if pct >= EP_MOVE_THRESHOLD else 0) + (1 if vol >= VOLUME_RATIO_MIN else 0)

    orig_votes = _ep_votes(t0_orig)
    swap_votes = _ep_votes(t0_swap)

    # Only swap when evidence is decisive: swapped date passes BOTH signals
    # and the original passes NEITHER (not just "one more vote").
    if swap_votes == 2 and orig_votes == 0:
        return 0, f"ddmm_swap_better:orig={orig_votes}vs_swap={swap_votes}", swapped
    return 1, f"ddmm_orig_ok:orig={orig_votes}vs_swap={swap_votes}", datum


# ── Per-row calibration ───────────────────────────────────────────────────────

def calibrate_row(row: pd.Series) -> dict:
    ticker = str(row.get("Ticker", "")).strip().upper()
    datum_str = str(row.get("Datum", "")).strip()

    base = {
        "ocr_Datum":       datum_str,
        "ocr_Ticker":      ticker,
        "source_file":     row.get("source_file", ""),
        "pdf_page":        row.get("pdf_page", ""),
    }

    # ── Basic parse ───────────────────────────────────────────────────────────
    if not ticker or not datum_str:
        return {**base, "Datum": "", "Ticker": ticker,
                "calibration_status": "rejected", "calibration_reason": "missing_ocr_data",
                "votes": 0, "vote_details": "",
                "close_ref": None, "close_t0": None,
                "close_t3": None, "close_t5": None, "close_t10": None,
                "rocp3": None, "rocp5": None, "rocp10": None,
                "verdict3": "missing_data", "verdict5": "missing_data", "verdict10": "missing_data"}

    try:
        datum = pd.Timestamp(datum_str)
        if pd.isna(datum):
            raise ValueError("NaT")
    except Exception:
        return {**base, "Datum": "", "Ticker": ticker,
                "calibration_status": "rejected", "calibration_reason": "invalid_date_format",
                "votes": 0, "vote_details": "",
                "close_ref": None, "close_t0": None,
                "close_t3": None, "close_t5": None, "close_t10": None,
                "rocp3": None, "rocp5": None, "rocp10": None,
                "verdict3": "invalid_date", "verdict5": "invalid_date", "verdict10": "invalid_date"}

    # ── Vote 1: Ticker Validity ───────────────────────────────────────────────
    v1, r1 = vote_ticker_validity(ticker)
    if v1 == 0:
        return {**base, "Datum": datum_str, "Ticker": ticker,
                "calibration_status": "rejected", "calibration_reason": r1,
                "votes": 0, "vote_details": r1,
                "close_ref": None, "close_t0": None,
                "close_t3": None, "close_t5": None, "close_t10": None,
                "rocp3": None, "rocp5": None, "rocp10": None,
                "verdict3": "no_parquet", "verdict5": "no_parquet", "verdict10": "no_parquet"}

    df = load_ohlcv(ticker)
    if df is None or df.empty:
        return {**base, "Datum": datum_str, "Ticker": ticker,
                "calibration_status": "rejected", "calibration_reason": "empty_parquet",
                "votes": 0, "vote_details": "empty_parquet",
                "close_ref": None, "close_t0": None,
                "close_t3": None, "close_t5": None, "close_t10": None,
                "rocp3": None, "rocp5": None, "rocp10": None,
                "verdict3": "no_data", "verdict5": "no_data", "verdict10": "no_data"}

    # ── Vote 5: DD/MM sanity (may adjust datum) ───────────────────────────────
    v5, r5, datum_auth = vote_ddmm_sanity(df, datum)
    date_corrected = (datum_auth != datum)

    # ── Vote 2: Date Reachability (use authoritative date) ────────────────────
    v2, r2, t0 = vote_date_reachability(df, datum_auth)

    # ── Votes 3 & 4: EP signal (only computable when date is reachable) ───────
    if t0 is not None:
        v3, r3 = vote_ep_catalyst(df, t0)
        v4, r4 = vote_volume_anomaly(df, t0)
    else:
        v3, r3 = 0, "date_unreachable"
        v4, r4 = 0, "date_unreachable"

    total_votes  = v1 + v2 + v3 + v4 + v5
    signal_votes = v3 + v4          # at least one EP signal required for "accepted"
    vote_details = "|".join([r1, r2, r3, r4, r5])

    # Status: accepted requires ≥3 total AND at least one signal vote (v3 or v4).
    # Date-unreachable entries are always rejected (can't verify EP signal).
    if t0 is None or total_votes == 0:
        status = "rejected"
    elif total_votes >= 3 and signal_votes >= 1:
        status = "accepted"
    else:
        status = "marginal"

    if status == "accepted":
        reason = "ok"
    elif t0 is None:
        reason = r2   # e.g. "date_before_data_start"
    else:
        reason = "no_signal" if signal_votes == 0 else f"votes={total_votes}/5"

    if date_corrected:
        reason += ":date_ddmm_corrected"

    # ── Forward returns (event-inclusive from prev close, and post-event from t0 close) ──
    if t0 is None:
        return {
            **base,
            "Datum": datum_auth.strftime("%Y-%m-%d"), "Ticker": ticker,
            "calibration_status": status, "calibration_reason": reason,
            "votes": total_votes, "signal_votes": signal_votes,
            "vote_details": vote_details, "date_corrected": date_corrected,
            "t0_date": None,
            "close_ref": None, "close_t0": None,
            "close_t3": None, "close_t5": None, "close_t10": None,
            "rocp3": None, "rocp5": None, "rocp10": None,
            "rocp_post3": None, "rocp_post5": None, "rocp_post10": None,
            "verdict3": "date_unreachable", "verdict5": "date_unreachable",
            "verdict10": "date_unreachable",
        }

    t0_pos = df.index.get_loc(t0)
    close_t0  = df["Close"].iloc[t0_pos]
    close_ref = df["Close"].iloc[t0_pos - 1] if t0_pos > 0 else close_t0

    c3,  _,  rocp3,  v3r  = calc_rocp(df, t0_pos, 3,  close_ref)
    c5,  _,  rocp5,  v5r  = calc_rocp(df, t0_pos, 5,  close_ref)
    c10, _,  rocp10, v10r = calc_rocp(df, t0_pos, 10, close_ref)

    # Post-event returns: measured from t0 close (excludes the entry-day move)
    _, _, rocp_post3,  _ = calc_rocp(df, t0_pos, 3,  close_t0)
    _, _, rocp_post5,  _ = calc_rocp(df, t0_pos, 5,  close_t0)
    _, _, rocp_post10, _ = calc_rocp(df, t0_pos, 10, close_t0)

    return {
        **base,
        "Datum":    t0.strftime("%Y-%m-%d"),
        "Ticker":   ticker,
        "calibration_status": status,
        "calibration_reason": reason,
        "votes":        total_votes,
        "signal_votes": signal_votes,
        "vote_details": vote_details,
        "date_corrected": date_corrected,
        "t0_date":  t0.date(),
        "close_ref": round(close_ref, 4),
        "close_t0":  round(close_t0, 4),
        "close_t3":  round(c3, 4)   if c3   is not None else None,
        "close_t5":  round(c5, 4)   if c5   is not None else None,
        "close_t10": round(c10, 4)  if c10  is not None else None,
        "rocp3":  round(rocp3, 2)   if rocp3  is not None else None,
        "rocp5":  round(rocp5, 2)   if rocp5  is not None else None,
        "rocp10": round(rocp10, 2)  if rocp10 is not None else None,
        "rocp_post3":  round(rocp_post3, 2)  if rocp_post3  is not None else None,
        "rocp_post5":  round(rocp_post5, 2)  if rocp_post5  is not None else None,
        "rocp_post10": round(rocp_post10, 2) if rocp_post10 is not None else None,
        "verdict3": v3r, "verdict5": v5r, "verdict10": v10r,
    }


# ── Statistics ────────────────────────────────────────────────────────────────

def print_statistics(df_clean: pd.DataFrame, lines: list[str]):
    def emit(s=""):
        print(s)
        lines.append(s)

    emit("=" * 70)
    emit("  EPISODIC PIVOT CALIBRATION STATISTICS")
    emit("=" * 70)

    total = len(df_clean)
    accepted  = (df_clean["calibration_status"] == "accepted").sum()
    marginal  = (df_clean["calibration_status"] == "marginal").sum()
    rejected  = (df_clean["calibration_status"] == "rejected").sum()
    corrected = df_clean.get("date_corrected", pd.Series(dtype=bool)).fillna(False).sum()

    emit(f"\n  Total extracted entries : {total}")
    emit(f"  Accepted (≥3+signal)    : {accepted}  ({accepted/total*100:.1f}%)")
    emit(f"  Marginal (no signal/few): {marginal}  ({marginal/total*100:.1f}%)")
    emit(f"  Rejected (unreachable)  : {rejected}  ({rejected/total*100:.1f}%)")
    emit(f"  Date corrected (DD↔MM)  : {int(corrected)}")
    emit(f"  Note: 'accepted' = ≥3 total votes AND ≥1 EP signal vote (catalyst or volume)")

    emit(f"\n── Council vote breakdown ──────────────────────────────────────────")
    emit(f"  {'Calibration reason':<45} {'Count':>6}")
    emit(f"  {'-'*51}")
    reason_counts = df_clean["calibration_reason"].value_counts()
    for r, c in reason_counts.items():
        emit(f"  {str(r):<45} {c:>6}")

    # Forward-return stats on ACCEPTED+MARGINAL entries only
    valid = df_clean[df_clean["calibration_status"].isin(["accepted", "marginal"])]
    valid3  = valid[valid["rocp3"].notna()]
    valid5  = valid[valid["rocp5"].notna()]
    valid10 = valid[valid["rocp10"].notna()]
    n3, n5, n10 = len(valid3), len(valid5), len(valid10)

    if n5 > 0:
        emit(f"\n── Forward return stats (event-inclusive, from prev close) ─────────")
        emit(f"  {'Statistic':<28} {'fwd-3d':>10} {'fwd-5d':>10} {'fwd-10d':>10}")
        emit(f"  {'-'*60}")
        emit(f"  {'n (valid)':<28} {n3:>10} {n5:>10} {n10:>10}")
        if n3:
            emit(f"  {'Mean':<28} {valid3['rocp3'].mean():>9.2f}% {valid5['rocp5'].mean():>9.2f}% {valid10['rocp10'].mean():>9.2f}%")
            emit(f"  {'Median':<28} {valid3['rocp3'].median():>9.2f}% {valid5['rocp5'].median():>9.2f}% {valid10['rocp10'].median():>9.2f}%")
            emit(f"  {'Std':<28} {valid3['rocp3'].std():>9.2f}% {valid5['rocp5'].std():>9.2f}% {valid10['rocp10'].std():>9.2f}%")
            emit(f"  {'Min':<28} {valid3['rocp3'].min():>9.2f}% {valid5['rocp5'].min():>9.2f}% {valid10['rocp10'].min():>9.2f}%")
            emit(f"  {'Max':<28} {valid3['rocp3'].max():>9.2f}% {valid5['rocp5'].max():>9.2f}% {valid10['rocp10'].max():>9.2f}%")

        # Post-event returns (from t0 close — excludes entry-day move)
        vp3  = valid[valid["rocp_post3"].notna()]
        vp5  = valid[valid["rocp_post5"].notna()]
        vp10 = valid[valid["rocp_post10"].notna()]
        np3, np5, np10 = len(vp3), len(vp5), len(vp10)
        if np5 > 0:
            emit(f"\n── Forward return stats (post-event, from t0 close) ────────────────")
            emit(f"  {'Statistic':<28} {'post-3d':>10} {'post-5d':>10} {'post-10d':>10}")
            emit(f"  {'-'*60}")
            emit(f"  {'n (valid)':<28} {np3:>10} {np5:>10} {np10:>10}")
            emit(f"  {'Mean':<28} {vp3['rocp_post3'].mean():>9.2f}% {vp5['rocp_post5'].mean():>9.2f}% {vp10['rocp_post10'].mean():>9.2f}%")
            emit(f"  {'Median':<28} {vp3['rocp_post3'].median():>9.2f}% {vp5['rocp_post5'].median():>9.2f}% {vp10['rocp_post10'].median():>9.2f}%")
            emit(f"  {'Std':<28} {vp3['rocp_post3'].std():>9.2f}% {vp5['rocp_post5'].std():>9.2f}% {vp10['rocp_post10'].std():>9.2f}%")

        def verdictN(df, col, v):
            return (df[col] == v).sum()

        emit(f"\n── Verdict distribution ────────────────────────────────────────────")
        emit(f"  {'Verdict':<30} {'fwd-3d':>8} {'fwd-5d':>8} {'fwd-10d':>8}")
        emit(f"  {'-'*58}")
        VERDICTS = ["STRONG", "positive", "flat", "negative",
                    "no_parquet", "date_mismatch", "data_gap",
                    "missing_data", "insufficient_future_data"]
        for v in VERDICTS:
            c3  = verdictN(valid, "verdict3", v)
            c5  = verdictN(valid, "verdict5", v)
            c10 = verdictN(valid, "verdict10", v)
            if c3 > 0 or c5 > 0 or c10 > 0:
                emit(f"  {v:<30} {c3:>8} {c5:>8} {c10:>8}")

        s5  = verdictN(valid5, "verdict5", "STRONG")
        p5  = valid5["verdict5"].isin(["STRONG", "positive"]).sum()
        emit(f"\n  >= {STRONG_THRESHOLD}% STRONG (fwd-5d):   {s5} / {n5} = {s5/n5*100:.1f}%")
        emit(f"  >= {POSITIVE_THRESHOLD}% positive (fwd-5d): {p5} / {n5} = {p5/n5*100:.1f}%")

        emit(f"\n── Top 20 (fwd-5d) ─────────────────────────────────────────────────")
        cols = ["Datum", "Ticker", "t0_date", "close_ref", "close_t5", "rocp5",
                "rocp_post5", "verdict5", "votes", "signal_votes", "calibration_status"]
        cols_avail = [c for c in cols if c in valid5.columns]
        emit(valid5.nlargest(20, "rocp5")[cols_avail].to_string(index=False))

        emit(f"\n── Worst 10 (fwd-5d) ───────────────────────────────────────────────")
        emit(valid5.nsmallest(10, "rocp5")[cols_avail].to_string(index=False))

    emit("=" * 70)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not INPUT_CSV.exists():
        sys.exit(f"ERROR: {INPUT_CSV} not found. Run extract_episodic_pivots.py first.")

    raw = pd.read_csv(INPUT_CSV, dtype=str)
    print(f"Loaded {len(raw)} rows from {INPUT_CSV}")

    results = []
    for i, row in raw.iterrows():
        if i % 50 == 0:
            print(f"  Processing row {i+1}/{len(raw)} …")
        results.append(calibrate_row(row))

    df_clean = pd.DataFrame(results)

    # Reorder columns for readability
    front = ["Datum", "Ticker", "calibration_status", "calibration_reason",
             "votes", "signal_votes", "date_corrected", "t0_date",
             "close_ref", "close_t0", "close_t3", "close_t5", "close_t10",
             "rocp3", "rocp5", "rocp10",
             "rocp_post3", "rocp_post5", "rocp_post10",
             "verdict3", "verdict5", "verdict10",
             "vote_details", "ocr_Datum", "ocr_Ticker", "source_file", "pdf_page"]
    ordered = [c for c in front if c in df_clean.columns] + \
              [c for c in df_clean.columns if c not in front]
    df_clean = df_clean[ordered]

    df_clean.to_csv(OUTPUT_CLEAN, index=False)
    print(f"\n✓ Calibrated CSV saved → {OUTPUT_CLEAN}")

    stat_lines = []
    print_statistics(df_clean, stat_lines)

    with open(STATS_FILE, "w", encoding="utf-8") as fh:
        fh.write("\n".join(stat_lines))
    print(f"✓ Statistics saved → {STATS_FILE}")


if __name__ == "__main__":
    main()
