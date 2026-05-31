#!/usr/bin/env python3
"""
Extract ticker symbols and episodic-pivot dates from eSignal chart screenshots
in the Episodic Pivot Database PDF(s).

PDF layout (groups of 3 pages per entry):
  Page N   (daily chart): eSignal toolbar upper-left shows
             Row 1: LTB | WS | NC | MDT | <TICKER> | timeframes …
             Row 2: DD/MM/YY  Volume  ADR  +X% …
  Page N+1 (comparison chart): skipped.
  Page N+2 (intraday chart):   skipped.

Per-file starting page (1-indexed):
  Part I:   page 5  (SWIR  14/03/18)
  Part II:  page 4  (PGTI  11/06/19)
  Part III: page 5  (PETS  03/08/20)
  Part IV:  page 4  (PEB   29/04/21)

Strategy: crop only the upper-left corner of each chart page (single zoom,
single OCR call) — fast and lightweight.
"""

import os
import csv
import re
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import fitz
import easyocr
import numpy as np
from PIL import Image, ImageEnhance

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR   = r"D:\dev\stock-ocr-extractor\data"
OUTPUT_CSV = os.path.join(DATA_DIR, "episodic_pivots.csv")

# (filename, first_chart_page_1indexed)
PDFS = [
    ("Episodic_Pivot_Database_Part_I.pdf",   5),
    ("Episodic_Pivot_Database_Part_II.pdf",  4),
    ("Episodic_Pivot_Database_Part_III.pdf", 5),
    ("Episodic_Pivot_Database_Part_IV.pdf",  4),
]

ZOOM      = 2      # render scale — enough for OCR, not excessive
UL_W_FRAC = 0.38   # upper-left crop: left 38% of page width
UL_H_PX   = 110    # upper-left crop: top 110 px at ZOOM resolution

# ── Patterns ──────────────────────────────────────────────────────────────────

TICKER_RE        = re.compile(r"^[A-Z]{1,5}$")
DATE_DDMMYY_RE   = re.compile(r"\b(\d{1,2}/\d{2}/\d{2})\b")
DATE_DDMMYYYY_RE = re.compile(r"\b(\d{1,2}/\d{2}/\d{4})\b")

NON_TICKER_WORDS = {
    "GET", "ADR", "ATR", "RSI", "EMA", "SMA", "MA", "BB", "MACD", "OBV",
    "VOL", "RSP", "PE", "EPS", "INC", "REV", "NET", "TL", "DL",
    "RHIT", "REIT", "ETF", "IPO", "SPY", "IWM", "DYN",
    "LTB", "WS", "NC", "MDT", "TI", "VWAP", "NA", "NB", "OK",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_date_iso(raw: str) -> str | None:
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(raw, fmt)
            if 2005 <= dt.year <= 2030:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def render_upper_left(doc: fitz.Document, page_idx: int) -> np.ndarray:
    """Render only the upper-left corner of a page — ticker and date live here."""
    page = doc[page_idx]
    mat  = fitz.Matrix(ZOOM, ZOOM)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w    = max(1, int(pix.width * UL_W_FRAC))
    h    = min(UL_H_PX, pix.height)
    crop = img.crop((0, 0, w, h))
    crop = ImageEnhance.Contrast(crop).enhance(1.5)
    return np.array(crop)


def extract_from_crop(reader, arr: np.ndarray) -> tuple[str | None, str | None]:
    """Single OCR pass → (ticker, date)."""
    results  = reader.readtext(arr)
    texts    = [t for _, t, _ in results]
    combined = re.sub(r"\s*/\s*", "/", " ".join(texts))

    # ── Date ──────────────────────────────────────────────────────────────────
    date = None
    for src in texts + [combined]:
        for pat in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
            for m in pat.finditer(src):
                iso = parse_date_iso(m.group(1))
                if iso:
                    date = iso
                    break
            if date:
                break
        if date:
            break

    # ── Ticker ────────────────────────────────────────────────────────────────
    ticker = None
    sorted_results = sorted(results, key=lambda r: r[0][0][1])  # top → bottom
    for threshold in (0.7, 0.4, 0.2):
        for _, text, conf in sorted_results:
            cleaned = re.sub(r"[^A-Z]", "", text.strip().upper())
            if (conf >= threshold
                    and TICKER_RE.match(cleaned)
                    and len(cleaned) >= 2
                    and cleaned not in NON_TICKER_WORDS):
                ticker = cleaned
                break
        if ticker:
            break

    return ticker, date


# ── Main ──────────────────────────────────────────────────────────────────────

def process_pdf(reader, pdf_path: str, first_page: int) -> list[dict]:
    doc         = fitz.open(pdf_path)
    total       = len(doc)
    chart_pages = list(range(first_page, total + 1, 3))  # 1-indexed, step 3
    name        = os.path.basename(pdf_path)
    print(f"\n{'='*60}")
    print(f"  {name}  ({total} pages, {len(chart_pages)} entries, start=p{first_page})")
    print(f"{'='*60}")

    rows   = []
    failed = []

    for i, page_1 in enumerate(chart_pages, start=1):
        page_idx = page_1 - 1
        if page_idx >= total:
            continue
        try:
            arr            = render_upper_left(doc, page_idx)
            ticker, date   = extract_from_crop(reader, arr)

            # If date missing (landed on 5-min or comparison page due to PDF
            # structural anomaly), check adjacent pages for same ticker + date.
            if ticker and not date:
                for offset in (-2, -1, 1, 2):
                    alt = page_idx + offset
                    if not (0 <= alt < total):
                        continue
                    alt_ticker, alt_date = extract_from_crop(
                        reader, render_upper_left(doc, alt))
                    if alt_date and alt_ticker == ticker:
                        date = alt_date
                        break

            rows.append({
                "Datum":       date   or "",
                "Ticker":      ticker or "",
                "source_file": name,
                "pdf_page":    page_1,
            })
            status = "OK" if ticker and date else "PARTIAL"
            print(f"  [{i:>4}/{len(chart_pages)}] p{page_1:>5}:  "
                  f"{str(ticker):<6}  {str(date):<12}  {status}")
            if status == "PARTIAL":
                failed.append(page_1)
        except Exception as exc:
            print(f"  [{i:>4}/{len(chart_pages)}] p{page_1:>5}: ERROR – {exc}")
            rows.append({"Datum": "", "Ticker": "", "source_file": name, "pdf_page": page_1})
            failed.append(page_1)

    print(f"\n  -> {len(rows)} entries, {len(failed)} partial/failed")
    if failed:
        print(f"     failed pages: {failed[:30]}{'…' if len(failed) > 30 else ''}")
    return rows


def main():
    print("Initialising EasyOCR …")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.\n")

    all_rows = []
    for filename, first_page in PDFS:
        pdf_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(pdf_path):
            print(f"WARNING: {pdf_path} not found, skipping.")
            continue
        all_rows.extend(process_pdf(reader, pdf_path, first_page))

    fieldnames = ["Datum", "Ticker", "source_file", "pdf_page"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    ok_count = sum(1 for r in all_rows if r["Datum"] and r["Ticker"])
    print(f"\n✓ Saved {len(all_rows)} total rows ({ok_count} complete) → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
