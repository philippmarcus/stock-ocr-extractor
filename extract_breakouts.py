#!/usr/bin/env python3
"""
Extract ticker symbols and breakout dates from TC2000 screenshots in multiple PDFs.

PDF layout (groups of 3 pages per entry):
  Page N   (chart page): TC2000 chart screenshot — ticker in top-left corner.
  Page N+1 (annotation page): Annotated chart — breakout date on x-axis (DD/MM/YYYY
            fused into regular axis labels, e.g. '31/01/201706 Feb').
  Page N+2 (text page): Explanatory text — ignored.

Per-file starting page:
  PDF 1: chart pages start at 6  (6, 9, 12, …)
  PDF 2: chart pages start at 5  (5, 8, 11, …)
  PDF 3: chart pages start at 5  (5, 8, 11, …)

Output: combined CSV  Datum,Ticker  (Datum in yyyy-mm-dd ISO format).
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

DATA_DIR   = r"e:\dev\stock-ocr-extractor\data"
OUTPUT_CSV = os.path.join(DATA_DIR, "breakouts.csv")

# (filename, first_chart_page_1indexed)
PDFS = [
    ("001_Breakouts_Qullamaggie_Style_Dataset_Part_I.pdf",   6),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  5),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 5),
]

ZOOM            = 2    # render scale factor
TOP_STRIP_PX    = 80   # pixels (at ZOOM) from top  → ticker
BOTTOM_STRIP_PX = 150  # pixels (at ZOOM) from bottom → date

# ── Patterns ──────────────────────────────────────────────────────────────────

TICKER_RE        = re.compile(r"^[A-Z]{1,5}$")
DATE_DDMMYYYY_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
DATE_DDMMYY_RE   = re.compile(r"(\d{2}/\d{2}/\d{2})\b")

# TC2000 UI text and common non-ticker words to skip
NON_TICKER_WORDS = {
    "GET", "ADR", "ATR", "RSI", "EMA", "SMA", "MA", "BB", "MACD", "OBV",
    "VOL", "RSP", "PE", "EPS", "INC", "REV", "NET", "TL", "DL",
    "RHIT", "REIT", "ETF", "IPO", "SPY", "IWM", "DYN",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_date_iso(raw: str) -> str | None:
    """Convert DD/MM/YY or DD/MM/YYYY → yyyy-mm-dd (ISO 8601)."""
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def _render_strip(doc: fitz.Document, page_idx: int,
                  from_top: bool, strip_px: int) -> np.ndarray:
    """Render a horizontal strip of a PDF page at ZOOM resolution."""
    page = doc[page_idx]
    mat  = fitz.Matrix(ZOOM, ZOOM)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    h = pix.height
    if from_top:
        region = img.crop((0, 0, pix.width // 2, min(strip_px, h)))
    else:
        region = img.crop((0, max(0, h - strip_px), pix.width, h))

    region = ImageEnhance.Contrast(region).enhance(1.5)
    return np.array(region)


def extract_ticker(reader, doc, page_idx: int) -> str | None:
    arr     = _render_strip(doc, page_idx, from_top=True, strip_px=TOP_STRIP_PX)
    results = sorted(reader.readtext(arr), key=lambda r: r[0][0][1])
    for threshold in (0.7, 0.4):
        for _, text, conf in results:
            text = text.strip()
            if conf >= threshold and TICKER_RE.match(text) and text not in NON_TICKER_WORDS:
                return text
    return None


def extract_date(reader, doc, page_idx: int) -> str | None:
    arr     = _render_strip(doc, page_idx, from_top=False, strip_px=BOTTOM_STRIP_PX)
    results = reader.readtext(arr)
    for pattern in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
        for _, text, _ in results:
            m = pattern.search(text)
            if m:
                iso = parse_date_iso(m.group(1))
                if iso:
                    return iso
    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def process_pdf(reader, pdf_path: str, first_page: int) -> list[dict]:
    doc         = fitz.open(pdf_path)
    total       = len(doc)
    chart_pages = list(range(first_page, total + 1, 3))
    name        = os.path.basename(pdf_path)
    print(f"\n{'='*60}")
    print(f"  {name}  ({total} pages, {len(chart_pages)} chart groups, start={first_page})")
    print(f"{'='*60}")

    rows   = []
    failed = []

    for i, page_1 in enumerate(chart_pages, start=1):
        chart_idx = page_1 - 1
        date_idx  = chart_idx + 1
        if date_idx >= total:
            continue
        try:
            ticker = extract_ticker(reader, doc, chart_idx)
            date   = extract_date(reader,   doc, date_idx)
            rows.append({"Datum": date or "", "Ticker": ticker or ""})
            ok = "OK" if ticker and date else "PARTIAL"
            print(f"  [{i:>4}/{len(chart_pages)}] p{page_1:>5}: "
                  f"{str(ticker):<6}  {str(date):<12}  {ok}")
            if not ticker or not date:
                failed.append(page_1)
        except Exception as exc:
            print(f"  [{i:>4}/{len(chart_pages)}] p{page_1:>5}: ERROR – {exc}")
            rows.append({"Datum": "", "Ticker": ""})
            failed.append(page_1)

    print(f"\n  → {len(rows)} entries, {len(failed)} partial/failed")
    if failed:
        print(f"     failed pages: {failed[:20]}{'…' if len(failed) > 20 else ''}")
    return rows


def main():
    print("Initialising EasyOCR (English, CPU) …")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.")

    all_rows = []
    for filename, first_page in PDFS:
        pdf_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(pdf_path):
            print(f"\nWARNING: {pdf_path} not found, skipping.")
            continue
        all_rows.extend(process_pdf(reader, pdf_path, first_page))

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Datum", "Ticker"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n✓ Saved {len(all_rows)} total rows → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
