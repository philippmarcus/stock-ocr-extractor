#!/usr/bin/env python3
"""
Repair partial/missing entries in breakouts.csv.

Strategy:
1. Map each CSV row back to its source page in the PDF.
2. For rows with missing Ticker: re-OCR chart page with larger strip + full width + higher zoom.
3. For rows with missing Datum:  re-OCR annotation page scanning ENTIRE page for DD/MM/YYYY.
4. Save repaired CSV. Dump images of still-failing rows for manual review.
"""

import os, csv, re, json
from datetime import datetime
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import fitz
import easyocr
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = r"e:\dev\stock-ocr-extractor\data"
INPUT_CSV   = os.path.join(DATA_DIR, "breakouts.csv")
OUTPUT_CSV  = os.path.join(DATA_DIR, "breakouts.csv")
REVIEW_DIR  = os.path.join(DATA_DIR, "review")   # images for manual review

PDFS = [
    ("001_Breakouts_Qullamaggie_Style_Dataset_Part_I.pdf",   6, 336),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  5, 314),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 5, 313),
]

TICKER_RE        = re.compile(r"^[A-Z]{1,5}$")
DATE_DDMMYYYY_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
DATE_DDMMYY_RE   = re.compile(r"(\d{2}/\d{2}/\d{2})\b")

NON_TICKER_WORDS = {
    "GET", "ADR", "ATR", "RSI", "EMA", "SMA", "MA", "BB", "MACD", "OBV",
    "VOL", "RSP", "PE", "EPS", "INC", "REV", "NET", "TL", "DL",
    "RHIT", "REIT", "ETF", "IPO", "SPY", "IWM", "DYN",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_date_iso(raw: str) -> str | None:
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def page_to_arr(doc: fitz.Document, page_idx: int, zoom: float = 3.0) -> np.ndarray:
    """Render full page at given zoom → numpy array."""
    page = doc[page_idx]
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return np.array(img), img


def try_ticker_enhanced(reader, doc, page_idx: int) -> str | None:
    """Try multiple strategies to extract ticker from chart page."""
    page = doc[page_idx]

    for zoom in (3.0, 4.0):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = pix.height, pix.width

        # Try increasingly large top strips and both halves
        for strip_h in (100, 160, 240):
            for x_end_frac in (0.5, 0.7, 1.0):
                region = img.crop((0, 0, int(w * x_end_frac), min(strip_h, h)))
                region = ImageEnhance.Contrast(region).enhance(2.0)
                arr = np.array(region)
                results = sorted(reader.readtext(arr), key=lambda r: r[0][0][1])
                # Try lower thresholds
                for threshold in (0.7, 0.4, 0.25):
                    for _, text, conf in results:
                        t = text.strip().upper()
                        if conf >= threshold and TICKER_RE.match(t) and t not in NON_TICKER_WORDS:
                            return t
    return None


def try_date_enhanced(reader, doc, page_idx: int) -> str | None:
    """Scan the entire annotation page for a DD/MM/YYYY date pattern."""
    page = doc[page_idx]

    for zoom in (3.0, 4.0):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = pix.height, pix.width

        # Scan bottom 40% of page in chunks (where x-axis lives)
        for top_frac in (0.6, 0.4, 0.0):   # increasingly large bottom region
            region = img.crop((0, int(h * top_frac), w, h))
            region = ImageEnhance.Contrast(region).enhance(2.0)
            arr = np.array(region)
            results = reader.readtext(arr)
            for pattern in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
                for _, text, _ in results:
                    m = pattern.search(text)
                    if m:
                        iso = parse_date_iso(m.group(1))
                        if iso:
                            return iso

    # Last resort: use PyMuPDF text extraction (no OCR, actual PDF text)
    page_obj = doc[page_idx]
    raw_text = page_obj.get_text("text")
    for pattern in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
        m = pattern.search(raw_text)
        if m:
            iso = parse_date_iso(m.group(1))
            if iso:
                return iso

    return None


def save_review_images(doc_chart, doc_date, chart_idx, date_idx,
                       pdf_short, pdf_page_1, out_dir):
    """Save chart and annotation page images for manual review."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for idx, label in [(chart_idx, "ticker"), (date_idx, "date")]:
        zoom = 2.0
        mat  = fitz.Matrix(zoom, zoom)
        pix  = doc_chart[idx].get_pixmap(matrix=mat)
        img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        fname = f"{pdf_short}_p{pdf_page_1:04d}_{label}.png"
        img.save(os.path.join(out_dir, fname))


# ── Build row→page mapping ────────────────────────────────────────────────────

def build_row_map():
    """Return list of (pdf_filename, chart_page_1idx, date_page_1idx) per CSV row."""
    row_map = []
    for filename, first_page, count in PDFS:
        pdf_path = os.path.join(DATA_DIR, filename)
        doc = fitz.open(pdf_path)
        total = len(doc)
        doc.close()
        chart_pages = list(range(first_page, total + 1, 3))
        for page_1 in chart_pages:
            chart_idx = page_1 - 1
            date_idx  = chart_idx + 1
            if date_idx >= total:
                continue
            row_map.append((filename, chart_idx, date_idx, page_1))
    return row_map


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Read current CSV
    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    print(f"Loaded {len(rows)} rows from CSV.")

    # Find partial indices
    partial_indices = [i for i, r in enumerate(rows)
                       if r["Datum"] == "" or r["Ticker"] == ""]
    print(f"Partial/missing: {len(partial_indices)} rows.\n")
    if not partial_indices:
        print("Nothing to repair.")
        return

    # Build page mapping
    print("Building page map…")
    row_map = build_row_map()
    if len(row_map) != len(rows):
        print(f"WARNING: row_map length {len(row_map)} != CSV rows {len(rows)}")

    # Initialize OCR
    print("Initialising EasyOCR…")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.\n")

    # Open PDFs
    open_docs = {}
    for filename, *_ in PDFS:
        path = os.path.join(DATA_DIR, filename)
        open_docs[filename] = fitz.open(path)

    still_missing = []
    fixed = 0

    for row_idx in partial_indices:
        if row_idx >= len(row_map):
            print(f"  Row {row_idx}: out of range in row_map, skipping.")
            continue

        filename, chart_idx, date_idx, page_1 = row_map[row_idx]
        doc = open_docs[filename]
        pdf_short = filename[:3]  # "001", "002", "003"
        old = rows[row_idx].copy()

        need_ticker = (old["Ticker"] == "")
        need_date   = (old["Datum"] == "")

        new_ticker = old["Ticker"]
        new_date   = old["Datum"]

        if need_ticker:
            result = try_ticker_enhanced(reader, doc, chart_idx)
            if result:
                new_ticker = result

        if need_date:
            result = try_date_enhanced(reader, doc, date_idx)
            if result:
                new_date = result

        status_ticker = f"{new_ticker or '?':6}"
        status_date   = f"{new_date or '?':12}"
        changed = (new_ticker != old["Ticker"]) or (new_date != old["Datum"])

        if changed:
            rows[row_idx]["Ticker"] = new_ticker
            rows[row_idx]["Datum"]  = new_date
            fixed += 1

        still_bad = (new_ticker == "") or (new_date == "")
        label = "FIXED" if changed and not still_bad else ("IMPROVED" if changed else "STILL MISSING")
        print(f"  [{row_idx:>4}] {pdf_short} p{page_1:<5} ticker={status_ticker} date={status_date}  {label}")

        if still_bad:
            still_missing.append((row_idx, filename, chart_idx, date_idx, page_1,
                                  new_ticker, new_date))
            # Save images for review
            save_review_images(doc, doc, chart_idx, date_idx, pdf_short, page_1, REVIEW_DIR)

    # Close PDFs
    for doc in open_docs.values():
        doc.close()

    # Write repaired CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Datum", "Ticker"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'='*60}")
    print(f"Fixed {fixed} rows. Saved → {OUTPUT_CSV}")
    print(f"Still missing: {len(still_missing)}")

    if still_missing:
        # Write a JSON manifest of pages needing manual input
        manifest_path = os.path.join(DATA_DIR, "manual_review.json")
        manifest = []
        for row_idx, filename, chart_idx, date_idx, page_1, ticker, date in still_missing:
            manifest.append({
                "csv_row":   row_idx,
                "pdf":       filename,
                "chart_page": page_1,
                "ticker":    ticker,
                "date":      date,
                "review_ticker_img": f"{filename[:3]}_p{page_1:04d}_ticker.png",
                "review_date_img":   f"{filename[:3]}_p{page_1:04d}_date.png",
            })
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        print(f"Manifest → {manifest_path}")
        print(f"Images   → {REVIEW_DIR}")


if __name__ == "__main__":
    main()
