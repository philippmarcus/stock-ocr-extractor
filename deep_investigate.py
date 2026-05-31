#!/usr/bin/env python3
"""
Deep investigation of 11 still-missing entries.
Tries: native PDF text extraction, full-page OCR, varied strip heights.
"""
import os, re, json
from datetime import datetime
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import fitz
import easyocr
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

DATA_DIR    = r"e:\dev\stock-ocr-extractor\data"
MANIFEST    = os.path.join(DATA_DIR, "manual_review.json")
INPUT_CSV   = os.path.join(DATA_DIR, "breakouts.csv")
REVIEW_DIR  = os.path.join(DATA_DIR, "review")

TICKER_RE        = re.compile(r"^[A-Z]{1,5}$")
DATE_DDMMYYYY_RE = re.compile(r"(\d{2}/\d{2}/\d{4})")
DATE_DDMMYY_RE   = re.compile(r"(\d{2}/\d{2}/\d{2})\b")
NON_TICKER_WORDS = {
    "GET","ADR","ATR","RSI","EMA","SMA","MA","BB","MACD","OBV",
    "VOL","RSP","PE","EPS","INC","REV","NET","TL","DL",
    "RHIT","REIT","ETF","IPO","SPY","IWM","DYN",
}

def parse_date_iso(raw):
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None

def search_date_in_text(text):
    for pattern in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
        m = pattern.search(text)
        if m:
            iso = parse_date_iso(m.group(1))
            if iso:
                return iso
    return None

def try_full_page_date(reader, doc, page_idx):
    """OCR entire page at multiple zooms."""
    page = doc[page_idx]
    for zoom in (2.0, 3.0, 4.0):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = pix.height, pix.width
        # Try bottom half, then bottom 30%, then bottom 20%, then full page
        for top_frac in (0.5, 0.65, 0.8, 0.0):
            region = img.crop((0, int(h * top_frac), w, h))
            # Try different contrast/filter combos
            for contrast in (1.5, 2.0, 3.0):
                enhanced = ImageEnhance.Contrast(region).enhance(contrast)
                # Also try grayscale + sharpening
                gray = ImageOps.grayscale(region)
                gray_sharp = gray.filter(ImageFilter.SHARPEN)
                gray_arr = np.stack([np.array(gray_sharp)]*3, axis=-1)
                for arr in (np.array(enhanced), gray_arr):
                    results = reader.readtext(arr)
                    for _, text, _ in results:
                        iso = search_date_in_text(text)
                        if iso:
                            return iso
    return None

def try_full_page_ticker(reader, doc, page_idx):
    """OCR top portion of chart page at multiple zooms/crops."""
    page = doc[page_idx]
    for zoom in (3.0, 4.0, 5.0):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = pix.height, pix.width
        for strip_h in (120, 200, 300):
            for x_end_frac in (0.5, 0.65, 0.8, 1.0):
                region = img.crop((0, 0, int(w * x_end_frac), min(strip_h, h)))
                for contrast in (1.5, 2.0, 3.0):
                    enhanced = ImageEnhance.Contrast(region).enhance(contrast)
                    results = sorted(reader.readtext(np.array(enhanced)),
                                     key=lambda r: r[0][0][1])
                    for threshold in (0.7, 0.4, 0.25, 0.1):
                        for _, text, conf in results:
                            t = text.strip().upper()
                            if (conf >= threshold and TICKER_RE.match(t)
                                    and t not in NON_TICKER_WORDS):
                                return t
    return None

def native_text_search(doc, page_idx):
    """Try native PDF text extraction (works if PDF has embedded text)."""
    page = doc[page_idx]
    text = page.get_text("text")
    return text

def save_full_page_img(doc, page_idx, out_path, zoom=2.0):
    page = doc[page_idx]
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    img.save(out_path)


def main():
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)

    print(f"Investigating {len(manifest)} still-missing entries.\n")
    print("Initialising EasyOCR…")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.\n")

    import csv
    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    open_docs = {}
    results_map = {}   # csv_row → {ticker, date}

    for entry in manifest:
        pdf      = entry["pdf"]
        csv_row  = entry["csv_row"]
        chart_pg = entry["chart_page"]    # 1-indexed
        chart_idx = chart_pg - 1
        date_idx  = chart_idx + 1
        has_ticker = entry["ticker"] != ""
        has_date   = entry["date"]   != ""
        pdf_short  = pdf[:3]

        if pdf not in open_docs:
            open_docs[pdf] = fitz.open(os.path.join(DATA_DIR, pdf))
        doc = open_docs[pdf]

        print(f"Row {csv_row:>4} | {pdf_short} p{chart_pg:<5} | "
              f"ticker={'[ok]' if has_ticker else '???':>5} "
              f"date={'[ok]' if has_date else '???':>12}")

        ticker = entry["ticker"]
        date   = entry["date"]

        # 1. Try native text extraction first (fast)
        if not has_date:
            native = native_text_search(doc, date_idx)
            print(f"     Native text (date page): {repr(native[:200])}")
            iso = search_date_in_text(native)
            if iso:
                date = iso
                print(f"     → Got date from native text: {date}")
        if not has_ticker:
            native = native_text_search(doc, chart_idx)
            print(f"     Native text (chart page): {repr(native[:200])}")
            # Scan for uppercase words that could be tickers
            words = re.findall(r'\b[A-Z]{1,5}\b', native)
            candidates = [w for w in words if TICKER_RE.match(w) and w not in NON_TICKER_WORDS]
            if candidates:
                print(f"     → Ticker candidates from native text: {candidates[:10]}")

        # 2. Try enhanced full-page OCR
        if not has_date and not date:
            print(f"     Trying full-page OCR for date…")
            iso = try_full_page_date(reader, doc, date_idx)
            if iso:
                date = iso
                print(f"     → Got date from full-page OCR: {date}")
            else:
                print(f"     → Date still not found.")

        if not has_ticker and not ticker:
            print(f"     Trying full-page OCR for ticker…")
            t = try_full_page_ticker(reader, doc, chart_idx)
            if t:
                ticker = t
                print(f"     → Got ticker from full-page OCR: {ticker}")
            else:
                print(f"     → Ticker still not found.")

        # Save full-page images for manual review
        out_ticker = os.path.join(REVIEW_DIR, f"{pdf_short}_p{chart_pg:04d}_FULL_chart.png")
        out_date   = os.path.join(REVIEW_DIR, f"{pdf_short}_p{chart_pg:04d}_FULL_date.png")
        if not has_ticker or not ticker:
            save_full_page_img(doc, chart_idx, out_ticker, zoom=2.0)
        if not has_date or not date:
            save_full_page_img(doc, date_idx, out_date, zoom=2.0)

        results_map[csv_row] = {"Ticker": ticker, "Datum": date}
        print(f"     Result: ticker={ticker!r:8} date={date!r}")
        print()

    for doc in open_docs.values():
        doc.close()

    # Update CSV
    changed = 0
    for csv_row, vals in results_map.items():
        if vals["Ticker"] and rows[csv_row]["Ticker"] == "":
            rows[csv_row]["Ticker"] = vals["Ticker"]
            changed += 1
        if vals["Datum"] and rows[csv_row]["Datum"] == "":
            rows[csv_row]["Datum"] = vals["Datum"]
            changed += 1

    print(f"\n{'='*60}")
    print(f"Updated {changed} fields. Writing CSV…")
    with open(INPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Datum", "Ticker"])
        writer.writeheader()
        writer.writerows(rows)

    # Print final still-missing
    still = [(i, r) for i, r in enumerate(rows) if r["Datum"] == "" or r["Ticker"] == ""]
    print(f"Still missing after deep investigation: {len(still)}")
    for i, r in still:
        print(f"  row {i:>4}: {r['Datum'] or '?':12} {r['Ticker'] or '?'}")


if __name__ == "__main__":
    main()
