#!/usr/bin/env python3
"""
Final targeted investigation of 5 remaining unknown entries.
Uses extremely aggressive OCR + renders full-page images at high zoom.
"""
import os, re, csv
from datetime import datetime
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import fitz
import easyocr
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

DATA_DIR   = r"e:\dev\stock-ocr-extractor\data"
REVIEW_DIR = os.path.join(DATA_DIR, "review")
INPUT_CSV  = os.path.join(DATA_DIR, "breakouts.csv")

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

def search_date(text):
    for pat in (DATE_DDMMYYYY_RE, DATE_DDMMYY_RE):
        m = pat.search(text)
        if m:
            return parse_date_iso(m.group(1))
    return None


def render_page(doc, page_idx, zoom=3.0):
    page = doc[page_idx]
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def full_page_ocr(reader, img, label=""):
    """Run OCR on multiple sub-regions of img, return all text found."""
    h, w = img.height, img.width
    all_text = []
    # Scan top 30% (ticker area) and full page
    for (y0f, y1f) in [(0.0, 0.3), (0.0, 0.6), (0.0, 1.0)]:
        region = img.crop((0, int(h*y0f), w, int(h*y1f)))
        for contrast in (1.5, 2.5):
            enhanced = ImageEnhance.Contrast(region).enhance(contrast)
            arr = np.array(enhanced)
            results = reader.readtext(arr)
            for _, text, conf in results:
                all_text.append((conf, text.strip()))
    return all_text


def try_ticker_aggressive(reader, img):
    """Very aggressive ticker extraction from full image."""
    h, w = img.height, img.width
    # Try many strips
    for y1f in (0.15, 0.25, 0.40):
        region = img.crop((0, 0, w, int(h*y1f)))
        for contrast in (1.5, 2.5, 3.5):
            enhanced = ImageEnhance.Contrast(region).enhance(contrast)
            # Also try grayscale version
            gray = ImageOps.grayscale(region).filter(ImageFilter.SHARPEN)
            gray_arr = np.stack([np.array(gray)]*3, axis=-1)
            for arr in (np.array(enhanced), gray_arr):
                results = sorted(reader.readtext(arr), key=lambda r: r[0][0][1])
                # Print all candidates for visibility
                for _, text, conf in results:
                    t = text.strip().upper()
                    if re.match(r'^[A-Z]{1,6}$', t):
                        print(f"      candidate: '{t}' conf={conf:.2f}")
                for thresh in (0.7, 0.4, 0.25, 0.1):
                    for _, text, conf in results:
                        t = text.strip().upper()
                        if (conf >= thresh and TICKER_RE.match(t)
                                and t not in NON_TICKER_WORDS):
                            return t
    return None


def try_date_aggressive(reader, img):
    """Try to find date in any part of the image."""
    h, w = img.height, img.width
    for y0f in (0.55, 0.4, 0.0):
        region = img.crop((0, int(h*y0f), w, h))
        for contrast in (1.5, 2.5):
            enhanced = ImageEnhance.Contrast(region).enhance(contrast)
            results = reader.readtext(np.array(enhanced))
            for _, text, _ in results:
                d = search_date(text)
                if d:
                    return d
    return None


def main():
    # Remaining 5 unknowns
    cases = [
        # (csv_row, pdf_file, chart_page_1indexed, need_ticker, need_date)
        (352, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  53,  True,  False),
        (380, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 137,  True,  False),
        (576, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 725,  True,  True),
        (769, "003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf",362,  True,  True),
        (833, "003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf",554,  True,  True),
    ]

    print("Initialising EasyOCR…")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.\n")

    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    Path(REVIEW_DIR).mkdir(parents=True, exist_ok=True)

    results = {}
    open_docs = {}

    for csv_row, pdf_file, chart_page, need_ticker, need_date in cases:
        pdf_path = os.path.join(DATA_DIR, pdf_file)
        pdf_short = pdf_file[:3]
        if pdf_file not in open_docs:
            open_docs[pdf_file] = fitz.open(pdf_path)
        doc = open_docs[pdf_file]
        chart_idx = chart_page - 1
        date_idx  = chart_idx + 1

        print(f"Row {csv_row} | {pdf_short} p{chart_page} | "
              f"need_ticker={need_ticker} need_date={need_date}")

        ticker = rows[csv_row]["Ticker"]
        date   = rows[csv_row]["Datum"]

        # Render full-page images (save for inspection)
        for idx, label in [(chart_idx, "chart"), (date_idx, "date")]:
            for zoom in (2.0, 3.5):
                img = render_page(doc, idx, zoom=zoom)
                fname = f"{pdf_short}_p{chart_page:04d}_{label}_z{zoom:.0f}x.png"
                img.save(os.path.join(REVIEW_DIR, fname))

        if need_ticker:
            print(f"  Trying ticker on chart page (p{chart_page}):")
            img_chart = render_page(doc, chart_idx, zoom=3.5)
            t = try_ticker_aggressive(reader, img_chart)
            if t:
                ticker = t
                print(f"  → Ticker: {ticker}")
            else:
                print(f"  → No ticker found. Try manual: {REVIEW_DIR}\\{pdf_short}_p{chart_page:04d}_chart_z4x.png")

            # Also check all pages around it for any text
            for offset in (-3, -2, -1, 0, 1, 2, 3):
                idx2 = chart_idx + offset
                if 0 <= idx2 < len(doc):
                    txt = doc[idx2].get_text("text").strip()
                    if txt and txt != "Not available in esignal" and "Data not available" not in txt:
                        print(f"  Native text p{chart_page+offset}: {repr(txt[:120])}")

        if need_date:
            print(f"  Trying date on date page (p{chart_page+1}):")
            img_date = render_page(doc, date_idx, zoom=3.5)
            d = try_date_aggressive(reader, img_date)
            if d:
                date = d
                print(f"  → Date: {date}")
            else:
                # Also try the chart page itself for date
                img_chart = render_page(doc, chart_idx, zoom=3.5)
                d = try_date_aggressive(reader, img_chart)
                if d:
                    date = d
                    print(f"  → Date (from chart page): {date}")
                else:
                    print(f"  → No date found.")

        results[csv_row] = (ticker, date)
        print(f"  RESULT: ticker={ticker!r} date={date!r}\n")

    for doc in open_docs.values():
        doc.close()

    # Update CSV
    changed = 0
    for csv_row, (ticker, date) in results.items():
        if ticker and not rows[csv_row]["Ticker"]:
            rows[csv_row]["Ticker"] = ticker
            changed += 1
        if date and not rows[csv_row]["Datum"]:
            rows[csv_row]["Datum"] = date
            changed += 1

    with open(INPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Datum", "Ticker"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated {changed} fields. CSV saved.")
    print("\nFinal still-missing:")
    for i, r in enumerate(rows):
        if not r["Datum"] or not r["Ticker"]:
            print(f"  row {i:>4}: {r['Datum'] or '?':12} {r['Ticker'] or '?'}")


if __name__ == "__main__":
    main()
