#!/usr/bin/env python3
"""
Comprehensive re-verification of all repaired tickers via annotation page title bar.
The TC2000 annotation page shows "Chart: TICKER, timeframe" in the title bar,
which is the authoritative source of the ticker.
"""
import os, re, csv, json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz, easyocr, numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter

DATA_DIR   = r"e:\dev\stock-ocr-extractor\data"
INPUT_CSV  = os.path.join(DATA_DIR, "breakouts.csv")
REVIEW_DIR = os.path.join(DATA_DIR, "review")

PDFS = [
    ("001_Breakouts_Qullamaggie_Style_Dataset_Part_I.pdf",   6, 336),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  5, 314),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 5, 313),
]

# All rows fixed by repair script (had empty Ticker in original run)
REPAIRED_ROWS = [
    23, 25, 49, 69, 98, 109, 115, 127, 132, 139, 151, 152, 160, 201, 203,
    210, 214, 240, 319,  # PDF1
    358, 367, 378, 382, 403, 405, 412, 424, 425, 466, 474, 476, 493, 498,
    499, 515, 542, 549, 554, 560, 564, 581, 584, 586, 587, 589, 595, 604,
    616, 628, 634, 646,  # PDF2
    661, 675, 676, 685, 695, 721, 725, 726, 732, 747, 757, 779, 806, 822,
    825, 828, 830, 844, 847, 875, 884, 897, 920, 932, 938, 940,  # PDF3
    # Also the ones found via annotation title bar
    352, 380,
]

NON_TICKER_WORDS = {
    "GET","FOR","THE","NOT","DATA","THIS","TIME","FRAME","ADR","ATR","RSI",
    "EMA","SMA","MA","BB","MACD","OBV","VOL","RSP","PE","EPS","INC","REV",
    "NET","TL","DL","RHIT","REIT","ETF","IPO","SPY","IWM","DYN","CHART","AND",
}

def build_row_map():
    """Return list of (pdf_filename, chart_idx_0based, date_idx_0based) per CSV row."""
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


def extract_ticker_from_title(reader, doc, date_idx, zoom=5.0):
    """
    Extract ticker from TC2000 annotation page title bar.
    Returns (ticker_str, confidence, full_texts_list)
    """
    page = doc[date_idx]
    mat  = fitz.Matrix(zoom, zoom)
    pix  = page.get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    h, w = img.height, img.width

    # Title bar is in the very top ~10% at this zoom
    region = img.crop((0, 0, w, int(h * 0.12)))
    enhanced = ImageEnhance.Contrast(region).enhance(3.0)
    arr = np.array(enhanced)
    results = reader.readtext(arr)

    all_texts = [r[1] for r in results if r[2] > 0.2]

    # Look for "Chart: TICKER" pattern (highest confidence)
    for text in all_texts:
        m = re.search(r'Chart[:\s]+([A-Z]{1,5})[,;\s]', text, re.IGNORECASE)
        if m:
            return m.group(1).upper(), 1.0, all_texts

    # Look for "TICKER; Full Company Name" pattern
    for text in all_texts:
        m = re.search(r'^([A-Z]{1,5})[;,]\s*[A-Z]', text)
        if m:
            t = m.group(1)
            if t not in NON_TICKER_WORDS:
                return t, 0.9, all_texts

    # Fall back to any standalone uppercase 1-5 char word near the start
    for text in all_texts[:5]:
        words = re.findall(r'[A-Z]{1,5}', text.upper())
        for w in words:
            if w not in NON_TICKER_WORDS and len(w) >= 2:
                return w, 0.5, all_texts

    return None, 0.0, all_texts


def main():
    print("Initialising EasyOCR…")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    print("Ready.\n")

    row_map = build_row_map()
    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    open_docs = {}
    corrections = []  # (row_idx, old_ticker, new_ticker, confidence, all_texts)
    ambiguous   = []  # rows where we still can't determine

    for row_idx in REPAIRED_ROWS:
        if row_idx >= len(row_map) or row_idx >= len(rows):
            continue
        filename, chart_idx, date_idx, page_1 = row_map[row_idx]
        current_ticker = rows[row_idx]["Ticker"]
        pdf_short = filename[:3]

        if filename not in open_docs:
            open_docs[filename] = fitz.open(os.path.join(DATA_DIR, filename))
        doc = open_docs[filename]

        ticker, conf, all_texts = extract_ticker_from_title(reader, doc, date_idx)

        if ticker and ticker != current_ticker:
            status = f"CHANGE: {current_ticker!r:8} -> {ticker!r} (conf={conf:.1f})"
        elif ticker == current_ticker:
            status = f"OK: {current_ticker!r}"
        else:
            status = f"UNKNOWN (current={current_ticker!r})"

        print(f"  Row {row_idx:>4} | {pdf_short} p{page_1:<5} | {status}")
        if ticker != current_ticker or conf < 0.9:
            print(f"    texts: {all_texts[:6]}")

        if ticker and conf >= 0.5 and ticker != current_ticker:
            corrections.append((row_idx, current_ticker, ticker, conf, all_texts))
        elif not ticker or conf < 0.5:
            ambiguous.append((row_idx, filename, chart_idx, date_idx, page_1,
                               current_ticker, all_texts))

    for doc in open_docs.values():
        doc.close()

    print(f"\n{'='*60}")
    print(f"Corrections to apply: {len(corrections)}")
    for row_idx, old, new, conf, _ in corrections:
        print(f"  Row {row_idx:>4}: {old!r:8} -> {new!r} (conf={conf:.1f})")

    print(f"\nAmbiguous (need manual review): {len(ambiguous)}")
    for item in ambiguous:
        row_idx, _, _, _, page_1, cur, texts = item
        print(f"  Row {row_idx:>4} p{page_1}: current={cur!r} texts={texts[:4]}")

    # Apply corrections
    for row_idx, old, new, conf, _ in corrections:
        rows[row_idx]["Ticker"] = new

    with open(INPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Datum", "Ticker"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nApplied {len(corrections)} corrections. CSV saved.")

    # Save ambiguous manifest
    manifest_path = os.path.join(DATA_DIR, "ambiguous_tickers.json")
    manifest = []
    for row_idx, filename, chart_idx, date_idx, page_1, cur, texts in ambiguous:
        manifest.append({
            "csv_row": row_idx,
            "pdf": filename,
            "chart_page": page_1,
            "current_ticker": cur,
            "ocr_texts": texts,
        })
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Ambiguous manifest -> {manifest_path}")

    # Final summary
    still_missing = [(i, r) for i, r in enumerate(rows)
                     if not r["Datum"] or not r["Ticker"]]
    print(f"\nFinal still-missing: {len(still_missing)}")
    for i, r in still_missing:
        print(f"  row {i:>4}: {r['Datum'] or '?':12} {r['Ticker'] or '?'}")


if __name__ == "__main__":
    main()
