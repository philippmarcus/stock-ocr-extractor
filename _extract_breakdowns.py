"""
Extract ticker + date from Breakdowns_Dataset.pdf.

Structure (starting page 3):
  - Odd pages (3, 5, 7, ...): 30-min chart image
      * Top-left:    "Chart: <TICKER>, 30 ..."  or ticker standalone
      * Bottom-mid:  "HH:MM DD/MM/YYYY"
  - Even pages (4, 6, 8, ...): daily stats page (skipped)
"""
import os, re
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import fitz
import numpy as np
from PIL import Image, ImageEnhance
import easyocr
import csv

PDF_PATH = r"e:\dev\stock-ocr-extractor\data\Breakdowns_Dataset.pdf"
OUT_PATH = r"e:\dev\stock-ocr-extractor\data\breakdowns.csv"
PDF_NAME = "Breakdowns_Dataset.pdf"

# Regex patterns
re_chart_ticker = re.compile(r"[Cc]hart[:\s]+([A-Z0-9]{1,6})[,\s]", re.IGNORECASE)
re_standalone_ticker = re.compile(r"^([A-Z]{1,6})$")
re_date_dmy = re.compile(r"(\d{1,2})[/\-\.](\d{2})[/\-\.](\d{4})")   # DD/MM/YYYY
re_time_date = re.compile(r"\d{1,2}[:\.,]\d{2}\s+(\d{1,2})[/\-\.](\d{2})[/\-\.](\d{4})")


def parse_date(texts: list[str]) -> str | None:
    """Try to parse a date from OCR text lines. Returns YYYY-MM-DD or None."""
    combined = " ".join(texts)
    # "HH:MM DD/MM/YYYY"
    m = re_time_date.search(combined)
    if m:
        d, mo, y = m.group(1).zfill(2), m.group(2).zfill(2), m.group(3)
        return f"{y}-{mo}-{d}"
    # plain DD/MM/YYYY
    m = re_date_dmy.search(combined)
    if m:
        d, mo, y = m.group(1).zfill(2), m.group(2).zfill(2), m.group(3)
        return f"{y}-{mo}-{d}"
    return None


def parse_ticker(texts: list[str]) -> str | None:
    """Try to parse a ticker from OCR text lines."""
    combined = " ".join(texts)
    # "Chart: AMN, 30" pattern
    m = re_chart_ticker.search(combined)
    if m:
        return m.group(1).upper()
    # look for a standalone all-caps token 1-6 chars
    for tok in combined.split():
        tok_clean = re.sub(r"[^A-Z0-9]", "", tok.upper())
        if re_standalone_ticker.match(tok_clean) and len(tok_clean) >= 1:
            # skip common false positives
            if tok_clean not in {"GET", "SET", "USE", "FOR", "THE", "AND", "OR", "IV",
                                  "OCR", "ADR", "LTD", "INC", "CO", "A", "I"}:
                return tok_clean
    return None


def ocr_page(reader: easyocr.Reader, page: fitz.Page, zoom: float = 2.5) -> dict:
    """OCR key regions of a chart page. Returns dict with 'ticker' and 'date'."""
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    h, w = img.height, img.width

    # Top-left: ticker region (25% width, 20% height)
    tl_crop = img.crop((0, 0, int(w * 0.35), int(h * 0.18)))
    tl_enh = ImageEnhance.Contrast(tl_crop).enhance(2.5)

    # Bottom-middle: date region (middle 50% width, bottom 12%)
    bm_crop = img.crop((int(w * 0.25), int(h * 0.87), int(w * 0.75), h))
    bm_enh = ImageEnhance.Contrast(bm_crop).enhance(2.5)

    tl_res = reader.readtext(np.array(tl_enh), detail=1)
    bm_res = reader.readtext(np.array(bm_enh), detail=1)

    tl_texts = [r[1] for r in tl_res if r[2] > 0.2]
    bm_texts = [r[1] for r in bm_res if r[2] > 0.2]

    ticker = parse_ticker(tl_texts)
    date = parse_date(bm_texts)

    # If date not found in bottom-mid, try wider bottom strip
    if date is None:
        bm2_crop = img.crop((0, int(h * 0.85), w, h))
        bm2_res = reader.readtext(np.array(bm2_crop), detail=1)
        bm2_texts = [r[1] for r in bm2_res if r[2] > 0.2]
        date = parse_date(bm2_texts)

    return {"ticker": ticker, "date": date, "tl_raw": tl_texts, "bm_raw": bm_texts}


def main():
    doc = fitz.open(PDF_PATH)
    total_pages = len(doc)
    print(f"PDF has {total_pages} pages")

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    rows = []
    failed = []

    # Chart pages: 3, 5, 7, 9, ... (0-indexed: 2, 4, 6, 8, ...)
    chart_page_indices = list(range(2, total_pages, 2))
    print(f"Processing {len(chart_page_indices)} chart pages...")

    for count, idx in enumerate(chart_page_indices, 1):
        page = doc[idx]
        pdf_page = idx + 1  # 1-based

        result = ocr_page(reader, page)
        ticker = result["ticker"]
        date = result["date"]

        if ticker and date:
            rows.append({
                "Datum": date,
                "Ticker": ticker,
                "source_file": PDF_NAME,
                "pdf_page": pdf_page,
                "rocp3": "",
                "rocp5": "",
                "rocp10": "",
            })
        else:
            failed.append((pdf_page, result))

        if count % 50 == 0:
            print(f"  {count}/{len(chart_page_indices)} done, {len(rows)} extracted, {len(failed)} failed")

    doc.close()

    print(f"\nExtracted: {len(rows)}, Failed: {len(failed)}")
    if failed:
        print("Failed pages:")
        for pg, r in failed[:20]:
            print(f"  p{pg}: ticker={r['ticker']}, date={r['date']}, TL={r['tl_raw'][:4]}, BM={r['bm_raw'][:4]}")

    # Sort by date
    rows.sort(key=lambda r: r["Datum"])

    # Write CSV
    fieldnames = ["Datum", "Ticker", "source_file", "pdf_page", "rocp3", "rocp5", "rocp10"]
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
