import os, re
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz
from PIL import Image, ImageEnhance
import numpy as np, easyocr
from datetime import datetime

DATA_DIR = r"e:\dev\stock-ocr-extractor\data"

cases = [
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  352,  53),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  380, 137),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  576, 725),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 769, 362),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 833, 554),
]

TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
NON_TICKER_WORDS = {
    "GET","ADR","ATR","RSI","EMA","SMA","MA","BB","MACD","OBV",
    "VOL","RSP","PE","EPS","INC","REV","NET","TL","DL",
    "RHIT","REIT","ETF","IPO","SPY","IWM","DYN","FOR","THE",
    "NOT","DATA","THIS","TIME","FRAME",
}

reader = easyocr.Reader(["en"], gpu=False, verbose=False)

open_docs = {}
for pdf_file, csv_row, chart_page in cases:
    if pdf_file not in open_docs:
        open_docs[pdf_file] = fitz.open(os.path.join(DATA_DIR, pdf_file))
    doc = open_docs[pdf_file]
    chart_idx = chart_page - 1
    date_idx  = chart_idx + 1

    print(f"\nRow {csv_row} | {pdf_file[:3]} p{chart_page}")

    # Check PDF annotations on chart and date pages
    for idx, label in [(chart_idx, "chart"), (date_idx, "date")]:
        page = doc[idx]
        annots = list(page.annots())
        if annots:
            print(f"  Annotations on {label} page:")
            for a in annots:
                print(f"    type={a.type[1]} content={repr(a.info.get('content',''))[:80]}")

        # Try xobject extraction (embedded images)   
        xrefs = page.get_images()
        print(f"  {label} page has {len(xrefs)} embedded images")
        
        # Get all text/words including dict format
        words = page.get_text("words")
        if words:
            print(f"  {label} page words: {[w[4] for w in words[:20]]}")

    # Try OCR on full annotation page with even higher zoom
    print(f"  Trying OCR on annotation page p{chart_page+1} at very high zoom:")
    for zoom in (4.0, 5.0):
        page = doc[date_idx]
        mat  = fitz.Matrix(zoom, zoom)
        pix  = page.get_pixmap(matrix=mat)
        img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = img.height, img.width
        # Top 20% (ticker area on annotation page)
        region = img.crop((0, 0, w//2, int(h*0.2)))
        region = ImageEnhance.Contrast(region).enhance(3.0)
        results = reader.readtext(np.array(region))
        for _, text, conf in results:
            t = text.strip().upper()
            if TICKER_RE.match(t) and t not in NON_TICKER_WORDS:
                print(f"    zoom={zoom} - ticker candidate: {t!r} conf={conf:.2f}")
        # All text for visibility
        all_texts = [r[1] for r in results if r[2] > 0.1]
        if all_texts:
            print(f"    zoom={zoom} top-20% text: {all_texts[:8]}")

for doc in open_docs.values():
    doc.close()
