import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz, easyocr, numpy as np, re
from PIL import Image, ImageEnhance

DATA_DIR = r"e:\dev\stock-ocr-extractor\data"

# Check a sample of CHAR-labeled entries via their annotation pages
# Also check other suspicious low-confidence tickers
# Format: (pdf_file, chart_page_1indexed, csv_row, current_ticker)
to_verify = [
    # CHAR entries
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  395, 466, "CHAR"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  419, 474, "CHAR"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  476, 493, "CHAR"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  755, 586, "CHAR"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  809, 604, "IN"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 140, 695, "CHAR"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 230, 725, "CHAR"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 560, 835, "CHAR"),
    # Other possibly incorrect OCR
    ("001_Breakouts_Qullamaggie_Style_Dataset_Part_I.pdf",   75,   25, "W"),
    ("001_Breakouts_Qullamaggie_Style_Dataset_Part_I.pdf",   153,  49, "SM"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  53,  352, "SPCE"),  # sanity check
]

reader = easyocr.Reader(["en"], gpu=False, verbose=False)
open_docs = {}

for pdf_file, chart_page, csv_row, current_ticker in to_verify:
    if pdf_file not in open_docs:
        open_docs[pdf_file] = fitz.open(os.path.join(DATA_DIR, pdf_file))
    doc = open_docs[pdf_file]
    chart_idx = chart_page - 1
    date_idx  = chart_idx + 1

    # OCR annotation page (date page) title bar at high zoom
    zoom = 4.0
    mat  = fitz.Matrix(zoom, zoom)
    pix  = doc[date_idx].get_pixmap(matrix=mat)
    img  = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    h, w = img.height, img.width
    top_region = ImageEnhance.Contrast(img.crop((0, 0, w, int(h * 0.12)))).enhance(2.5)
    results = reader.readtext(np.array(top_region))
    top_texts = [r[1] for r in results if r[2] > 0.3]
    
    # Look for ticker in title bar (format: "Chart: XXXX," or "XXXXX, Full Name,")
    title_ticker = None
    for text in top_texts:
        # Match "Chart: TICKER," or "TICKER, Company Name,"
        m = re.search(r'Chart:\s*([A-Z]{1,5})[,;\s]', text)
        if m:
            title_ticker = m.group(1)
            break
        m = re.search(r'^([A-Z]{1,5})[,;\s]', text)
        if m and m.group(1) not in {"GET","FOR","THE","NOT","ADR","ATR"}:
            title_ticker = m.group(1)

    match = "OK" if title_ticker == current_ticker else (f"MISMATCH: was {current_ticker!r}, found {title_ticker!r}" if title_ticker else f"NOT FOUND (current={current_ticker!r})")
    print(f"Row {csv_row:>4} | {pdf_file[:3]} p{chart_page} | {match}")
    if title_ticker != current_ticker:
        print(f"  Title texts: {top_texts[:5]}")

for doc in open_docs.values():
    doc.close()
