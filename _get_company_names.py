import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz, easyocr, numpy as np, re
from PIL import Image, ImageEnhance

DATA_DIR = r"e:\dev\stock-ocr-extractor\data"

# Ambiguous cases: (pdf_file, chart_page_1indexed, csv_row, current_ticker)
ambiguous = [
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 476, 493, "ILL"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 491, 498, "PL"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 755, 586, "OLL"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 140, 695, "OLL"),  # Wait, this is PDF3
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 764, 589, "X"),   # sanity check
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 230, 725, "CHAR"),  # 0l
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 251, 732, "ILL"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 530, 825, "SL"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 746, 897, "LII"),  # sanity check
]

# Fix PDF3 entry that was listed wrong above
ambiguous_fixed = [
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 476, 493, "ILL"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 491, 498, "PL"),
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 755, 586, "OLL"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 140, 695, "OLL"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 230, 725, "CHAR"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 251, 732, "ILL"),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 530, 825, "SL"),
]

reader = easyocr.Reader(["en"], gpu=False, verbose=False)
open_docs = {}

for pdf_file, chart_page, csv_row, cur in ambiguous_fixed:
    if pdf_file not in open_docs:
        open_docs[pdf_file] = fitz.open(os.path.join(DATA_DIR, pdf_file))
    doc = open_docs[pdf_file]
    chart_idx = chart_page - 1
    date_idx  = chart_idx + 1

    page = doc[date_idx]

    # Get full top section - wider strip to capture full company name line
    for zoom in (5.0,):
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = img.height, img.width

        # Top 15% - should include the title bar with company name
        region = img.crop((0, 0, w, int(h * 0.15)))
        region = ImageEnhance.Contrast(region).enhance(3.0)
        results = reader.readtext(np.array(region))
        all_texts = [r[1] for r in results if r[2] > 0.1]
        print(f"\nRow {csv_row:>4} | {pdf_file[:3]} p{chart_page} | current={cur!r}")
        print(f"  full title OCR: {all_texts}")

for doc in open_docs.values():
    doc.close()
