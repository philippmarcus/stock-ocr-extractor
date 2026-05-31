import os, re, csv
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz

DATA_DIR = r"e:\dev\stock-ocr-extractor\data"

# Cases: (csv_row, pdf_file, chart_page_1indexed)
cases = [
    (352, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  53),
    (380, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 137),
    (576, "002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf", 725),
    (769, "003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf",362),
    (833, "003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf",554),
]

open_docs = {}

for csv_row, pdf_file, chart_page in cases:
    pdf_short = pdf_file[:3]
    if pdf_file not in open_docs:
        open_docs[pdf_file] = fitz.open(os.path.join(DATA_DIR, pdf_file))
    doc = open_docs[pdf_file]

    chart_idx = chart_page - 1  # 0-indexed
    print(f"\nRow {csv_row} | {pdf_short} chart_page={chart_page}")

    # Check chart page, annotation page, text page, AND a few neighbours
    for offset in range(-3, 5):
        idx = chart_idx + offset
        if 0 <= idx < len(doc):
            txt = doc[idx].get_text("text").strip()
            page_1 = idx + 1
            if txt:
                print(f"  page {page_1:4d} (offset {offset:+d}): {repr(txt[:200])}")

for doc in open_docs.values():
    doc.close()
