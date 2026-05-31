import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import fitz, easyocr, numpy as np
from PIL import Image, ImageEnhance

DATA_DIR = r"e:\dev\stock-ocr-extractor\data"

cases = [
    ("002_Breakouts_Qullamaggie_Style_Dataset_Part_II.pdf",  725),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 362),
    ("003_Breakouts_Qullamaggie_Style_Dataset_Part_III.pdf", 554),
]

reader = easyocr.Reader(["en"], gpu=False, verbose=False)

for pdf_file, chart_page in cases:
    doc = fitz.open(os.path.join(DATA_DIR, pdf_file))
    chart_idx = chart_page - 1
    pdf_short = pdf_file[:3]

    print(f"\n{pdf_short} p{chart_page}")
    # Check the text page (N+2), N+3 (start of next entry chart), N-1 (previous text page)
    for offset in (-1, 2, 3):
        idx = chart_idx + offset
        if 0 <= idx < len(doc):
            page = doc[idx]
            # Native text
            txt = page.get_text("text").strip()
            n_images = len(page.get_images())
            print(f"  page {idx+1} (offset {offset:+d}): native_text={repr(txt[:80])!r:60} images={n_images}")

            # OCR if there are images or no native text
            if n_images > 0 or not txt:
                for zoom in (3.0,):
                    mat = fitz.Matrix(zoom, zoom)
                    pix = page.get_pixmap(matrix=mat)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    h, w = img.height, img.width
                    # Top 30% for ticker
                    top_region = ImageEnhance.Contrast(img.crop((0,0,w//2,int(h*0.3)))).enhance(2.5)
                    results = reader.readtext(np.array(top_region))
                    ocr_text = [r[1] for r in results if r[2] > 0.3]
                    if ocr_text:
                        print(f"    OCR top-30%: {ocr_text[:10]}")
    doc.close()
