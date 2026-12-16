"""Page images for the app's page chips.

Rendered from the PDF (pypdfium2) and cached as JPEG in page_images/. For the cloud the images are
rendered once by build_cloud.py and committed, so the cloud app needs neither the PDFs nor pypdfium2.
"""
from docs_config import CORPUS, DOCS_BY_ID, ROOT

IMG_DIR = ROOT / "page_images"


def page_png(doc_id, pdf_page, scale=1.4):
    IMG_DIR.mkdir(exist_ok=True)
    path = IMG_DIR / f"{doc_id}_p{pdf_page}.jpg"
    if not path.exists():
        import pypdfium2 as pdfium                  # only needed when the image is not cached yet
        pdf = pdfium.PdfDocument(CORPUS / DOCS_BY_ID[doc_id]["file"])
        try:
            img = pdf[pdf_page - 1].render(scale=scale).to_pil().convert("RGB")   # pdfium pages are 0-based
            img.save(path, quality=72, optimize=True)
        finally:
            pdf.close()
    return path


if __name__ == "__main__":
    # Check: render the TCW 2000 troubleshooting page.
    p = page_png("tcw2000_manual", 17)
    print(p, f"{p.stat().st_size // 1024} KB")
