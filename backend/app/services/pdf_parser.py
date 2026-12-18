import pdfplumber


def extract_pdf_text(path: str, max_pages: int = 50) -> str:
    parts = []
    with pdfplumber.open(path) as pdf:
        pages = pdf.pages
        if len(pages) > max_pages:
            raise ValueError(f"PDF 页数 {len(pages)} 超过上限 {max_pages}")
        for page in pages:
            text = page.extract_text() or ""
            parts.append(text)
    return "\n".join(parts).strip()
