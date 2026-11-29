
import fitz
from pathlib import Path


MAX_PAGES = 50


def extract_pdf_text(file_path: str):

    pdf_path = Path(file_path)

    # Check whether file exists
    if not pdf_path.exists():
        raise FileNotFoundError("PDF file not found")

    extracted_pages = []

    # Open PDF
    with fitz.open(pdf_path) as document:

        # Validate page count
        total_pages = len(document)

        if total_pages == 0:
            raise ValueError("PDF contains no pages")

        if total_pages > MAX_PAGES:
            raise ValueError(
                f"PDF cannot contain more than {MAX_PAGES} pages"
            )

        # Extract text from each page
        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text").strip()

            if text:
                extracted_pages.append({
                    "page": page_number,
                    "text": text
                })

    # Check if PDF contains extractable text
    if not extracted_pages:
        raise ValueError(
            "No extractable text found in this PDF. "
            "It may be a scanned document."
        )

    return {
        "total_pages": total_pages,
        "extracted_pages": extracted_pages
    }
