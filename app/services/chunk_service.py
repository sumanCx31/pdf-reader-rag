
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(extracted_pages):

    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    # Process each extracted page
    for page_data in extracted_pages:

        page_number = page_data["page"]
        page_text = page_data["text"]

        # Split page text
        chunks = text_splitter.split_text(page_text)

        # Store chunks with metadata
        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "chunk_id": len(all_chunks),
                "page": page_number,
                "text": chunk
            })

    return all_chunks
