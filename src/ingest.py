import json
import shutil
import requests
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from src.config import (
    PDF_URL, PDF_PATH, DATA_DIR, CHROMA_DIR, CHUNKS_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, MAX_PDF_BYTES, EMBEDDING_MODEL,
)


def download_reference_pdf():
    """Download the configured PDF with timeout, type and size checks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(PDF_URL, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            content_length = int(response.headers.get("Content-Length", "0") or 0)
            if content_length > MAX_PDF_BYTES:
                raise ValueError("Reference PDF exceeds the 50 MB limit.")
            total = 0
            first_chunk = True
            with PDF_PATH.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    if first_chunk:
                        if not chunk.startswith(b"%PDF-"):
                            raise ValueError("Downloaded content is not a PDF.")
                        first_chunk = False
                    total += len(chunk)
                    if total > MAX_PDF_BYTES:
                        raise ValueError("Reference PDF exceeds the 50 MB limit.")
                    output.write(chunk)
            if first_chunk or not PDF_PATH.exists() or PDF_PATH.stat().st_size == 0:
                raise ValueError("Downloaded PDF is empty.")
        return PDF_PATH
    except requests.RequestException as exc:
        raise RuntimeError(f"PDF download failed: {exc}") from exc


def load_pdf_documents(pdf_path):
    """Extract text page-by-page and retain page numbers."""
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            raise ValueError("The PDF is encrypted.")
        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                documents.append(Document(
                    page_content=page_text,
                    metadata={"source": pdf_path.name, "page": page_number},
                ))
        if not documents:
            raise ValueError("No extractable text found in the PDF.")
        return documents
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise RuntimeError(f"PDF extraction failed: {exc}") from exc


def split_documents(documents):
    """Fixed-size chunks: 1000 characters with 200 characters overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Chunking produced no documents.")
    return chunks


def save_chunks(chunks):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        for doc in chunks:
            file.write(json.dumps({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }, ensure_ascii=False) + "\n")


def build_vector_store(chunks):
    """Create persistent Chroma embeddings; replace the previous index."""
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="telangana_summit_report",
    )


def run_ingestion():
    pdf_path = download_reference_pdf()
    pages = load_pdf_documents(pdf_path)
    chunks = split_documents(pages)
    save_chunks(chunks)
    build_vector_store(chunks)
    return {
        "pdf": pdf_path.name,
        "pages_with_text": len(pages),
        "chunks_created": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


if __name__ == "__main__":
    print(run_ingestion())
