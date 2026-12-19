from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PDF_PATH = DATA_DIR / "source.pdf"
CHROMA_DIR = DATA_DIR / "chroma"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

PDF_URL = (
    "https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/"
    "main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf"
)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
MAX_PDF_BYTES = 50 * 1024 * 1024
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
