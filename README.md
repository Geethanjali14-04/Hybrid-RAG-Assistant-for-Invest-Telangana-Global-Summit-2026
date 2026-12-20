# Invest Telangana Global Summit 2026 — Hybrid RAG

A modular RAG application using LangChain, Gemini, ChromaDB, BM25 and Streamlit.

## 1. Features

- PDF ingestion from the specified GitHub repository.
- Fixed chunking: 1000 characters, 200-character overlap.
- Persistent Chroma vector database.
- BM25 keyword retrieval and dense semantic retrieval.
- Reciprocal Rank Fusion (RRF) to combine ranked results.
- Gemini answer generation grounded in retrieved chunks.
- Streamlit chat UI with source page references.
- Environment-based API key and bounded PDF download.

## 2. Project structure

```text
telangana_hybrid_rag/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── retriever.py
│   └── rag.py
└── data/
    └── source.pdf
```

The `chunks.jsonl` and `chroma/` directory are generated during ingestion.

## 3. Windows PowerShell setup

Run these commands inside the project folder:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Create your environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Add your Google AI Studio API key and model settings:

```text
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Never upload `.env` or share your actual API key.

## 4. Run the project

### Step 1 — Run ingestion

```powershell
python -m src.ingest
```

This downloads the reference PDF, extracts text page-by-page, splits it into fixed chunks, saves the chunks and creates the Chroma vector index.

### Step 2 — Start Streamlit

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually http://localhost:8501.

Alternatively, use the sidebar button to build or rebuild the knowledge base.

## 5. Hybrid retrieval

1. BM25 retrieves keyword-relevant chunks.
2. Chroma retrieves semantically similar chunks using Gemini embeddings.
3. Reciprocal Rank Fusion combines both result lists:

   `RRF score = Σ 1 / (60 + rank)`

4. The top five chunks are supplied to Gemini as context.
5. The UI displays the retrieved source pages.

## 6. Example questions

- What are the major sectors highlighted in the summit report?
- Explain Telangana's CURE, PURE and RARE framework.
- What investment opportunities are described for life sciences?
- What is the role of Bharat Future City?
- Which summit sessions discuss AI and semiconductors?

## 7. Evaluation criteria mapping

| Criterion | Implementation |
|---|---|
| Task completeness | PDF ingestion, fixed chunking, hybrid retrieval, Streamlit Q&A |
| Secure coding | API key in environment, fixed PDF URL, size limit, timeouts |
| Code modularity | Separate config, ingestion, retrieval, RAG and UI modules |
| Error handling | Download, parsing, index and model failures handled |
| LangChain API | Document, text splitter, Chroma, retriever invoke, prompt chain |

## 8. Notes

- Initial ingestion needs internet access and a valid Google API key.
- The PDF is fetched from the repository's `main` branch at runtime.
- The baseline uses text extraction; scanned PDFs would need OCR.
- Check model availability for your Google AI Studio account if a model name has changed.

## 9. Self Attention Review & Future Improvements

### Review Feedback

The project received positive feedback for its hybrid retrieval architecture, combining BM25 keyword search with dense vector embeddings. Reciprocal Rank Fusion (RRF) improves retrieval by combining keyword-based and semantic search results.

### Areas for Improvement

- **Error Handling:** Implement more granular exception handling and proper logging for PDF downloads, document processing and text splitting.
- **Configuration Management:** Move hardcoded parameters such as maximum PDF size, chunk size and chunk overlap into environment variables or a separate configuration file.
- **Performance Optimization:** Experiment with retrieval weighting and ranking parameters to improve the balance between keyword-based and semantic retrieval.
- **Documentation:** Add detailed docstrings to functions and classes to improve code readability and maintainability.

### Future Scope

- Improve error handling and application logging.
- Make configuration parameters more flexible.
- Experiment with hybrid retrieval weighting and ranking strategies.
- Add function and class docstrings.
- Evaluate retrieval accuracy and response performance.

### Conclusion

The project demonstrates a hybrid question-answering system using BM25, dense vector embeddings and Reciprocal Rank Fusion. The review highlights opportunities to improve maintainability, configuration flexibility, error handling and retrieval performance.
The Telangana Global Summit 2026 Hybrid RAG application successfully combines keyword-based and semantic retrieval to generate context-aware answers from PDF documents with source page references. The project provides a strong foundation for further improvements in accuracy, scalability, and performance.
