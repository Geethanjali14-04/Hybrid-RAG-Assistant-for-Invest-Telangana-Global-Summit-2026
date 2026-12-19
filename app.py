import os
import streamlit as st
from dotenv import load_dotenv

from src.ingest import run_ingestion
from src.rag import RAGPipeline
from src.config import PDF_PATH, CHUNKS_PATH, CHROMA_DIR

load_dotenv()
st.set_page_config(page_title="Telangana Summit RAG", page_icon="📘", layout="wide")
st.title("📘 Invest Telangana Global Summit 2026")
st.caption("Ask questions about the summit report using Hybrid RAG.")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to .env and restart Streamlit.")
    st.stop()

with st.sidebar:
    st.header("Knowledge Base")
    st.write("Reference: Invest Telangana Global Summit 2026 Report.pdf")
    st.write("Chunking: 1000 characters / 200 overlap")
    st.write("Retrieval: BM25 + Vector Search + RRF")
    if st.button("Build / Rebuild knowledge base", use_container_width=True):
        with st.spinner("Downloading and indexing the report..."):
            try:
                result = run_ingestion()
                st.cache_resource.clear()
                st.success(
                    f"Indexed {result['pages_with_text']} pages into "
                    f"{result['chunks_created']} chunks."
                )
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
    ready = PDF_PATH.exists() and CHUNKS_PATH.exists() and CHROMA_DIR.exists()
    st.caption("Status: " + ("Ready" if ready else "Not indexed"))

if not (CHUNKS_PATH.exists() and CHROMA_DIR.exists()):
    st.info("Click **Build / Rebuild knowledge base** in the sidebar to begin.")
    st.stop()


@st.cache_resource(show_spinner="Loading retrieval and language models...")
def get_pipeline():
    return RAGPipeline()


try:
    rag = get_pipeline()
except Exception as exc:
    st.error(f"Could not initialize RAG: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved source pages"):
                for source in message["sources"]:
                    st.markdown(f"**{source['source']} — Page {source['page']}**")
                    st.caption(source["preview"])

question = st.chat_input("Ask about sectors, investments, policies or sessions...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                result = rag.ask(question)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Retrieved source pages", expanded=True):
                        for source in result["sources"]:
                            st.markdown(f"**{source['source']} — Page {source['page']}**")
                            st.caption(source["preview"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                message = f"Sorry, the question could not be processed: {exc}"
                st.error(message)
                st.session_state.messages.append({
                    "role": "assistant", "content": message
                })

if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()
