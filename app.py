"""Streamlit UI.  Run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

import rag

st.set_page_config(page_title="Study Assistant", page_icon="📚")
st.title("Personal Study Assistant")
Path(rag.PDF_DIR).mkdir(exist_ok=True)

with st.sidebar:
    st.header("Your notes")
    size = st.selectbox("Chunk size (characters)", rag.CHUNK_SIZES, index=1)
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process files") and files:
        with st.spinner("Reading and indexing..."):
            for f in files:
                path = Path(rag.PDF_DIR) / f.name
                path.write_bytes(f.getbuffer())
                st.success(f"{f.name}: {rag.ingest_pdf(path, size)} chunks")

    if st.button("Clear index"):
        rag.clear(size)
        st.info("Index cleared.")

    st.caption(f"Chunks stored for size {size}: {rag.count(size)}")
    st.caption("If you change the chunk size, click 'Process files' again.")


def show_sources(sources):
    if sources:
        st.caption("Sources: " + ", ".join(f"{s['source']} (p.{s['page']})" for s in sources))


if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"))

question = st.chat_input("Ask a question about your notes")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if rag.count(size) == 0:
            result = {"answer": "Please upload and process a PDF first.", "sources": []}
        else:
            try:
                with st.spinner("Thinking..."):
                    result = rag.ask(question, size)
            except Exception as e:
                result = {"answer": f"Error: {e}", "sources": []}
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.history.append(
        {"role": "assistant", "content": result["answer"], "sources": result["sources"]})