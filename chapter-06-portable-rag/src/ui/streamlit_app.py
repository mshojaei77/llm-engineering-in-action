from __future__ import annotations

import os

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="PortableRAG", layout="wide")
st.title("PortableRAG")

with st.sidebar:
    st.subheader("Documents")
    uploads = st.file_uploader(
        "Upload Markdown, TXT, HTML, or PDF",
        type=["md", "markdown", "txt", "html", "htm", "pdf"],
        accept_multiple_files=True,
    )
    if st.button("Ingest", type="primary", disabled=not uploads):
        for upload in uploads or []:
            response = requests.post(
                f"{API_URL}/ingest",
                files={"file": (upload.name, upload.getvalue())},
                timeout=120,
            )
            if response.ok:
                st.success(f"Ingested {upload.name}")
            else:
                st.error(response.text)

    if st.button("Refresh documents"):
        st.session_state["documents"] = requests.get(f"{API_URL}/documents", timeout=30).json()

    for doc_id in st.session_state.get("documents", {}).get("documents", []):
        st.caption(doc_id)

question = st.text_input("Question", placeholder="Can employees work remotely from another country?")
top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=5)

left, right = st.columns([2, 1])
with left:
    if st.button("Ask", type="primary", disabled=not question.strip()):
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question, "top_k": top_k},
            timeout=120,
        )
        if not response.ok:
            st.error(response.text)
        else:
            st.session_state["answer"] = response.json()

    result = st.session_state.get("answer")
    if result:
        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Sources")
        for source in result["sources"]:
            page = f", page {source['page']}" if source.get("page") else ""
            section = f", {source['section']}" if source.get("section") else ""
            st.markdown(f"**[{source['source_id']}]** {source['file']}{page}{section}")
            st.caption(source["quote"])

with right:
    st.subheader("Retrieved Evidence")
    result = st.session_state.get("answer")
    if result:
        for chunk in result["retrieved_chunks"]:
            label = f"{chunk['source']} | {chunk['chunk_id']}"
            with st.expander(label):
                st.caption(f"score: {chunk.get('score')}")
                st.write(chunk["text"])
