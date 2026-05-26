import os
import re
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

st.set_page_config(
    page_title="PDF RAG Demo",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #f8fafc;
    }
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
    }
    .metric-box {
        background: #111827;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .chunk-box {
        border-left: 4px solid #38bdf8;
        padding: 1rem;
        margin-bottom: 1rem;
        background: #0f172a;
        border-radius: 12px;
    }
    .score-pill {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        background: #0f766e;
        color: #ccfbf1;
        font-size: 0.85rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("📄 PDF RAG Demo")
st.caption("Upload a PDF, search it with RAG, and inspect the exact chunks that matched your question.")


@st.cache_data(show_spinner=False)
def extract_pdf_text(uploaded_file) -> tuple[list[str], list[int]]:
    reader = PdfReader(uploaded_file)
    page_texts = []
    page_numbers = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_texts.append(text)
        page_numbers.append(page_num)
    return page_texts, page_numbers


@st.cache_data(show_spinner=False)
def build_chunks(page_texts: list[str], page_numbers: list[int]) -> tuple[list[str], list[dict]]:
    chunks = []
    chunk_meta = []

    for page_text, page_num in zip(page_texts, page_numbers):
        text = re.sub(r"\s+", " ", page_text).strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > 800:
                if current:
                    chunks.append(current.strip())
                    chunk_meta.append({"page": page_num, "text": current.strip()})
                current = para
            else:
                current = (current + " " + para).strip() if current else para

        if current:
            chunks.append(current.strip())
            chunk_meta.append({"page": page_num, "text": current.strip()})

    return chunks, chunk_meta


@st.cache_data(show_spinner=False)
def build_index(chunks: list[str]):
    vectorizer = TfidfVectorizer(stop_words="english")
    embeddings = vectorizer.fit_transform(chunks)
    return vectorizer, embeddings


@st.cache_data(show_spinner=False)
def search_chunks(query: str, _vectorizer, _embeddings, chunks: list[str], top_k: int = 5):
    query_vec = _vectorizer.transform([query])
    sims = cosine_similarity(query_vec, _embeddings).flatten()
    top_indices = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(sims[idx])
        if score <= 0:
            continue
        results.append({"index": int(idx), "score": score, "text": chunks[idx]})

    return results


with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document that you want to search using RAG.",
    )
    st.markdown("---")
    st.write("**How it works**")
    st.write(
        "1. Upload a PDF.\n"
        "2. Ask a question about the document.\n"
        "3. The app retrieves the best matching chunks and shows them.")


if uploaded_file is None:
    st.info("Upload a PDF from the sidebar to get started.")
    st.markdown(
        """
        <div class="metric-box">
            <h3>What this demo does</h3>
            <ul>
                <li>Extracts text from your PDF</li>
                <li>Splits it into search chunks</li>
                <li>Uses TF-IDF retrieval to find the most relevant chunks</li>
                <li>Shows the exact chunks that match your query</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


page_texts, page_numbers = extract_pdf_text(uploaded_file)
chunks, chunk_meta = build_chunks(page_texts, page_numbers)
vectorizer, embeddings = build_index(chunks)

st.success(f"Loaded {len(chunks)} chunks from {len(page_numbers)} page(s).")

col1, col2 = st.columns([2, 1])
with col1:
    query = st.text_input(
        "Ask a question about the PDF",
        placeholder="e.g. What are the key terms and conditions?",
        key="rag_query",
    )

with col2:
    top_k = st.slider("Number of chunks to show", 1, 10, 5)

if query.strip():
    results = search_chunks(query, vectorizer, embeddings, chunks, top_k=top_k)

    st.subheader("🔎 Relevant chunks")
    if not results:
        st.warning("No matching chunks found for that query.")
    else:
        for result in results:
            meta = chunk_meta[result["index"]]
            score_pct = round(result["score"] * 100, 2)
            st.markdown(
                f"""
                <div class="chunk-box">
                    <div style="display:flex; justify-content:space-between; gap:1rem; align-items:center; flex-wrap:wrap; margin-bottom:0.75rem;">
                        <span class="score-pill">Similarity: {score_pct}%</span>
                        <span style="color:#94a3b8; font-size:0.9rem;">Page {meta['page']}</span>
                    </div>
                    <p style="white-space: pre-wrap; color:#e2e8f0; margin:0;">{meta['text']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.info("Enter a question in the input box to search the document.")

st.markdown("---")
with st.expander("📚 Uploaded PDF Preview"):
    st.write(f"File name: {uploaded_file.name}")
    st.write(f"File size: {uploaded_file.size / 1024:.1f} KB")
