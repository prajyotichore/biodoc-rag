import io
from pathlib import Path

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

st.set_page_config(page_title="BioDoc RAG", page_icon="🧬", layout="wide")
st.title("🧬 BioDoc RAG")
st.write("Ask questions using only the documents you provide. Answers include retrieved passages and source citations.")

@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def read_upload(uploaded_file):
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    if suffix in {".txt", ".md"}:
        return uploaded_file.getvalue().decode("utf-8", errors="replace")
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Unsupported file type: {suffix}")

def chunk_text(text, chunk_words=120, overlap_words=25):
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks

def build_index(documents, model):
    passages = []
    for filename, text in documents:
        for i, chunk in enumerate(chunk_text(text)):
            if chunk.strip():
                passages.append({"source": filename, "chunk": i + 1, "text": chunk})
    if not passages:
        return [], None
    vectors = model.encode([p["text"] for p in passages], normalize_embeddings=True)
    return passages, np.asarray(vectors)

def retrieve(question, passages, vectors, model, top_k=3):
    q_vector = model.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q_vector
    order = np.argsort(scores)[::-1][:top_k]
    return [(passages[i], float(scores[i])) for i in order]

with st.sidebar:
    st.header("1. Add your documents")
    uploads = st.file_uploader(
        "Upload TXT, Markdown, or text-based PDF files",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    st.caption("The first run downloads the embedding model. Scanned PDFs may need OCR before upload.")
    top_k = st.slider("Passages to retrieve", min_value=1, max_value=5, value=3)
    threshold = st.slider("Minimum similarity score", min_value=0.10, max_value=0.80, value=0.30, step=0.05)

documents = []
if uploads:
    for uploaded in uploads:
        try:
            documents.append((uploaded.name, read_upload(uploaded)))
        except Exception as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")

if not documents:
    sample_path = Path(__file__).parent / "documents" / "bioinformatics_notes.txt"
    if sample_path.exists():
        documents = [(sample_path.name, sample_path.read_text(encoding="utf-8"))]
        st.info("Using the included sample document. Upload your own documents in the sidebar to replace it.")

if documents:
    model = load_model()
    passages, vectors = build_index(documents, model)
    st.success(f"Loaded {len(documents)} document(s) and indexed {len(passages)} text chunk(s).")
    question = st.text_input("2. Ask a question", placeholder="Example: What does a FASTA header begin with?")
    if question.strip():
        if not passages:
            st.warning("No readable text was found in the provided documents.")
        else:
            results = retrieve(question.strip(), passages, vectors, model, top_k=top_k)
            best_passage, best_score = results[0]
            if best_score < threshold:
                st.warning("Not found in the provided documents. I cannot answer this question using the available sources.")
                st.caption(f"Best similarity score: {best_score:.3f} (below threshold {threshold:.2f})")
                st.subheader("Retrieved passages checked")
            else:
                st.subheader("Answer")
                st.write(
                    f"Based on the provided documents: {best_passage['text']} "
                    f"(Source: **{best_passage['source']}**, chunk **{best_passage['chunk']}**.)"
                )
                st.caption("This is an extractive, document-grounded answer. It does not use an external generative AI model.")
                st.subheader("Retrieved passages")
            for passage, score in results:
                with st.expander(f"{passage['source']} · Chunk {passage['chunk']} · Similarity {score:.3f}", expanded=True):
                    st.write(passage["text"])
else:
    st.info("Upload at least one TXT, Markdown, or PDF document to begin.")
