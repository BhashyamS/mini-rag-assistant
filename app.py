
import os
import re
import numpy as np
import streamlit as st
from google import genai
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Mini RAG Assistant", page_icon="🔎", layout="wide")

st.title("🔎 AI Mini RAG Assistant")
st.caption("Upload local documents, ask questions, retrieve relevant context, and generate grounded AI answers with confidence scores.")

def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        return os.getenv("GEMINI_API_KEY")

def generate_ai_text(prompt: str):
    api_key = get_api_key()
    if not api_key:
        st.error("Gemini API key not found. Add GEMINI_API_KEY in Streamlit secrets.")
        st.stop()

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

def read_txt(uploaded_file):
    return uploaded_file.read().decode("utf-8", errors="ignore")

def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

def read_docx(uploaded_file):
    doc = Document(uploaded_file)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return read_txt(uploaded_file)
    if name.endswith(".pdf"):
        return read_pdf(uploaded_file)
    if name.endswith(".docx"):
        return read_docx(uploaded_file)
    return ""

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text(text, chunk_size=900, overlap=150):
    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks

def build_chunks(uploaded_files, chunk_size, overlap):
    records = []
    for file in uploaded_files:
        text = extract_text(file)
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(chunks):
            records.append({"source": file.name, "chunk_id": idx + 1, "text": chunk})
    return records

def retrieve_chunks(question, chunk_records, top_k=3):
    texts = [r["text"] for r in chunk_records]

    if not texts:
        return [], 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [question])

    doc_vectors = matrix[:-1]
    question_vector = matrix[-1]

    similarities = cosine_similarity(question_vector, doc_vectors).flatten()
    top_indices = similarities.argsort()[::-1][:top_k]

    retrieved = []
    for i in top_indices:
        retrieved.append({**chunk_records[i], "score": float(similarities[i])})

    avg_score = float(np.mean([r["score"] for r in retrieved])) if retrieved else 0.0
    confidence = min(avg_score * 100 * 3, 100)

    return retrieved, confidence

def make_answer_prompt(question, retrieved_chunks, confidence):
    context = "\n\n".join(
        [
            f"Source: {chunk['source']} | Chunk {chunk['chunk_id']} | Retrieval Score: {chunk['score']:.3f}\n{chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    return f"""
You are a retrieval-augmented AI assistant.

Answer the user's question using ONLY the retrieved context below.
Do not use outside knowledge.
If the retrieved context does not contain the answer, say:
"I do not have enough information in the uploaded documents to answer that."

Include:
1. Direct Answer
2. Supporting Evidence
3. Source References
4. Confidence Explanation

User Question:
{question}

Retrieved Context:
{context}

Calculated Retrieval Confidence:
{confidence:.1f}%
"""

with st.sidebar:
    st.header("RAG Settings")
    top_k = st.slider("Retrieved chunks", 1, 6, 3)
    chunk_size = st.slider("Chunk size", 500, 1500, 900, step=100)
    overlap = st.slider("Chunk overlap", 0, 300, 150, step=50)

    st.divider()
    st.write("Supported files:")
    st.write("- TXT")
    st.write("- PDF")
    st.write("- DOCX")

st.subheader("1. Upload Local Knowledge Base")

uploaded_files = st.file_uploader(
    "Upload one or more documents",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True
)

if not uploaded_files:
    st.info("Upload documents to create a searchable knowledge base.")
    st.stop()

with st.spinner("Processing documents into searchable chunks..."):
    chunk_records = build_chunks(uploaded_files, chunk_size, overlap)

if not chunk_records:
    st.error("No readable text was found in the uploaded documents.")
    st.stop()

st.success(f"Knowledge base ready: {len(uploaded_files)} file(s), {len(chunk_records)} searchable chunks.")

with st.expander("View Knowledge Base Chunks"):
    for record in chunk_records[:10]:
        st.markdown(f"**{record['source']} — Chunk {record['chunk_id']}**")
        st.write(record["text"][:500] + "...")
        st.divider()

st.subheader("2. Ask a Question")

example_questions = [
    "What is the refund policy?",
    "How many vacation days are allowed?",
    "What should a customer do if login fails?",
    "What are the main support escalation steps?"
]

selected_example = st.selectbox("Example questions", [""] + example_questions)
question = st.text_input("Enter your question", value=selected_example)

if st.button("Generate Grounded Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    retrieved_chunks, confidence = retrieve_chunks(question, chunk_records, top_k=top_k)

    st.subheader("3. Retrieved Context")
    st.metric("Retrieval Confidence", f"{confidence:.1f}%")

    for chunk in retrieved_chunks:
        with st.expander(f"{chunk['source']} — Chunk {chunk['chunk_id']} | Score: {chunk['score']:.3f}"):
            st.write(chunk["text"])

    prompt = make_answer_prompt(question, retrieved_chunks, confidence)

    with st.spinner("Generating answer from retrieved context..."):
        answer = generate_ai_text(prompt)

    st.subheader("4. Grounded AI Answer")
    st.markdown(answer)

    qa_log = f"""
# Mini RAG Assistant Q&A Log

## Question
{question}

## Retrieval Confidence
{confidence:.1f}%

## Answer
{answer}

## Retrieved Sources
{chr(10).join([f"- {c['source']} | Chunk {c['chunk_id']} | Score: {c['score']:.3f}" for c in retrieved_chunks])}
"""

    st.download_button("Download Q&A Log", qa_log, file_name="rag_qa_log.md", mime="text/markdown")

st.subheader("5. RAG Pipeline Design")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("### 📄 Ingest")
    st.write("Upload TXT, PDF, or DOCX files.")

with c2:
    st.markdown("### ✂️ Chunk")
    st.write("Documents are split into overlapping text chunks.")

with c3:
    st.markdown("### 🔎 Retrieve")
    st.write("TF-IDF search finds the most relevant chunks.")

with c4:
    st.markdown("### 🤖 Generate")
    st.write("Gemini answers using only retrieved context.")

st.divider()
st.caption("Built as a lightweight Retrieval-Augmented Generation prototype: local documents → retrieval → grounded answer → source transparency.")
