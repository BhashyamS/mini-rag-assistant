# AI Mini RAG Assistant

A lightweight Retrieval-Augmented Generation prototype that answers user questions using uploaded local documents.

## Features
- Upload TXT, PDF, and DOCX files
- Split documents into chunks
- Retrieve relevant chunks using TF-IDF
- Generate grounded answers with Gemini AI
- Show source snippets and retrieval confidence
- Download Q&A logs

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Secrets

```toml
GEMINI_API_KEY = "your_key_here"
```

## Demo Questions
- What is the refund policy?
- How many vacation days are allowed?
- What should a customer do if login fails?
- What are the main support escalation steps?
