# Research Paper QA Explorer

A lightweight research paper explainer that lets users upload a PDF, build a retrieval index, and ask natural language questions about the document.

## Overview

This project uses a FastAPI backend to:
- accept a PDF upload
- extract text with PyMuPDF
- chunk text and build a FAISS vector index
- answer user queries by retrieving and reranking relevant chunks
- generate responses using Gemini via the Google `genai` client

A Streamlit frontend sends PDF uploads and user queries to the backend.

## Features

- PDF upload endpoint: `POST /upload_pdf`
- Question answering endpoint: `GET /ask?query=...`
- Context-aware prompt generation
- Query reranking with a CrossEncoder
- Automatic JSON error handling in the UI

## Requirements

- Python 3.11+
- `fastapi`
- `uvicorn`
- `streamlit`
- `sentence-transformers`
- `transformers`
- `faiss-cpu`
- `numpy`
- `PyMuPDF` (`fitz`)
- `google-genai`

## Setup

1. Copy your API key into `research_paper_rag/backend/apiKey.txt` or set `GEMINI_API_KEY`.
2. Install dependencies:

```bash
pip install fastapi uvicorn streamlit sentence-transformers transformers faiss-cpu numpy PyMuPDF google-genai
```

3. Start the backend from the `research_paper_rag/backend` folder:

```bash
uvicorn main:app --reload
```

4. Start the Streamlit app from the `research_paper_rag/backend` folder:

```bash
streamlit run streamlit_ui.py
```

## Usage

1. Open the Streamlit URL shown in the terminal.
2. Upload a research PDF.
3. Enter a question in the text box.
4. View the generated answer.

## Notes

- The system uses an in-memory FAISS index, so each restart requires re-uploading the PDF.
- If the uploaded PDF contains little or no extractable text, the backend will return an error.
- The prompt instructs the model to answer only from the provided document context.

## Improvements

Possible next steps:
- persist the index to disk
- support multiple PDFs
- add query history and answer confidence
- improve PDF chunking and metadata handling
