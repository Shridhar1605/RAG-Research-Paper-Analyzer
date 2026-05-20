import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.title("Research Paper RAG Explainer")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    files = {"file": uploaded_file.getvalue()}
    requests.post(f"{API_URL}/upload_pdf", files=files)
    st.success("PDF processed!")

query = st.text_input("Ask a question")

if query:
    response = requests.get(f"{API_URL}/ask", params={"query": query})
    if response.status_code != 200:
        st.error(f"Request failed {response.status_code}: {response.text}")
    else:
        try:
            data = response.json()
            st.write(data.get("answer", data))
        except ValueError:
            st.error(f"Invalid JSON response: {response.text}")
