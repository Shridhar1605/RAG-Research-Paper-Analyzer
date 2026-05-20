import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer
from google import genai
import os
import re

def load_api_key():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    if os.path.exists("apiKey.txt"):
        with open("apiKey.txt", "r", encoding="utf-8") as file:
            return file.read().strip()

    raise RuntimeError("Set GEMINI_API_KEY or create apiKey.txt before asking questions.")

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
#Load model
model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
client = genai.Client(api_key=load_api_key())

index = None
chunks = None

#Chunking improved by using tokenizer and Reranking of retrieved 
#chunks by comparison with query

#Extract text from pdf
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, chunk_size = 800, overlap = 150):
    #Clean excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    #Remove metadata sections
    text = re.sub(r'References.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'Acknowledg(e)?ments.*', '', text, flags=re.IGNORECASE)

    tokens = tokenizer.encode(text)
    chunks = []

    start = 0
    while start <  len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)

        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 100]

def build_index(pdf_path):
    global index, chunks

    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text chunks could be extracted from the uploaded PDF.")

    #Embed chunks
    chunk_embeddings = model.encode(chunks)

    #FAISS Normalize
    faiss.normalize_L2(chunk_embeddings)

    #Create FAISS index
    dimension = chunk_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(chunk_embeddings)

def ask_question(query):
    global index, chunks

    if index is None or chunks is None:
        raise ValueError("No PDF index available. Upload a PDF first.")
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    query_embedding = model.encode([query])
    faiss.normalize_L2(query_embedding)

    #Retrieving Relevant Chunks
    k = min(10, len(chunks))
    distances, indices = index.search(np.array(query_embedding), k)

    distances = distances[0]
    indices = indices[0]
    valid_mask = indices >= 0
    valid_indices = [int(i) for i in indices[valid_mask]]
    candidate_chunks = [chunks[i] for i in valid_indices]

    if not candidate_chunks:
        raise ValueError("No relevant chunks were retrieved from the PDF index.")

    #Create query-chunk pairs
    pairs = [(query, chunk) for chunk in candidate_chunks]

    #Rerank
    scores = reranker.predict(pairs)

    #Sort by score descending
    ranked = sorted(zip(candidate_chunks, scores), key=lambda x: x[1], reverse=True)

    #Take top 3 after reranking 
    top_chunks = [chunk for chunk, score in ranked[:3]]

    #Building prompt
    retrieved_text = "\n\n".join(top_chunks)

    prompt = f"""
    You are an academic assistant.
    Answer strictly using the provided context in a detailed manner.
    If the answer is not found in the context, say "Not found in context."

    Context:
    {retrieved_text}

    Question:
    {query}
    """

    similarity_values = np.array(distances[:3], dtype=np.float64)
    similarity_values = np.nan_to_num(similarity_values, nan=0.0, posinf=0.0, neginf=0.0)
    if similarity_values.size == 0:
        avg_similarity = 0.0
    else:
        avg_similarity = float(np.mean(similarity_values))

    response = client.models.generate_content(
        model="gemini-3-flash-preview", contents = prompt
    )
    return {
        "answer": response.text,
        "avg_similarity": avg_similarity
    }
