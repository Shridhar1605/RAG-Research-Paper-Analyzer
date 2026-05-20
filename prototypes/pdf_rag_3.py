import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer
import re
import os
#Chunking improved by using tokenizer and Reranking of retrieved 
#chunks by comparison with query

def load_api_key():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    if os.path.exists("apiKey.txt"):
        with open("apiKey.txt", "r", encoding="utf-8") as file:
            return file.read().strip()

    raise RuntimeError("Set GEMINI_API_KEY or create apiKey.txt before running this script.")

#Extract text from pdf
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

#Chunk text with overlap

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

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
    return chunks

#Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

#Extract and chunk
text = extract_text_from_pdf("sample.pdf")
chunks = chunk_text(text)
chunks = [c for c in chunks if len(c) > 100]

print("Total chunks:", len(chunks))

#Embed chunks
chunk_embeddings = model.encode(chunks)

#FAISS Normalize
faiss.normalize_L2(chunk_embeddings)

#Create FAISS index
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(chunk_embeddings)

print("FAISS index built with", index.ntotal, "chunks")

#Query
query = "What novel method or technique does the paper propose?"
query_embedding = model.encode([query])
faiss.normalize_L2(query_embedding)

#Retrieving Relevant Chunks
k = 10
distances, indices = index.search(np.array(query_embedding), k)

candidate_chunks = [chunks[i] for i in indices[0]]

#Create query-chunk pairs
pairs = [(query, chunk) for chunk in candidate_chunks]

#Rerank
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
scores = reranker.predict(pairs)

#Sort by score decscending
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

#LLM integration
from google import genai

client = genai.Client(api_key=load_api_key())

response = client.models.generate_content(
    model="gemini-3-flash-preview", contents = prompt
)
print(response.text)
