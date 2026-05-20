import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re
import os
#Chunking improved
#Cosine similarity search and Inner product instead of Euclidean Search L2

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
def chunk_text(text, chunk_size = 800, overlap = 150):
    #Clean excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    sentences = text.split('. ')
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "

    if current_chunk:
        chunks.append(current_chunk.strip())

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

k = 5
distances, indices = index.search(np.array(query_embedding), k)

#Building prompt
retrieved_text = "\n\n".join([chunks[i] for i in indices[0]])

prompt = f"""
You are an academic assistant.
Answer strictly using the provided context.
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
