import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

#Extract text from pdf
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

#Chunk text with overlap
def chunk_text(text, chunk_size = 600, overlap = 200):
    chunks = []
    start = 0   
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

#Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

#Extract and chunk
text = extract_text_from_pdf("sample.pdf")
chunks = chunk_text(text)

print("Total chunks:", len(chunks))

#Embed chunks
chunk_embeddings = model.encode(chunks)

#Create FAISS index
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(chunk_embeddings))

print("FAISS index built with", index.ntotal, "chunks")

#Query
query = "What is a transformer?"
query_embedding = model.encode([query])

k = 3
distances, indices = index.search(np.array(query_embedding), k)

print("Top relevant chunks:")

for i in indices.flatten():
    print("-")
    print(chunks[int(i)][:500])