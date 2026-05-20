import numpy as np
import faiss 
from sentence_transformers import SentenceTransformer

#Load Embedding Model
model = SentenceTransformer('all-MiniLM-L6-v2')

#Documents
documents = [
    "Gradient descent is an optimization algorithm used to minimize loss.",
    "Transformers use self-attention to process sequences.",
    "Overfitting occurs when a model memorizes the training data.",
    "Backpropagation computes gradients for neural networks."
]

#Encode documents
doc_embedding = model.encode(documents)

#Create FAISS index
dimension = doc_embedding.shape[1]
index = faiss.IndexFlatL2(dimension)

index.add(np.array(doc_embedding))

print("Vector DB built. Total documents:", index.ntotal)

#Searching with query
query = "How do neural networks compute gradints?"
query_embedding = model.encode([query])

k = 2
distances, indices = index.search(np.array(query_embedding), k)

print("\nQuery:", query)
print("\nTop matches:")

for i in indices.flatten():
    print("-", documents[int(i)])