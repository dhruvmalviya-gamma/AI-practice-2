from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How can I get a refund?",
    "I want my money back.",
    "What is the refund policy?",
    "How do I reset my password?",
    "I forgot my login password.",
    "How can I change my account password?"
]

# Generate embeddings
embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

# Compare every sentence with every other sentence
matrix = cosine_similarity(embeddings)

print(np.round(matrix, 2))