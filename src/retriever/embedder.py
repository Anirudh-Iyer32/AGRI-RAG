from sentence_transformers import SentenceTransformer

def load_embedder(name="all-MiniLM-L6-v2"):
    return SentenceTransformer(name)