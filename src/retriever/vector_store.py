import faiss
import numpy as np

def build_index(chunks, model):
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    return index, chunks   # return full chunks, not just texts