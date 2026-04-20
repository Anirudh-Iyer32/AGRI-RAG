def search(query, model, index, chunks, k=5):
    q_emb = model.encode([query])
    distances, indices = index.search(q_emb, k)

    results = []

    for dist, idx in zip(distances[0], indices[0]):
        chunk = chunks[idx]

        results.append({
            "text": chunk["text"],
            "score": float(dist),
            "source": chunk.get("source", ""),
            "category": chunk.get("category", "")
        })

    results = sorted(results, key=lambda x: x["score"])

    return results