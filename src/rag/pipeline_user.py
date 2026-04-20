from src.retriever.search import search
from src.rag.llm import generate_answer


# -------- Detect if RAG is useful --------
def is_rag_useful(retrieved):
    if not retrieved:
        return False

    avg_score = sum(r["score"] for r in retrieved) / len(retrieved)

    return avg_score < 0.6  # good retrieval


# -------- Build User Prompt --------
def build_user_prompt(query, retrieved_chunks):
    context = ""

    for c in retrieved_chunks[:5]:
        context += c["text"] + "\n\n"

    prompt = f"""
You are an expert in Indian agriculture.

Your goal is to provide a COMPLETE and PRACTICAL answer.

You may:
- Use the provided context
- Improve clarity
- Add missing practical steps
- Use your own knowledge if needed

Context (if relevant):
{context}

Question:
{query}

Give a clear, helpful, and structured answer:
"""
    return prompt


# -------- FINAL USER PIPELINE --------
def rag_query_user(query, model, index, chunks):

    retrieved = search(query, model, index, chunks, k=5)

    use_rag = is_rag_useful(retrieved)

    if use_rag:
        prompt = build_user_prompt(query, retrieved)
    else:
        # fallback to pure LLM
        prompt = f"""
You are an expert in Indian agriculture.

Answer the following question clearly and practically:

{query}
"""

    answer = generate_answer(prompt)

    return answer, retrieved