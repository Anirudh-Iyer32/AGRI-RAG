from src.retriever.search import search
from src.rag.llm import generate_answer  # Groq
from src.rag.openrouter_llm import generate_answer_openrouter


# -------- Confidence Check --------
def is_low_confidence(retrieved):
    if not retrieved:
        return True

    avg_score = sum(r["score"] for r in retrieved) / len(retrieved)
    return avg_score > 0.6


# -------- Build Prompt --------
def build_prompt(query, retrieved_chunks, max_chars=1800):
    context = ""

    for i, c in enumerate(retrieved_chunks):
        chunk_text = c["text"]

        if not chunk_text:
            continue

        if len(context) + len(chunk_text) > max_chars:
            break

        context += f"[Source {i+1}]: {chunk_text}\n\n"

    if context.strip() == "":
        return None

    prompt = f"""
You are an expert in Indian agriculture.

FORMAT:

1. From Sources:
- Provide ONLY information present in the sources
- Do NOT include research citations
- Keep it simple and factual

2. Additional Knowledge (Not from Sources):
- Only provide if necessary
- Clearly label it as NOT from sources

RULES:
- Do NOT mix the two sections
- If sources are weak or insufficient, say:
  "Insufficient data in sources"
- Do NOT invent facts
- Keep answers concise and practical

Sources:
{context}

Question:
{query}

Answer:
"""
    return prompt


# -------- Main RAG Pipeline --------
def rag_query(query, model, index, chunks, llm="groq"):

    # Step 1: Retrieve
    retrieved = search(query, model, index, chunks, k=5)

    if len(retrieved) == 0:
        return "No relevant information found in database.", []

    # Step 2: Confidence Check
    if is_low_confidence(retrieved):
        return "Insufficient relevant data in sources.", retrieved

    # Step 3: Build Prompt
    prompt = build_prompt(query, retrieved)

    if not prompt:
        return "Context could not be built properly.", retrieved

    # 🔥 Step 4: LLM SWITCH
    if llm == "openrouter":
        answer = generate_answer_openrouter(prompt)
    else:
        answer = generate_answer(prompt)  # Groq

    return answer, retrieved