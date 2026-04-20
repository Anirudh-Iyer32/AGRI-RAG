import re


def clean_text(text):
    # normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # remove references section
    text = re.sub(r'References.*', '', text, flags=re.IGNORECASE)

    return text.strip()


def sentence_split(text):
    # split into sentences (basic but effective)
    sentences = re.split(r'(?<=[.!?]) +', text)
    return sentences


def smart_chunk(text, max_length=400):
    sentences = sentence_split(text)

    chunks = []
    current_chunk = ""

    for sent in sentences:
        if len(sent) < 30:
            continue

        if len(current_chunk) + len(sent) <= max_length:
            current_chunk += " " + sent
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sent

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def chunk_documents(docs):
    chunks = []

    for doc in docs:
        text = clean_text(doc["text"])
        splits = smart_chunk(text)

        category = infer_category(doc["path"])

        for chunk in splits:
            chunks.append({
                "text": chunk,
                "source": doc["source"],
                "category": category
            })

    return chunks


def infer_category(path):
    path = path.lower()

    if "disease" in path or "pest" in path:
        return "disease"
    elif "soil" in path or "fertilizer" in path:
        return "soil"
    elif "advisory" in path or "kvk" in path:
        return "advisory"
    elif "crop" in path or "cultivation" in path:
        return "crop"

    return "general"