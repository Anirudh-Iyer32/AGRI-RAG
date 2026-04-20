import re

def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def clean_documents(docs):
    for doc in docs:
        doc["text"] = clean_text(doc["text"])
    return docs