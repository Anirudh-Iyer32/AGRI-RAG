import fitz
import os

def load_pdfs(folder_path):
    docs = []

    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".pdf"):
                path = os.path.join(root, file)
                doc = fitz.open(path)

                text = ""
                for page in doc:
                    text += page.get_text()

                docs.append({
                    "text": text,
                    "source": file,
                    "path": path
                })

    return docs