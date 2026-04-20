from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
from sentence_transformers import SentenceTransformer
from PIL import Image
import io
import os

from dotenv import load_dotenv
load_dotenv()

# RAG + LLM
from src.rag.pipeline_user import rag_query_user
from src.rag.llm import generate_answer

# Vision
from transformers import BlipProcessor, BlipForConditionalGeneration

app = FastAPI()

# 🔥 Enable CORS (important for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------- Load Everything ONCE --------
print("🔄 Loading models...")

# ✅ UPDATED PATH
with open("models/faiss_index.pkl", "rb") as f:
    index, chunks = pickle.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
vision_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("✅ Models loaded successfully")


# -------- TEXT QUERY --------
class QueryRequest(BaseModel):
    query: str


@app.post("/ask")
def ask_question(req: QueryRequest):
    answer, _ = rag_query_user(req.query, model, index, chunks)

    return {
        "query": req.query,
        "answer": answer
    }


# -------- IMAGE QUERY --------
@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    context: str = Form(None)
):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # 🔥 Step 1: Caption
    inputs = processor(image, return_tensors="pt")
    out = vision_model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # 🔥 Step 2: Combine context
    combined_context = f"""
Image description:
{caption}

User context:
{context if context else "No additional info"}
"""

    # 🔥 Step 3: LLM reasoning
    prompt = f"""
You are an expert in Indian agriculture.

Use the following:

{combined_context}

Provide:
1. Disease or issue
2. Symptoms
3. Treatment
4. Prevention

Be clear and practical.
"""

    answer = generate_answer(prompt)

    return {
        "caption": caption,
        "answer": answer
    }


# -------- Required for Render --------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)