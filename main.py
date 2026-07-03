import os
import base64
import re
import google.generativeai as genai
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- Config ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-2.0-flash"  # fast + cheap, good for OCR/chart reading

app = FastAPI(title="Multimodal Image QA API")

# --- CORS: allow all origins (grader calls from Cloudflare Worker) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageQARequest(BaseModel):
    image_base64: str
    question: str


def extract_clean_answer(raw_text: str) -> str:
    """
    Cleans model output down to just the raw answer value.
    - Strips whitespace, quotes, currency symbols, commas in numbers.
    - Keeps text answers as-is (trimmed).
    """
    text = raw_text.strip()
    text = text.strip('"\'')
    candidate = re.sub(r"[₹$€£,]", "", text).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", candidate):
        return candidate
    return text


@app.post("/answer-image")
async def answer_image(payload: ImageQARequest):
    try:
        image_bytes = base64.b64decode(payload.image_base64)
    except Exception:
        return {"answer": "ERROR: invalid base64 image"}

    if not GEMINI_API_KEY:
        return {"answer": "ERROR: GEMINI_API_KEY not configured on server"}

    prompt = (
        "You are an expert document and chart reading assistant. "
        "Look at the image carefully and answer the question with ONLY the raw answer value. "
        "Do not include units, currency symbols, explanations, or extra words. "
        "If the answer is a number, return just the number.\n\n"
        f"Question: {payload.question}"
    )

    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(
            [
                {"mime_type": "image/png", "data": image_bytes},
                prompt,
            ]
        )
        raw_answer = response.text or ""
        clean_answer = extract_clean_answer(raw_answer)
        return {"answer": clean_answer}
    except Exception as e:
        return {"answer": f"ERROR: {str(e)}"}


@app.get("/")
async def root():
    return {"status": "ok", "message": "Multimodal Image QA API is running"}
