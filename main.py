# main.py
# Smart Household Medicine Intelligence System
# FastAPI Backend — REST API + Static File Serving
#
# Install:
#   pip install fastapi uvicorn python-multipart paddlepaddle paddleocr
#              ultralytics langchain langchain-community langchain-groq
#              langchain-huggingface faiss-cpu sentence-transformers
#              opencv-python anthropic
#
# Run:
#   uvicorn main:app --reload --port 8000

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import cv2
import numpy as np
import base64
import os
import re
from datetime import datetime
from pathlib import Path

# ── Project modules ──────────────────────────────────────────
from preprocessing import MedicinePreprocessor
from detection     import MedicineDetector
from ocr           import MedicineOCR
from safety        import SafetyEvaluator
from genai         import MedicineRAG

# ──────────────────────────────────────────────────────────────
# ⚠️  Set your Groq API key here or via environment variable
# ──────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_YOUR_GROQ_API_KEY_HERE")

YOLO_MODEL_PATH = (
    "runs/content/runs/detect/medicine_detection/"
    "strip_yolo26s4/weights/best.pt"
)

# ─────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Smart Household Medicine Intelligence System",
    description=(
        "AI-powered medicine safety checker using "
        "YOLO, PaddleOCR, and GenAI (RAG)"
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# ─────────────────────────────────────────────────────────────
# Lazy-load AI pipeline (shared across requests)
# ─────────────────────────────────────────────────────────────

_preprocessor: MedicinePreprocessor | None = None
_detector:     MedicineDetector     | None = None
_ocr:          MedicineOCR          | None = None
_safety:       SafetyEvaluator      | None = None
_rag:          MedicineRAG          | None = None


def get_pipeline():
    global _preprocessor, _detector, _ocr, _safety, _rag
    if _preprocessor is None:
        _preprocessor = MedicinePreprocessor()
        _detector     = MedicineDetector(YOLO_MODEL_PATH)
        _ocr          = MedicineOCR(lang="en")
        _safety       = SafetyEvaluator()
        _rag          = MedicineRAG(api_key=GROQ_API_KEY)
    return _preprocessor, _detector, _ocr, _safety, _rag


# ─────────────────────────────────────────────────────────────
# Pydantic response models
# ─────────────────────────────────────────────────────────────

class AnalysisResult(BaseModel):
    medicine_name:       str | None
    expiry_date:         str | None
    expiry_status:       str           # e.g. "✅ SAFE — 365 days remaining"
    safety_warnings:     list[str]
    risk_level:          str           # LOW / MEDIUM / HIGH
    ai_report:           str           # Full GenAI safety report
    extracted_text:      str           # Best OCR text


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


class HistoryResponse(BaseModel):
    log: list[dict]


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = static_dir / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        content=(
            "<h1>Smart Medicine Intelligence API</h1>"
            "<p>Place <code>index.html</code> inside <code>/static</code> folder.</p>"
            "<p>Docs: <a href='/docs'>/docs</a></p>"
        )
    )


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_medicine(file: UploadFile = File(...)):
    """
    Upload a JPG / PNG medicine image.
    Returns a full AI safety analysis.
    """
    allowed = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
    if (file.content_type or "") not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. "
                   "Please upload JPG, PNG, or WEBP.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 15 MB).")

    # Decode image bytes → OpenCV array
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="Could not decode image.")

    try:
        pre, det, ocr, safety, rag = get_pipeline()

        # Preprocess
        processed = pre.preprocess(image)

        # Detect
        detections = det.detect(processed)
        crops      = det.crop_detections(processed, detections)

        # PaddleOCR
        all_texts = ocr.ocr_all_directions(crops[0])
        best_text = ocr.get_best_text(all_texts)

        # Expiry
        expiry        = ocr.extract_expiry(best_text)
        expiry_status = ocr.check_expiry_status(expiry)

        # Safety rules
        warnings   = safety.evaluate(best_text, expiry_status)
        risk       = safety.risk_level(warnings)

        # GenAI report
        report = rag.analyze(all_texts, expiry_status, warnings)

        # Extract medicine name from report
        medicine_name = "Unknown"
        for line in report.splitlines():
            if "MEDICINE NAME" in line.upper() and ":" in line:
                medicine_name = line.split(":", 1)[-1].strip()
                break

        return AnalysisResult(
            medicine_name   = medicine_name,
            expiry_date     = expiry,
            expiry_status   = expiry_status,
            safety_warnings = warnings,
            risk_level      = risk,
            ai_report       = report,
            extracted_text  = best_text,
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the medicine safety assistant.
    The assistant remembers all previously scanned medicines.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Empty message.")
    try:
        _, _, _, _, rag = get_pipeline()
        reply = rag.chat(request.message)
        return ChatResponse(reply=reply)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat error: {exc}")


@app.get("/history", response_model=HistoryResponse)
async def get_history():
    """Return the full medicine scan history log."""
    try:
        _, _, _, _, rag = get_pipeline()
        return HistoryResponse(log=rag.medicine_log)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
async def health():
    return {
        "status":  "ok",
        "service": "Smart Household Medicine Intelligence System v2.0",
        "ocr":     "PaddleOCR PP-OCRv4",
        "llm":     "Groq llama-3.3-70b-versatile",
    }