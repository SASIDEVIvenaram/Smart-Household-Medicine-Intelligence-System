# pipeline.py
# Smart Household Medicine Intelligence System
# Main Orchestration Pipeline

import cv2
from preprocessing import MedicinePreprocessor
from detection    import MedicineDetector
from ocr          import MedicineOCR
from safety       import SafetyEvaluator
from genai        import MedicineRAG

# ──────────────────────────────────────────────────────────────
# ⚠️  Replace with your own Groq API key or set env var GROQ_API_KEY
# ──────────────────────────────────────────────────────────────
GROQ_API_KEY = "gsk_YOUR_GROQ_API_KEY_HERE"

YOLO_MODEL_PATH = (
    "runs/content/runs/detect/medicine_detection/"
    "strip_yolo26s4/weights/best.pt"
)


class MedicinePipeline:
    """
    End-to-end pipeline:
      Image → Preprocess → Detect → PaddleOCR (4 rotations)
            → Safety Rules → GenAI + RAG → Safety Report
    """

    def __init__(self):
        self.preprocessor = MedicinePreprocessor()
        self.detector     = MedicineDetector(YOLO_MODEL_PATH)
        self.ocr          = MedicineOCR(lang="en")
        self.safety       = SafetyEvaluator()
        self.rag          = MedicineRAG(api_key=GROQ_API_KEY)

    # ─────────────────────────────────────────
    # Single image scan
    # ─────────────────────────────────────────

    def run(self, image_path: str) -> dict:
        """
        Process one medicine image end-to-end.

        Returns a result dict with keys:
            ocr_texts, expiry, expiry_status, warnings, report
        """
        print(f"\n{'='*55}")
        print(f"🔄  Processing: {image_path}")
        print(f"{'='*55}")

        # 1. Load image
        image = cv2.imread(image_path)
        if image is None:
            print("❌ Could not load image.")
            return {"error": "Could not load image"}

        # 2. Preprocess
        print("\n1️⃣  Preprocessing…")
        processed = self.preprocessor.preprocess(image)

        # 3. Detect medicine object(s)
        print("2️⃣  Detecting medicine strip/bottle…")
        detections = self.detector.detect(processed)
        print(f"   Found {len(detections)} detection(s).")
        crops = self.detector.crop_detections(processed, detections)

        # 4. PaddleOCR — all 4 rotations on best crop
        print("3️⃣  Running PaddleOCR (4 rotations)…")
        all_texts = self.ocr.ocr_all_directions(crops[0])
        best_text = self.ocr.get_best_text(all_texts)

        # 5. Expiry date extraction
        expiry        = self.ocr.extract_expiry(best_text)
        expiry_status = self.ocr.check_expiry_status(expiry)
        print(f"\n📅  Expiry: {expiry or 'not found'}  →  {expiry_status}")

        # 6. Rule-based safety evaluation
        print("4️⃣  Evaluating safety rules…")
        warnings = self.safety.evaluate(best_text, expiry_status)
        for w in warnings:
            print(f"   {w}")

        # 7. GenAI safety report (RAG)
        print("\n5️⃣  Generating AI safety report…")
        report = self.rag.analyze(all_texts, expiry_status, warnings)

        print(f"\n{'='*55}")
        print("📋  SAFETY REPORT")
        print(f"{'='*55}")
        print(report)
        print(f"{'='*55}\n")

        return {
            "ocr_texts":     all_texts,
            "expiry":        expiry,
            "expiry_status": expiry_status,
            "warnings":      warnings,
            "report":        report,
        }

    # ─────────────────────────────────────────
    # Interactive chatbot mode
    # ─────────────────────────────────────────

    def chat_mode(self) -> None:
        """
        Start an interactive terminal chatbot session.
        Commands:
            scan     → scan a new medicine image
            history  → show medicine scan log
            quit     → exit
        """
        print("\n💬  Chatbot Mode  (type 'quit' to exit)")
        print("    Commands: scan | history | quit\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Goodbye!")
                break

            if not user_input:
                continue
            elif user_input.lower() == "quit":
                print("👋 Goodbye! Stay safe!")
                break
            elif user_input.lower() == "scan":
                path = input("Enter image path: ").strip()
                self.run(path)
            elif user_input.lower() == "history":
                print("\n📋 Medicine Scan History:")
                print(self.rag.get_log_summary())
            else:
                response = self.rag.chat(user_input)
                print(f"\n🤖 Assistant: {response}\n")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = MedicinePipeline()

    # Scan a test image
    pipeline.run("test_image.jpg")

    # Drop into chatbot
    pipeline.chat_mode()