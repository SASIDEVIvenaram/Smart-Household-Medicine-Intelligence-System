# ocr.py
# Smart Household Medicine Intelligence System
# PaddleOCR-based Text Extraction Module
#
# Install: pip install paddlepaddle paddleocr

import cv2
import re
import numpy as np
from datetime import datetime
from paddleocr import PaddleOCR


class MedicineOCR:
    """
    Uses PaddleOCR (PP-OCRv4) to extract text from medicine strips.
    Scans the image in 4 rotations to handle any orientation.
    PaddleOCR is significantly more accurate than Tesseract for
    small printed text on medicine packaging.
    """

    def __init__(self, lang: str = "en"):
        print("🔤 Initialising PaddleOCR (PP-OCRv4)…")
        # use_angle_cls=True  → auto corrects minor tilts within each crop
        # show_log=False      → suppress verbose paddle logs
        self.ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    # ─────────────────────────────────────────
    # Rotation helpers
    # ─────────────────────────────────────────

    @staticmethod
    def _rotate(image: np.ndarray, angle: int) -> np.ndarray:
        """Rotate image by 0 / 90 / 180 / 270 degrees."""
        if angle == 0:
            return image
        elif angle == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        elif angle == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image

    # ─────────────────────────────────────────
    # Core OCR
    # ─────────────────────────────────────────

    def _run_paddle(self, image: np.ndarray) -> str:
        """
        Run PaddleOCR on a single image array and return joined text.
        Filters out low-confidence detections (< 0.4).
        """
        result = self.ocr.ocr(image, cls=True)
        if not result or result[0] is None:
            return ""
        lines = []
        for line in result[0]:
            text, confidence = line[1][0], line[1][1]
            if confidence >= 0.4:
                lines.append(text)
        return " ".join(lines).strip()

    def ocr_all_directions(self, image: np.ndarray) -> dict[str, str]:
        """
        Run OCR on all 4 rotations and return a dict of
        { "0°": text, "90°": text, … } keeping only non-empty results.
        """
        all_texts: dict[str, str] = {}
        for angle in [0, 90, 180, 270]:
            rotated = self._rotate(image, angle)
            text = self._run_paddle(rotated)
            if len(text.strip()) > 5:
                all_texts[f"{angle}°"] = text
                print(f"✅ {angle}° → {text[:70]}…")
            else:
                print(f"❌ {angle}° → No meaningful text")
        return all_texts

    def get_best_text(self, all_texts: dict[str, str]) -> str:
        """Return the longest (most complete) OCR result."""
        if not all_texts:
            return ""
        return max(all_texts.values(), key=len)

    # ─────────────────────────────────────────
    # Expiry date extraction
    # ─────────────────────────────────────────

    def extract_expiry(self, text: str) -> str | None:
        """
        Extract expiry date from OCR text using multiple regex patterns.
        Handles common formats: MM/YYYY, MM-YYYY, DD/MM/YYYY, Mon YYYY, etc.
        """
        patterns = [
            # Labelled patterns (highest priority)
            r'(?:EXP(?:IRY)?|EXPIRATION|USE\s+BEFORE|BEST\s+BEFORE)'
            r'[:\s.]*(\d{1,2}[\/\-\.]\d{4})',
            r'(?:EXP(?:IRY)?|EXPIRATION|USE\s+BEFORE|BEST\s+BEFORE)'
            r'[:\s.]*([A-Za-z]{3,9}[\s\-]\d{4})',
            r'(?:EXP(?:IRY)?|EXPIRATION|USE\s+BEFORE|BEST\s+BEFORE)'
            r'[:\s.]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            # Unlabelled patterns
            r'\b(\d{2}[\/\-]\d{4})\b',
            r'\b(\d{2}[\/\-]\d{2}[\/\-]\d{4})\b',
            r'\b([A-Za-z]{3,9}[\s]\d{4})\b',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    def check_expiry_status(self, expiry_str: str | None) -> str:
        """
        Parse expiry string and return a human-readable status:
        ❌ EXPIRED / ⚠️ Expiring Soon / ✅ SAFE / ⚠️ Not Found
        """
        if not expiry_str:
            return "⚠️ Expiry date not found"

        now = datetime.today()
        formats = [
            "%m/%Y", "%m-%Y",
            "%d/%m/%Y", "%d-%m-%Y",
            "%b %Y", "%B %Y",
            "%Y/%m", "%Y-%m",
        ]
        for fmt in formats:
            try:
                expiry = datetime.strptime(expiry_str, fmt)
                days_left = (expiry - now).days
                if days_left < 0:
                    return "❌ EXPIRED"
                elif days_left <= 90:
                    return f"⚠️ Expiring Soon — {days_left} days left"
                else:
                    return f"✅ SAFE — {days_left} days remaining"
            except ValueError:
                continue

        return "⚠️ Could not parse expiry date"