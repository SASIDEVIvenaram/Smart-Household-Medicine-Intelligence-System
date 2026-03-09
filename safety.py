# safety.py
# Smart Household Medicine Intelligence System
# Rule-Based Safety Evaluator Module

import re


# ─────────────────────────────────────────────────────────────
# Static rule tables
# ─────────────────────────────────────────────────────────────

CHILD_DANGEROUS_KEYWORDS = [
    "iron", "ferrous", "warfarin", "digoxin", "methotrexate",
    "amiodarone", "lithium", "codeine", "morphine", "fentanyl",
    "oxycodone", "tramadol", "antidepressant", "benzodiazepine",
    "clonazepam", "diazepam", "alprazolam", "phenobarbitone",
]

ANTIBIOTIC_KEYWORDS = [
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline",
    "metronidazole", "cefixime", "cefpodoxime", "levofloxacin",
    "clarithromycin", "clindamycin", "augmentin", "zithromax",
]

PRESCRIPTION_ONLY_KEYWORDS = [
    "metformin", "atorvastatin", "amlodipine", "losartan",
    "enalapril", "warfarin", "digoxin", "lithium", "insulin",
    "prednisolone", "methylprednisolone", "levothyroxine",
]

STORAGE_SENSITIVE_KEYWORDS = [
    "insulin", "vaccine", "biological", "refrigerate", "2°c",
    "8°c", "cold chain",
]


class SafetyEvaluator:
    """
    Applies rule-based logic to OCR text and expiry status
    to produce a list of actionable safety warnings.
    """

    def evaluate(self, ocr_text: str, expiry_status: str) -> list[str]:
        """
        Evaluate medicine text against safety rules.

        Args:
            ocr_text:      Best OCR text from the scanned image.
            expiry_status: Human-readable expiry status string.

        Returns:
            List of warning strings (may be empty if all clear).
        """
        warnings: list[str] = []
        text_lower = ocr_text.lower()

        # ── Expiry checks ────────────────────────────────────────
        if "❌ EXPIRED" in expiry_status:
            warnings.append(
                "🚫 EXPIRED medicine detected. Do NOT use. "
                "Return to pharmacy for safe disposal."
            )
        elif "⚠️ Expiring Soon" in expiry_status:
            warnings.append(
                "⚠️  This medicine is expiring soon. "
                "Consult a pharmacist before use."
            )

        # ── Child safety check ───────────────────────────────────
        for kw in CHILD_DANGEROUS_KEYWORDS:
            if kw in text_lower:
                warnings.append(
                    f"👶 CHILD SAFETY: '{kw.title()}' detected — "
                    "keep strictly out of reach of children."
                )
                break

        # ── Antibiotic misuse check ──────────────────────────────
        for kw in ANTIBIOTIC_KEYWORDS:
            if kw in text_lower:
                warnings.append(
                    f"💊 ANTIBIOTIC detected ({kw.title()}). "
                    "Do NOT self-medicate. Complete the full prescribed course. "
                    "Antibiotic resistance is a serious public health risk."
                )
                break

        # ── Prescription-only check ──────────────────────────────
        for kw in PRESCRIPTION_ONLY_KEYWORDS:
            if kw in text_lower:
                warnings.append(
                    f"📋 PRESCRIPTION REQUIRED: '{kw.title()}' should only be "
                    "taken under medical supervision. Do not reuse old prescriptions."
                )
                break

        # ── Cold-chain / storage sensitivity ────────────────────
        for kw in STORAGE_SENSITIVE_KEYWORDS:
            if kw in text_lower:
                warnings.append(
                    f"🌡️  COLD STORAGE: '{kw.title()}' requires refrigeration "
                    "(2–8 °C). Check it was stored correctly before use."
                )
                break

        # ── Unidentified medicine ────────────────────────────────
        if len(ocr_text.strip()) < 10:
            warnings.append(
                "❓ Medicine label could not be read clearly. "
                "Do NOT use unidentified medicines. Consult a pharmacist."
            )

        if not warnings:
            warnings.append(
                "✅ No critical safety warnings found. "
                "Always follow the prescribing doctor's advice."
            )

        return warnings

    def risk_level(self, warnings: list[str]) -> str:
        """Derive an overall risk level from the warnings list."""
        combined = " ".join(warnings).upper()
        if "EXPIRED" in combined or "DO NOT USE" in combined:
            return "HIGH"
        elif "⚠️" in combined or "ANTIBIOTIC" in combined or "PRESCRIPTION" in combined:
            return "MEDIUM"
        return "LOW"