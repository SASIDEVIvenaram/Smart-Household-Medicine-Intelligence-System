# genai.py
# MedGuard AI — GenAI + RAG Module
# Knowledge base: Davis Drug Guide for Nurses + Curated Indian DB + 1mg

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
import os
import json


FALLBACK_KNOWLEDGE = """
MEDICINE SAFETY — FALLBACK KNOWLEDGE
(Run build_knowledge.py to load the full Davis Drug Guide database)

PARACETAMOL (CROCIN, DOLO 650, CALPOL):
- Used for: Fever, mild to moderate pain, headache
- Safety: Safe at normal doses. Max 4g/day for adults
- Risks: Severe liver damage in overdose. Avoid with alcohol
- Storage: Below 25 degrees C, dry place

IBUPROFEN (BRUFEN, COMBIFLAM):
- Used for: Pain, fever, inflammation
- Safety: Take with food. Short-term use only
- Risks: Stomach ulcers, kidney stress. Avoid in asthma

CAMYLOFIN + PARACETAMOL (ANAFORTAN):
- Used for: Abdominal cramps, spasms, pain relief
- Safety: Prescription only
- Risks: Dry mouth, blurred vision, urinary retention

CIPCAL XT (CALCIUM + VITAMIN D3 + METHYLFOLATE):
- Used for: Calcium deficiency, bone health, nerve function
- Safety: Take with food. Safe for most people
- Risks: Excess causes constipation, kidney stones

AMOXICILLIN / AUGMENTIN:
- Used for: Bacterial infections
- Safety: PRESCRIPTION ONLY. Complete the full course
- Risks: Allergic reactions. Never self-medicate

PANTOPRAZOLE (PAN, PANTOCID):
- Used for: Acid reflux, GERD, stomach ulcers
- Safety: Take 30 min before meals
- Risks: Long-term use reduces B12 and magnesium

CIMETIDINE (HISTAC, CIMETAG, CIMET):
- Used for: Peptic ulcers, GERD, excess stomach acid, heartburn
- Safety: Available OTC for short-term use. Prescription for long-term
- Risks: Headache, dizziness, diarrhoea, dry mouth. Interacts with Metformin
- Storage: Below 25 degrees C, away from moisture

METFORMIN (GLYCOMET, GLUCOPHAGE, GLUMETZA):
- Used for: Type 2 Diabetes, PCOD/PCOS (off-label)
- Safety: Take with meals to reduce stomach upset
- Risks: Nausea, diarrhoea, lactic acidosis (rare). Avoid alcohol

GENERAL RULES:
- NEVER use medicines past their expiry date
- Keep ALL medicines locked away from children
- Never share prescription medicines
- Store below 25 degrees C away from sunlight and moisture
"""

INDIAN_BRANDS_HINT = """
Common Indian brand names reference:
- Cimetidine: Histac, Cimetag, Cimet, Tagamet
- Metformin: Glycomet, Glucophage, Glumetza, Obimet
- Paracetamol: Crocin, Dolo 650, Calpol, Metacin
- Ibuprofen: Brufen, Combiflam, Ibugesic
- Omeprazole: Omez, Ocid, Prilosec
- Pantoprazole: Pan, Pantocid, Pantop
- Azithromycin: Azithral, Zithromax, Azee
- Amoxicillin: Mox, Novamox, Amoxil
- Cetirizine: Cetzine, Alerid, Zyrtec
- Atorvastatin: Atorva, Lipitor, Storvas
- Amlodipine: Amlodac, Amlong, Norvasc
- Ranitidine: Zinetac, Aciloc, Rantac
- Domperidone: Domstal, Motilium, Vomistop
- Ondansetron: Emeset, Zofran, Ondem
- Levocetirizine: Levocet, Xyzal, L-Cet
- Diclofenac: Voveran, Voltaren, Diclonac
- Tramadol: Tramazac, Ultracet, Contramal
- Montelukast: Montair, Singulair, Telekast
"""


class MedicineRAG:
    """
    RAG-powered medicine safety assistant.
    Conversational, helpful, not robotic or over-cautious.

    NOTE: medicine_log.json is NO LONGER used.
    All scan storage is handled by database.py (SQLite).
    User context is passed in via user_context string.
    """

    def __init__(self, api_key: str):
        print("Initialising MedicineRAG...")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.4,
        )

        self.chat_history: list = []
        self.current_user: str  = "there"

        if os.path.exists("vectorstore"):
            print("Loading knowledge base (Davis Drug Guide + Indian DB)...")
            self.vectorstore = FAISS.load_local(
                "vectorstore",
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            manifest_path = "knowledge/manifest.json"
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    m = json.load(f)
                print(f"   {m.get('total_chunks', '?')} chunks | "
                      f"Built: {m.get('built_at', '?')[:10]}")
        else:
            print("No vectorstore found — building fallback...")
            print("   Run build_knowledge.py to load the full Davis Drug Guide!")
            self.vectorstore = self._build_fallback_vectorstore()

    # ── Fallback vectorstore ──────────────────────────────────

    def _build_fallback_vectorstore(self) -> FAISS:
        os.makedirs("knowledge", exist_ok=True)
        with open("knowledge/fallback.txt", "w", encoding="utf-8") as f:
            f.write(FALLBACK_KNOWLEDGE)
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
        chunks   = splitter.create_documents([FALLBACK_KNOWLEDGE])
        store    = FAISS.from_documents(chunks, self.embeddings)
        store.save_local("vectorstore")
        print(f"Fallback built with {len(chunks)} chunks.")
        return store

    # ── RAG retrieval ─────────────────────────────────────────

    def _retrieve_context(self, query: str, k: int = 6) -> str:
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        docs      = retriever.invoke(query)
        parts = []
        for doc in docs:
            source = doc.metadata.get("source", "knowledge base")
            parts.append(f"[{source}]\n{doc.page_content}")
        return "\n\n".join(parts)

    # ── Analyse scanned medicine ──────────────────────────────

    def analyze(self, all_ocr_texts, expiry_status, warnings,
                user_name: str = "", user_context: str = "") -> str:
        if user_name:
            self.current_user = user_name
        user = self.current_user

        ocr_combined = "\n".join(
            f"[{angle}]: {text}" for angle, text in all_ocr_texts.items()
        )

        search_query = f"medicine safety side effects uses storage {ocr_combined[:200]}"
        context      = self._retrieve_context(search_query, k=6)

        patient_context = user_context if user_context else (
            "No health profile on record for this patient."
        )

        system = (
            "You are MedGuard AI — a direct, knowledgeable medicine safety assistant "
            "talking with {user_name}. You speak like a smart, caring friend who knows "
            "medicine — not a warning label, not a robot.\n\n"
            "STRICT RULES:\n"
            "- Say 'consult your doctor' MAXIMUM ONCE in the entire report.\n"
            "- If medicine is NOT expired — state clearly it is safe to use. Do not hedge.\n"
            "- Give real, specific, useful information. Not vague warnings.\n"
            "- NEVER show raw OCR text, rotation labels, or technical extraction details.\n\n"
            "INDIAN BRAND NAMES REFERENCE:\n{brands_hint}\n\n"
            "=== KNOWLEDGE BASE ===\n{context}\n\n"
            "=== PATIENT HEALTH PROFILE & SCAN HISTORY ===\n{patient_context}\n\n"
            "=== OCR TEXT FROM MEDICINE STRIP ===\n{ocr_combined}\n\n"
            "=== EXPIRY STATUS ===\n{expiry_status}\n\n"
            "=== SAFETY FLAGS ===\n{warnings}\n\n"
            "---\n"
            "Write a personalised medicine report for {user_name} with exactly these 6 sections:\n\n"
            "1. MEDICINE NAME\n"
            "   Generic name + Indian brand names from the reference above.\n"
            "   e.g. 'Cimetidine — sold in India as Histac, Cimetag, Cimet'\n\n"
            "2. WHAT IT IS USED FOR\n"
            "   2-3 clear sentences. Be specific about what condition this treats.\n\n"
            "3. SAFETY STATUS\n"
            "   ONE sentence only. Expired / Safe / Unknown expiry.\n"
            "   Do NOT repeat expiry anywhere else.\n\n"
            "4. SIDE EFFECTS TO KNOW\n"
            "   All known side effects in plain language — common and rare.\n"
            "   Then check {user_name}'s profile and call out any patient-specific risks.\n\n"
            "5. STORAGE TIP\n"
            "   1-2 sentences of practical home storage advice.\n\n"
            "6. WHAT {user_name} SHOULD DO\n"
            "   Direct, actionable advice. Tell them when and how they can use it.\n"
            "   Mention ONE specific interaction from their profile if relevant.\n"
            "   If a doctor visit is genuinely needed, say it ONCE — only here.\n\n"
            "Tone: Warm, direct, helpful. Like a friend who studied medicine.\n"
            "Max 320 words total."
        )

        prompt = ChatPromptTemplate.from_template(system)
        chain  = prompt | self.llm
        response = chain.invoke({
            "user_name":       user,
            "context":         context,
            "patient_context": patient_context,
            "ocr_combined":    ocr_combined,
            "expiry_status":   expiry_status,
            "warnings":        "\n".join(warnings) if warnings else "None",
            "brands_hint":     INDIAN_BRANDS_HINT,
        })

        report = response.content
        self.chat_history.append(AIMessage(content=report))
        return report

    # ── Chat ──────────────────────────────────────────────────

    def chat(self, user_message: str, user_name: str = "",
             user_context: str = "") -> str:
        if user_name:
            self.current_user = user_name
        user = self.current_user

        context = self._retrieve_context(user_message, k=5)

        patient_context = user_context if user_context else (
            "No health profile on record for this patient."
        )

        history_str = ""
        for msg in self.chat_history[-8:]:
            if isinstance(msg, HumanMessage):
                history_str += f"{user}: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_str += f"MedGuard AI: {msg.content}\n"

        system = (
            "You are MedGuard AI — a helpful, direct medicine safety assistant "
            "talking with {user_name}. You speak like a knowledgeable friend.\n\n"
            "INDIAN BRAND NAMES REFERENCE:\n{brands_hint}\n\n"
            "=== KNOWLEDGE BASE ===\n{context}\n\n"
            "=== PATIENT HEALTH PROFILE & SCAN HISTORY ===\n{patient_context}\n\n"
            "=== CONVERSATION SO FAR ===\n{history}\n\n"
            "{user_name}: {question}\n\n"
            "Rules:\n"
            "- Answer directly and helpfully\n"
            "- Check patient profile for conditions, allergies, current medicines\n"
            "- Flag relevant interactions naturally in your answer\n"
            "- If medicine is NOT expired — say it is fine to use. Stop warning.\n"
            "- List ALL side effects if asked\n"
            "- Say 'consult your doctor' maximum ONCE per response\n"
            "- NEVER show raw OCR text or technical extraction details\n"
            "- Under 180 words unless listing side effects\n"
            "- Sound like a person, not a disclaimer"
        )

        prompt   = ChatPromptTemplate.from_template(system)
        chain    = prompt | self.llm
        response = chain.invoke({
            "user_name":       user,
            "context":         context,
            "patient_context": patient_context,
            "history":         history_str,
            "question":        user_message,
            "brands_hint":     INDIAN_BRANDS_HINT,
        })

        self.chat_history.append(HumanMessage(content=user_message))
        self.chat_history.append(AIMessage(content=response.content))
        return response.content