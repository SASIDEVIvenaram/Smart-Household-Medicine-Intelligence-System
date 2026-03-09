# genai.py
# Smart Household Medicine Intelligence System
# GenAI + RAG Module (Groq LLaMA-3.3 + FAISS + HuggingFace Embeddings)
#
# Install:
#   pip install langchain langchain-community langchain-groq
#   pip install langchain-huggingface faiss-cpu sentence-transformers

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
import os
import json
from datetime import datetime


# ─────────────────────────────────────────────────────────────
# Verified medical knowledge base (kept deliberately concise
# to stay within model context window)
# ─────────────────────────────────────────────────────────────
MEDICINE_KNOWLEDGE = """
MEDICINE SAFETY AND USAGE GUIDELINES

PANTOPRAZOLE (PAN, PANPLUS, PANTOCID, PANTOP):
- Used for: Acid reflux, GERD, stomach ulcers, heartburn
- Class: Proton pump inhibitor (PPI)
- Safety: Generally safe; take 30 min before meals
- Risks: Long-term use may reduce bone density and magnesium levels
- Keep away from children

PARACETAMOL (CROCIN, DOLO, CALPOL, TYLENOL):
- Used for: Fever, mild-to-moderate pain, headache
- Class: Analgesic and antipyretic
- Safety: Safe at normal doses (500 mg–1 g per dose for adults)
- Risks: Severe liver damage in overdose; do not exceed 4 g/day
- Alcohol increases liver risk

AMOXICILLIN:
- Used for: Bacterial infections (ear, throat, urinary, skin)
- Class: Antibiotic – Penicillin group
- Safety: Prescription only; complete the full course
- Risks: Allergic reactions (rash, anaphylaxis in rare cases)
- Never self-medicate with antibiotics

AZITHROMYCIN (AZEE, ZITHROMAX):
- Used for: Respiratory infections, skin and soft-tissue infections
- Class: Antibiotic – Macrolide group
- Safety: Prescription only; short 3–5 day courses
- Risks: QT interval prolongation (heart rhythm) in rare cases
- Inform doctor of existing heart conditions

CETIRIZINE (ZYRTEC, ALERID, CETZINE):
- Used for: Allergies, hay fever, urticaria (hives), itching
- Class: Second-generation antihistamine
- Safety: Generally safe; may cause mild drowsiness
- Avoid driving or operating machinery

METFORMIN (GLUCOPHAGE, GLYCOMET):
- Used for: Type 2 diabetes management
- Class: Biguanide antidiabetic
- Safety: Prescription only; take with food to reduce GI side effects
- Risks: Lactic acidosis (rare); avoid in kidney disease

ATORVASTATIN (LIPITOR, ATORVA, TONACT):
- Used for: High cholesterol (hyperlipidaemia)
- Class: Statin
- Safety: Prescription only; best taken at bedtime
- Risks: Muscle pain/weakness (myopathy); report unexplained muscle aches

GENERAL EXPIRY DATE RULES:
- NEVER use medicines past their expiry date
- Expired medicines may lose potency or become chemically harmful
- Liquid medicines degrade faster than tablets or capsules
- Partially used strips should be checked individually
- Store at room temperature below 25 °C, away from sunlight and humidity
- Refrigerate insulin, vaccines, and biologicals (2–8 °C)

CHILD SAFETY:
- Lock ALL medicines away from children at all times
- Iron/ferrous tablets are highly toxic to children even in small amounts
- Never call medicine "candy" to a child
- Common poisonings: paracetamol, iron, sleeping pills, heart medicines

ANTIBIOTIC STEWARDSHIP:
- Never share prescription antibiotics with others
- Do not stop antibiotics early even if feeling better
- Antibiotic resistance is a global health emergency
- Self-medication with antibiotics can be life-threatening

PRESCRIPTION RULES:
- Do not reuse old prescriptions without consulting a doctor
- Do not share prescription medicines (e.g., antihypertensives, antidiabetics)

SAFE DISPOSAL:
- Return expired or unused medicines to a pharmacy disposal bin
- Do NOT flush medicines down the toilet
- Do NOT crush and throw in household bin
"""


class MedicineRAG:
    """
    Retrieval-Augmented Generation system for medicine safety.
    - Embeddings: sentence-transformers/all-MiniLM-L6-v2 (free, local)
    - Vector DB:  FAISS (free, local)
    - LLM:        Groq llama-3.3-70b-versatile (free tier)
    """

    def __init__(self, api_key: str):
        print("🤖 Initialising MedicineRAG…")

        # Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # LLM via Groq
        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.3,
        )

        # Chat history (in-memory, last N turns)
        self.chat_history: list = []

        # Persistent medicine scan log
        self.medicine_log: list[dict] = self._load_log()

        # Vector store
        if os.path.exists("vectorstore"):
            print("📚 Loading existing knowledge base from disk…")
            self.vectorstore = FAISS.load_local(
                "vectorstore",
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            print("📚 Building knowledge base (first run)…")
            self.vectorstore = self._build_vectorstore()

    # ─────────────────────────────────────────
    # Medicine log (persistent JSON)
    # ─────────────────────────────────────────

    @staticmethod
    def _log_path() -> str:
        return "medicine_log.json"

    def _load_log(self) -> list[dict]:
        path = self._log_path()
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return []

    def _save_log(self) -> None:
        with open(self._log_path(), "w") as f:
            json.dump(self.medicine_log, f, indent=2)

    def add_to_log(
        self, medicine_name: str, expiry_status: str, safety_report: str
    ) -> None:
        entry = {
            "date_scanned": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "medicine":     medicine_name,
            "expiry":       expiry_status,
            "report":       safety_report,
        }
        self.medicine_log.append(entry)
        self._save_log()
        print(f"💾 Saved to medicine log: {medicine_name}")

    def get_log_summary(self) -> str:
        if not self.medicine_log:
            return "No medicines scanned yet."
        summary = "Previously scanned medicines (most recent 10):\n"
        for entry in self.medicine_log[-10:]:
            summary += (
                f"  • {entry['date_scanned']}: "
                f"{entry['medicine']} → {entry['expiry']}\n"
            )
        return summary

    # ─────────────────────────────────────────
    # Knowledge base
    # ─────────────────────────────────────────

    def _build_vectorstore(self) -> FAISS:
        os.makedirs("knowledge", exist_ok=True)
        with open("knowledge/medicine_safety.txt", "w") as f:
            f.write(MEDICINE_KNOWLEDGE)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=60
        )
        chunks = splitter.create_documents([MEDICINE_KNOWLEDGE])
        store = FAISS.from_documents(chunks, self.embeddings)
        store.save_local("vectorstore")
        print(f"✅ Knowledge base built with {len(chunks)} chunks.")
        return store

    def _retrieve_context(self, query: str, k: int = 4) -> str:
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(query)
        return "\n".join(doc.page_content for doc in docs)

    # ─────────────────────────────────────────
    # Analyse a scanned medicine
    # ─────────────────────────────────────────

    def analyze(
        self,
        all_ocr_texts: dict[str, str],
        expiry_status: str,
        warnings: list[str],
    ) -> str:
        """Generate a safety report after a scan."""

        ocr_combined = "\n".join(
            f"[{angle}]: {text}" for angle, text in all_ocr_texts.items()
        )
        context     = self._retrieve_context(f"medicine safety {ocr_combined[:120]}")
        log_summary = self.get_log_summary()

        prompt = ChatPromptTemplate.from_template("""
You are a personal medicine safety assistant for a household user.
Use ONLY the verified knowledge provided below. Do NOT invent information.

=== VERIFIED MEDICAL KNOWLEDGE ===
{context}

=== USER'S MEDICINE SCAN HISTORY ===
{log_summary}

=== OCR RESULTS (4 rotations) ===
{ocr_combined}

=== EXPIRY STATUS ===
{expiry_status}

=== RULE-BASED SAFETY WARNINGS ===
{warnings}

Please produce a concise safety report with exactly these 6 sections:

1. MEDICINE NAME: Identify from OCR text
2. WHAT IT IS USED FOR: Simple 1-sentence explanation
3. SAFETY STATUS: Safe / Expired / Warning — and why
4. RISKS TO KNOW: Key risks or side effects to be aware of
5. STORAGE TIP: How and where to store this medicine
6. ACTION: What the user should do right now

Rules:
- Do NOT recommend dosages
- Do NOT provide medical diagnosis
- Be simple and clear for a non-medical household user
- Maximum 200 words total
- Friendly, helpful tone
""")

        chain    = prompt | self.llm
        response = chain.invoke({
            "context":       context,
            "log_summary":   log_summary,
            "ocr_combined":  ocr_combined,
            "expiry_status": expiry_status,
            "warnings":      "\n".join(warnings),
        })

        report = response.content

        # Extract medicine name for log
        medicine_name = "Unknown"
        for line in report.splitlines():
            if "MEDICINE NAME" in line.upper() and ":" in line:
                medicine_name = line.split(":", 1)[-1].strip()
                break

        self.add_to_log(medicine_name, expiry_status, report)
        self.chat_history.append(AIMessage(content=report))

        return report

    # ─────────────────────────────────────────
    # Chat with memory
    # ─────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """Interactive chatbot with conversation + scan history memory."""

        context     = self._retrieve_context(user_message, k=3)
        log_summary = self.get_log_summary()

        # Last 6 turns
        history_str = ""
        for msg in self.chat_history[-6:]:
            if isinstance(msg, HumanMessage):
                history_str += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_str += f"Assistant: {msg.content}\n"

        prompt = ChatPromptTemplate.from_template("""
You are a helpful personal medicine safety chatbot.
You remember all medicines the user has scanned before.
Answer questions using verified knowledge only.

=== VERIFIED MEDICAL KNOWLEDGE ===
{context}

=== USER'S SCANNED MEDICINE HISTORY ===
{log_summary}

=== CONVERSATION HISTORY ===
{history}

User: {question}

Rules:
- Reference scan history where relevant
- Do NOT give dosage or diagnosis
- Safety awareness only
- Friendly and concise (max 150 words)
""")

        chain    = prompt | self.llm
        response = chain.invoke({
            "context":     context,
            "log_summary": log_summary,
            "history":     history_str,
            "question":    user_message,
        })

        self.chat_history.append(HumanMessage(content=user_message))
        self.chat_history.append(AIMessage(content=response.content))

        return response.content