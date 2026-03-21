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
from datetime import datetime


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

GENERAL RULES:
- NEVER use medicines past their expiry date
- Keep ALL medicines locked away from children
- Never share prescription medicines
- Store below 25 degrees C away from sunlight and moisture
"""


class MedicineRAG:
    """
    RAG-powered medicine safety assistant.
    Conversational, helpful, not robotic or over-cautious.
    """

    def __init__(self, api_key: str):
        print("🤖 Initialising MedicineRAG…")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.4,
        )

        self.chat_history: list = []
        self.medicine_log: list[dict] = self._load_log()
        self.current_user: str = "there"

        if os.path.exists("vectorstore"):
            print("📚 Loading knowledge base (Davis Drug Guide + Indian DB)…")
            self.vectorstore = FAISS.load_local(
                "vectorstore",
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            manifest_path = "knowledge/manifest.json"
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    m = json.load(f)
                print(f"   📦 {m.get('total_chunks', '?')} chunks | "
                      f"Built: {m.get('built_at', '?')[:10]}")
        else:
            print("📚 No vectorstore found — building fallback…")
            print("   ⚠️  Run build_knowledge.py to load the full Davis Drug Guide!")
            self.vectorstore = self._build_fallback_vectorstore()

    # ── Medicine log ──────────────────────────────────────────

    @staticmethod
    def _log_path() -> str:
        return "medicine_log.json"

    def _load_log(self) -> list[dict]:
        path = self._log_path()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_log(self) -> None:
        with open(self._log_path(), "w", encoding="utf-8") as f:
            json.dump(self.medicine_log, f, indent=2)

    def add_to_log(self, medicine_name, expiry_status, safety_report, user_name=""):
        entry = {
            "date_scanned": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "medicine":     medicine_name,
            "expiry":       expiry_status,
            "report":       safety_report,
            "scanned_by":   user_name or self.current_user,
        }
        self.medicine_log.append(entry)
        self._save_log()
        print(f"💾 Saved: {medicine_name} (by {entry['scanned_by']})")

    def get_log_summary(self) -> str:
        if not self.medicine_log:
            return "No medicines scanned yet."
        summary = "Previously scanned medicines:\n"
        for entry in self.medicine_log[-10:]:
            by = f" by {entry.get('scanned_by','')}" if entry.get("scanned_by") else ""
            summary += f"  - {entry['date_scanned']}{by}: {entry['medicine']} -> {entry['expiry']}\n"
        return summary

    # ── Fallback vectorstore ──────────────────────────────────

    def _build_fallback_vectorstore(self) -> FAISS:
        os.makedirs("knowledge", exist_ok=True)
        with open("knowledge/fallback.txt", "w", encoding="utf-8") as f:
            f.write(FALLBACK_KNOWLEDGE)
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
        chunks   = splitter.create_documents([FALLBACK_KNOWLEDGE])
        store    = FAISS.from_documents(chunks, self.embeddings)
        store.save_local("vectorstore")
        print(f"✅ Fallback built with {len(chunks)} chunks.")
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

    def analyze(self, all_ocr_texts, expiry_status, warnings, user_name="") -> str:

        if user_name:
            self.current_user = user_name
        user = self.current_user

        ocr_combined = "\n".join(
            f"[{angle}]: {text}" for angle, text in all_ocr_texts.items()
        )

        search_query = f"medicine safety side effects uses storage {ocr_combined[:200]}"
        context      = self._retrieve_context(search_query, k=6)
        log_summary  = self.get_log_summary()

        prompt = ChatPromptTemplate.from_template("""
You are MedGuard AI — a friendly, knowledgeable medicine safety assistant talking
with {user_name}. You speak like a helpful, informed friend — not like a warning label.

Your knowledge is from the Davis Drug Guide for Nurses (11th edition) and a
verified Indian medicine database. Always use plain simple English.
Use Indian brand names where possible (Crocin, Dolo, Augmentin, Atorva, etc.)

=== KNOWLEDGE BASE (Davis Drug Guide + Indian DB) ===
{context}

=== {user_name}'s SCAN HISTORY ===
{log_summary}

=== OCR TEXT FROM THE MEDICINE STRIP ===
{ocr_combined}

=== EXPIRY STATUS (calculated from OCR date) ===
{expiry_status}

=== RULE-BASED SAFETY FLAGS ===
{warnings}

---
Write a scan report for {user_name} with these 6 sections.
Be natural and conversational — like a knowledgeable friend explaining it:

1. MEDICINE NAME: Name + common Indian brand names

2. WHAT IT IS USED FOR: What does this medicine actually do? 
   Be specific and helpful. e.g. "This is the tablet people 
   commonly take for fever and body pain — like during a cold or flu."

3. SAFETY STATUS:
   - If EXPIRED: Clearly say it's expired and NOT safe to use.
   - If NOT EXPIRED: Say it's fine to use. Don't over-warn.
     e.g. "You can take this — it's a very common medicine."
   - If expiry date seems wrong or OCR misread it, say so honestly.

4. SIDE EFFECTS TO KNOW: List ALL relevant side effects from the 
   knowledge base — be thorough here. Don't just say "a few risks."
   Include both common and rare ones in simple language.
   Also mention: if someone has diabetes / kidney disease / liver 
   disease / heart problems / is pregnant — should they be careful?

5. STORAGE TIP: Simple practical advice for storing at home.

6. ACTION FOR {user_name}: 
   - If safe: "You can take this for [use]. If you have [condition], 
     check with your doctor first."
   - If expired: "Please don't use this — dispose of it safely."
   - Always mention when a doctor should be consulted.

Tone rules:
- Talk TO {user_name} directly, mention their name naturally once or twice
- DO NOT repeat expiry warnings more than once
- DO NOT be preachy or over-cautious for non-expired medicines  
- DO NOT recommend specific dosages
- Be like a smart friend who knows medicine — helpful, clear, honest
- Max 280 words
""")

        chain    = prompt | self.llm
        response = chain.invoke({
            "user_name":     user,
            "context":       context,
            "log_summary":   log_summary,
            "ocr_combined":  ocr_combined,
            "expiry_status": expiry_status,
            "warnings":      "\n".join(warnings) if warnings else "None",
        })

        report = response.content

        medicine_name = "Unknown"
        for line in report.splitlines():
            if "MEDICINE NAME" in line.upper() and ":" in line:
                medicine_name = line.split(":", 1)[-1].strip()
                break

        self.add_to_log(medicine_name, expiry_status, report, user)
        self.chat_history.append(AIMessage(content=report))

        return report

    # ── Chat ──────────────────────────────────────────────────

    def chat(self, user_message: str, user_name: str = "") -> str:

        if user_name:
            self.current_user = user_name
        user = self.current_user

        context     = self._retrieve_context(user_message, k=5)
        log_summary = self.get_log_summary()

        history_str = ""
        for msg in self.chat_history[-8:]:
            if isinstance(msg, HumanMessage):
                history_str += f"{user}: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_str += f"MedGuard AI: {msg.content}\n"

        prompt = ChatPromptTemplate.from_template("""
You are MedGuard AI — a helpful, friendly medicine safety chatbot talking with {user_name}.
You speak like a knowledgeable friend, not a robot or a warning label.

Knowledge source: Davis Drug Guide for Nurses (11th ed.) + Indian medicine database.
Always use plain English. Use Indian brand names where possible.

=== KNOWLEDGE BASE ===
{context}

=== {user_name}'s SCAN HISTORY ===
{log_summary}

=== CONVERSATION SO FAR ===
{history}

{user_name}: {question}

How to respond:
- Be natural and conversational — like texting a knowledgeable friend
- Answer the actual question asked, directly and helpfully
- If they ask what the knowledge base contains — tell them specifically
  what medicines and topics are covered
- If they ask about a medicine's side effects — list ALL of them properly
- If they correct you (e.g. "the expiry is actually 2026") — acknowledge
  it, update your understanding, and give appropriate advice
- If a medicine is NOT expired — say it's okay to use, don't keep warning
- If someone has a health condition (diabetes, kidney issues, etc.) —
  mention relevant precautions naturally, not as a lecture
- Reference their scan history when it's relevant and helpful
- Do NOT give specific dosage advice
- Do NOT repeat the same warning over and over
- If you don't know something — say so honestly
- Keep it under 180 words unless a detailed list is needed
- Sound like a person, not a medical disclaimer
""")

        chain    = prompt | self.llm
        response = chain.invoke({
            "user_name":   user,
            "context":     context,
            "log_summary": log_summary,
            "history":     history_str,
            "question":    user_message,
        })

        self.chat_history.append(HumanMessage(content=user_message))
        self.chat_history.append(AIMessage(content=response.content))

        return response.content