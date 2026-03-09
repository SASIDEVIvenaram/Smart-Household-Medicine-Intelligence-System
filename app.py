# app.py
# Smart Household Medicine Intelligence System
# Streamlit Web Application (Full Frontend)
#
# Install:
#   pip install streamlit requests Pillow
#
# Run:
#   streamlit run app.py
#   (make sure main.py / uvicorn is running on port 8000)

import streamlit as st
import requests
from PIL import Image
import io
import json
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Smart Medicine Safety System",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 { color: #e94560; font-size: 2.4rem; margin: 0; }
    .main-header p  { color: #a8b2d8; font-size: 1rem; margin-top: 0.5rem; }

    .status-safe    { background:#0d2e1a; border-left:5px solid #00e676;
                      padding:1rem; border-radius:8px; color:#00e676; }
    .status-expired { background:#2e0d0d; border-left:5px solid #f44336;
                      padding:1rem; border-radius:8px; color:#f44336; }
    .status-warning { background:#2e2000; border-left:5px solid #ffc107;
                      padding:1rem; border-radius:8px; color:#ffc107; }
    .status-unknown { background:#1a1a2e; border-left:5px solid #607d8b;
                      padding:1rem; border-radius:8px; color:#90a4ae; }

    .report-box {
        background:#0f1929; border:1px solid #1e3a5f;
        border-radius:12px; padding:1.5rem;
        font-family: 'Segoe UI', sans-serif;
        line-height: 1.7; color: #c8d8e8;
    }
    .warning-item {
        background:#1a2a1a; border-left:4px solid #ff9800;
        padding:0.6rem 1rem; margin:0.4rem 0; border-radius:4px;
        color:#ffcc80;
    }
    .chat-user      { background:#1e3a5f; border-radius:12px 12px 4px 12px;
                      padding:0.8rem 1.2rem; margin:0.5rem 0; color:#e0f0ff; }
    .chat-assistant { background:#0f2a1a; border-radius:4px 12px 12px 12px;
                      padding:0.8rem 1.2rem; margin:0.5rem 0; color:#c8ffc8; }

    .stButton > button {
        background: linear-gradient(135deg,#e94560,#c0392b);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: bold;
        transition: all 0.3s;
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 4px 16px rgba(233,69,96,0.4); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>💊 Smart Household Medicine Intelligence System</h1>
        <p>AI-powered medicine safety checker using YOLO · PaddleOCR · GenAI + RAG</p>
        <p style="color:#607d8b;font-size:0.85rem;">
            Scan medicine images to check expiry, safety warnings, and get AI explanations
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Sidebar — navigation
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    page = st.radio(
        "",
        ["🔬 Scan Medicine", "💬 Chat Assistant", "📋 Scan History"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        """
        **Pipeline:**
        1. 📷 Image upload
        2. 🔍 YOLO detection
        3. 📝 PaddleOCR (4 rotations)
        4. 🛡️ Safety rule check
        5. 🤖 GenAI + RAG report

        **Safety focus only** — no dosage or diagnosis.
        """
    )


# ─────────────────────────────────────────────────────────────
# Helper — call API
# ─────────────────────────────────────────────────────────────
def api_analyze(image_bytes: bytes, filename: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/analyze",
            files={"file": (filename, image_bytes, "image/jpeg")},
            timeout=120,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error {resp.status_code}: {resp.json().get('detail', resp.text)}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure `uvicorn main:app` is running on port 8000.")
    return None


def api_chat(message: str) -> str | None:
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={"message": message},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json()["reply"]
        st.error(f"Chat API error: {resp.json().get('detail','')}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API.")
    return None


def api_history() -> list[dict]:
    try:
        resp = requests.get(f"{API_BASE}/history", timeout=30)
        if resp.status_code == 200:
            return resp.json().get("log", [])
    except Exception:
        pass
    return []


def status_class(status: str) -> str:
    s = status.upper()
    if "EXPIRED" in s:
        return "status-expired"
    elif "EXPIRING SOON" in s or "WARNING" in s:
        return "status-warning"
    elif "SAFE" in s:
        return "status-safe"
    return "status-unknown"


# ─────────────────────────────────────────────────────────────
# PAGE: Scan Medicine
# ─────────────────────────────────────────────────────────────
if "Scan" in page:
    st.markdown("## 🔬 Scan a Medicine")
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 📤 Upload Image")
        uploaded = st.file_uploader(
            "Upload a medicine strip, bottle, or packaging",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded image", use_container_width=True)

            if st.button("🚀 Analyse Medicine", use_container_width=True):
                with st.spinner("🔄 Analysing — YOLO → PaddleOCR → AI…"):
                    img_bytes = uploaded.getvalue()
                    result    = api_analyze(img_bytes, uploaded.name)
                    if result:
                        st.session_state.last_result = result

    with col2:
        st.markdown("### 📊 Analysis Result")
        result = st.session_state.last_result

        if result is None:
            st.info("Upload a medicine image and click **Analyse Medicine** to see results.")
        else:
            # Expiry status badge
            st.markdown(
                f'<div class="{status_class(result["expiry_status"])}">'
                f'<strong>⏰ Expiry Status</strong><br>{result["expiry_status"]}'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown("")

            # Key info
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("💊 Medicine", result.get("medicine_name") or "Unknown")
            with col_b:
                risk = result.get("risk_level", "UNKNOWN")
                colour = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(risk, "⚪")
                st.metric("⚠️ Risk Level", f"{colour} {risk}")

            if result.get("expiry_date"):
                st.markdown(f"**📅 Expiry Date detected:** `{result['expiry_date']}`")

            # Safety warnings
            if result.get("safety_warnings"):
                st.markdown("**🛡️ Safety Warnings:**")
                for w in result["safety_warnings"]:
                    st.markdown(
                        f'<div class="warning-item">{w}</div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("")

            # AI report
            st.markdown("**🤖 AI Safety Report:**")
            st.markdown(
                f'<div class="report-box">{result["ai_report"].replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True,
            )

            # Raw OCR
            with st.expander("🔍 Raw OCR Text"):
                st.code(result.get("extracted_text", ""), language="text")


# ─────────────────────────────────────────────────────────────
# PAGE: Chat Assistant
# ─────────────────────────────────────────────────────────────
elif "Chat" in page:
    st.markdown("## 💬 Medicine Safety Chat Assistant")
    st.info(
        "Ask anything about your medicines. "
        "The assistant remembers all previously scanned medicines.",
        icon="ℹ️",
    )

    # Display conversation
    for msg in st.session_state.chat_messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-user">👤 <strong>You:</strong> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-assistant">🤖 <strong>Assistant:</strong> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # Input
    user_msg = st.chat_input("Ask about medicine safety…")
    if user_msg:
        st.session_state.chat_messages.append({"role": "user", "content": user_msg})
        with st.spinner("🤖 Thinking…"):
            reply = api_chat(user_msg)
        if reply:
            st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_messages = []
        st.rerun()


# ─────────────────────────────────────────────────────────────
# PAGE: Scan History
# ─────────────────────────────────────────────────────────────
elif "History" in page:
    st.markdown("## 📋 Medicine Scan History")
    log = api_history()

    if not log:
        st.info("No medicines scanned yet. Go to **Scan Medicine** to start.")
    else:
        st.success(f"Found **{len(log)}** scanned medicine(s).")
        for i, entry in enumerate(reversed(log), 1):
            with st.expander(
                f"#{i}  {entry.get('medicine','Unknown')}  —  {entry.get('date_scanned','')}"
            ):
                cols = st.columns(2)
                with cols[0]:
                    st.markdown(f"**💊 Medicine:** {entry.get('medicine','N/A')}")
                    st.markdown(f"**📅 Scanned:** {entry.get('date_scanned','N/A')}")
                with cols[1]:
                    st.markdown(
                        f'<div class="{status_class(entry.get("expiry",""))}">'
                        f'{entry.get("expiry","N/A")}</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown("**📄 Safety Report:**")
                st.markdown(
                    f'<div class="report-box">'
                    f'{str(entry.get("report","")).replace(chr(10),"<br>")}'
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#607d8b;font-size:0.8rem;">'
    "Smart Household Medicine Intelligence System · "
    "Saveetha Engineering College · Dept. of AI & Data Science · 2026"
    "</p>",
    unsafe_allow_html=True,
)