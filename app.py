# app.py
# MedGuard AI — Full Width UI, Fixed Markdown, No Gaps
# Run: streamlit run app.py

import streamlit as st
import requests
from PIL import Image
import io
from datetime import datetime

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="MedGuard AI",
    page_icon="💊",
    layout="wide",          # FULL SCREEN
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=DM+Mono:wght@400;500&display=swap');

section[data-testid="stSidebar"] { display: none !important; }
#MainMenu, footer, header { visibility: hidden; }

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: #0a0c10;
    color: #e2e8f0;
}

/* Full width, minimal padding */
.block-container {
    max-width: 100% !important;
    padding: 1.5rem 3rem 4rem 3rem !important;
}

/* Header */
.app-header {
    padding: 1.5rem 0 1rem 0;
}
.app-header h1 {
    font-size: 1.9rem;
    font-weight: 700;
    color: #00e5c0;
    margin: 0;
}
.app-header .sub {
    color: #475569;
    font-size: 0.8rem;
    margin-top: 0.3rem;
    font-family: 'DM Mono', monospace;
}
.app-header .greeting {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-top: 0.4rem;
    font-weight: 600;
}

/* Status banners */
.status-safe    { background:#0d2e1a; border-left:4px solid #00e5c0; padding:0.8rem 1.2rem; border-radius:10px; color:#00e5c0; font-weight:600; margin:0.6rem 0; }
.status-expired { background:#2e0d0d; border-left:4px solid #ff4d6d; padding:0.8rem 1.2rem; border-radius:10px; color:#ff4d6d; font-weight:600; margin:0.6rem 0; }
.status-warning { background:#2e1f00; border-left:4px solid #ffb347; padding:0.8rem 1.2rem; border-radius:10px; color:#ffb347; font-weight:600; margin:0.6rem 0; }
.status-unknown { background:#111827;  border-left:4px solid #475569; padding:0.8rem 1.2rem; border-radius:10px; color:#94a3b8; font-weight:600; margin:0.6rem 0; }

/* Metric cards */
.metrics-row {
    display: flex;
    gap: 0.75rem;
    margin: 0.75rem 0;
}
.metric-box {
    flex: 1;
    background: #111827;
    border: 1px solid #1e2535;
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.metric-box .val { font-size: 0.95rem; font-weight: 700; color: #e2e8f0; }
.metric-box .lbl { font-size: 0.62rem; color: #475569; font-family: 'DM Mono', monospace; text-transform: uppercase; letter-spacing: 1px; margin-top: 0.2rem; }

/* Section label */
.sec-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #334155;
    margin: 1.2rem 0 0.4rem 0;
}

/* Warning pills */
.warn-pill {
    background: rgba(255,179,71,0.07);
    border-left: 3px solid #ffb347;
    border-radius: 0 8px 8px 0;
    padding: 0.5rem 1rem;
    margin: 0.25rem 0;
    color: #ffd580;
    font-size: 0.85rem;
    line-height: 1.5;
}

/* Report — use st.markdown natively, no custom box needed */
.report-text {
    background: #0f1929;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    font-size: 0.9rem;
    line-height: 1.75;
    color: #cbd5e1;
}

/* Chat bubbles */
.chat-you {
    background: rgba(0,229,192,0.07);
    border: 1px solid rgba(0,229,192,0.18);
    border-radius: 14px 14px 4px 14px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
    color: #e2e8f0;
    font-size: 0.9rem;
    line-height: 1.6;
}
.chat-ai {
    background: #111827;
    border: 1px solid #1e2535;
    border-radius: 4px 14px 14px 14px;
    padding: 0.7rem 1rem;
    margin: 0.3rem 0;
    color: #cbd5e1;
    font-size: 0.9rem;
    line-height: 1.6;
}
.chat-lbl {
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #334155;
    margin-bottom: 0.1rem;
    margin-top: 0.5rem;
}

/* Divider */
.divider { border: none; border-top: 1px solid #1e2535; margin: 1.5rem 0; }

/* Welcome box */
.welcome-box {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    max-width: 480px;
    margin: 4rem auto;
}
.welcome-box h2 { color: #00e5c0; font-size: 1.5rem; margin-bottom: 0.4rem; }
.welcome-box p  { color: #64748b; font-size: 0.88rem; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00e5c0, #00b89c) !important;
    color: #0a0c10 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-family: 'Sora', sans-serif !important;
}
.stButton > button:hover {
    box-shadow: 0 4px 16px rgba(0,229,192,0.25) !important;
    transform: translateY(-1px) !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
for k, v in [
    ("user_name", None),
    ("chat_messages", []),
    ("last_result", None),
    ("scan_history", []),
    ("page", "scan"),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def api_analyze(image_bytes, filename):
    try:
        resp = requests.post(
            f"{API_BASE}/analyze",
            files={"file": (filename, image_bytes, "image/jpeg")},
            timeout=300,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error {resp.status_code}: {resp.json().get('detail', resp.text)}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Run: `uvicorn main:app --port 8000`")
    except requests.exceptions.ReadTimeout:
        st.error("⏱️ Timed out — model still loading. Try again in 30 seconds.")
    return None

def api_chat(message, user_name):
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={"message": message, "user_name": user_name},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json()["reply"]
        st.error(f"Chat error: {resp.json().get('detail','')}")
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API.")
    return None

def api_history():
    try:
        resp = requests.get(f"{API_BASE}/history", timeout=30)
        if resp.status_code == 200:
            return resp.json().get("log", [])
    except Exception:
        pass
    return []

def status_cls(s):
    s = (s or "").upper()
    if "EXPIRED" in s:   return "status-expired"
    if "EXPIRING" in s:  return "status-warning"
    if "SAFE" in s:      return "status-safe"
    return "status-unknown"

def render_report(text):
    """Render AI report as clean markdown — no raw HTML, no gaps."""
    # Strip leading/trailing whitespace per line, remove excess blank lines
    lines = text.split("\n")
    cleaned = []
    prev_blank = False
    for line in lines:
        stripped = line.strip()
        is_blank = stripped == ""
        if is_blank and prev_blank:
            continue  # remove double blank lines
        cleaned.append(stripped)
        prev_blank = is_blank
    return "\n".join(cleaned)

def render_chat_message(text):
    """Clean chat message — preserve markdown bold/italic."""
    return text.strip()

# ─────────────────────────────────────────────────────────────
# NAME ENTRY SCREEN
# ─────────────────────────────────────────────────────────────
if not st.session_state.user_name:
    st.markdown("""
    <div class="app-header">
        <h1>💊 MedGuard AI</h1>
        <div class="sub">Smart Household Medicine Intelligence System</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="welcome-box">
        <h2>👋 Welcome!</h2>
        <p>Enter your name so I can personalize your medicine safety experience.</p>
    </div>""", unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns([2, 2, 2])
    with col_b:
        name_input = st.text_input("Your name", placeholder="e.g. Sasidevi",
                                   label_visibility="collapsed")
        if st.button("Get Started →", use_container_width=True):
            if name_input.strip():
                st.session_state.user_name = name_input.strip()
                st.session_state.chat_messages = [{
                    "role": "ai",
                    "content": (
                        f"Hi {name_input.strip()}! 👋 I'm MedGuard AI. "
                        "Scan a medicine and I'll check if it's safe to use. "
                        "You can also ask me anything about medicines!"
                    )
                }]
                st.rerun()
            else:
                st.warning("Please enter your name.")
    st.stop()

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
name = st.session_state.user_name
hour = datetime.now().hour
greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"

st.markdown(f"""
<div class="app-header">
    <h1>💊 MedGuard AI</h1>
    <div class="greeting">{greeting}, {name}! 👤</div>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# NAV
# ─────────────────────────────────────────────────────────────
col_n1, col_n2, col_n3, col_spacer = st.columns([1.2, 1.2, 0.8, 6])
with col_n1:
    if st.button("🔬 Scan Medicine", use_container_width=True):
        st.session_state.page = "scan"
        st.rerun()
with col_n2:
    if st.button("📋 Scan History", use_container_width=True):
        st.session_state.page = "history"
        st.rerun()
with col_n3:
    if st.button("🚪 Logout", use_container_width=True):
        for k in ["user_name", "last_result", "scan_history"]:
            st.session_state[k] = None if k != "scan_history" else []
        st.session_state.chat_messages = []
        st.session_state.page = "scan"
        st.rerun()

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: SCAN
# ─────────────────────────────────────────────────────────────
if st.session_state.page == "scan":

    uploaded = st.file_uploader(
        "Upload medicine strip, bottle or packaging — JPG · PNG · WEBP",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="visible",
    )

    if uploaded:
        img_bytes = uploaded.getvalue()
        img = Image.open(io.BytesIO(img_bytes))

        # Two column layout: image left, results right
        col_left, col_right = st.columns([1, 1.6], gap="large")

        with col_left:
            st.markdown('<div class="sec-label">📸 Uploaded Image</div>', unsafe_allow_html=True)
            st.image(img, use_column_width=True, caption=uploaded.name)
            analyse_clicked = st.button("🚀 Analyse Medicine", use_container_width=True)

        with col_right:
            st.markdown('<div class="sec-label">📊 Analysis Result</div>', unsafe_allow_html=True)

            if analyse_clicked:
                with st.spinner(f"Analysing for {name}…"):
                    result = api_analyze(img_bytes, uploaded.name)
                    if result:
                        st.session_state.last_result = result
                        st.session_state.scan_history.append({
                            "result": result,
                            "image_bytes": img_bytes,
                            "filename": uploaded.name,
                            "scanned_at": datetime.now().strftime("%d %b %Y, %H:%M"),
                        })
                        med = result.get("medicine_name", "Unknown")
                        exp = result.get("expiry_status", "")
                        st.session_state.chat_messages.append({
                            "role": "ai",
                            "content": (
                                f"✅ I just analysed **{med}** for you, {name}! "
                                f"Expiry: **{exp}**. "
                                "Ask me anything about this medicine below."
                            )
                        })

            result = st.session_state.last_result
            if result is None:
                st.info("Click **Analyse Medicine** to see results here.")
            else:
                # Expiry status
                st.markdown(
                    f'<div class="{status_cls(result["expiry_status"])}">'
                    f'⏰ {result["expiry_status"]}</div>',
                    unsafe_allow_html=True,
                )

                # Metrics
                risk = result.get("risk_level", "UNKNOWN")
                rc = {"HIGH": "#ff4d6d", "MEDIUM": "#ffb347", "LOW": "#00e5c0"}.get(risk, "#94a3b8")
                st.markdown(f"""
                <div class="metrics-row">
                    <div class="metric-box">
                        <div class="val">{result.get("medicine_name","Unknown")}</div>
                        <div class="lbl">💊 Medicine</div>
                    </div>
                    <div class="metric-box">
                        <div class="val" style="color:{rc}">{risk}</div>
                        <div class="lbl">⚠️ Risk Level</div>
                    </div>
                    <div class="metric-box">
                        <div class="val">{result.get("expiry_date") or "Not detected"}</div>
                        <div class="lbl">📅 Expiry Date</div>
                    </div>
                </div>""", unsafe_allow_html=True)

                # Warnings
                if result.get("safety_warnings"):
                    st.markdown('<div class="sec-label">🛡️ Safety Warnings</div>',
                                unsafe_allow_html=True)
                    for w in result["safety_warnings"]:
                        st.markdown(f'<div class="warn-pill">⚠️ {w}</div>',
                                    unsafe_allow_html=True)

                # AI Report — rendered as proper markdown (bold, italic work)
                st.markdown('<div class="sec-label">🤖 AI Safety Report</div>',
                            unsafe_allow_html=True)
                with st.container():
                    st.markdown(
                        render_report(result["ai_report"]),
                        unsafe_allow_html=False,   # native markdown rendering
                    )

                with st.expander("🔍 Raw OCR Text"):
                    st.code(result.get("extracted_text", ""), language="text")

        # ── CHAT — full width below both columns ──
        if st.session_state.last_result:
            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown(f"### 💬 Ask AI About This Medicine")
            st.caption(f"Ask me anything, {name} — I remember everything you've scanned.")

            # Chat messages
            for msg in st.session_state.chat_messages:
                if msg["role"] == "user":
                    st.markdown('<div class="chat-lbl">You</div>', unsafe_allow_html=True)
                    # Use st.markdown for native bold/italic rendering
                    st.markdown(
                        f'<div class="chat-you">{render_chat_message(msg["content"])}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown('<div class="chat-lbl">MedGuard AI</div>',
                                unsafe_allow_html=True)
                    # Render AI messages with proper markdown
                    st.markdown(render_chat_message(msg["content"]))

            # Input
            user_msg = st.chat_input(
                f"Ask about {st.session_state.last_result.get('medicine_name','this medicine')}…"
            )
            if user_msg:
                st.session_state.chat_messages.append({"role": "user", "content": user_msg})
                with st.spinner("Thinking…"):
                    reply = api_chat(user_msg, name)
                if reply:
                    st.session_state.chat_messages.append({"role": "ai", "content": reply})
                st.rerun()

            if len(st.session_state.chat_messages) > 1:
                if st.button("🗑️ Clear Chat", use_container_width=False):
                    st.session_state.chat_messages = [{
                        "role": "ai",
                        "content": f"Chat cleared! What would you like to know, {name}?"
                    }]
                    st.rerun()

    else:
        # Empty state
        st.markdown("""
        <div style="background:#111827;border:1px solid #1e2535;border-radius:16px;
                    padding:3rem 2rem;text-align:center;margin-top:1rem;">
            <div style="font-size:3rem;margin-bottom:1rem;">💊</div>
            <div style="color:#475569;font-size:0.9rem;line-height:2.2;">
                Upload a medicine image above to get started.<br>
                Supports strips · bottles · packaging<br>
                JPG · PNG · WEBP · max 15 MB
            </div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: HISTORY
# ─────────────────────────────────────────────────────────────
elif st.session_state.page == "history":
    st.markdown("### 📋 Scan History")

    local   = list(reversed(st.session_state.scan_history))
    api_log = list(reversed(api_history()))

    if not local and not api_log:
        st.info("No medicines scanned yet. Go to **Scan Medicine** to start.")
    else:
        if local:
            st.success(f"**{len(local)}** scan(s) this session")
            for entry in local:
                result = entry["result"]
                risk = result.get("risk_level", "UNKNOWN")
                rc   = {"HIGH": "#ff4d6d", "MEDIUM": "#ffb347",
                        "LOW": "#00e5c0"}.get(risk, "#94a3b8")
                med  = result.get("medicine_name", "Unknown")
                exp  = result.get("expiry_status", "")

                col_img, col_info = st.columns([1, 3], gap="medium")
                with col_img:
                    st.image(Image.open(io.BytesIO(entry["image_bytes"])),
                             use_column_width=True)
                with col_info:
                    st.markdown(f"**💊 {med}**")
                    st.markdown(
                        f'<div class="{status_cls(exp)}" style="padding:0.5rem 0.8rem;font-size:0.85rem;">{exp}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"Risk: <span style='color:{rc};font-weight:700'>{risk}</span>"
                        f" &nbsp;·&nbsp; Scanned: {entry['scanned_at']}",
                        unsafe_allow_html=True,
                    )
                    with st.expander("📄 Full AI Report"):
                        st.markdown(render_report(result["ai_report"]))
                st.markdown("---")

        elif api_log:
            st.info("Showing server log — images only available for current session.")
            for entry in api_log:
                with st.expander(
                    f"💊 {entry.get('medicine','Unknown')} — {entry.get('date_scanned','')}"
                ):
                    st.markdown(
                        f'<div class="{status_cls(entry.get("expiry",""))}">'
                        f'{entry.get("expiry","N/A")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(render_report(entry.get("report", "")))

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown(
    f'<p style="text-align:center;color:#1e2535;font-size:0.72rem;margin-top:3rem;">'
    f'MedGuard AI · Saveetha Engineering College · Dept. AI & Data Science · 2026 · {name}'
    f'</p>',
    unsafe_allow_html=True,
)