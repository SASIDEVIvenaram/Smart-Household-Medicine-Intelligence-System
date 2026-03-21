from dotenv import load_dotenv
load_dotenv()
import streamlit as st
import os
from datetime import datetime
from PIL import Image

# ── Internal modules ──────────────────────────
from database import (
    init_db, save_scan, get_user_scans,
    get_scan_by_id, save_chat_message,
    get_chat_history, build_user_context_for_llm,
    get_profile
)
from auth import init_session, is_logged_in, logout, show_auth_page
from med_profile import show_profile_page, show_profile_summary
from pillguide import show_pill_guide_page

# ── ML / pipeline ─────────────────────────────
try:
    from pipeline import run_pipeline
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False

# ── LLM for scan chat ─────────────────────────
try:
    from langchain_groq import ChatGroq
    from langchain.schema import SystemMessage, HumanMessage
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="MedGuard AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Global CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stButton > button { border-radius: 8px; }
    .status-safe     { color: #1a7a4a; font-weight: 600; }
    .status-expired  { color: #c0392b; font-weight: 600; }
    .status-warning  { color: #d68910; font-weight: 600; }
    .status-unknown  { color: #7f8c8d; font-weight: 600; }
    .scan-card       { border: 1px solid #e0e0e0; border-radius: 10px;
                       padding: 1rem; margin-bottom: 0.75rem; }
    .profile-badge   { background: #f0f4ff; border-radius: 8px;
                       padding: 0.4rem 0.75rem; font-size: 0.85rem; }
    /* Fix tab text visibility in dark mode */
    .stTabs [data-baseweb="tab"] { color: #ffffff !important; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #ff4b4b !important; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] { background-color: transparent; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Bootstrap
# ─────────────────────────────────────────────
init_db()
init_session()

# ─────────────────────────────────────────────
#  Auth gate
# ─────────────────────────────────────────────
if not is_logged_in():
    show_auth_page()
    st.stop()

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
user_id   = st.session_state["user_id"]
username  = st.session_state["username"]
profile   = get_profile(user_id)
disp_name = profile["name"] if profile else username

with st.sidebar:
    st.markdown("### 💊 MedGuard AI")
    st.markdown(f"**{disp_name}**")
    st.caption(f"@{username}")
    st.markdown("---")

    pages = {
        "scan":       "🔬  Scan Medicine",
        "history":    "📋  Scan History",
        "pill_guide": "💡  Medicine Guide",
        "profile":    "👤  My Profile",
    }
    for page_key, page_label in pages.items():
        is_active = st.session_state.get("current_page") == page_key
        if st.button(
            page_label,
            key=f"nav_{page_key}",
            type="primary" if is_active else "secondary",
        ):
            st.session_state["current_page"]    = page_key
            st.session_state["current_scan_id"] = None
            st.rerun()

    st.markdown("---")

    if profile:
        st.markdown("**Health snapshot**")
        if profile["conditions"]:
            st.caption("Conditions: " + ", ".join(profile["conditions"][:2]) +
                       (f" +{len(profile['conditions'])-2} more"
                        if len(profile["conditions"]) > 2 else ""))
        if profile["allergies"]:
            st.caption("Allergies: " + ", ".join(profile["allergies"][:2]))
        if profile["medicines"]:
            st.caption(f"Medicines: {len(profile['medicines'])} on record")
    else:
        st.caption("⚠️ Health profile not set up.")
        if st.button("Set up now", key="sidebar_setup"):
            st.session_state["current_page"] = "profile_setup"
            st.rerun()

    st.markdown("---")
    if st.button("🚪  Sign out", key="logout_btn"):
        logout()
        st.rerun()


# ─────────────────────────────────────────────
#  Helper: status badge
# ─────────────────────────────────────────────
def _status_badge(status: str) -> str:
    s = (status or "").lower()
    if "safe" in s:
        return f'<span class="status-safe">✅ {status}</span>'
    elif "expired" in s:
        return f'<span class="status-expired">❌ {status}</span>'
    elif "warning" in s or "caution" in s:
        return f'<span class="status-warning">⚠️ {status}</span>'
    else:
        return f'<span class="status-unknown">ℹ️ {status}</span>'


# ─────────────────────────────────────────────
#  Helper: LLM chat for a scan
# ─────────────────────────────────────────────
def _get_scan_llm():
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key or not GROQ_AVAILABLE:
        return None
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=api_key,
        temperature=0.3,
        max_tokens=1024,
    )


def _scan_chat_response(user_message: str, scan: dict, user_id: int) -> str:
    llm = _get_scan_llm()
    if llm is None:
        return "AI is unavailable. Please check your GROQ_API_KEY."

    user_context = build_user_context_for_llm(user_id)

    system_prompt = (
        "You are MedGuard AI, a direct and helpful medicine safety assistant.\n"
        "Answer the patient's question clearly — like a knowledgeable friend, not a disclaimer.\n\n"
        f"Patient health profile and history:\n{user_context}\n\n"
        f"Scanned medicine details:\n"
        f"- Safety status: {scan.get('safety_status', 'N/A')}\n"
        f"- AI safety report: {scan.get('ai_report', 'N/A')}\n\n"
        "Rules:\n"
        "- Be direct and give real, useful information\n"
        "- Consider the patient's conditions, allergies, and current medicines\n"
        "- Say 'consult your doctor' maximum ONCE per response\n"
        "- If medicine is not expired, say it is fine to use\n"
        "- Never show raw OCR text or technical details to the user\n"
        "- Keep under 200 words unless listing side effects"
    )

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])
        return response.content
    except Exception as e:
        return f"Error contacting AI: {str(e)}"


# ─────────────────────────────────────────────
#  PAGE: Scan
# ─────────────────────────────────────────────
def show_scan_page():
    st.markdown("## 🔬 Scan a Medicine")
    st.markdown("Upload a photo of your medicine strip or packet to check its safety.")

    if not PIPELINE_AVAILABLE:
        st.error(
            "The scanning pipeline could not be loaded. "
            "Make sure `pipeline.py` and all dependencies are installed."
        )
        return

    uploaded = st.file_uploader(
        "Upload medicine image",
        type=["jpg", "jpeg", "png", "webp"],
        key="scan_uploader",
        help="Take a clear photo of the medicine strip, showing the label and expiry date."
    )

    if uploaded:
        col1, col2 = st.columns([1, 2])
        with col1:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded image", use_column_width=True)

        with col2:
            st.markdown("**File:** " + uploaded.name)
            st.markdown(f"**Size:** {uploaded.size // 1024} KB")

            if st.button("Run Safety Scan", type="primary", key="run_scan_btn"):
                img_dir = "scanned_images"
                os.makedirs(img_dir, exist_ok=True)
                ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
                img_path = os.path.join(img_dir, f"user{user_id}_{ts}_{uploaded.name}")
                with open(img_path, "wb") as f:
                    f.write(uploaded.getbuffer())

                with st.spinner("Scanning... extracting text and checking safety..."):
                    try:
                        result = run_pipeline(
                            img_path,
                            user_name=disp_name,
                            user_context=build_user_context_for_llm(user_id)
                        )
                    except Exception as e:
                        st.error(f"Pipeline error: {str(e)}")
                        return

                ocr_text      = result.get("ocr_text", "")
                safety_status = result.get("safety_status", "Unknown")
                ai_report     = result.get("ai_report", "")

                scan_id = save_scan(
                    user_id=user_id,
                    image_path=img_path,
                    ocr_text=ocr_text,
                    safety_status=safety_status,
                    ai_report=ai_report
                )

                st.session_state["current_scan_id"] = scan_id
                st.session_state["chat_messages"]   = []
                st.rerun()

    # ── Show scan result ──────────────────────
    scan_id = st.session_state.get("current_scan_id")
    if scan_id:
        scan = get_scan_by_id(scan_id, user_id)
        if not scan:
            return

        st.markdown("---")
        st.markdown("### Scan Result")

        col1, col2 = st.columns([1, 2])
        with col1:
            if scan["image_path"] and os.path.exists(scan["image_path"]):
                st.image(scan["image_path"], use_column_width=True)

        with col2:
            st.markdown("**Safety status:**")
            st.markdown(_status_badge(scan["safety_status"]), unsafe_allow_html=True)
            st.markdown("")
            with st.expander("🤖 AI Safety Report", expanded=True):
                st.markdown(scan["ai_report"] or "No AI report generated.")

        # ── Post-scan chat ────────────────────
        st.markdown("---")
        st.markdown("#### 💬 Ask about this scan")
        st.caption(
            "Ask anything about this medicine — storage, dosage, interactions with "
            "your conditions, what to do if it's expired, etc."
        )

        db_history = get_chat_history(scan_id, user_id)
        if not st.session_state.get("chat_messages"):
            st.session_state["chat_messages"] = [
                {"role": m["role"], "content": m["message"]}
                for m in db_history
            ]

        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input("Ask about this medicine...")
        if user_q:
            st.session_state["chat_messages"].append({"role": "user", "content": user_q})
            save_chat_message(scan_id, user_id, "user", user_q)

            with st.chat_message("user"):
                st.markdown(user_q)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = _scan_chat_response(user_q, scan, user_id)
                st.markdown(answer)

            st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
            save_chat_message(scan_id, user_id, "assistant", answer)


# ─────────────────────────────────────────────
#  PAGE: Scan History
# ─────────────────────────────────────────────
def show_history_page():
    st.markdown("## 📋 Scan History")
    st.caption(f"Showing scans for **{disp_name}** only.")

    scans = get_user_scans(user_id)

    if not scans:
        st.info("No scans yet. Go to **Scan Medicine** to analyse your first medicine.")
        return

    st.markdown(f"**{len(scans)} scan(s) on record**")
    st.markdown("")

    for scan in scans:
        with st.container(border=True):
            col1, col2, col3 = st.columns([1, 4, 1])

            with col1:
                if scan["image_path"] and os.path.exists(scan["image_path"]):
                    st.image(scan["image_path"], use_column_width=True)
                else:
                    st.markdown("🖼️")

            with col2:
                date_str = scan["scanned_at"][:16].replace("T", " at ")
                st.markdown(f"**Scanned:** {date_str}")
                st.markdown(_status_badge(scan["safety_status"]), unsafe_allow_html=True)
                # Show first line of AI report as preview (not raw OCR)
                if scan["ai_report"]:
                    first_line = scan["ai_report"].split("\n")[0][:100]
                    st.caption(first_line)

            with col3:
                if st.button("View", key=f"view_scan_{scan['id']}"):
                    st.session_state["current_scan_id"] = scan["id"]
                    st.session_state["chat_messages"]   = []
                    st.session_state["current_page"]    = "scan_detail"
                    st.rerun()

    # ── Detail view ───────────────────────────
    if st.session_state.get("current_page") == "scan_detail":
        scan_id = st.session_state.get("current_scan_id")
        scan    = get_scan_by_id(scan_id, user_id)
        if not scan:
            return

        st.markdown("---")
        st.markdown("### Scan Detail")

        if st.button("← Back to history", key="back_to_history"):
            st.session_state["current_page"]    = "history"
            st.session_state["current_scan_id"] = None
            st.rerun()

        col1, col2 = st.columns([1, 2])
        with col1:
            if scan["image_path"] and os.path.exists(scan["image_path"]):
                st.image(scan["image_path"], use_column_width=True)

        with col2:
            date_str = scan["scanned_at"][:16].replace("T", " at ")
            st.markdown(f"**Date:** {date_str}")
            st.markdown("**Status:**")
            st.markdown(_status_badge(scan["safety_status"]), unsafe_allow_html=True)
            st.markdown("")
            with st.expander("🤖 AI Safety Report", expanded=True):
                st.markdown(scan["ai_report"] or "No report.")

        st.markdown("---")
        st.markdown("#### 💬 Conversation about this scan")

        db_history = get_chat_history(scan_id, user_id)
        if not st.session_state.get("chat_messages"):
            st.session_state["chat_messages"] = [
                {"role": m["role"], "content": m["message"]}
                for m in db_history
            ]

        if not st.session_state["chat_messages"]:
            st.caption("No conversation recorded for this scan.")
        else:
            for msg in st.session_state["chat_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        user_q = st.chat_input("Ask about this scan...")
        if user_q:
            st.session_state["chat_messages"].append({"role": "user", "content": user_q})
            save_chat_message(scan_id, user_id, "user", user_q)
            with st.chat_message("user"):
                st.markdown(user_q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = _scan_chat_response(user_q, scan, user_id)
                st.markdown(answer)
            st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
            save_chat_message(scan_id, user_id, "assistant", answer)


# ─────────────────────────────────────────────
#  PAGE: Profile
# ─────────────────────────────────────────────
def show_profile_page_wrapper():
    tab1, tab2 = st.tabs(["View Profile", "Edit Profile"])
    with tab1:
        show_profile_summary(user_id)
    with tab2:
        show_profile_page(setup_mode=False)


# ─────────────────────────────────────────────
#  Router
# ─────────────────────────────────────────────
current_page = st.session_state.get("current_page", "scan")

if current_page == "profile_setup":
    show_profile_page(setup_mode=True)
elif current_page == "scan":
    show_scan_page()
elif current_page in ("history", "scan_detail"):
    show_history_page()
elif current_page == "pill_guide":
    show_pill_guide_page()
elif current_page == "profile":
    show_profile_page_wrapper()
else:
    show_scan_page()