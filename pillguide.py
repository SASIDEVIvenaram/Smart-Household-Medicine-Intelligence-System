import streamlit as st
from database import get_profile, build_user_context_for_llm
from auth import get_current_user_id, get_current_username

# Groq via langchain
try:
    from langchain_groq import ChatGroq
    from langchain.schema import SystemMessage, HumanMessage
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

import os

# ─────────────────────────────────────────────
#  LLM setup
# ─────────────────────────────────────────────

def _get_llm():
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key or not GROQ_AVAILABLE:
        return None
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=api_key,
        temperature=0.3,
        max_tokens=1024,
    )


# ─────────────────────────────────────────────
#  System prompt builder
# ─────────────────────────────────────────────

SYSTEM_PROMPT_TEMPLATE = """You are MedGuard AI, a knowledgeable and caring medicine safety assistant.
You are helping a specific patient understand their medicines.

Here is the patient's health profile and scan history:
{user_context}

Your job is to explain medicines clearly and safely for this patient.
Always consider their health conditions, current medicines, and allergies when answering.
Flag any interactions or contraindications specific to this patient.
Use simple language — avoid heavy medical jargon.
Always end your response with a safety reminder to consult a doctor or pharmacist before making any changes.

Format your response in clear sections using these headers:
- What it is
- What it treats
- How and when to take it
- Important warnings for you
- Drug interactions (check against the patient's current medicines)
- Safe disposal

Never recommend stopping or changing any medicine without professional advice."""


# ─────────────────────────────────────────────
#  Core query function
# ─────────────────────────────────────────────

def query_pill_guide(drug_name: str, user_id: int, extra_question: str = "") -> str:
    """
    Query the LLM about a specific medicine, personalised for this user.
    Returns the AI response as a string.
    Falls back to a structured placeholder if LLM is unavailable.
    """
    llm = _get_llm()
    user_context = build_user_context_for_llm(user_id)

    if extra_question.strip():
        user_query = (
            f"Tell me everything I need to know about the medicine: {drug_name}\n"
            f"I also have a specific question: {extra_question}"
        )
    else:
        user_query = f"Tell me everything I need to know about the medicine: {drug_name}"

    if llm is None:
        return _fallback_response(drug_name)

    try:
        system_msg = SystemMessage(
            content=SYSTEM_PROMPT_TEMPLATE.format(user_context=user_context)
        )
        human_msg = HumanMessage(content=user_query)
        response = llm.invoke([system_msg, human_msg])
        return response.content
    except Exception as e:
        return f"Could not reach the AI at this time. Error: {str(e)}\n\n{_fallback_response(drug_name)}"


def _fallback_response(drug_name: str) -> str:
    return f"""**{drug_name} — General Guide**

The AI assistant is currently unavailable (check your GROQ_API_KEY).

Here is what you should find out about **{drug_name}** from your pharmacist or doctor:

- **What it is** — The drug class and active ingredient
- **What it treats** — The condition(s) it is prescribed for
- **How and when to take it** — Dosage, timing, with or without food
- **Important warnings** — Side effects, who should avoid it
- **Drug interactions** — Other medicines it may react with
- **Safe disposal** — How to dispose of unused or expired pills

⚠️ Always consult your doctor or pharmacist before taking any medicine."""


# ─────────────────────────────────────────────
#  Chat follow-up within pill guide
# ─────────────────────────────────────────────

def _handle_followup_chat(drug_name: str, user_id: int):
    """Render a follow-up chat box for the current drug query."""
    st.markdown("---")
    st.markdown("#### Ask a follow-up question")
    st.caption(f"Ask anything else about **{drug_name}** — the AI will consider your health profile.")

    if "pill_chat_history" not in st.session_state:
        st.session_state["pill_chat_history"] = []

    # Display past follow-up messages
    for msg in st.session_state["pill_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    followup = st.chat_input(f"Ask about {drug_name}...")
    if followup:
        st.session_state["pill_chat_history"].append(
            {"role": "user", "content": followup}
        )
        with st.chat_message("user"):
            st.markdown(followup)

        with st.chat_message("assistant"):
            with st.spinner("Checking for you..."):
                answer = query_pill_guide(drug_name, user_id, extra_question=followup)
            st.markdown(answer)

        st.session_state["pill_chat_history"].append(
            {"role": "assistant", "content": answer}
        )


# ─────────────────────────────────────────────
#  Main pill guide page
# ─────────────────────────────────────────────

def show_pill_guide_page():
    user_id  = get_current_user_id()
    username = get_current_username()
    profile  = get_profile(user_id)

    # ── Header ────────────────────────────────
    st.markdown("## Medicine Guide")
    st.markdown(
        "Don't know what a pill is or how to take it safely? "
        "Enter the medicine name below and get personalised guidance based on your health profile."
    )

    # Profile context notice
    if profile:
        med_count  = len(profile.get("medicines", []))
        cond_count = len(profile.get("conditions", []))
        st.info(
            f"Personalised for **{profile['name']}** — "
            f"{cond_count} condition(s) and {med_count} current medicine(s) on record. "
            f"The AI will check for interactions automatically."
        )
    else:
        st.warning(
            "Your health profile is not set up yet. "
            "Responses will be general — set up your profile for personalised interaction warnings."
        )

    st.markdown("---")

    # ── Search form ───────────────────────────
    st.markdown("#### Enter medicine name")
    col1, col2 = st.columns([4, 1])
    with col1:
        drug_input = st.text_input(
            "Medicine name",
            placeholder="e.g. Paracetamol, Metformin, Aspirin, Azithromycin...",
            key="pill_drug_input",
            label_visibility="collapsed"
        )
    with col2:
        search_btn = st.button("Look up", type="primary", key="pill_search_btn")

    # Common medicines quick-select
    st.caption("Common searches:")
    quick_cols = st.columns(6)
    quick_pills = ["Paracetamol", "Ibuprofen", "Metformin", "Aspirin", "Omeprazole", "Azithromycin"]
    for i, pill in enumerate(quick_pills):
        with quick_cols[i]:
            if st.button(pill, key=f"quick_{pill}"):
                st.session_state["pill_drug_input"]  = pill
                st.session_state["pill_current_drug"] = pill
                st.session_state["pill_result"]       = None
                st.session_state["pill_chat_history"] = []
                st.rerun()

    st.markdown("")

    # ── Trigger lookup ────────────────────────
    if search_btn and drug_input.strip():
        drug_name = drug_input.strip()
        if st.session_state.get("pill_current_drug") != drug_name:
            st.session_state["pill_chat_history"] = []

        st.session_state["pill_current_drug"] = drug_name
        st.session_state["pill_result"] = None  # clear to force fresh query

    # ── Display result ────────────────────────
    current_drug = st.session_state.get("pill_current_drug", "")

    if current_drug:
        # Run query if no cached result
        if not st.session_state.get("pill_result"):
            with st.spinner(f"Looking up {current_drug} and checking against your profile..."):
                result = query_pill_guide(current_drug, user_id)
            st.session_state["pill_result"] = result

        result_text = st.session_state.get("pill_result", "")

        st.markdown(f"### About: {current_drug}")

        # Parse and display sections with expanders for clean layout
        sections = _parse_sections(result_text)

        if sections:
            # Show "What it is" and "What it treats" always expanded
            priority = ["What it is", "What it treats",
                        "How and when to take it", "Important warnings for you",
                        "Drug interactions", "Safe disposal"]

            for section_title in priority:
                content = sections.get(section_title, "")
                if not content:
                    continue
                is_warning = "warning" in section_title.lower() or "interaction" in section_title.lower()
                icon = "⚠️" if is_warning else "💊" if "take" in section_title.lower() else "ℹ️"
                with st.expander(f"{icon} {section_title}", expanded=True):
                    st.markdown(content)
        else:
            # Fallback: just render the full text
            st.markdown(result_text)

        # Safety disclaimer
        st.markdown("")
        st.markdown(
            "> ⚕️ **Always consult your doctor or pharmacist** before starting, stopping, "
            "or changing any medication. This information is for educational purposes only."
        )

        # Follow-up chat
        _handle_followup_chat(current_drug, user_id)

        # Clear / search another
        st.markdown("")
        if st.button("Search another medicine", key="pill_clear_btn"):
            st.session_state["pill_current_drug"] = ""
            st.session_state["pill_result"] = ""
            st.session_state["pill_chat_history"] = []
            st.rerun()


# ─────────────────────────────────────────────
#  Section parser
# ─────────────────────────────────────────────

def _parse_sections(text: str) -> dict:
    """
    Parse LLM response into sections based on markdown headers.
    Returns a dict of {section_title: content}.
    """
    import re
    sections = {}
    current_title = None
    current_lines = []

    for line in text.splitlines():
        # Match lines like "- What it is" or "**What it is**" or "## What it is"
        header_match = re.match(
            r"^[-#*\s]*\*{0,2}(What it is|What it treats|How and when to take it"
            r"|Important warnings for you|Drug interactions.*|Safe disposal)\*{0,2}\s*$",
            line, re.IGNORECASE
        )
        if header_match:
            if current_title and current_lines:
                sections[current_title] = "\n".join(current_lines).strip()
            current_title = header_match.group(1).strip()
            # Normalise title
            for canonical in ["What it is", "What it treats",
                               "How and when to take it",
                               "Important warnings for you",
                               "Drug interactions", "Safe disposal"]:
                if canonical.lower() in current_title.lower():
                    current_title = canonical
                    break
            current_lines = []
        elif current_title:
            current_lines.append(line)

    if current_title and current_lines:
        sections[current_title] = "\n".join(current_lines).strip()

    return sections