import streamlit as st
from database import save_profile, get_profile, profile_exists
from auth import get_current_user_id, get_current_username


# ─────────────────────────────────────────────
#  Common condition suggestions
# ─────────────────────────────────────────────

COMMON_CONDITIONS = [
    "Diabetes (Type 1)", "Diabetes (Type 2)", "Hypertension",
    "Asthma", "Heart disease", "Thyroid disorder",
    "Kidney disease", "Liver disease", "Arthritis",
    "Anaemia", "PCOD / PCOS", "Depression", "Anxiety",
    "Epilepsy", "Migraine", "None"
]

COMMON_ALLERGIES = [
    "Penicillin", "Aspirin", "Ibuprofen", "Sulfa drugs",
    "Codeine", "Latex", "None"
]

FREQUENCY_OPTIONS = [
    "Once daily", "Twice daily", "Three times daily",
    "Every 4 hours", "Every 6 hours", "Every 8 hours",
    "Once weekly", "As needed (SOS)", "Before meals",
    "After meals", "At bedtime"
]


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

def _init_profile_state(existing: dict | None):
    """
    Pre-fill session state from existing DB profile (for edit mode).
    Only initialises keys that are not already set.
    """
    if "prof_name" not in st.session_state:
        st.session_state["prof_name"] = existing["name"] if existing else ""
    if "prof_age" not in st.session_state:
        st.session_state["prof_age"] = existing["age"] if existing else 25
    if "prof_conditions" not in st.session_state:
        st.session_state["prof_conditions"] = existing["conditions"] if existing else []
    if "prof_allergies" not in st.session_state:
        st.session_state["prof_allergies"] = existing["allergies"] if existing else []
    if "prof_medicines" not in st.session_state:
        # medicines is a list of dicts: [{name, dosage, frequency}]
        st.session_state["prof_medicines"] = (
            existing["medicines"] if existing else []
        )


def _reset_profile_state():
    for key in ["prof_name", "prof_age", "prof_conditions",
                "prof_allergies", "prof_medicines"]:
        if key in st.session_state:
            del st.session_state[key]


# ─────────────────────────────────────────────
#  Medicine entry sub-form
# ─────────────────────────────────────────────

def _show_medicine_editor():
    """Render the dynamic add/remove medicine list."""
    st.markdown("#### Current medicines you take")
    st.caption("Add every medicine you take regularly — this helps the AI detect drug interactions.")

    medicines = st.session_state["prof_medicines"]

    # Display existing entries
    to_remove = None
    for i, med in enumerate(medicines):
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 2, 3, 1])
            with c1:
                med["name"] = st.text_input(
                    "Medicine name", value=med.get("name", ""),
                    key=f"med_name_{i}", placeholder="e.g. Metformin"
                )
            with c2:
                med["dosage"] = st.text_input(
                    "Dosage", value=med.get("dosage", ""),
                    key=f"med_dose_{i}", placeholder="e.g. 500mg"
                )
            with c3:
                freq_val = med.get("frequency", FREQUENCY_OPTIONS[0])
                if freq_val not in FREQUENCY_OPTIONS:
                    freq_val = FREQUENCY_OPTIONS[0]
                med["frequency"] = st.selectbox(
                    "Frequency", FREQUENCY_OPTIONS,
                    index=FREQUENCY_OPTIONS.index(freq_val),
                    key=f"med_freq_{i}"
                )
            with c4:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("✕", key=f"remove_med_{i}", help="Remove this medicine"):
                    to_remove = i

    if to_remove is not None:
        st.session_state["prof_medicines"].pop(to_remove)
        st.rerun()

    if st.button("＋ Add medicine", key="add_medicine"):
        st.session_state["prof_medicines"].append(
            {"name": "", "dosage": "", "frequency": FREQUENCY_OPTIONS[0]}
        )
        st.rerun()


# ─────────────────────────────────────────────
#  Profile display (read-only summary card)
# ─────────────────────────────────────────────

def show_profile_summary(user_id: int):
    """Show a read-only summary of the user's health profile."""
    profile = get_profile(user_id)
    if not profile:
        st.info("No health profile found. Please complete your profile setup.")
        return

    st.markdown(f"### {profile['name']}'s Health Profile")
    st.caption(f"Age: {profile['age']}")
    st.markdown("")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Health conditions**")
        if profile["conditions"]:
            for c in profile["conditions"]:
                st.markdown(f"- {c}")
        else:
            st.markdown("_None reported_")

        st.markdown("")
        st.markdown("**Known allergies**")
        if profile["allergies"]:
            for a in profile["allergies"]:
                st.markdown(f"- {a}")
        else:
            st.markdown("_None reported_")

    with col2:
        st.markdown("**Current medicines**")
        if profile["medicines"]:
            for m in profile["medicines"]:
                dose_str = f" — {m['dosage']}" if m["dosage"] else ""
                freq_str = f" ({m['frequency']})" if m["frequency"] else ""
                st.markdown(f"- **{m['name']}**{dose_str}{freq_str}")
        else:
            st.markdown("_None reported_")


# ─────────────────────────────────────────────
#  Main profile page
# ─────────────────────────────────────────────

def show_profile_page(setup_mode: bool = False):
    """
    Full profile setup / edit page.
    setup_mode=True  → shown after registration (must complete to proceed)
    setup_mode=False → shown from sidebar as "Edit Profile"
    """
    user_id  = get_current_user_id()
    username = get_current_username()

    # Load existing profile from DB (None if first time)
    existing = get_profile(user_id)

    # Pre-fill session state
    _init_profile_state(existing)

    # ── Header ────────────────────────────────
    if setup_mode:
        st.markdown("## Set up your health profile")
        st.markdown(
            "This information helps MedGuard AI give you **personalised safety advice**. "
            "It is stored securely and only visible to you."
        )
    else:
        st.markdown("## Edit health profile")
        st.caption(f"Logged in as **{username}**")

    st.markdown("---")

    # ── Basic info ────────────────────────────
    st.markdown("#### Basic information")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.session_state["prof_name"] = st.text_input(
            "Full name", value=st.session_state["prof_name"],
            placeholder="e.g. Sasidevi R", key="input_name"
        )
    with col2:
        st.session_state["prof_age"] = st.number_input(
            "Age", min_value=1, max_value=120,
            value=st.session_state["prof_age"], key="input_age"
        )

    st.markdown("")

    # ── Health conditions ─────────────────────
    st.markdown("#### Health conditions")
    st.caption("Select all that apply. You can also type custom conditions.")
    st.session_state["prof_conditions"] = st.multiselect(
        "Conditions",
        options=COMMON_CONDITIONS,
        default=[c for c in st.session_state["prof_conditions"] if c in COMMON_CONDITIONS],
        key="input_conditions",
        label_visibility="collapsed"
    )
    custom_condition = st.text_input(
        "Add a condition not listed above (press Enter to add)",
        placeholder="e.g. Chronic kidney disease stage 3",
        key="custom_condition"
    )
    if custom_condition.strip() and custom_condition.strip() not in st.session_state["prof_conditions"]:
        if st.button("Add condition", key="add_condition_btn"):
            st.session_state["prof_conditions"].append(custom_condition.strip())
            st.rerun()

    st.markdown("")

    # ── Allergies ─────────────────────────────
    st.markdown("#### Known allergies")
    st.caption("Select medicines or substances you are allergic to.")
    st.session_state["prof_allergies"] = st.multiselect(
        "Allergies",
        options=COMMON_ALLERGIES,
        default=[a for a in st.session_state["prof_allergies"] if a in COMMON_ALLERGIES],
        key="input_allergies",
        label_visibility="collapsed"
    )
    custom_allergy = st.text_input(
        "Add an allergy not listed above",
        placeholder="e.g. Erythromycin",
        key="custom_allergy"
    )
    if custom_allergy.strip() and custom_allergy.strip() not in st.session_state["prof_allergies"]:
        if st.button("Add allergy", key="add_allergy_btn"):
            st.session_state["prof_allergies"].append(custom_allergy.strip())
            st.rerun()

    st.markdown("")

    # ── Medicines ─────────────────────────────
    _show_medicine_editor()

    st.markdown("")
    st.markdown("---")

    # ── Save button ───────────────────────────
    save_label = "Save and continue →" if setup_mode else "Save profile"
    if st.button(save_label, type="primary", key="save_profile_btn"):
        name = st.session_state["prof_name"].strip()
        age  = st.session_state["prof_age"]

        if not name:
            st.error("Please enter your name.")
            return
        if age < 1:
            st.error("Please enter a valid age.")
            return

        # Filter out "None" from conditions and allergies
        conditions = [
            c for c in st.session_state["prof_conditions"] if c != "None"
        ]
        allergies = [
            a for a in st.session_state["prof_allergies"] if a != "None"
        ]
        medicines = [
            m for m in st.session_state["prof_medicines"]
            if m.get("name", "").strip()
        ]

        success, msg = save_profile(
            user_id=user_id,
            name=name,
            age=age,
            conditions=conditions,
            medicines=medicines,
            allergies=allergies
        )

        if success:
            _reset_profile_state()
            st.success("Profile saved successfully!")
            if setup_mode:
                st.session_state["current_page"] = "scan"
                st.rerun()
        else:
            st.error(f"Could not save profile: {msg}")

    # ── Skip option (setup mode only) ─────────
    if setup_mode:
        st.markdown("")
        if st.button("Skip for now", key="skip_profile"):
            st.session_state["current_page"] = "scan"
            _reset_profile_state()
            st.rerun()
        st.caption("You can complete your profile later from the sidebar.")