import streamlit as st
from database import login_user, register_user, profile_exists


# ─────────────────────────────────────────────
#  Session state helpers
# ─────────────────────────────────────────────

def init_session():
    """
    Call once at the top of app.py to ensure all session keys exist.
    """
    defaults = {
        "logged_in":    False,
        "user_id":      None,
        "username":     None,
        "user_email":   None,
        "auth_page":    "login",   # "login" | "register"
        "current_page": "scan",    # "scan" | "history" | "profile" | "pill_guide"
        "current_scan_id": None,
        "chat_messages": [],       # in-memory chat for active scan session
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def is_logged_in() -> bool:
    return st.session_state.get("logged_in", False)


def get_current_user_id() -> int | None:
    return st.session_state.get("user_id")


def get_current_username() -> str | None:
    return st.session_state.get("username")


def logout():
    """Clear all session state and return to login screen."""
    for key in ["logged_in", "user_id", "username", "user_email",
                "current_scan_id", "chat_messages"]:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["auth_page"] = "login"
    st.session_state["logged_in"] = False


# ─────────────────────────────────────────────
#  Login UI
# ─────────────────────────────────────────────

def show_login():
    st.markdown("### Welcome back")
    st.markdown("Sign in to your MedGuard AI account")
    st.markdown("")

    username = st.text_input("Username", placeholder="Enter your username", key="login_username")
    password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_password")

    col1, col2 = st.columns([2, 1])
    with col1:
        login_btn = st.button("Sign in", type="primary", key="login_btn")
    with col2:
        if st.button("Create account", key="go_register"):
            st.session_state["auth_page"] = "register"
            st.rerun()

    if login_btn:
        if not username.strip() or not password.strip():
            st.error("Please enter both username and password.")
            return

        success, result = login_user(username, password)
        if success:
            st.session_state["logged_in"]   = True
            st.session_state["user_id"]     = result["id"]
            st.session_state["username"]    = result["username"]
            st.session_state["user_email"]  = result["email"]
            st.session_state["chat_messages"] = []

            # Redirect to profile setup if first login
            if not profile_exists(result["id"]):
                st.session_state["current_page"] = "profile_setup"
            else:
                st.session_state["current_page"] = "scan"

            st.success(f"Welcome back, {result['username']}!")
            st.rerun()
        else:
            st.error(result)


# ─────────────────────────────────────────────
#  Register UI
# ─────────────────────────────────────────────

def show_register():
    st.markdown("### Create your account")
    st.markdown("Join MedGuard AI — your personal medicine safety assistant")
    st.markdown("")

    username = st.text_input("Username", placeholder="Choose a username", key="reg_username")
    email    = st.text_input("Email", placeholder="your@email.com", key="reg_email")
    password = st.text_input("Password", type="password",
                             placeholder="At least 6 characters", key="reg_password")
    confirm  = st.text_input("Confirm password", type="password",
                             placeholder="Repeat your password", key="reg_confirm")

    col1, col2 = st.columns([2, 1])
    with col1:
        register_btn = st.button("Create account", type="primary", key="register_btn")
    with col2:
        if st.button("Sign in instead", key="go_login"):
            st.session_state["auth_page"] = "login"
            st.rerun()

    if register_btn:
        # Validation
        if not all([username.strip(), email.strip(), password.strip(), confirm.strip()]):
            st.error("Please fill in all fields.")
            return
        if len(password) < 6:
            st.error("Password must be at least 6 characters.")
            return
        if password != confirm:
            st.error("Passwords do not match.")
            return
        if "@" not in email or "." not in email:
            st.error("Please enter a valid email address.")
            return

        success, result = register_user(username, email, password)
        if success:
            # Auto-login after registration
            st.session_state["logged_in"]   = True
            st.session_state["user_id"]     = result
            st.session_state["username"]    = username.strip()
            st.session_state["user_email"]  = email.strip().lower()
            st.session_state["chat_messages"] = []
            st.session_state["current_page"] = "profile_setup"

            st.success("Account created! Let's set up your health profile.")
            st.rerun()
        else:
            st.error(result)


# ─────────────────────────────────────────────
#  Auth gate — main entry point for app.py
# ─────────────────────────────────────────────

def show_auth_page():
    """
    Renders login or register form depending on session state.
    Call this from app.py when the user is not logged in.
    """
    # Branding header
    st.markdown("""
        <div style='text-align:center; padding: 2rem 0 1rem 0;'>
            <h1 style='font-size:2rem; font-weight:600; margin-bottom:0.25rem;'>
                MedGuard AI
            </h1>
            <p style='color: gray; font-size:1rem;'>
                Smart Household Medicine Intelligence System
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Center the form using columns
    _, center, _ = st.columns([1, 2, 1])
    with center:
        if st.session_state.get("auth_page", "login") == "login":
            show_login()
        else:
            show_register()