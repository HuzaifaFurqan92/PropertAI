import streamlit as st
import uuid
import requests
import json

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
API_BASE = "http://localhost:8000"
STREAM_ENDPOINT  = f"{API_BASE}/stream_chat"
REGULAR_ENDPOINT = f"{API_BASE}/chat"

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PropertAI",
    page_icon="🏠",
    layout="centered"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 6rem !important;
    max-width: 780px !important;
}
.hero { text-align: center; padding: 2.5rem 1rem 1.5rem; }
.hero h1 { font-size: 2.2rem; font-weight: 700; color: #ffffff; margin-bottom: 0.4rem; letter-spacing: -0.5px; }
.hero p { font-size: 1rem; color: #8b9ab0; margin: 0; }
.hero .badge {
    display: inline-block; background: #1a2744; color: #4e9af1;
    font-size: 0.72rem; font-weight: 600; padding: 0.25rem 0.75rem;
    border-radius: 999px; margin-bottom: 1rem; letter-spacing: 0.5px;
    text-transform: uppercase; border: 1px solid #243560;
}
[data-testid="stChatMessage"] {
    border-radius: 14px !important; padding: 0.75rem 1rem !important;
    margin-bottom: 0.5rem !important; border: none !important; background: transparent !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: #0f1c30 !important; border: 1px solid #1a2e4a !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: #0a1628 !important; border: 1px solid #142038 !important;
}
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] { display: none !important; }
[data-testid="stChatInput"] {
    border-radius: 14px !important; border: 1px solid #1e3050 !important; background: #0d1b2e !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #4e9af1 !important; box-shadow: 0 0 0 3px rgba(78,154,241,0.12) !important;
}
[data-testid="stSidebar"] { background: #080f1c !important; border-right: 1px solid #111e30 !important; }
.stat-card { background: #0d1b2e; border: 1px solid #1a2e4a; border-radius: 10px; padding: 0.75rem 1rem; margin-bottom: 0.5rem; }
.stat-card .label { font-size: 0.7rem; color: #4e9af1; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.stat-card .value { font-size: 1rem; color: #ffffff; font-weight: 600; margin-top: 0.1rem; }
.status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.status-online { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
.status-offline { background: #ef4444; }
.stButton button {
    background: #0d1b2e !important; border: 1px solid #1e3050 !important;
    color: #8b9ab0 !important; border-radius: 10px !important; font-size: 0.85rem !important; transition: all 0.2s !important;
}
.stButton button:hover { border-color: #e05252 !important; color: #e05252 !important; background: #1a0f0f !important; }
hr { border-color: #111e30 !important; margin: 1rem 0 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())

# ─────────────────────────────────────────────
# BACKEND HEALTH CHECK
# ─────────────────────────────────────────────
def check_backend() -> bool:
    try:
        r = requests.get(f"{API_BASE}/", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

backend_online = check_backend()

# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="badge">🇵🇰 Pakistan Real Estate · 7,500+ Listings</div>
    <h1>🏠 PropertAI</h1>
    <p>Search properties across Pakistan using plain English — no filters, no forms.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SUGGESTION CHIPS
# ─────────────────────────────────────────────
suggestions = [
    "House in Islamabad under 1.5 crore",
    "Most expensive property",
    "3 bed flat in DHA Lahore under 3 crore",
    "Cheapest listing available",
]

if not st.session_state.messages:
    cols = st.columns(2)
    for i, s in enumerate(suggestions):
        if cols[i % 2].button(s, use_container_width=True, key=f"chip_{i}"):
            st.session_state.pending_prompt = s
            st.rerun()

# ─────────────────────────────────────────────
# CHAT HISTORY
# ─────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ─────────────────────────────────────────────
# INPUT
# ─────────────────────────────────────────────
prompt = st.chat_input(
    "Ask about properties — city, budget, size...",
    disabled=not backend_online
)

if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

# ─────────────────────────────────────────────
# STREAMING CALL TO main.py
# ─────────────────────────────────────────────
def stream_from_api(message: str, user_id: str):
    """Calls /stream_chat and yields tokens as they arrive via SSE."""
    payload = {"message": message, "user_id": user_id}
    with requests.post(STREAM_ENDPOINT, json=payload, stream=True, timeout=60) as r:
        for line in r.iter_lines():
            if line:
                decoded = line.decode("utf-8")
                if decoded.startswith("data: "):
                    token = decoded[len("data: "):]
                    if token == "[DONE]":
                        break
                    yield token

# ─────────────────────────────────────────────
# CHAT LOGIC
# ─────────────────────────────────────────────
if prompt:
    if not backend_online:
        st.error("⚠️ Backend is offline. Start main.py first: `py main.py`")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for token in stream_from_api(prompt, st.session_state.user_id):
                full_response += token
                placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)

        except requests.exceptions.ConnectionError:
            full_response = "⚠️ Could not reach the backend. Is `main.py` running?"
            placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"⚠️ Something went wrong: {str(e)}"
            placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 0.5rem 0 1rem'>
        <div style='font-size:1.2rem; font-weight:700; color:#ffffff'>🏠 PropertAI</div>
        <div style='font-size:0.78rem; color:#4e6a8a; margin-top:0.2rem'>AI-Powered Real Estate Search</div>
    </div>
    """, unsafe_allow_html=True)

    # Backend status indicator
    if backend_online:
        st.markdown("<div style='font-size:0.82rem; color:#22c55e; margin-bottom:1rem'><span class='status-dot status-online'></span> Backend online</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size:0.82rem; color:#ef4444; margin-bottom:1rem'><span class='status-dot status-offline'></span> Backend offline — run <code>py main.py</code></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='stat-card'><div class='label'>Dataset</div><div class='value'>7,500+ Listings</div></div>
    <div class='stat-card'><div class='label'>Coverage</div><div class='value'>Lahore · Islamabad · Karachi</div></div>
    <div class='stat-card'><div class='label'>Model</div><div class='value'>Llama 3.3 · 70B</div></div>
    <div class='stat-card'><div class='label'>Vector DB</div><div class='value'>Chroma (local)</div></div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.78rem; color:#4e6a8a; font-weight:600; text-transform:uppercase;
                letter-spacing:0.5px; margin-bottom:0.6rem'>Pipeline</div>
    """, unsafe_allow_html=True)

    for icon, label in [
        ("🔍", "Chroma Vector Search"),
        ("🛡️", "Metadata Filter Fallback"),
        ("🎯", "FlashRank Reranking"),
        ("⚡", "Semantic Cache"),
        ("🧠", "Per-user SQLite Memory"),
        ("🚀", "Superlative Bypass Router"),
        ("🌐", "FastAPI Backend"),
    ]:
        st.markdown(f"""
        <div style='display:flex; align-items:center; gap:0.6rem; padding:0.35rem 0;
                    font-size:0.82rem; color:#8b9ab0; border-bottom:1px solid #0d1b2e'>
            <span>{icon}</span><span>{label}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    if st.button("🗑️  Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.user_id = str(uuid.uuid4())
        st.rerun()

    st.markdown(f"""
    <div style='font-size:0.7rem; color:#2a3f5a; margin-top:1rem; text-align:center'>
        Session · {st.session_state.user_id[:8]}
    </div>
    """, unsafe_allow_html=True)