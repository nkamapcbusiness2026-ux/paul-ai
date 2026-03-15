"""
ui/web.py
----------
Streamlit web interface for the Progressive AI Chatbot.

Run with:  streamlit run ui/web.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.models.schemas import ChatRequest
from app.services.chatbot_service import ChatbotService
from configs.settings import ChatbotMode

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🤖 AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark modern theme overrides */
    body { background: #0f1117; }
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1d27 100%); }
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(90deg, #6c63ff, #3ecf8e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    /* Chat bubbles */
    .chat-user {
        background: #6c63ff22;
        border-left: 3px solid #6c63ff;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #e0e0e0;
    }
    .chat-bot {
        background: #3ecf8e11;
        border-left: 3px solid #3ecf8e;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #e0e0e0;
    }
    .meta-badge {
        font-size: 0.7rem;
        color: #666;
        margin-top: 4px;
    }
    /* Engine badge */
    .engine-badge {
        display: inline-block;
        background: #6c63ff33;
        border: 1px solid #6c63ff77;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.78rem;
        color: #a090ff;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ────────────────────────────────────────────────────
if "messages"   not in st.session_state:   st.session_state.messages   = []
if "session_id" not in st.session_state:   st.session_state.session_id = "web_session"
if "engine"     not in st.session_state:   st.session_state.engine     = ChatbotMode.RULE_BASED.value
if "service"    not in st.session_state:   st.session_state.service    = ChatbotService()

service: ChatbotService = st.session_state.service

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    engine_options = {
        "Stage 1 – Rule Based":  ChatbotMode.RULE_BASED.value,
        "Stage 2 – NLP":         ChatbotMode.NLP.value,
        "Stage 3 – ML Vector":   ChatbotMode.ML.value,
        "Stage 4 – LLM (GPT)":  ChatbotMode.LLM.value,
    }
    selected_label = st.selectbox(
        "🤖 Chatbot Engine",
        options=list(engine_options.keys()),
        index=0,
    )
    st.session_state.engine = engine_options[selected_label]

    st.markdown("---")
    st.markdown("**Session**")
    st.session_state.session_id = st.text_input(
        "Session ID", value=st.session_state.session_id
    )

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        service._memory.clear_session(st.session_state.session_id)
        st.success("Conversation cleared!")

    st.markdown("---")
    if st.button("🏋️ Retrain engine"):
        with st.spinner("Training…"):
            ok, msg = service.train(st.session_state.engine)
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "Progressive AI Chatbot with 4 intelligence stages.\n\n"
        "Switch engines to compare rule-based vs NLP vs ML vs LLM responses."
    )

# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🤖 AI Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Progressive AI Chatbot Framework — switch engines to explore each stage</div>', unsafe_allow_html=True)

# Engine info bar
engine_desc = {
    ChatbotMode.RULE_BASED.value: "🔧 Stage 1: Regex + Keyword Rules",
    ChatbotMode.NLP.value:        "🧠 Stage 2: TF-IDF + Logistic Regression",
    ChatbotMode.ML.value:         "🔍 Stage 3: Sentence Embeddings + FAISS",
    ChatbotMode.LLM.value:        "🚀 Stage 4: LangChain LLM (GPT / HuggingFace)",
}
st.markdown(
    f'<div class="engine-badge">{engine_desc.get(st.session_state.engine, "")}</div>',
    unsafe_allow_html=True,
)

st.divider()

# ── Chat display ─────────────────────────────────────────────────────────────
chat_container = st.container(height=520)
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-user"><strong>You:</strong> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            confidence = msg.get("confidence")
            conf_str   = f" • conf: {confidence:.2f}" if confidence is not None else ""
            st.markdown(
                f'<div class="chat-bot"><strong>Bot:</strong> {msg["content"]}'
                f'<div class="meta-badge">{msg.get("engine","")}{conf_str}</div></div>',
                unsafe_allow_html=True,
            )

# ── Input ─────────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([8, 1])
with col_input:
    user_input = st.chat_input("Type a message…")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("Thinking…"):
        response = service.chat(ChatRequest(
            user_message=user_input,
            session_id=st.session_state.session_id,
            engine=st.session_state.engine,
        ))

    st.session_state.messages.append({
        "role":       "assistant",
        "content":    response.bot_response,
        "engine":     response.engine_used,
        "confidence": response.confidence,
    })
    st.rerun()
