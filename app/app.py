"""
Smart SMS Scam Detection - Streamlit app
CS4083 Text Mining and NLP - Effat University

The app uses the fine-tuned DistilBERT model saved on Hugging Face Hub.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

# Hugging Face model repo (change this to your own repo name)
MODEL_ID = "jumanah-99/sms-scam-distilbert"

MAX_LENGTH = 128

CLASS_INFO = {
    "ham": {
        "title": "Ham",
        "subtitle": "Looks like a normal message",
        "color": "#22c55e",
        "icon": "✅",
        "advice": "No scam pattern was found. Still be careful with unknown senders.",
    },
    "spam": {
        "title": "Spam",
        "subtitle": "Unwanted promotional message",
        "color": "#f59e0b",
        "icon": "📢",
        "advice": "This looks like advertising or a subscription offer. You can ignore it or reply STOP if you trust the sender.",
    },
    "smishing": {
        "title": "Smishing",
        "subtitle": "Possible SMS phishing",
        "color": "#ef4444",
        "icon": "🚨",
        "advice": "Do not click links, call numbers or share codes or personal details. Contact the company using its official number.",
    },
}

EXAMPLES = {
    "Personal message": "Hey, are we still meeting for lunch today?",
    "Bank warning": "Security alert: your card has been restricted. Verify your identity at https://card-check.example to restore access.",
    "Promotion": "FREE ringtones this week only! Text TONES to 80082. Reply STOP to opt out.",
}

st.set_page_config(
    page_title="SMS Scam Detector",
    page_icon="🛡️",
    layout="centered",
)

# --------------------------------------------------
# 2. Style (dark, techy)
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background: radial-gradient(circle at 20% 0%, #0f2a3d 0%, #0a0f1a 45%, #05070d 100%);
    }
    .block-container { padding-top: 2.5rem; max-width: 760px; }

    .hero { text-align: center; margin-bottom: 1.8rem; }
    .hero .badge {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        border: 1px solid #1f3b52; color: #38bdf8; font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace; letter-spacing: 0.08em;
        background: rgba(56, 189, 248, 0.08);
    }
    .hero h1 {
        font-size: 2.6rem; font-weight: 800; margin: 0.6rem 0 0.3rem 0;
        background: linear-gradient(90deg, #e2e8f0, #38bdf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p { color: #94a3b8; font-size: 1rem; }

    .stTextArea textarea {
        background: #0b1220 !important; color: #e2e8f0 !important;
        border: 1px solid #1e293b !important; border-radius: 14px !important;
        font-family: 'JetBrains Mono', monospace; font-size: 0.95rem;
    }
    .stTextArea textarea:focus { border-color: #38bdf8 !important; box-shadow: 0 0 0 1px #38bdf8 !important; }

    div.stButton > button {
        border-radius: 12px; font-weight: 600; border: 1px solid #1e293b;
        background: #0b1220; color: #cbd5e1;
    }
    div.stButton > button:hover { border-color: #38bdf8; color: #38bdf8; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #38bdf8); color: #05070d; border: none;
    }

    .result-card {
        border-radius: 18px; padding: 1.4rem 1.6rem; margin-top: 1.2rem;
        background: rgba(15, 23, 42, 0.85); border: 1px solid #1e293b;
    }
    .result-top { display: flex; align-items: center; gap: 14px; }
    .result-icon { font-size: 2.2rem; }
    .result-label { font-size: 1.7rem; font-weight: 800; margin: 0; }
    .result-sub { color: #94a3b8; margin: 0; font-size: 0.95rem; }
    .advice {
        margin-top: 1rem; padding: 0.8rem 1rem; border-radius: 12px;
        background: rgba(148, 163, 184, 0.08); color: #cbd5e1; font-size: 0.92rem;
    }

    .bar-row { margin-top: 0.9rem; }
    .bar-head { display: flex; justify-content: space-between; color: #cbd5e1;
                font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }
    .bar-bg { height: 10px; border-radius: 999px; background: #1e293b; overflow: hidden; margin-top: 4px; }
    .bar-fill { height: 100%; border-radius: 999px; }

    .note { color: #64748b; font-size: 0.8rem; margin-top: 1rem; text-align: center; }
    section[data-testid="stSidebar"] { background: #070b14; border-right: 1px solid #111827; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 3. Load model (cached, loaded once)
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model


def classify(text, tokenizer, model):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**inputs).logits
    scores = torch.softmax(logits, dim=1)[0].tolist()

    # Use the label names saved in the model config
    id2label = model.config.id2label
    results = {id2label[i].lower(): scores[i] for i in range(len(scores))}

    n_tokens = len(tokenizer(text, truncation=False)["input_ids"])
    return results, n_tokens > MAX_LENGTH

# --------------------------------------------------
# 4. Sidebar
# --------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ About")
    st.write(
        "This app classifies an SMS message into three classes using a "
        "fine-tuned **DistilBERT** model."
    )
    for key in ["ham", "spam", "smishing"]:
        info = CLASS_INFO[key]
        st.markdown(f"**{info['icon']} {info['title']}** — {info['subtitle']}")
    st.divider()
    st.caption(
        "Trained on English SMS messages (Mishra & Soni dataset). "
        "Results may be less accurate for other languages or new scam types."
    )
    st.caption("CS4083 Text Mining & NLP · Effat University")

# --------------------------------------------------
# 5. Main page
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <span class="badge">DISTILBERT · NLP</span>
        <h1>SMS Scam Detector</h1>
        <p>Paste an SMS message to check if it is Ham, Spam, or Smishing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "message" not in st.session_state:
    st.session_state.message = ""

st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (name, text) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.message = text

message = st.text_area(
    "SMS message",
    key="message",
    height=150,
    placeholder="Type or paste the SMS message here...",
    label_visibility="collapsed",
)

analyze = st.button("Analyze message", type="primary", use_container_width=True)

if analyze:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        try:
            tokenizer, model = load_model()
            results, was_cut = classify(message, tokenizer, model)
        except Exception as error:
            st.error(f"Could not analyze the message: {error}")
            st.stop()

        predicted = max(results, key=results.get)
        info = CLASS_INFO[predicted]

        bars = ""
        for key in ["ham", "spam", "smishing"]:
            score = results.get(key, 0.0) * 100
            color = CLASS_INFO[key]["color"]
            bars += f"""
            <div class="bar-row">
                <div class="bar-head"><span>{CLASS_INFO[key]['title']}</span><span>{score:.1f}%</span></div>
                <div class="bar-bg"><div class="bar-fill" style="width:{score:.1f}%; background:{color};"></div></div>
            </div>"""

        st.markdown(
            f"""
            <div class="result-card" style="border-color:{info['color']}55; box-shadow:0 0 30px {info['color']}22;">
                <div class="result-top">
                    <div class="result-icon">{info['icon']}</div>
                    <div>
                        <p class="result-label" style="color:{info['color']};">{info['title']}</p>
                        <p class="result-sub">{info['subtitle']}</p>
                    </div>
                </div>
                {bars}
                <div class="advice">{info['advice']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if was_cut:
            st.info(f"The message is long, so only the first {MAX_LENGTH} tokens were analyzed.")

        st.markdown(
            '<p class="note">Scores are the model\'s softmax outputs, not guaranteed probabilities. '
            "A Ham result does not prove that a message is safe.</p>",
            unsafe_allow_html=True,
        )
