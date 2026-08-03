"""
app.py
------
AI Fish Identification Assistant — Streamlit app.

Flow (single continuous page):
    1. User uploads a fish photo.
    2. CNN (MobileNetV2) classifies the species.
    3. LangChain + Gemini generates a fact sheet about that fish.
    4. The fact sheet is read aloud via text-to-speech.
    5. Directly below: user can ask follow-up questions by TYPING or SPEAKING;
       speech is transcribed, answered by the LLM (with conversation memory),
       and read back aloud.

Run:
    cd src
    streamlit run app.py
"""

import hashlib
import os
import re
import sys

import streamlit as st
from streamlit_mic_recorder import mic_recorder

sys.path.append(os.path.dirname(__file__))

from predict import FishClassifier
from llm_chain import generate_fish_info, ask_followup, LANGUAGE_NAMES
from speech_utils import speech_to_text_from_bytes, text_to_speech_bytes
from report_utils import generate_fact_sheet_pdf

st.set_page_config(
    page_title="AI Fish Identification Assistant",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "fish_classifier.h5")
CLASS_INDICES_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "class_indices.json")

FACT_ICONS = {
    "Fish Name": "🐟",
    "Scientific Name": "🔬",
    "Habitat": "🌊",
    "Nutrition": "🥗",
    "Average Weight": "⚖️",
    "Cooking Uses": "🍳",
    "Health Benefits": "💪",
}

CUSTOM_CSS = """
<style>
.stApp {
    background: linear-gradient(180deg, #071c2c 0%, #0b2f45 45%, #0e3b52 100%);
}
[data-testid="stSidebar"] {
    background: #05141f;
}
.hero {
    padding: 1.6rem 1.8rem;
    border-radius: 18px;
    background: linear-gradient(120deg, #0f4c6b 0%, #147d92 100%);
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1.4rem;
}
.hero h1 { margin: 0; font-size: 2rem; color: #ffffff; }
.hero p { margin: 0.3rem 0 0 0; color: #d7f2f7; font-size: 1rem; }
.result-badge {
    display: inline-block;
    padding: 0.5rem 1.1rem;
    border-radius: 999px;
    background: linear-gradient(120deg, #1fb17a, #17a389);
    color: white;
    font-weight: 600;
    font-size: 1.05rem;
    margin-bottom: 0.6rem;
}
.fact-card {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.7rem;
}
.fact-label {
    color: #7fd8e8;
    font-weight: 700;
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.15rem;
}
.fact-value { color: #f2fbfd; font-size: 1rem; line-height: 1.4; }
.qa-bubble-q {
    background: rgba(20,125,146,0.25);
    border-radius: 12px 12px 2px 12px;
    padding: 0.6rem 0.9rem;
    margin: 0.3rem 0;
    color: #eafcff;
}
.qa-bubble-a {
    background: rgba(31,177,122,0.18);
    border-radius: 12px 12px 12px 2px;
    padding: 0.6rem 0.9rem;
    margin: 0.3rem 0 0.9rem 0;
    color: #eafcff;
}
.section-divider { margin: 1.6rem 0 1rem 0; border-top: 1px solid rgba(255,255,255,0.12); }
</style>
"""


def parse_fact_sheet(text: str) -> dict:
    facts = {}
    pattern = r"(Fish Name|Scientific Name|Habitat|Nutrition|Average Weight|Cooking Uses|Health Benefits):\s*"
    parts = re.split(pattern, text)
    for i in range(1, len(parts) - 1, 2):
        label = parts[i].strip()
        value = parts[i + 1].strip()
        facts[label] = value
    return facts


def render_fact_sheet(text: str):
    facts = parse_fact_sheet(text)
    if not facts:
        st.markdown(text)
        return
    cols = st.columns(2)
    for idx, (label, value) in enumerate(facts.items()):
        icon = FACT_ICONS.get(label, "📌")
        with cols[idx % 2]:
            st.markdown(
                f"""<div class="fact-card">
                        <div class="fact-label">{icon} {label}</div>
                        <div class="fact-value">{value}</div>
                    </div>""",
                unsafe_allow_html=True,
            )


@st.cache_resource
def load_classifier():
    return FishClassifier(MODEL_PATH, CLASS_INDICES_PATH)


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """<div class="hero">
                <h1>🐟 AI Fish Identification Assistant</h1>
                <p>Upload a photo of an Indian seafood fish — a CNN identifies the species,
                Gemini writes a fact sheet, and you can ask follow-up questions by voice or text.</p>
            </div>""",
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_fish" not in st.session_state:
        st.session_state.current_fish = None

    with st.sidebar:
        st.markdown("### 🌐 Output language")
        language_label = st.selectbox(
            "Fact sheets and answers will be generated in:",
            options=["English", "Hindi (हिन्दी)", "Marathi (मराठी)"],
            index=0,
            label_visibility="collapsed",
        )
        language_code = {"English": "en", "Hindi (हिन्दी)": "hi", "Marathi (मराठी)": "mr"}[language_label]
        st.session_state.language = language_code

        st.divider()
        st.markdown("### 🧭 How it works")
        st.markdown(
            "1. **Upload** a fish photo\n"
            "2. **CNN** predicts the species\n"
            "3. **Gemini (via LangChain)** writes a fact sheet\n"
            "4. **Text-to-speech** reads it aloud\n"
            "5. **Ask anything** by typing or speaking, right below"
        )
        st.divider()
        st.markdown("### 🐠 Supported species")
        st.caption("Pomfret · Black Pomfret · Rohu · Mackerel · Tilapia · Prawn · Rani Fish · Bhetki")
        st.divider()
        if st.session_state.chat_history:
            if st.button("🗑️ Clear conversation"):
                st.session_state.chat_history = []
                st.rerun()

    # ----------------------------------------------------------------- #
    # SECTION 1 — Identify
    # ----------------------------------------------------------------- #
    try:
        classifier = load_classifier()
        model_ready = True
    except FileNotFoundError:
        model_ready = False
        st.warning(
            "⚠️ No trained model found yet. Run `split_dataset.py` then "
            "`train_cnn.py` first (see README). You can still try the LLM "
            "explanation below by typing a fish name manually."
        )

    st.markdown("### 1️⃣ Identify a fish")
    col_upload, col_result = st.columns([1, 1.3], gap="large")

    with col_upload:
        uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png"])
        manual_fish_name = None
        if not model_ready:
            manual_fish_name = st.text_input("Or type a fish name to test the LLM explanation:")
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded image", width="stretch")

    info_text = None
    with col_result:
        if uploaded_file is not None and model_ready:
            # Streamlit reruns this whole script on every interaction (e.g. typing
            # a follow-up question). Without caching, that would re-run the CNN
            # AND call Gemini again on every keystroke, burning API quota fast.
            # We cache results per (image, language) so they're computed once.
            cache_key = (uploaded_file.file_id, st.session_state.language)

            if st.session_state.get("cache_key") != cache_key:
                tmp_path = os.path.join(os.path.dirname(__file__), "_tmp_upload.jpg")
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                with st.spinner("🔍 Classifying fish species..."):
                    label, confidence, top3 = classifier.predict(tmp_path)
                os.remove(tmp_path)

                st.session_state.current_fish = label

                try:
                    with st.spinner("✍️ Asking Gemini to write a fact sheet..."):
                        info_text = generate_fish_info(label, confidence, language=st.session_state.language)
                except Exception as e:
                    st.error(
                        f"⚠️ Couldn't reach Gemini ({type(e).__name__}: {e}). "
                        "Check your `.env` API key, your internet connection, "
                        "or you may have hit the free-tier daily quota — see "
                        "https://ai.google.dev/gemini-api/docs/rate-limits"
                    )
                    info_text = None

                # Cache everything for this image so later reruns (e.g. asking
                # a follow-up question) reuse it instead of calling the API again.
                st.session_state.cache_key = cache_key
                st.session_state.cached_label = label
                st.session_state.cached_confidence = confidence
                st.session_state.cached_top3 = top3
                st.session_state.cached_info_text = info_text

                cached_audio = None
                if info_text:
                    try:
                        with st.spinner("🔊 Generating audio..."):
                            cached_audio = text_to_speech_bytes(info_text, lang=st.session_state.language)
                    except Exception as e:
                        st.warning(f"⚠️ Fact sheet generated, but audio failed: {e}")
                st.session_state.cached_audio = cached_audio
            else:
                # Same image + language as last run — reuse cached results, no API call.
                label = st.session_state.cached_label
                confidence = st.session_state.cached_confidence
                top3 = st.session_state.cached_top3
                info_text = st.session_state.cached_info_text

            st.markdown(
                f'<div class="result-badge">🐟 {label} · {confidence:.1%} confidence</div>',
                unsafe_allow_html=True,
            )
            with st.expander("See top 3 predictions"):
                for cls, conf in top3:
                    st.progress(conf, text=f"{cls} — {conf:.1%}")

            if info_text:
                st.markdown("#### 📋 Fish Fact Sheet")
                render_fact_sheet(info_text)

                if st.session_state.get("cached_audio"):
                    st.audio(st.session_state.cached_audio, format="audio/mp3")

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "⬇️ Download as .txt",
                        data=info_text,
                        file_name=f"{label.replace(' ', '_')}_fact_sheet.txt",
                        mime="text/plain",
                    )
                with dl_col2:
                    pdf_bytes = generate_fact_sheet_pdf(f"{label} — Fish Fact Sheet", info_text)
                    st.download_button(
                        "⬇️ Download as PDF",
                        data=pdf_bytes,
                        file_name=f"{label.replace(' ', '_')}_fact_sheet.pdf",
                        mime="application/pdf",
                    )

        elif manual_fish_name:
            st.session_state.current_fish = manual_fish_name
            try:
                with st.spinner("✍️ Asking Gemini..."):
                    info_text = generate_fish_info(manual_fish_name, 1.0, language=st.session_state.language)
                st.markdown("#### 📋 Fish Fact Sheet")
                render_fact_sheet(info_text)
                audio_bytes = text_to_speech_bytes(info_text, lang=st.session_state.language)
                st.audio(audio_bytes, format="audio/mp3")
            except Exception as e:
                st.error(f"⚠️ Couldn't reach Gemini ({type(e).__name__}: {e}).")
        else:
            st.info("👈 Upload a fish photo to get started.")

    # ----------------------------------------------------------------- #
    # SECTION 2 — Ask (directly below, same page, same flow)
    # ----------------------------------------------------------------- #
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 2️⃣ Ask a follow-up question")
    if st.session_state.current_fish:
        st.caption(f"Currently discussing: **{st.session_state.current_fish}**")
    else:
        st.caption("Type a question, or record your voice and it will be transcribed automatically.")

    col_type, col_mic = st.columns([3, 1])
    with col_type:
        typed_question = st.text_input(
            "Type your question", key="typed_q",
            placeholder="e.g. Is this fish good for weight loss?"
        )
        ask_clicked = st.button("💬 Ask")
    with col_mic:
        st.write("")
        audio = mic_recorder(start_prompt="🎤 Record", stop_prompt="⏹ Stop", key="recorder")

    # A question can come from two independent sources — typing + clicking "Ask",
    # or recording a new voice clip. We handle them separately instead of one
    # "question" variable with an if/elif, because that let a stale typed
    # question silently keep winning over a freshly recorded voice question.
    question = None

    if ask_clicked and typed_question.strip():
        # st.button() only returns True on the exact rerun it was clicked —
        # never on unrelated reruns — so this naturally fires once per click.
        question = typed_question.strip()

    elif audio and audio.get("bytes"):
        # mic_recorder keeps returning the SAME last recording on every rerun
        # until you record again, so we hash the audio bytes and only process
        # it when the hash actually changes (i.e. a genuinely new recording).
        audio_hash = hashlib.md5(audio["bytes"]).hexdigest()
        if audio_hash != st.session_state.get("last_audio_hash"):
            st.session_state.last_audio_hash = audio_hash
            with st.spinner("🎙️ Transcribing your voice..."):
                question = speech_to_text_from_bytes(audio["bytes"], suffix=".wav")
            st.info(f'You said: "{question}"')

    if question:
        context_note = (
            f" (regarding the {st.session_state.current_fish})"
            if st.session_state.current_fish else ""
        )
        try:
            with st.spinner("🤔 Thinking..."):
                answer = ask_followup(question + context_note, language=st.session_state.language)
        except Exception as e:
            st.error(
                f"⚠️ Couldn't get an answer from Gemini ({type(e).__name__}: {e}). "
                "This is usually a rate limit, network timeout, or an invalid API key — "
                "check your `.env` file and try again in a moment."
            )
            answer = None

        if answer:
            st.session_state.chat_history.append((question, answer))
            st.session_state.last_answered_question = question
            st.session_state.last_answer = answer

            try:
                st.session_state.last_answer_audio = text_to_speech_bytes(answer, lang=st.session_state.language)
            except Exception as e:
                st.warning(f"⚠️ Got the answer, but couldn't generate audio: {e}")
                st.session_state.last_answer_audio = None

    # Show the most recent Q&A even on reruns that weren't triggered by a new
    # question (e.g. you switched the language dropdown) — otherwise the
    # answer would vanish from view even though it's still the current one.
    if st.session_state.get("last_answer"):
        st.markdown(f'<div class="qa-bubble-q">🧑 {st.session_state.last_answered_question}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="qa-bubble-a">🤖 {st.session_state.last_answer}</div>', unsafe_allow_html=True)
        if st.session_state.get("last_answer_audio"):
            st.audio(st.session_state.last_answer_audio, format="audio/mp3")

    if st.session_state.chat_history:
        with st.expander(f"📜 Full conversation ({len(st.session_state.chat_history)} messages)"):
            for q, a in st.session_state.chat_history:
                st.markdown(f'<div class="qa-bubble-q">🧑 {q}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="qa-bubble-a">🤖 {a}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
