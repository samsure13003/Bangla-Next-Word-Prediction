from pathlib import Path
import json
import pickle
import re
import unicodedata

import numpy as np
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------
# Paths and model configuration
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts_bn_lm"
MODEL_PATH = ARTIFACT_DIR / "bangla_next_word_bilstm.keras"
TOKENIZER_PATH = ARTIFACT_DIR / "bangla_tokenizer.pkl"
REPORT_PATH = ARTIFACT_DIR / "training_report.json"

CONTEXT_LENGTH_DEFAULT = 15

# Keep text normalization consistent with the training notebook.
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
HTML_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
KEEP_RE = re.compile(
    r"[^\u0980-\u09ff\u0964\u0965A-Za-z0-9\s.,;:!?'" + '"' + r"()\-]"
)


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = KEEP_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text.lower()


@st.cache_resource(show_spinner="Loading the trained BiLSTM model...")
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, TOKENIZER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required artifact(s): " + ", ".join(missing)
            + ". Put the model and tokenizer inside artifacts_bn_lm/."
        )

    # compile=False avoids loading training-only optimizer state.
    loaded_model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # The notebook uses left-padding with Embedding(mask_zero=True).
    # Disable the cuDNN fast path to support this mask after loading.
    for layer in loaded_model.layers:
        if isinstance(layer, tf.keras.layers.Bidirectional):
            layer.forward_layer.use_cudnn = False
            layer.backward_layer.use_cudnn = False

    with TOKENIZER_PATH.open("rb") as f:
        loaded_tokenizer = pickle.load(f)

    report = {}
    if REPORT_PATH.exists():
        with REPORT_PATH.open("r", encoding="utf-8") as f:
            report = json.load(f)

    config = report.get("configuration", {})
    context_length = int(config.get("context_length", CONTEXT_LENGTH_DEFAULT))
    vocab_size = int(config.get("vocab_size", loaded_model.output_shape[-1]))
    oov_id = int(loaded_tokenizer.word_index.get("<OOV>", 1))

    return loaded_model, loaded_tokenizer, report, context_length, vocab_size, oov_id


def encode_context(text, tokenizer, context_length):
    cleaned = normalize_text(text)
    ids = tokenizer.texts_to_sequences([cleaned])[0]
    if not ids:
        raise ValueError(
            "এই লেখার কোনো পরিচিত token পাওয়া যায়নি। প্রশিক্ষণের ডেটার সঙ্গে "
            "মিলে এমন কিছু বাংলা শব্দ লিখে আবার চেষ্টা করুন।"
        )

    x = np.zeros((1, context_length), dtype=np.int32)
    x[0, -min(len(ids), context_length):] = ids[-context_length:]
    return x, ids


def get_probabilities(text, model, tokenizer, context_length, oov_id):
    x, ids = encode_context(text, tokenizer, context_length)
    probs = model.predict(x, verbose=0)[0].astype(np.float64)
    probs[0] = 0.0
    if 0 <= oov_id < len(probs):
        probs[oov_id] = 0.0
    total = probs.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("মডেল থেকে বৈধ prediction পাওয়া যায়নি।")
    probs /= total
    return probs, ids, x[0]


def top_predictions(text, model, tokenizer, context_length, oov_id, k=5):
    probs, _, _ = get_probabilities(
        text, model, tokenizer, context_length, oov_id
    )
    ids = np.argsort(probs)[::-1][:k]
    return [
        (tokenizer.index_word.get(int(i), "<OOV>"), float(probs[i]))
        for i in ids
        if probs[i] > 0
    ]


def sample_next_word(text, model, tokenizer, context_length, oov_id,
                     temperature=0.8, top_k=30, rng=None):
    rng = rng or np.random.default_rng()
    probs, _, _ = get_probabilities(
        text, model, tokenizer, context_length, oov_id
    )

    temperature = max(float(temperature), 1e-3)
    logits = np.log(np.maximum(probs, 1e-12)) / temperature
    scaled = np.exp(logits - np.max(logits))
    scaled[0] = 0.0
    if 0 <= oov_id < len(scaled):
        scaled[oov_id] = 0.0

    if top_k and top_k > 0:
        top_ids = np.argsort(scaled)[-top_k:]
        filtered = np.zeros_like(scaled)
        filtered[top_ids] = scaled[top_ids]
        scaled = filtered

    total = scaled.sum()
    if total <= 0:
        return ""
    scaled /= total
    next_id = int(rng.choice(len(scaled), p=scaled))
    return tokenizer.index_word.get(next_id, "")


def generate_text(seed_text, num_words, model, tokenizer, context_length,
                  oov_id, temperature, top_k, random_seed):
    rng = np.random.default_rng(random_seed)
    generated = normalize_text(seed_text)
    for _ in range(num_words):
        word = sample_next_word(
            generated, model, tokenizer, context_length, oov_id,
            temperature=temperature, top_k=top_k, rng=rng
        )
        if not word:
            break
        generated += " " + word
    return generated


# ---------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------
st.set_page_config(
    page_title="Bangla Next-Word Prediction | BiLSTM",
    page_icon="বাংলা",
    layout="wide",
)

st.title("বাংলা Next-Word Prediction")
st.caption("Bidirectional LSTM দিয়ে পরবর্তী শব্দ অনুমান ও বাক্য তৈরি")

try:
    model, tokenizer, report, context_length, vocab_size, oov_id = load_artifacts()
except Exception as exc:
    st.error(f"মডেল লোড করা যায়নি: {exc}")
    st.info(
        "প্রয়োজনীয় ফাইলের অবস্থান:\n\n"
        "artifacts_bn_lm/bangla_next_word_bilstm.keras\n\n"
        "artifacts_bn_lm/bangla_tokenizer.pkl\n\n"
        "training_report.json ঐচ্ছিক, তবে থাকলে ভালো।"
    )
    st.stop()

with st.sidebar:
    st.header("Model information")
    st.success("Model loaded successfully")
    st.write(f"**Architecture:** Bidirectional LSTM")
    st.write(f"**Vocabulary size:** {vocab_size:,}")
    st.write(f"**Context length:** {context_length} tokens")
    st.write(f"**Parameters:** {model.count_params():,}")
    st.divider()
    st.caption("Prediction is based on patterns learned from the training corpus.")

tab_predict, tab_generate, tab_inspect, tab_about = st.tabs(
    ["🔮 Next-word prediction", "✍️ Text generation", "🔎 Tokenizer inspector", "📊 Model details"]
)

with tab_predict:
    st.subheader("পরবর্তী শব্দ অনুমান করুন")
    prompt = st.text_area(
        "বাংলা বাক্য বা phrase লিখুন",
        value="বাংলাদেশ একটি সুন্দর দেশ",
        height=100,
        key="prediction_prompt",
        placeholder="যেমন: বাংলা ভাষা আমাদের"
    )
    top_n = st.slider("কতগুলো সম্ভাব্য শব্দ দেখাব?", 1, 10, 5, key="top_n")

    if st.button("Predict next word", type="primary", key="predict_button"):
        if not prompt.strip():
            st.warning("প্রথমে একটি বাক্য বা phrase লিখুন।")
        else:
            try:
                predictions = top_predictions(
                    prompt, model, tokenizer, context_length, oov_id, k=top_n
                )
                if predictions:
                    st.markdown("### সম্ভাব্য পরবর্তী শব্দ")
                    best_word, best_prob = predictions[0]
                    st.success(f"সবচেয়ে সম্ভাব্য শব্দ: **{best_word}** ({best_prob:.2%})")
                    for word, probability in predictions:
                        st.write(f"**{word}** — {probability:.2%}")
                        st.progress(min(max(probability, 0.0), 1.0))
                    st.info(f"প্রস্তাবিত বাক্য: {normalize_text(prompt)} {best_word}")
            except Exception as exc:
                st.error(str(exc))

with tab_generate:
    st.subheader("নতুন শব্দ যোগ করে বাক্য তৈরি করুন")
    seed_text = st.text_area(
        "শুরুর বাক্য",
        value="বাংলাদেশ একটি সুন্দর দেশ",
        height=90,
        key="generation_prompt"
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        num_words = st.slider("কতটি শব্দ তৈরি হবে?", 1, 60, 15)
    with col2:
        temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
    with col3:
        top_k = st.slider("Top-K", 1, 100, 30)

    random_seed = st.number_input("Random seed", min_value=0, value=42, step=1)

    if st.button("Generate text", type="primary"):
        if not seed_text.strip():
            st.warning("শুরুর বাক্য লিখুন।")
        else:
            try:
                result = generate_text(
                    seed_text, num_words, model, tokenizer, context_length,
                    oov_id, temperature, top_k, int(random_seed)
                )
                st.markdown("### Generated text")
                st.success(result)
                st.download_button(
                    "Download generated text",
                    data=result.encode("utf-8"),
                    file_name="bangla_generated_text.txt",
                    mime="text/plain"
                )
            except Exception as exc:
                st.error(str(exc))

with tab_inspect:
    st.subheader("Tokenizer ও model input পরীক্ষা করুন")
    inspect_text = st.text_input(
        "একটি বাংলা বাক্য লিখুন",
        value="বাংলাদেশ একটি সুন্দর দেশ",
        key="inspect_prompt"
    )
    if st.button("Inspect tokens"):
        try:
            x, ids = encode_context(inspect_text, tokenizer, context_length)
            tokens = [
                tokenizer.index_word.get(int(token_id), "<OOV>")
                for token_id in ids
            ]
            st.write("**Token IDs:**", ids)
            st.write("**Tokens:**", tokens)
            st.write("**Left-padded model input:**")
            st.code(x[0].tolist())
            st.write(f"**Known input words:** {sum(i != oov_id for i in ids)} / {len(ids)}")
            if oov_id in ids:
                st.warning("কিছু শব্দ tokenizer-এর vocabulary-তে নেই; সেগুলো <OOV> হিসেবে encode হয়েছে।")
        except Exception as exc:
            st.error(str(exc))

with tab_about:
    st.subheader("Model details")
    st.write("এই অ্যাপটি আপনার notebook-এ train করা Bangla word-level Bidirectional LSTM model ব্যবহার করে।")
    st.write(
        "Input text প্রথমে notebook-এর একই normalization পদ্ধতিতে পরিষ্কার করা হয়, "
        "তারপর Keras tokenizer দিয়ে token ID-তে রূপান্তর করা হয়।"
    )
    st.write(
        f"মডেলটি সর্বশেষ {context_length}টি token ব্যবহার করে পরবর্তী শব্দের probability "
        "অনুমান করে।"
    )

    metrics = report.get("metrics", {})
    if metrics:
        st.markdown("### Saved evaluation metrics")
        for split in ("train_subset", "validation", "test"):
            values = metrics.get(split)
            if isinstance(values, dict):
                st.markdown(f"**{split.replace('_', ' ').title()}**")
                st.json(values)

    config = report.get("configuration", {})
    if config:
        st.markdown("### Training configuration")
        st.json(config)

st.divider()
st.caption("Educational language-modeling project · Predictions may be incorrect or repetitive.")
