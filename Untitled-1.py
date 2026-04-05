"""
Tomato Detection - Streamlit Web App
======================================
Upload a tomato image and get an instant classification.

Install & run:
    pip install streamlit tensorflow pillow
    streamlit run 4_app.py
"""

import io
import numpy as np
from pathlib import Path
import streamlit as st
from PIL import Image
import tensorflow as tf

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "tomato_cnn.keras"
IMG_SIZE   = (128, 128)
CLASSES    = ["ripe", "unripe", "spoil"]

CLASS_INFO = {
    "ripe": {
        "emoji": "🍅",
        "color": "#22c55e",
        "bg":    "#f0fdf4",
        "desc":  "This tomato is ripe and ready to eat! Deep red colour, firm yet yielding texture.",
    },
    "unripe": {
        "emoji": "🟢",
        "color": "#f59e0b",
        "bg":    "#fffbeb",
        "desc":  "This tomato is unripe. It will need a few more days at room temperature to ripen.",
    },
    "spoil": {
        "emoji": "⚠️",
        "color": "#ef4444",
        "bg":    "#fef2f2",
        "desc":  "This tomato shows signs of spoilage. It should be discarded.",
    },
}


# ─── Load model (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not Path(MODEL_PATH).exists():
        st.error(
            f"Model file **{MODEL_PATH}** not found.\n\n"
            "Please run `python 2_train_model.py` first to train and save the model."
        )
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)


# ─── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(image: Image.Image) -> np.ndarray:
    img   = image.convert("RGB").resize(IMG_SIZE)
    arr   = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)


# ─── Prediction ───────────────────────────────────────────────────────────────
def predict(model, image: Image.Image) -> tuple[str, float, dict]:
    batch = preprocess(image)
    probs = model.predict(batch, verbose=0)[0]
    idx   = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]), {c: float(probs[i]) for i, c in enumerate(CLASSES)}


# ─── UI ───────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Tomato Classifier",
        page_icon="🍅",
        layout="centered",
    )

    # Header
    st.title("🍅 Tomato Classification")
    st.markdown(
        "Upload a tomato image and the CNN model will classify it as "
        "**Ripe**, **Unripe**, or **Spoil**."
    )
    st.divider()

    model = load_model()

    # Upload widget
    uploaded = st.file_uploader(
        "Choose a tomato image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )

    if uploaded is not None:
        image = Image.open(uploaded)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.subheader("Uploaded image")
            st.image(image, use_container_width=True, caption=uploaded.name)

        with col2:
            st.subheader("Prediction")
            with st.spinner("Analysing..."):
                pred_class, confidence, probs = predict(model, image)

            info = CLASS_INFO[pred_class]

            # Result card
            st.markdown(
                f"""
                <div style="
                    background:{info['bg']};
                    border-left: 4px solid {info['color']};
                    border-radius: 8px;
                    padding: 16px 20px;
                    margin-bottom: 16px;
                ">
                    <span style="font-size:2rem">{info['emoji']}</span>
                    <h2 style="color:{info['color']};margin:4px 0 8px">{pred_class.upper()}</h2>
                    <p style="color:#374151;margin:0">{info['desc']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Confidence bar
            st.markdown(f"**Confidence: {confidence * 100:.1f}%**")
            st.progress(confidence)

            # All class probabilities
            st.markdown("**All class probabilities**")
            for cls, prob in sorted(probs.items(), key=lambda x: -x[1]):
                bar_pct = int(prob * 100)
                c_info  = CLASS_INFO[cls]
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:6px'>"
                    f"  <span style='width:60px;font-size:13px;color:#6b7280'>{cls}</span>"
                    f"  <div style='flex:1;background:#e5e7eb;border-radius:4px;height:12px'>"
                    f"    <div style='width:{bar_pct}%;background:{c_info['color']};height:100%;border-radius:4px'></div>"
                    f"  </div>"
                    f"  <span style='font-size:13px;min-width:42px;text-align:right'>{prob*100:.1f}%</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    else:
        # Placeholder state
        st.info("👆 Upload a tomato image above to get started.")

        # Show class info cards
        st.subheader("What does each class mean?")
        cols = st.columns(3)
        for col, cls in zip(cols, CLASSES):
            info = CLASS_INFO[cls]
            with col:
                st.markdown(
                    f"""
                    <div style="
                        border:1px solid #e5e7eb;
                        border-radius:8px;
                        padding:16px;
                        text-align:center;
                    ">
                        <div style="font-size:2rem">{info['emoji']}</div>
                        <h4 style="color:{info['color']};margin:8px 0 4px">{cls.capitalize()}</h4>
                        <p style="font-size:13px;color:#6b7280;margin:0">{info['desc']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Footer
    st.divider()
    st.markdown(
        "<p style='text-align:center;color:#9ca3af;font-size:12px'>"
        "Tomato Classifier · CNN trained with TensorFlow/Keras"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()