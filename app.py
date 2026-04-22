import tempfile
from pathlib import Path

import streamlit as st

from model_utils import get_device, load_model_from_checkpoint, predict_single


st.set_page_config(page_title="Deepfake Voice Demo", page_icon="🎙️", layout="centered")

st.title("🎙️ Deepfake Voice Detection Demo")
st.caption("Upload a .wav or .flac file and run inference using your pretrained SE-CNN checkpoint.")

checkpoint_path = st.text_input("Checkpoint path", value="deepfake_voice_cnn.pth")
threshold = st.slider("Fake decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01)

uploaded_file = st.file_uploader("Upload audio file", type=["wav", "flac"])

if st.button("Load model"):
    try:
        device = get_device()
        model, config, metrics = load_model_from_checkpoint(checkpoint_path, device=device)
        st.session_state["model"] = model
        st.session_state["config"] = config
        st.session_state["device"] = device
        st.session_state["metrics"] = metrics
        st.success(f"Model loaded on {device}")
    except Exception as exc:
        st.error(f"Could not load checkpoint: {exc}")

if "metrics" in st.session_state and st.session_state["metrics"]:
    st.subheader("Checkpoint metrics")
    metrics = st.session_state["metrics"]
    cols = st.columns(3)
    cols[0].metric("Dev Acc (%)", metrics.get("accuracy", "-"))
    cols[1].metric("Dev AUC", metrics.get("auc", "-"))
    cols[2].metric("Eval EER (%)", metrics.get("eval_eer", metrics.get("eer", "-")))

if uploaded_file is not None:
    st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")

if st.button("Predict"):
    if "model" not in st.session_state:
        st.warning("Load the model first.")
    elif uploaded_file is None:
        st.warning("Please upload a .wav or .flac file.")
    else:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            result = predict_single(
                tmp_path,
                model=st.session_state["model"],
                config=st.session_state.get("config"),
                device=st.session_state.get("device"),
                threshold=threshold,
            )

            st.subheader("Prediction")
            st.write(f"**Label:** {result['label']}")
            st.write(f"**Confidence:** {result['confidence'] * 100:.2f}%")

            st.subheader("Class probabilities")
            st.progress(float(result["p_fake"]), text=f"Fake probability: {result['p_fake']:.4f}")
            st.progress(float(result["p_real"]), text=f"Real probability: {result['p_real']:.4f}")

            if result["label"] == "Fake Voice":
                st.error("Model prediction: Fake voice")
            else:
                st.success("Model prediction: Real voice")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
