import os
import streamlit as st
import tempfile
import requests
import librosa

st.set_page_config(page_title="Audio Emotion Lite", page_icon="🎧", layout="centered")

st.title("🎧 Audio Emotion Lite")

api_url = st.text_input("API URL", value=os.environ.get("AEL_API_URL", "http://localhost:8000"))
model = st.selectbox("Model", ["CNN (Torch/ONNX)", "RandomForest"])

if model.startswith("CNN"):
    ckpt = st.text_input("Torch checkpoint (optional if ONNX)", value="")
    onnx = st.text_input("ONNX path (optional)", value="")
else:
    rf_path = st.text_input("RandomForest joblib path", value="runs/rf/rf.joblib")

uploaded_files = st.file_uploader("Upload WAV files", type=["wav"], accept_multiple_files=True)

if st.button("Run Inference") and uploaded_files:
    files = [("files", (f.name, f.getvalue(), f.type or "audio/wav")) for f in uploaded_files]
    if model.startswith("CNN"):
        data = {}
        if ckpt:
            data["checkpoint"] = ckpt
        if onnx:
            data["onnx_path"] = onnx
        resp = requests.post(f"{api_url}/predict/cnn", files=files, data=data, timeout=300)
    else:
        data = {"joblib_path": rf_path}
        resp = requests.post(f"{api_url}/predict/rf", files=files, data=data, timeout=300)
    if resp.ok:
        res = resp.json()
        for item in res.get("results", []):
            st.write(f"File: {item['path']}")
            st.write(f"Prediction: {item['label']}")
            st.write(f"Latency: {item['latency_sec']:.3f}s, RTF: {item['rtf']:.2f}")
            st.json(item.get("probs", {}))
    else:
        st.error(f"Request failed: {resp.status_code} {resp.text}")

st.caption("Tip: Start the API with uvicorn audio_emotion_lite.infer.api:app --port 8000")
