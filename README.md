# audio-emotion-lite

Lightweight speech emotion recognition with MFCC/Chroma features and small CNN/RandomForest baselines. Includes batch inference API, Streamlit UI, ONNX export, and evaluation utilities.

## Features
- MFCC + Chroma features
- Baselines: PyTorch CNN and scikit-learn RandomForest
- Batch inference FastAPI
- Streamlit UI for single/batch files
- Evaluations: accuracy, F1, confusion matrix
- Latency metrics and real-time factor (RTF)
- Datasets: RAVDESS and CREMA-D
- Optional upsell: simple multi-speaker diarization + call summaries

## Setup
```bash
python -m venv .venv
. .venv/Scripts/activate  # on Windows PowerShell use: . .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

Optional system deps (Docker image includes these):
- ffmpeg
- libsndfile1

## Quickstart
- Train CNN:
```bash
python -m audio_emotion_lite.train.train_cnn --data_dir path/to/data --dataset ravdess crema --epochs 5
```
- Train RandomForest (features precomputed on the fly):
```bash
python -m audio_emotion_lite.train.train_rf --data_dir path/to/data --dataset ravdess crema
```
- Export ONNX:
```bash
python -m audio_emotion_lite.onnx.export --checkpoint runs/cnn/best.pt --out model.onnx
```
- Run API:
```bash
uvicorn audio_emotion_lite.infer.api:app --host 0.0.0.0 --port 8000
```
- Run Streamlit UI:
```bash
streamlit run audio_emotion_lite/ui/app.py
```

## Datasets
Place RAVDESS and CREMA-D under a common `data_dir`.
- RAVDESS: `RAVDESS/Audio_Speech_Actors_01-24/Actor_*/**/*.wav`
- CREMA-D: `CREMA-D/AudioWAV/*.wav`

The loaders infer labels from filenames.

## Docker
```bash
docker build -t audio-emotion-lite -f docker/Dockerfile .
docker run -p 8000:8000 -p 8501:8501 -v %cd%/data:/app/data audio-emotion-lite
```

Inside the container, API is on 8000 and Streamlit on 8501.

## Evaluation
```bash
python -m audio_emotion_lite.eval.metrics --data_dir path --dataset ravdess crema --checkpoint runs/cnn/best.pt
python -m audio_emotion_lite.eval.latency --files data/some/*.wav
```

## Diarization (upsell)
A lightweight, dependency-free diarization demo using spectral clustering over MFCC stats is provided in `audio_emotion_lite/upsell/diarize.py`. It is not production-grade but works for demo call summaries.
