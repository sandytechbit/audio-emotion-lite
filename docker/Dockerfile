FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD bash -lc "uvicorn audio_emotion_lite.infer.api:app --host 0.0.0.0 --port 8000 & streamlit run audio_emotion_lite/ui/app.py --server.port 8501 --server.address 0.0.0.0"
