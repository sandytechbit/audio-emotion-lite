import io
import time
from typing import List, Dict, Tuple, Optional

import numpy as np
import librosa
import torch
import onnxruntime as ort
import joblib

from audio_emotion_lite.models import SmallCNN


class CNNPredictor:
    def __init__(self, checkpoint: Optional[str] = None, onnx_path: Optional[str] = None):
        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}
        self.session: Optional[ort.InferenceSession] = None
        self.model: Optional[SmallCNN] = None
        if onnx_path:
            self._load_onnx(onnx_path)
        elif checkpoint:
            self._load_torch(checkpoint)
        else:
            raise ValueError("Provide checkpoint or onnx_path")

    def _load_torch(self, checkpoint: str) -> None:
        ckpt = torch.load(checkpoint, map_location="cpu")
        self.label_to_idx = ckpt.get("label_to_idx", {})
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        model = SmallCNN(num_classes=len(self.label_to_idx) or 8)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.model = model

    def _load_onnx(self, path: str) -> None:
        sess_opts = ort.SessionOptions()
        self.session = ort.InferenceSession(path, sess_options=sess_opts, providers=["CPUExecutionProvider"]) 
        # Labels can be stored externally; default to common set
        labels = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
        self.label_to_idx = {e: i for i, e in enumerate(labels)}
        self.idx_to_label = {i: e for e, i in self.label_to_idx.items()}

    def _to_input(self, y: np.ndarray, sr: int) -> np.ndarray:
        if y.ndim > 1:
            y = np.mean(y, axis=0)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        x = mel_db.astype(np.float32)[None, None, :, :]  # (1,1,F,T)
        return x

    def predict(self, wav_path: str) -> Tuple[str, Dict[str, float], float]:
        y, sr = librosa.load(wav_path, sr=16000)
        x = self._to_input(y, sr)
        start = time.time()
        if self.session is not None:
            logits = self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
            logits = torch.from_numpy(logits)
        else:
            with torch.no_grad():
                logits = self.model(torch.from_numpy(x))  # type: ignore[arg-type]
        probs = torch.softmax(logits[0], dim=-1).numpy()
        latency = time.time() - start
        pred_idx = int(np.argmax(probs))
        label = self.idx_to_label.get(pred_idx, str(pred_idx))
        return label, {self.idx_to_label[i]: float(p) for i, p in enumerate(probs)}, latency

    def predict_batch(self, wav_paths: List[str]) -> List[Dict[str, object]]:
        results = []
        for p in wav_paths:
            label, probs, latency = self.predict(p)
            duration = librosa.get_duration(path=p)
            rtf = latency / max(duration, 1e-6)
            results.append({"path": p, "label": label, "probs": probs, "latency_sec": latency, "rtf": rtf})
        return results


class RFPredictor:
    def __init__(self, joblib_path: str):
        data = joblib.load(joblib_path)
        self.model = data["model"]
        self.label_to_idx = data.get("label_to_idx", {})
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}

    def _feat(self, wav_path: str) -> np.ndarray:
        y, sr = librosa.load(wav_path, sr=16000)
        # Use same extractors as training
        import audio_emotion_lite.features as F

        feat, _ = F.extract_features(y, sr)
        return feat

    def predict(self, wav_path: str) -> Tuple[str, Dict[str, float], float]:
        start = time.time()
        feat = self._feat(wav_path)
        proba = self.model.predict_proba([feat])[0]
        latency = time.time() - start
        idx = int(np.argmax(proba))
        label = self.idx_to_label.get(idx, str(idx))
        return label, {self.idx_to_label[i]: float(p) for i, p in enumerate(proba)}, latency

    def predict_batch(self, wav_paths: List[str]) -> List[Dict[str, object]]:
        results = []
        for p in wav_paths:
            label, probs, latency = self.predict(p)
            duration = librosa.get_duration(path=p)
            rtf = latency / max(duration, 1e-6)
            results.append({"path": p, "label": label, "probs": probs, "latency_sec": latency, "rtf": rtf})
        return results
