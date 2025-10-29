import os
import argparse
from typing import List, Tuple

import joblib
import numpy as np
import librosa

from audio_emotion_lite.data import RAVDESSDataset, CREAMADataset
from audio_emotion_lite.features import extract_features
from audio_emotion_lite.models import build_random_forest

EMOTIONS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]


def build_index(data_dir: str, datasets: List[str]) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    if "ravdess" in datasets:
        d = RAVDESSDataset(data_dir)
        items.extend(list(zip(d.files, d.labels)))
    if "crema" in datasets or "cremad" in datasets:
        d = CREAMADataset(data_dir)
        items.extend(list(zip(d.files, d.labels)))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--dataset", nargs="+", default=["ravdess", "crema"])
    parser.add_argument("--out_dir", default="runs/rf")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    items = build_index(args.data_dir, args.dataset)
    label_to_idx = {e: i for i, e in enumerate(EMOTIONS)}

    X: List[np.ndarray] = []
    y: List[int] = []
    for path, label in items:
        audio, sr = librosa.load(path, sr=16000)
        feat, _ = extract_features(audio, sr)
        X.append(feat)
        y.append(label_to_idx.get(label, 0))

    X_mat = np.stack(X)
    y_arr = np.array(y)

    clf = build_random_forest()
    clf.fit(X_mat, y_arr)

    out_path = os.path.join(args.out_dir, "rf.joblib")
    joblib.dump({"model": clf, "label_to_idx": label_to_idx}, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
