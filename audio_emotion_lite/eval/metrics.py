import argparse
import itertools
from typing import List

import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from audio_emotion_lite.infer import CNNPredictor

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="*")
    parser.add_argument("--list", help="Path to a text file with wav_path,label per line", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_cm", default="confusion_matrix.png")
    args = parser.parse_args()

    predictor = CNNPredictor(checkpoint=args.checkpoint)

    wavs: List[str] = []
    labels: List[str] = []

    if args.list:
        with open(args.list, "r", encoding="utf-8") as f:
            for line in f:
                p, l = line.strip().split(",")
                wavs.append(p)
                labels.append(l)
    else:
        wavs = list(args.files)
        labels = ["unknown"] * len(wavs)

    y_true: List[int] = []
    y_pred: List[int] = []
    for p, l in zip(wavs, labels):
        pred, probs, _ = predictor.predict(p)
        y_pred.append(predictor.label_to_idx.get(pred, 0))
        y_true.append(predictor.label_to_idx.get(l, 0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTIONS))))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(args.out_cm)
    print(f"Saved confusion matrix to {args.out_cm}")

    print(classification_report(y_true, y_pred, target_names=EMOTIONS))


if __name__ == "__main__":
    main()
