import argparse
from typing import List, Tuple
import numpy as np
import librosa
from sklearn.cluster import SpectralClustering


def segment_mfcc(y: np.ndarray, sr: int, win: float = 1.0, hop: float = 0.5) -> np.ndarray:
    n_fft = int(win * sr)
    hop_len = int(hop * sr)
    feats = []
    for start in range(0, len(y) - n_fft, hop_len):
        seg = y[start : start + n_fft]
        mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
        feats.append(np.mean(mfcc, axis=1))
    if not feats:
        return np.zeros((0, 13), dtype=np.float32)
    return np.stack(feats).astype(np.float32)


def diarize(y: np.ndarray, sr: int, num_speakers: int = 2) -> List[int]:
    X = segment_mfcc(y, sr)
    if len(X) == 0:
        return []
    clustering = SpectralClustering(n_clusters=num_speakers, assign_labels="discretize", random_state=0)
    labels = clustering.fit_predict(X)
    return labels.tolist()


def summarize_call(labels: List[int]) -> str:
    if not labels:
        return "No speech detected."
    counts = {i: labels.count(i) for i in set(labels)}
    turns = sum(1 for i in range(1, len(labels)) if labels[i] != labels[i - 1])
    return f"Speakers: {len(counts)}, Turns: {turns}, Distribution: {counts}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--speakers", type=int, default=2)
    args = parser.parse_args()

    y, sr = librosa.load(args.wav, sr=16000)
    labels = diarize(y, sr, args.speakers)
    summary = summarize_call(labels)
    print(summary)


if __name__ == "__main__":
    main()
