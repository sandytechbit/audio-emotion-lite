import os
import argparse
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import librosa

from audio_emotion_lite.data import RAVDESSDataset, CREAMADataset
from audio_emotion_lite.features import extract_features
from audio_emotion_lite.models import SmallCNN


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


def make_tensor(y: np.ndarray, sr: int) -> torch.Tensor:
    # Build a 2D time-frequency representation using mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    x = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)  # (1, F, T)
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--dataset", nargs="+", default=["ravdess", "crema"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_dir", default="runs/cnn")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    items = build_index(args.data_dir, args.dataset)
    label_to_idx = {e: i for i, e in enumerate(EMOTIONS)}

    model = SmallCNN(num_classes=len(EMOTIONS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        total = 0
        for path, label in items:
            y, sr = librosa.load(path, sr=16000)
            x2d = make_tensor(y, sr)  # (1, F, T)
            x = x2d.unsqueeze(0).to(device)  # (B=1, 1, F, T)
            target = torch.tensor([label_to_idx.get(label, 0)], dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total += 1
        print(f"epoch {epoch+1}/{args.epochs} loss={total_loss/max(total,1):.4f}")

    ckpt = os.path.join(args.out_dir, "best.pt")
    torch.save({"state_dict": model.state_dict(), "label_to_idx": label_to_idx}, ckpt)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
