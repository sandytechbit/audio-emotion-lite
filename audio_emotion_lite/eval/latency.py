import argparse
import time
import librosa
from typing import List

from audio_emotion_lite.infer import CNNPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    predictor = CNNPredictor(checkpoint=args.checkpoint)

    for p in args.files:
        duration = librosa.get_duration(path=p)
        start = time.time()
        pred, probs, lat = predictor.predict(p)
        rtf = lat / max(duration, 1e-6)
        print(f"{p}: pred={pred} latency={lat:.3f}s duration={duration:.3f}s RTF={rtf:.2f}")


if __name__ == "__main__":
    main()
