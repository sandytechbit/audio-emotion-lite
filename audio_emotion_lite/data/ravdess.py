import os
import re
from glob import glob
from typing import List, Tuple

import soundfile as sf

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

FILENAME_RE = re.compile(r"^([0-9]{2})-([0-9]{2})-([0-9]{2})-([0-9]{2})-([0-9]{2})-([0-9]{2})-([0-9]{2})\.wav$")


class RAVDESSDataset:
    def __init__(self, root: str):
        self.root = root
        self.files: List[str] = []
        self.labels: List[str] = []
        self._index()

    def _index(self) -> None:
        pattern = os.path.join(self.root, "RAVDESS", "Audio_Speech_Actors_01-24", "Actor_*", "*.wav")
        for path in glob(pattern):
            name = os.path.basename(path)
            m = FILENAME_RE.match(name)
            if not m:
                continue
            emotion_id = m.group(3)
            label = EMOTION_MAP.get(emotion_id)
            if label is None:
                continue
            self.files.append(path)
            self.labels.append(label)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[str, str, int]:
        path = self.files[idx]
        label = self.labels[idx]
        info = sf.info(path)
        return path, label, info.samplerate
