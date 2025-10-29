import os
from glob import glob
from typing import List, Tuple

import soundfile as sf

# CREMA-D filenames like: 1001_IEO_SAD_XX.wav
# Label is the third token

class CREAMADataset:
    def __init__(self, root: str):
        self.root = root
        self.files: List[str] = []
        self.labels: List[str] = []
        self._index()

    def _index(self) -> None:
        pattern = os.path.join(self.root, "CREMA-D", "AudioWAV", "*.wav")
        for path in glob(pattern):
            name = os.path.basename(path)
            parts = name.split("_")
            if len(parts) < 3:
                continue
            label = parts[2]
            self.files.append(path)
            self.labels.append(label)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[str, str, int]:
        path = self.files[idx]
        label = self.labels[idx]
        info = sf.info(path)
        return path, label, info.samplerate
