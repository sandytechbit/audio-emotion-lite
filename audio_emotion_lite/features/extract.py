from typing import Dict, Tuple
import numpy as np
import librosa


def extract_features(y: np.ndarray, sr: int, n_mfcc: int = 20) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    # Mono
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    # Chroma
    stft = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    # Spectral contrast (optional, helps)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)
    # Concatenate
    feat = np.concatenate([mfcc_mean, chroma_mean, contrast_mean], axis=0)
    extras = {
        "mfcc": mfcc,
        "chroma": chroma,
        "contrast": contrast,
    }
    return feat.astype(np.float32), extras
