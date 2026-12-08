"""Extracción de rasgos con librosa: log-mel espectrogramas (CNN) y MFCC + deltas (LSTM).

Pipeline por clip (idéntico para ambos modelos, para que la comparación sea justa):
  1. Cargar a 22.05 kHz, mono (el original es 44.1 kHz mono).
  2. Normalizar amplitud por pico (|y|max = 1); los niveles originales varían ~26 dB entre clases (EDA).
  3. STFT: n_fft=1024, hop=512, centrado -> 216 cuadros para 5 s.
  4. log-mel: 128 mels, 0-11025 Hz, power_to_db(ref=1, top_db=80)          -> (128, 216)
     MFCC: 40 coeficientes sobre el mismo mel + delta + delta-delta          -> (120, 216)

NO se normaliza por media/desviación aquí: esas estadísticas se calculan SOLO con los pliegues de
entrenamiento de cada iteración (en el entrenamiento) para no filtrar información del pliegue de prueba.

Uso: python -m src.features      -> data/processed/{logmel.npy, mfcc.npy, meta.csv}
"""
import numpy as np, pandas as pd, librosa
from src.utils import AUDIO, META, ROOT

SR, DUR = 22050, 5.0
N_FFT, HOP, N_MELS, N_MFCC = 1024, 512, 128, 40
N_SAMPLES = int(SR * DUR)                    # 110 250
N_FRAMES = 1 + N_SAMPLES // HOP              # 216
OUT = ROOT / "data" / "processed"


def load_clip(path) -> np.ndarray:
    """Audio a 22.05 kHz mono, exactamente 5 s, normalizado por pico."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = librosa.util.fix_length(y, size=N_SAMPLES)
    peak = np.abs(y).max()
    return y / peak if peak > 1e-8 else y


def logmel(y: np.ndarray) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    return librosa.power_to_db(S, ref=1.0, top_db=80.0).astype(np.float32)


def mfcc_deltas(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.mfcc(S=logmel(y), n_mfcc=N_MFCC)          # DCT del log-mel
    return np.concatenate([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)]).astype(np.float32)


def build_all():
    meta = pd.read_csv(META)
    LM = np.zeros((len(meta), N_MELS, N_FRAMES), np.float16)
    MF = np.zeros((len(meta), 3 * N_MFCC, N_FRAMES), np.float32)
    for i, f in enumerate(meta.filename):
        y = load_clip(AUDIO / f)
        LM[i] = logmel(y); MF[i] = mfcc_deltas(y)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "logmel.npy", LM); np.save(OUT / "mfcc.npy", MF)
    meta[["filename", "fold", "target", "category", "esc10", "src_file"]].to_csv(OUT / "meta.csv", index=False)
    return LM, MF, meta


if __name__ == "__main__":
    LM, MF, meta = build_all()
    print("logmel", LM.shape, LM.dtype, "| mfcc", MF.shape, MF.dtype)
