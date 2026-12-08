"""Utilidades comunes: rutas y semilla global."""
import os, random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ESC-50-master"
AUDIO = RAW / "audio"
META = RAW / "meta" / "esc50.csv"

# ESC-50 ordena sus 50 clases en 5 grupos de 10 por índice (target)
GRUPOS = ["Animales", "Paisajes naturales y agua", "Humano (no habla)", "Interior/doméstico", "Exterior/urbano"]


def grupo(target: int) -> str:
    return GRUPOS[int(target) // 10]


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
