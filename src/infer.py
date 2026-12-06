"""Usar un modelo guardado en models/final/ para clasificar un archivo de audio.

  python -m src.infer models/final/cnn_logmel_all_seed0.pt ruta/al/audio.wav
"""
import json, sys, numpy as np, torch
from pathlib import Path
from src import features as F
from src.models import CNN


def load_model(pt_path, device="cpu"):
    pt = Path(pt_path); info = json.loads(pt.with_suffix(".json").read_text())
    cfg = info["config"]; m = CNN(n_classes=len(info["clases"]), width=cfg["width"], p_drop=cfg["p_drop"])
    m.load_state_dict(torch.load(pt, map_location=device)); return m.to(device).eval(), info


@torch.no_grad()
def predict_file(pt_path, audio_path, k=3, device="cpu"):
    """Devuelve las k clases más probables [(clase, probabilidad)] para un clip (se usan los primeros 5 s)."""
    m, info = load_model(pt_path, device)
    x = torch.from_numpy(F.logmel(F.load_clip(audio_path))).float()[None, None]
    x = (x - info["normalizacion"]["media"]) / info["normalizacion"]["desv"]
    p = torch.softmax(m(x.to(device)), 1)[0]; top = p.topk(k)
    return [(info["clases"][i], float(v)) for v, i in zip(top.values, top.indices)]


if __name__ == "__main__":
    for c, p in predict_file(sys.argv[1], sys.argv[2], k=5): print(f"{c:>18}  {p:.3f}")
