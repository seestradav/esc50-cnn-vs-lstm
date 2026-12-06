"""Entrena y guarda los modelos FINALES de la CNN en models/final/ (peso .pt + configuración .json).

  python -m src.save_model
Genera:
  cnn_logmel_fold1_seed0.pt   entrenado con pliegues 2-5, evaluado UNA vez en el pliegue 1 (exactitud honesta)
  cnn_logmel_all_seed0.pt     entrenado con los 2000 clips (el que se usa en la práctica; sin conjunto de prueba)
"""
import json, subprocess, numpy as np, torch
from src.train import *
from src.models import CNN
from src.run_cnn import CONFIGS, EPOCHS
from src.utils import ROOT

OUT = ROOT / "models" / "final"
CFG = CONFIGS["A"]


def commit():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception: return "desconocido"


def train_and_save(name, tr, ev, X, y, meta, note, cv_ref):
    Xn = normalize(X, tr)
    mean, std = float(X[tr].mean()), float(X[tr].std())
    model = CNN(width=CFG["width"], p_drop=CFG["p_drop"])
    set_seed(0)
    curve, logits = fit(model, Xn, y, tr, ev, epochs=EPOCHS, lr=CFG["lr"], wd=CFG["wd"], label_smoothing=CFG["label_smoothing"], seed=0)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    classes = meta.drop_duplicates("target").sort_values("target").category.tolist()
    info = dict(name=name, arquitectura="CNN (src/models.py::CNN)", entrada="log-mel (1,128,216), 22.05 kHz, hop 512, normalizada por pico",
                normalizacion=dict(media=mean, desv=std, calculada_con=note), config=CFG, epocas=EPOCHS, semilla=0,
                clases=classes, n_entrenamiento=int(len(tr)), torch=torch.__version__, commit=commit(), cv_5_pliegues_exactitud="81.2 ± 1.8 %",
                **cv_ref)
    if note.startswith("pliegues"):
        info["exactitud_prueba_pliegue1"] = float(curve[-1])
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(name, "listo", {k: info[k] for k in info if k.startswith("exactitud_prueba")}, f"{(OUT/(name+'.pt')).stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, meta = load_logmel(get_device()); fold = meta.fold.values
    tr, va, te, tr4 = split_folds(fold, 1)
    train_and_save("cnn_logmel_fold1_seed0", tr4, te, X, y, meta, "pliegues 2-5", {})
    allidx = np.arange(len(meta))
    train_and_save("cnn_logmel_all_seed0", allidx, te, X, y, meta, "los 2000 clips (sin conjunto de prueba)",
                   dict(nota="Entrenado con todos los datos: no hay exactitud de prueba propia; la esperada es la de la validación cruzada."))
