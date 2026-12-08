"""Experimentos de la CNN con el protocolo común (src/train.py).

  python -m src.run_cnn dev   # compara configuraciones SOLO con validación (prueba pliegue 1 -> entrena 2,3,4 / valida 5)
  python -m src.run_cnn cv --config A [--seeds 0 1 2]   # 5 pliegues x semillas: entrena con 4 pliegues, evalúa 1 vez en prueba
Salidas: results/metrics/cnn_dev.csv, cnn_cv_<config>.csv
"""
import argparse, json, numpy as np, pandas as pd, torch
from src.train import *
from src.models import CNN
from src.metrics import summarize
from src.utils import ROOT, grupo

MET = ROOT / "results" / "metrics"
CONFIGS = {
    "A": dict(width=32, p_drop=0.3, lr=2e-3, wd=1e-2, label_smoothing=0.0),
    "B": dict(width=32, p_drop=0.5, lr=2e-3, wd=5e-2, label_smoothing=0.1),
    "C": dict(width=16, p_drop=0.3, lr=3e-3, wd=1e-2, label_smoothing=0.0),
}
EPOCHS = 40


def build(cfg):
    return CNN(width=cfg["width"], p_drop=cfg["p_drop"])


def fit_cfg(cfg, X, y, tr, ev, seed, epochs=EPOCHS):
    set_seed(seed)
    return fit(build(cfg), X, y, tr, ev, epochs=epochs, lr=cfg["lr"], wd=cfg["wd"],
               label_smoothing=cfg["label_smoothing"], seed=seed)


def dev():
    dev_ = get_device(); X, y, meta = load_logmel(dev_); fold = meta.fold.values
    tr, va, te, tr4 = split_folds(fold, 1)           # se usa SOLO tr y va; te (pliegue 1) no se toca
    Xn = normalize(X, tr); rows = []
    for name, cfg in CONFIGS.items():
        curve, _ = fit_cfg(cfg, Xn, y, tr, va, seed=0)
        rows += [dict(config=name, epoch=e + 1, val_acc=a, **cfg) for e, a in enumerate(curve)]
        print(f"config {name}: val_acc final {curve[-1]:.3f} | máx {max(curve):.3f} (ép {int(np.argmax(curve))+1})", flush=True)
        pd.DataFrame(rows).to_csv(MET / "cnn_dev.csv", index=False)


def cv(config, seeds):
    cfg = CONFIGS[config]; dev_ = get_device(); X, y, meta = load_logmel(dev_); fold = meta.fold.values
    yn = y.cpu().numpy(); urban = np.array([grupo(t) == "Exterior/urbano" for t in yn]); esc10 = meta.esc10.values
    rows = []
    for k in FOLDS:
        tr, va, te, tr4 = split_folds(fold, k)
        Xn = normalize(X, tr4)                        # estadísticas SOLO con los 4 pliegues de entrenamiento
        for s in seeds:
            curve, logits = fit_cfg(cfg, Xn, y, tr4, te, seed=s)   # última época; sin selección en prueba
            pred = logits.argmax(1)
            rows.append(dict(model=f"cnn_{config}", fold=k, seed=s, **summarize(yn[te], pred, urban[te], esc10[te]),
                             curve=json.dumps([round(c, 4) for c in curve])))
            print(f"pliegue {k} semilla {s}: acc {rows[-1]['acc']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(MET / f"cnn_cv_{config}.csv", index=False)
            np.save(MET / f"cnn_{config}_logits_f{k}_s{s}.npy", logits.astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dev", "cv"])
    ap.add_argument("--config", default="A"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(); dev() if a.mode == "dev" else cv(a.config, a.seeds)
