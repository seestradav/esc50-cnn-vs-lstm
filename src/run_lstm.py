"""Experimentos de la LSTM con el protocolo común (src/train.py), igual que src/run_cnn.py.

  python -m src.run_lstm dev                          # configuraciones SOLO con validación (prueba pliegue 1 intacto; entrena 2,3,4 / valida 5)
  python -m src.run_lstm cv --config A [--seeds 0 1 2]   # 5 pliegues x semillas: entrena con 4 pliegues, 1 evaluación en prueba
Salidas: results/metrics/lstm_dev.csv, lstm_cv_<config>.csv
"""
import argparse, json, numpy as np, pandas as pd
from src.train import *
from src.models import RNN
from src.metrics import summarize
from src.utils import ROOT, grupo

MET = ROOT / "results" / "metrics"
CONFIGS = {
    "A": dict(hidden=128, layers=2, p_drop=0.3, lr=2e-3, wd=1e-2, epochs=60),
    "B": dict(hidden=128, layers=2, p_drop=0.3, lr=1e-3, wd=1e-2, epochs=60),
    "C": dict(hidden=192, layers=2, p_drop=0.4, lr=2e-3, wd=1e-2, epochs=60),
    "D": dict(hidden=192, layers=2, p_drop=0.4, lr=2e-3, wd=1e-2, epochs=30),   # C con la mitad de épocas (C se estanca desde la ép. 20-30)
}


def build(cfg):
    return RNN(hidden=cfg["hidden"], layers=cfg["layers"], cell="lstm", p_drop=cfg["p_drop"])


def fit_cfg(cfg, X, y, tr, ev, seed):
    set_seed(seed)
    return fit(build(cfg), X, y, tr, ev, epochs=cfg["epochs"], lr=cfg["lr"], wd=cfg["wd"], seed=seed, clip=5.0)


def dev(names=None):
    names = names or list(CONFIGS)
    dv = get_device(); X, y, meta = load_mfcc(dv); fold = meta.fold.values
    tr, va, te, tr4 = split_folds(fold, 1)            # solo tr y va; el pliegue de prueba 1 no se toca
    Xn, _, _ = normalize_seq(X, tr)
    path = MET / "lstm_dev.csv"; rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    rows = [r for r in rows if r["config"] not in names]
    for name in names:
        cfg = CONFIGS[name]
        curve, _ = fit_cfg(cfg, Xn, y, tr, va, seed=0)
        rows += [dict(config=name, epoch=e + 1, val_acc=a, **cfg) for e, a in enumerate(curve)]
        print(f"config {name}: val_acc final {curve[-1]:.3f} | máx {max(curve):.3f} (ép {int(np.argmax(curve))+1})", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)


def cv(config, seeds):
    cfg = CONFIGS[config]; dv = get_device(); X, y, meta = load_mfcc(dv); fold = meta.fold.values
    yn = y.cpu().numpy(); urban = np.array([grupo(t) == "Exterior/urbano" for t in yn]); esc10 = meta.esc10.values
    rows = []
    for k in FOLDS:
        tr, va, te, tr4 = split_folds(fold, k)
        Xn, _, _ = normalize_seq(X, tr4)               # estadísticas por canal SOLO con los 4 pliegues de entrenamiento
        for s in seeds:
            curve, logits = fit_cfg(cfg, Xn, y, tr4, te, seed=s)
            pred = logits.argmax(1)
            rows.append(dict(model=f"lstm_{config}", fold=k, seed=s, **summarize(yn[te], pred, urban[te], esc10[te]),
                             curve=json.dumps([round(c, 4) for c in curve])))
            print(f"pliegue {k} semilla {s}: acc {rows[-1]['acc']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(MET / f"lstm_cv_{config}.csv", index=False)
            np.save(MET / f"lstm_{config}_logits_f{k}_s{s}.npy", logits.astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dev", "cv"])
    ap.add_argument("--config", default="A"); ap.add_argument("--only", nargs="*"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(); dev(a.only) if a.mode == "dev" else cv(a.config, a.seeds)
