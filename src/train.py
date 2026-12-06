"""Entrenamiento y evaluación con validación cruzada de 5 pliegues (pliegues oficiales de ESC-50).

Protocolo común a TODOS los modelos (líneas base, CNN, LSTM):
  - Para cada pliegue de PRUEBA k (1..5): validación = el pliegue anterior (k-1, cíclico); entrenamiento = los otros 3.
  - Los hiperparámetros / la época se eligen con VALIDACIÓN. Luego se reentrena con los 4 pliegues
    (entrenamiento + validación) y se evalúa UNA sola vez en el pliegue de prueba.
  - Normalización (media/desv.) calculada solo con los datos de entrenamiento.
"""
import numpy as np
from src.utils import ROOT

PROC = ROOT / "data" / "processed"
FOLDS = (1, 2, 3, 4, 5)


def split_folds(fold_col: np.ndarray, test_fold: int):
    """Devuelve índices (train3, val, test, train4) para un pliegue de prueba dado."""
    val_fold = (test_fold - 2) % 5 + 1
    te = np.flatnonzero(fold_col == test_fold)
    va = np.flatnonzero(fold_col == val_fold)
    tr = np.flatnonzero(~np.isin(fold_col, [test_fold, val_fold]))
    tr4 = np.flatnonzero(fold_col != test_fold)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    return tr, va, te, tr4


# ----------------------------------------------------------------------------------------------
# Entrenamiento de redes en PyTorch (CNN / LSTM)
# ----------------------------------------------------------------------------------------------
import time, torch, torch.nn as nn, torch.nn.functional as Fn
from src.utils import set_seed


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def fit(model, X, y, tr, ev, *, epochs=40, lr=2e-3, wd=1e-2, bs=32, label_smoothing=0.0, seed=0,
        augment=None, device=None, log_every=0, clip=None):
    """Entrena `model` con X[tr] y devuelve (curva por época de exactitud en X[ev], logits finales en X[ev]).

    X: tensor (N, ...) ya NORMALIZADO y en `device`; y: tensor long (N,). `ev` solo se EVALÚA (no se usa para
    decidir nada dentro de esta función): sirve para monitorear validación o para medir prueba al final.
    Receta: AdamW + calentamiento lineal de 3 épocas + coseno. No hay selección de época: se usa la última.
    """
    device = device or X.device
    set_seed(seed); g = torch.Generator().manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(tr) + bs - 1) // bs); warm = 3 * ((len(tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    tr_t = torch.as_tensor(tr, device=device); ev_t = torch.as_tensor(ev, device=device)
    curve, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr), generator=g).to(device)]
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue                                   # BatchNorm necesita > 1 muestra
            xb, yb = X[idx], y[idx]
            if augment is not None: xb = augment(xb)
            loss = Fn.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip: nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step()
        logits = predict(model, X, ev_t)
        curve.append(float((logits.argmax(1) == y[ev_t]).float().mean()))
        if log_every and (ep + 1) % log_every == 0:
            print(f"  ép {ep+1:3d}  pérd.entr {loss.item():.3f}  exact.ev {curve[-1]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return curve, logits.cpu().numpy()


@torch.no_grad()
def predict(model, X, idx, bs=128):
    model.eval()
    return torch.cat([model(X[idx[i:i + bs]]) for i in range(0, len(idx), bs)])


def load_logmel(device=None):
    """log-mel (N,1,128,216) float32 en `device` SIN normalizar, y vector de etiquetas / pliegues."""
    import pandas as pd
    device = device or get_device()
    meta = pd.read_csv(PROC / "meta.csv")
    X = torch.from_numpy(np.load(PROC / "logmel.npy")).float().unsqueeze(1).to(device)
    return X, torch.as_tensor(meta.target.values, device=device), meta


def normalize(X, train_idx):
    """Estandariza con media/desv. escalares calculadas SOLO con los clips de entrenamiento."""
    m, s = X[train_idx].mean(), X[train_idx].std()
    return (X - m) / s


def load_mfcc(device=None):
    """MFCC+Δ+ΔΔ como secuencia (N, T=216, F=120) float32 en `device`, SIN normalizar, y etiquetas / metadatos."""
    import pandas as pd
    device = device or get_device()
    meta = pd.read_csv(PROC / "meta.csv")
    X = torch.from_numpy(np.load(PROC / "mfcc.npy").copy()).float().transpose(1, 2).contiguous().to(device)
    return X, torch.as_tensor(meta.target.values, device=device), meta


def normalize_seq(X, train_idx):
    """Estandariza CADA rasgo (canal MFCC) con media/desv. de entrenamiento (las escalas de c0 y de los Δ difieren mucho)."""
    m = X[train_idx].mean(dim=(0, 1), keepdim=True); s = X[train_idx].std(dim=(0, 1), keepdim=True) + 1e-6
    return (X - m) / s, m, s
