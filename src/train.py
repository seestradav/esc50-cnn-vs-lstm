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
