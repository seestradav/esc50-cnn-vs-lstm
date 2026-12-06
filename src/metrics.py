"""Métricas comunes a todos los modelos."""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


def summarize(y_true, y_pred, urban_mask=None, esc10_mask=None) -> dict:
    """Exactitud (métrica oficial de ESC-50), F1 macro, y exactitud en subconjuntos.

    urban_mask / esc10_mask: máscaras booleanas sobre los CLIPS de prueba cuya clase real es urbana / de ESC-10.
    Son exactitud del modelo de 50 clases evaluada solo sobre esos clips.
    """
    out = {"acc": accuracy_score(y_true, y_pred),
           "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    if urban_mask is not None and urban_mask.any():
        out["acc_urbano"] = accuracy_score(y_true[urban_mask], y_pred[urban_mask])
    if esc10_mask is not None and esc10_mask.any():
        out["acc_esc10"] = accuracy_score(y_true[esc10_mask], y_pred[esc10_mask])
    return out
