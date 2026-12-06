# esc50-cnn-vs-lstm
Clasificación de sonido ambiental urbano: CNN sobre espectrogramas vs. LSTM sobre MFCC (ESC-50)

## Pregunta
¿Conviene tratar el audio como imagen (CNN sobre espectrograma) o como secuencia (LSTM sobre MFCC)?
Línea base de referencia: exactitud humana en ESC-50 = 81,3 %.

## Datos
[ESC-50](https://github.com/karolpiczak/ESC-50): 2.000 clips de 5 s, 50 clases, 5 pliegues oficiales.
Los datos no se suben al repositorio; van en `data/raw/`.

## Estructura
```
esc50-cnn-vs-lstm/
├── data/
│   ├── raw/          # audio original de ESC-50 (ignorado por git)
│   └── processed/    # log-mel y MFCC en .npy (ignorado por git)
├── notebooks/        # 01_eda, 02_features, 03_cnn, 04_lstm, 05_comparacion
├── src/              # features.py, augment.py, models.py, train.py
├── results/
│   ├── figures/      # curvas, matrices de confusión, Grad-CAM
│   └── metrics/      # métricas por pliegue
└── report/           # informe final
```

## Documentación
- [Explicaciones (empieza aquí)](docs/EXPLICACIONES.md) · [Plan](docs/PLAN.md) · [Bitácora](docs/BITACORA.md) · [Consideraciones](docs/CONSIDERACIONES.md) · [Modelos finales](models/final/README.md)

## Puesta en marcha
```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
# Si pip/venv fallan (Mac con Python de Homebrew dañado):
#   brew install uv && uv venv --python 3.12 --managed-python .venv
#   uv pip install --python .venv/bin/python -r requirements.txt

bash scripts/download_data.sh      # ESC-50 en data/raw/ (≈ 600 MB, sin cuenta)
```

## Modelos entrenados
Solo se suben los modelos **finales y livianos** (< 50 MB) en `models/final/` junto a un `.json` con su configuración y métricas; los checkpoints intermedios no se suben. Si un modelo pesa más, va a Releases de GitHub o Drive y se enlaza en `models/final/README.md`.
