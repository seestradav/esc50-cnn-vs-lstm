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
