# Bitácora

Una entrada por sesión: qué se hizo, resultados con números, decisiones y por qué.

## 2026-12-06 — Arranque del proyecto
- Tema asignado: clasificación de sonidos urbanos con ESC-50; comparar CNN sobre espectrogramas (Semana 2) vs LSTM sobre MFCC (Semana 5).
- Se adoptó la estructura del repo del equipo (https://github.com/seestradav/esc50-cnn-vs-lstm); la documentación vive en `docs/` y los datos en `data/raw/`. Cambio de `.gitignore`: se permiten modelos finales livianos en `models/final/`. Trabajo en la rama `feat/maria-plan-inicial` + PR.
- ESC-50 descargado y verificado: 2 000 clips, 50 clases, 40 por clase, 5 pliegues oficiales de 400 clips, 400 clips en ESC-10.
- Referencias publicadas verificadas en el README de ESC-50: humanos 81.3 %, CNN baseline 64.5 %, RF 44.3 %, SVM 39.6 %, k-NN 32.2 %.
- Hallazgo: ESC-50 no contiene la clase "taladro/drilling" mencionada en el enunciado (sí existe en UrbanSound8K). Pendiente decidir con el equipo/profesor.
- Siguiente paso: entorno, EDA y preprocesamiento.

<!-- Plantilla
## AAAA-MM-DD — Tema (autor)
- Qué hice:
- Resultados (métrica, conjunto, semilla):
- Decisiones / cambios respecto al plan y por qué:
- Siguiente paso:
-->

## 2026-12-06 — Entorno y EDA
- Entorno: `.venv` con `uv` (Python 3.12.16 gestionado por uv) y `requirements.txt` instalado; PyTorch 2.15 con MPS disponible. Se revisó el repo del equipo: sin avances de código más allá del esqueleto (los `src/*.py` solo tienen docstrings).
- **Pista de los esqueletos:** `KERAS_BACKEND=torch` y `.gitignore` con `*.keras`/`*.h5` sugieren Keras 3 con backend PyTorch; el plan asumía PyTorch puro. **Pendiente decidir en equipo.**
- Notebook: `notebooks/01_eda.ipynb`; figuras en `results/figures/`, tabla por clip en `results/metrics/eda_clips.csv`.
- Datos: 2 000 clips, 50 clases (40 c/u), 5 pliegues de 400 con exactamente 8 clips por clase y pliegue. 5 grupos de 10 clases; ESC-10 = 400 clips. Audio uniforme: 44.1 kHz, mono, 5.0 s (220 500 muestras).
- **Fuga:** 1 524 grabaciones originales (`src_file`), 319 con más de un clip. Solo 4 grabaciones (9 clips, 0.45 %) aparecen en más de un pliegue y, en cada caso, con clases distintas (clock_tick/clock_alarm, hen/rooster). Se corrige la afirmación inicial de que no había ninguna; el efecto es despreciable y se usan los pliegues oficiales sin cambios.
- **Silencio de relleno:** 404 clips (20.2 %) con > 10 % de silencio exacto; 216 (10.8 %) con > 50 %; 4 con > 90 %; ninguno totalmente silencioso. `car_horn` tiene el 24 % de silencio medio; airplane, church_bells y train 0 %.
- Nivel RMS mediano por clase: de −39 a −13 dBFS → conviene normalizar la amplitud.
- Rasgos a 22.05 kHz, hop 512: log-mel (128×216) para la CNN; MFCC 40×216 (120×216 con deltas) para la LSTM.
- **Clases del enunciado:** siren, car_horn, dog y engine existen; **drilling no existe** (solo `hand_saw` y `chainsaw` cerca). Pendiente con el profesor.
- Decisiones propuestas: remuestrear a 22.05 kHz; normalizar amplitud por clip; dejar el silencio (no recortar) en la primera versión y probar recortarlo como experimento; estadísticas de normalización solo con train de cada iteración.
- Siguiente paso: `src/features.py` + `notebooks/02_features.ipynb` y las líneas base.
