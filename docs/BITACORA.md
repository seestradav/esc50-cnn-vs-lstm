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

## 2026-12-06 — Rasgos (PyTorch)
Decisión: seguimos con **PyTorch** (instalado y probado con MPS) mientras el equipo no decida lo contrario. Código: `src/features.py`; verificación: `notebooks/02_features.ipynb`; figuras 04–06 en `results/figures/`.
- Pipeline (idéntico para CNN y LSTM): 22.05 kHz mono → 5 s exactos (110 250 muestras) → **normalización por pico** → STFT n_fft 1024, hop 512 → 216 cuadros.
  - **log-mel** (128 mels, `power_to_db(ref=1, top_db=80)`): `(2000, 128, 216)` float16, 111 MB → CNN.
  - **MFCC 40 + Δ + ΔΔ**: `(2000, 120, 216)` float32, 207 MB → LSTM (216 pasos × 120 rasgos).
  - Salida en `data/processed/` (no se sube); `meta.csv` con fold, target, categoría. Tarda 21 s en total.
- Verificado: formas, sin NaN/Inf, y recalculando 5 clips al azar coinciden con lo guardado (alineación fila ↔ metadatos). Rango log-mel: −81.6 a 35.1 dB (media −27.6).
- La normalización por pico **reduce pero no elimina** la variación de nivel: la desviación del nivel RMS entre clips (200 de muestra) baja de 10.0 a 6.5 dB, porque clips con la misma amplitud pico pueden tener energía muy distinta (impulsos vs ruido continuo). Alternativa a probar: normalización por RMS.
- No se normaliza por media/desviación en esta etapa: se hará con estadísticas **solo de los pliegues de entrenamiento** de cada iteración.
- Siguiente paso: líneas base (MFCC resumidos → regresión logística / RF / SVM, y clase aleatoria) con los 5 pliegues, en `notebooks/02b_baselines.ipynb`.

## 2026-12-06 — Líneas base clásicas (5 pliegues)
Código: `src/train.py` (protocolo CV), `src/metrics.py`; notebook `notebooks/02b_baselines.ipynb`; tablas `results/metrics/baselines_{folds,summary}.csv`; figuras 07–08.
- **Protocolo (el mismo para CNN y LSTM):** prueba = pliegue k, validación = pliegue k−1 (cíclico), entrenamiento = otros 3; hiperparámetros en **validación**; reentrenar con los 4 pliegues y evaluar **una vez** en prueba. Rasgos: media y desv. en el tiempo de MFCC+Δ+ΔΔ (240), estandarizados con estadísticas de entrenamiento. RF y aleatorio: 3 semillas.
- **Resultados** (exactitud en prueba, media ± desv. entre los 5 pliegues):

| Modelo | Exactitud % | F1 macro % | Exact. % clips urbanos | Exact. % clips ESC-10 |
|---|---|---|---|---|
| Aleatorio | 2.1 ± 0.2 | 2.0 ± 0.2 | 2.7 ± 0.6 | 2.4 ± 1.2 |
| k-NN (k=10–20) | 25.7 ± 2.4 | 22.8 ± 2.5 | 16.0 ± 5.7 | 41.8 ± 4.9 |
| Regresión logística | 43.9 ± 2.6 | 43.3 ± 2.8 | 42.0 ± 9.6 | 50.2 ± 5.5 |
| SVM (RBF) | 45.8 ± 3.9 | 44.5 ± 3.8 | 49.2 ± 10.5 | 53.5 ± 11.9 |
| **Random Forest (500 árboles)** | **51.1 ± 3.4** | **47.7 ± 3.4** | **56.8 ± 8.6** | **56.7 ± 5.3** |

- **Lectura:** RF > SVM en los 5 pliegues (diferencia media 5.3 puntos, mayor que la desv. entre pliegues de ~3.5) → ventaja consistente. SVM vs regresión logística (1.9 puntos): no se distinguen (cambian de signo entre pliegues). Todos muy por encima del azar (2 %) y lejos de los humanos (81.3 %): faltan ~30 puntos al mejor clásico.
- **Contexto publicado:** RF 44.3 %, SVM 39.6 %, k-NN 32.2 % usaban MFCC + ZCR con otro esquema; los nuestros salen más altos probablemente por usar deltas y desviaciones y 500 árboles; no son directamente comparables.
- **Subconjuntos:** la exactitud sobre clips urbanos (RF 56.8 %) tiene desviación alta (±8.6) porque en cada pliegue son solo 80 clips; usarla con cautela. Clases más difíciles (RF): mouse_click 0 %, water_drops 0 %, door_wood_creaks 2 %, clock_tick 5 %, washing_machine 10 %; más fáciles: thunderstorm 95 %, toilet_flush 88 %, airplane 88 %.
- **Hiperparámetros:** primera pasada con rejillas estrechas eligió el extremo (SVM C=100, k-NN k=10); se amplió la rejilla (SVM hasta C=10⁴, k-NN hasta k=40, logreg hasta C=10). Resultado: k-NN subió de 24.3 a 25.7 %; el SVM no cambió (saturado para C ≥ 100); logreg sin cambio.
- **Pendiente:** estas son la referencia a superar por la CNN (log-mel) y la LSTM (secuencia MFCC). Para llamarlas mejores, la diferencia debe superar ~3–4 puntos de desv. entre pliegues, con 3 semillas.
- Siguiente paso: CNN (`notebooks/03_cnn.ipynb`) con el mismo protocolo.

## 2026-12-06 — CNN sobre log-mel: desarrollo
Código: `src/models.py` (CNN), `src/train.py` (bucle de entrenamiento), `src/run_cnn.py`. Mac con MPS: ≈ 5.5 s por época con 1 200 clips.
- **Modelo:** 4 bloques (2 conv 3×3 + BN + ReLU + MaxPool), promedio en frecuencia, media+máx en el tiempo, FC; 1.2 M parámetros (`width=32`). Entrada: log-mel (1,128,216) estandarizada con estadísticas escalares **solo de entrenamiento**. AdamW, calentamiento de 3 épocas + coseno, 40 épocas, lote 32, **sin aumento de datos** (se mide aparte), se usa la última época (sin elegir época con prueba).
- **Desarrollo (solo validación; pliegue de prueba 1 intacto):** entrenar con pliegues 2,3,4 y validar con el 5, semilla 0. Exactitud de validación en la época 40: **A** (ancho 32, dropout .3) 75.7 %; **B** (dropout .5, wd .05, label smoothing .1) 76.0 %; **C** (ancho 16) 75.2 %. Con 400 clips el error estándar es ≈ 2 puntos → **las tres configuraciones no se distinguen**; se elige la **A** por simplicidad.
- **Sesgo a declarar:** la receta se decidió mirando el pliegue 5 como validación; ese pliegue es de prueba en la iteración 5 y entra a entrenamiento en las otras. Con tres configuraciones casi iguales el sesgo esperado es pequeño, pero queda anotado. La misma receta de desarrollo se usará para la LSTM.
- La CNN supera con holgura a las líneas base (RF: 51 %) ya en validación; antes de creerlo se hace un control de cordura (etiquetas permutadas debe dar ≈ 2 %) en `03_cnn.ipynb`.
- En curso: CV completa (5 pliegues × 3 semillas, entrenando con 4 pliegues, una evaluación en prueba) → `results/metrics/cnn_cv_A.csv`.

## 2026-12-06 — CNN sobre log-mel: resultados de la CV
Notebook `notebooks/03_cnn.ipynb`; tablas `results/metrics/cnn_cv_A.csv` (+ logits por pliegue/semilla); figuras 09–12. 15 corridas (5 pliegues × 3 semillas), ≈ 4.8 min c/u en MPS (1 h 12 min en total). Configuración A, 40 épocas, última época, sin aumento.
- **Resultado en prueba (media ± desv. entre pliegues):** exactitud **81.2 ± 1.8 %**, F1 macro 80.7 ± 2.0 %, clips urbanos 77.2 ± 6.3 %, clips ESC-10 83.5 ± 4.6 %. Por pliegue: 78.7, 80.0, 82.6, 83.1, 81.6. Desviación entre semillas dentro de un pliegue ≈ 1.2 puntos.
- **Frente a las líneas base** (mismos pliegues): CNN − Random Forest = +30.1 puntos de media (desv. 1.7), mejor en **5/5 pliegues** → la diferencia es muy superior a la variación entre pliegues (~2–3) y entre semillas (~1.2). RF 51.1 %, SVM 45.8 %, azar 2.1 %.
- **Referencias publicadas:** humanos 81.3 % (la CNN queda a la par, dentro de ±1.8), CNN de 2015 64.5 %. Los mejores publicados (88–97 %) usan preentrenamiento y/o aumento; nosotros ni lo uno ni lo otro todavía.
- **Control de cordura (fuga):** con etiquetas de entrenamiento permutadas la exactitud en prueba es **2.3 %** (azar 2.0 %) → no hay fuga detectable.
- **Curva:** la exactitud media sube de 72.1 % (época 20) a 80.2 % (30) y 81.2 % (40); el máximo es 81.4 % en la época 39. Aún sube al final → probable subentrenamiento leve; no se alargó para no elegir con la prueba.
- **Por clase:** más fáciles (98 %) toilet_flush, clock_alarm, church_bells, rooster; más difíciles helicopter 45 %, water_drops 60 %, wind 61 %, laughing 62 %, engine 63 %. Confusiones principales: helicopter → airplane (19) / engine (17), train → airplane (15), cat ↔ crying_baby, laughing ↔ hen, water_drops → clock_tick. Entre las urbanas la confusión es entre sonidos de motor/aeronave (espectros de banda ancha y de bajas frecuencias parecidos).
- **Limitaciones a declarar:** (1) la receta se eligió con validación del pliegue 5 (ver entrada anterior), sesgo esperado pequeño; (2) la variación entre pliegues es el ruido a superar al comparar con la LSTM (≈ 2 puntos); (3) las exactitudes sobre subconjuntos (80 clips por pliegue) son ruidosas.
- Pendiente: no se guardaron pesos en la CV; para compartir con el equipo hay que entrenar un modelo final y guardarlo en `models/final/`.
- Siguiente paso: LSTM sobre MFCC+Δ+ΔΔ con el mismo protocolo y la misma receta de desarrollo (`notebooks/04_lstm.ipynb`).

## 2026-12-06 — Modelos finales de la CNN guardados
`python -m src.save_model` → `models/final/` (4.8 MB cada `.pt`, con `.json`). Uso: `python -m src.infer <modelo.pt> <audio.wav>` (`src/infer.py`).
- `cnn_logmel_fold1_seed0`: entrenado con pliegues 2–5, evaluado una vez en el pliegue 1: **79.0 %** (la CV con 3 semillas dio 78.7 % en ese pliegue; reentrenar en MPS no es bit a bit idéntico). Recargado desde disco reproduce 0.7900.
- `cnn_logmel_all_seed0`: entrenado con los 2 000 clips; sin conjunto de prueba, se espera ≈ 81 % (CV). Es el modelo para usar; la exactitud NO se mide con los clips de entrenamiento.

## 2026-12-06 — LSTM sobre MFCC+Δ+ΔΔ: desarrollo (en curso)
Código: `src/models.py::RNN`, `src/run_lstm.py`, `src/train.py` (`load_mfcc`, `normalize_seq`, recorte de gradiente); tabla `results/metrics/lstm_dev.csv`.
- **Modelo:** LSTM bidireccional de 2 capas sobre la secuencia `(216 pasos, 120 rasgos)`; salida = media + máximo de los estados ocultos en el tiempo → dropout → FC. Cada rasgo (canal MFCC/Δ/ΔΔ) se estandariza con estadísticas **solo de entrenamiento** (las escalas de c0 y los Δ difieren mucho). Recorte de gradiente a 5.0; mismo optimizador y calendario que la CNN (AdamW, calentamiento 3 épocas + coseno); última época; sin aumento.
- **Velocidad en MPS** (1 200 clips, medida): LSTM 128 unidades ≈ 4.1 s/época; LSTM 256 ≈ 19 s/época; GRU 128 ≈ 10.8 s/época (más lenta que la LSTM en MPS; se descartó). Con 60 épocas, la CV completa de la config. C se estima en > 3 h (estimado, no medido).
- **Desarrollo (solo validación; pliegue de prueba 1 intacto; entrena 2,3,4 / valida 5; semilla 0; 60 épocas):**

| Config | Descripción | Val. época 60 | Máx. (época) |
|---|---|---|---|
| A | 128 unidades, dropout .3, lr 2e-3 | 45.5 % | 46.0 % (28) |
| B | 128 unidades, dropout .3, lr 1e-3 | 45.0 % | 45.8 % (30) |
| **C** | **192 unidades, dropout .4, lr 2e-3** | **51.7 %** | 52.2 % (33) |

- **Lectura:** A y B son indistinguibles (error estándar con 400 clips ≈ 2.5 puntos). C mejora ≈ 6 puntos, así que más capacidad ayuda. En las tres la exactitud de validación se estanca pronto (A: 42.5 % en la época 10 y 45.5 % en la 60) → el cuello de botella no parece ser el tiempo de entrenamiento.
- **Frente a la CNN en la misma validación** (mismos pliegues 2,3,4 → 5): CNN 75.7 % vs LSTM-C 51.7 % → ≈ 24 puntos de diferencia, mucho mayor que el error estándar. **Es una comparación de desarrollo, no de prueba**: se confirmará con los 5 pliegues y 3 semillas.
- **Estado:** la config. D (= C con 30 épocas, para abaratar la CV) se lanzó pero se interrumpió antes de terminar; **no hay resultado**. La CV de la LSTM **todavía no se ha ejecutado**. Plan: validar D en desarrollo (≈ 5–10 min); si rinde como C, CV con D (≈ 1.7 h estimadas); si no, CV con C.
- **Sesgo a declarar (igual que la CNN):** la receta se elige mirando el pliegue 5 como validación; ese pliegue es de prueba en otra iteración.
