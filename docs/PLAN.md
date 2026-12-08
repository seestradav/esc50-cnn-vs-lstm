# Plan: clasificación de sonidos urbanos/ambientales con Deep Learning

## 1. Problema
Identificar qué suena en un clip de 5 s (sirena, bocina, ladrido, motor, …). Aplicación: monitoreo de ruido urbano / ciudades inteligentes.

## 2. Datos
- **ESC-50** — https://github.com/karolpiczak/ESC-50 — 2 000 clips de 5 s, 50 clases, 40 clips por clase. Descarga: `bash scripts/download_data.sh` (≈ 600 MB, sin cuenta).
- Metadatos: `data/raw/ESC-50-master/meta/esc50.csv` (columnas `filename, fold, target, category, esc10, src_file, take`).
- **Validación cruzada oficial de 5 pliegues** (columna `fold`, 400 clips cada uno). Los clips recortados de una misma grabación original (`src_file`) están, salvo 4 excepciones (9 clips, 0.45 %, y en ellas las dos partes tienen clases distintas), en el mismo pliegue, por lo que usar los pliegues oficiales evita prácticamente toda la fuga de datos. **No se parten los clips al azar.**
- Licencia: CC BY-NC (uso no comercial). No redistribuimos el audio en el repo.
- Alternativa más grande: UrbanSound8K (8 732 clips ≤ 4 s, 10 clases, 10 pliegues). Solo se usa si el equipo decide cambiar.
- **Clases "urbanas" (categoría *Exterior/urban noises* de ESC-50):** helicopter, chainsaw, siren, car_horn, engine, train, church_bells, airplane, fireworks, hand_saw. Se reporta también el desempeño en este subconjunto, además de las 50 clases y de ESC-10.
- ⚠ ESC-50 **no tiene "taladro" (drilling)**; está en UrbanSound8K. Lo más cercano: `hand_saw`, `chainsaw`. Decisión pendiente del equipo.

## 3. Preguntas
1. ¿Una CNN sobre espectrogramas log-mel (Semana 2) supera las líneas base clásicas?
2. ¿Una LSTM sobre la secuencia de MFCC (Semana 5) rinde igual, mejor o peor que la CNN, y con cuánto costo?
3. ¿Ayuda el aumento de datos (SpecAugment, mixup, ruido, desplazamiento)? Con solo 1 600 clips de entrenamiento por pliegue, se espera que sí.
4. ¿Ayuda el preentrenamiento (transfer learning)? ¿Qué clases se confunden (y por qué)?

## 4. Referencias para comparar (publicadas, del README de ESC-50)
| Referencia | Exactitud |
|---|---|
| Aleatorio | 2 % |
| Baseline k-NN (MFCC + ZCR) | 32.2 % |
| Baseline SVM | 39.6 % |
| Baseline Random Forest | 44.3 % |
| CNN baseline (Piczak 2015, mel-espectrograma) | 64.5 % |
| **Humanos (crowdsourcing)** | **81.3 %** |
| Mejores publicados (con preentrenamiento / ensamble) | 88–97 % |

Nuestras propias líneas base se entrenan y miden con el mismo protocolo; las publicadas son contexto, no sustituto.

## 5. Fases (estructura del repo del equipo)
| Fase | Entregable | Archivo |
|---|---|---|
| 0. Entorno | venv, semilla global | `src/utils.py` |
| 1. EDA | clases, duraciones, silencios, ejemplos de espectrogramas | `notebooks/01_eda.ipynb` |
| 2. Rasgos | audio → 22.05 kHz mono → 5 s → log-mel y MFCC; cache en `data/processed/` | `src/features.py`, `notebooks/02_features.ipynb` |
| 3. Líneas base | aleatoria; MFCC+ZCR → RF / SVM / LogReg (propuesta: `notebooks/02b_baselines.ipynb`) | `src/models.py` |
| 4. CNN (Semana 2) | CNN pequeña sobre log-mel | `notebooks/03_cnn.ipynb` |
| 5. LSTM (Semana 5) | LSTM/BiLSTM sobre secuencia de MFCC | `notebooks/04_lstm.ipynb` |
| 6. Aumento de datos | SpecAugment, mixup, ruido, desplazamiento | `src/augment.py` |
| 7. (Opcional) Transfer | CNN preentrenada (ImageNet/AudioSet) | `src/models.py` |
| 8. Comparación | CNN vs LSTM vs bases, 5 pliegues × 3 semillas | `notebooks/05_comparacion.ipynb` |
| 9. Análisis y conclusiones | matriz de confusión, clases urbanas; figuras en `results/figures/`, métricas por pliegue en `results/metrics/`, informe en `report/` | `report/informe.md` |
Entrenamiento común: `src/train.py`.

## 6. Evaluación honesta (rúbrica del curso)
- **5-fold CV oficial**: se reporta media ± desviación entre pliegues (y entre semillas). La diferencia entre CNN y LSTM solo se llama "real" si supera esa variación.
- Selección de hiperparámetros y de época **sin tocar el pliegue de prueba**: dentro de cada iteración, de los 4 pliegues de entrenamiento se aparta uno para validación (p. ej. test=5, val=4, train=1–3). Se documenta el esquema.
- Normalización (media/desv.) calculada **solo con los pliegues de entrenamiento**.
- Líneas base presentes siempre; ≥ 3 semillas por modelo.
- Todo cambio de lo planeado (menos épocas, sin GPU, subconjunto) se registra en `BITACORA.md` con el motivo.
- Cada notebook: semilla al inicio, corre de principio a fin, secciones tituladas, figuras con ejes.

## 7. Cómputo
Mac con MPS para prototipar (2 000 clips es muy poco; una CNN pequeña entrena en minutos). Colab/Kaggle si hace falta para 5 pliegues × 3 semillas o transfer learning.

## 8. Qué se sube a GitHub
**Sí:** código, notebooks, `docs/`, `results/`, `report/`, `requirements.txt`, y **modelos finales livianos** (`models/final/*.pt` < 50 MB + su `.json`).
**No:** `data/raw`, `data/processed`, checkpoints intermedios (`checkpoints/`), caches, credenciales.

## 9. Flujo de equipo
Ramas `feat/<nombre>-<tema>` + PR corto; `git pull` antes de cada sesión; entrada en `BITACORA.md` al terminar; limpiar salidas pesadas de notebooks antes de commit.
