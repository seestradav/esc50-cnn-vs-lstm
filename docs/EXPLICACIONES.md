# Explicaciones del proyecto (estado actual)

Documento para que cualquiera del equipo entienda **qué se hizo, por qué y cómo reproducirlo**. Los detalles y fechas están en la [bitácora](BITACORA.md); los riesgos y decisiones abiertas, en [consideraciones](CONSIDERACIONES.md).

## 1. Qué problema resolvemos
Dado un clip de 5 s de sonido ambiental/urbano, decir cuál de las **50 clases** de ESC-50 es (perro, sirena, bocina, motor, lluvia…). La pregunta del proyecto: **¿conviene tratar el audio como imagen (CNN sobre espectrograma) o como secuencia (LSTM sobre MFCC)?**

Datos: ESC-50 — 2 000 clips, 40 por clase, 5 pliegues oficiales de 400 clips. Referencia humana: 81.3 %.

## 2. Pipeline
```
audio .wav (44.1 kHz)
   │  src/features.py: 22.05 kHz mono, 5 s, normalizar por pico
   ├──► log-mel (128 × 216)  ──► CNN (src/models.py::CNN)      [notebook 03]
   └──► MFCC 40 + Δ + ΔΔ (120 × 216, como secuencia) ──► LSTM (src/models.py::RNN)  [notebook 04]
   └──► resumen (media y desv. en el tiempo, 240 números) ──► RF / SVM / LogReg / k-NN  [notebook 02b]
```
- **log-mel:** «foto» tiempo-frecuencia del sonido en una escala de frecuencias parecida al oído (mel) y en decibeles.
- **MFCC:** compresión del log-mel (DCT) a 40 coeficientes por instante; **Δ y ΔΔ** son su velocidad y aceleración. Resume la forma del espectro y descarta detalle fino.
- **CNN:** detecta patrones locales (ruido de banda ancha, tonos, impulsos) con filtros que se desplazan por tiempo y frecuencia.
- **LSTM:** lee los 216 instantes en orden y mantiene una memoria; en teoría capta la evolución en el tiempo.

## 3. Cómo evaluamos (y por qué)
| Decisión | Por qué |
|---|---|
| Pliegues oficiales de ESC-50 | Clips de una misma grabación original comparten pliegue (salvo 9 clips); partir al azar infla la exactitud. |
| Prueba = pliegue k, validación = k−1, entrenamiento = el resto | Los hiperparámetros se eligen con validación; la prueba se mira **una sola vez**. |
| Estadísticas de normalización solo con entrenamiento | Si usáramos todo el conjunto, la prueba «se filtraría» en el modelo. |
| 5 pliegues × 3 semillas, media ± desviación | Muestra cuánto varía el resultado; una mejora menor que ese ruido no cuenta. |
| Líneas base propias (azar, k-NN, LogReg, SVM, RF) | Para saber qué aporta el deep learning y no compararnos solo con números de otros trabajos. |
| Última época, sin elegir con la prueba | Evita optimismo por «escoger el mejor momento» mirando los datos de prueba. |
| Control con etiquetas permutadas | Si el modelo sigue acertando con etiquetas sin sentido, hay fuga. Dio 2.3 % (azar = 2 %). |

## 4. Resultados hasta ahora
Exactitud en prueba, media ± desv. entre los 5 pliegues:

| Modelo | Exactitud |
|---|---|
| Aleatorio | 2.1 ± 0.2 % |
| k-NN | 25.7 ± 2.4 % |
| Regresión logística | 43.9 ± 2.6 % |
| SVM (RBF) | 45.8 ± 3.9 % |
| Random Forest | 51.1 ± 3.4 % |
| **CNN sobre log-mel (sin aumento)** | **81.2 ± 1.8 %** |
| LSTM sobre MFCC | *en desarrollo: ≈ 52 % en validación (config. C), CV pendiente* |
| *Referencias publicadas* | *humanos 81.3 %; CNN de 2015: 64.5 %* |

- La CNN supera al Random Forest por **30 puntos en los 5 pliegues** (ruido entre pliegues ≈ 2–3 puntos): la diferencia es real.
- Clases urbanas: **77.2 ± 6.3 %**. Las mejores (≈ 98 %): church_bells, clock_alarm, toilet_flush, rooster. Las peores: **helicopter (45 %)**, water_drops, wind, laughing, engine. Confusiones típicas: helicopter → airplane/engine, train → airplane (sonidos de motor de banda ancha y baja frecuencia), cat ↔ crying_baby, laughing ↔ hen.
- En desarrollo (misma validación, mismos pliegues de entrenamiento): **CNN 75.7 % vs LSTM 51.7 %**. Aún no es un resultado de prueba.

## 5. Cómo interpretar (hipótesis, no verificadas)
- La brecha CNN–LSTM puede venir de la **representación** (los MFCC descartan detalle espectral fino que la CNN sí ve), no solo del tipo de modelo. Para separar ambos efectos se puede probar una **CNN sobre MFCC** o una **LSTM sobre log-mel**.
- Con solo 1 600 clips de entrenamiento por iteración, los modelos con más parámetros sobreajustan; el **aumento de datos** (SpecAugment, mixup, ruido, desplazamiento) es el siguiente experimento natural y está planeado.
- Esto son explicaciones plausibles que **todavía no medimos**; el informe final debe respaldarlas con experimentos o decirlo como hipótesis.

## 6. Cómo reproducirlo
```bash
bash scripts/download_data.sh              # ESC-50 → data/raw/
python -m src.features                     # rasgos → data/processed/   (≈ 20 s)
# líneas base: notebooks/02b_baselines.ipynb
python -m src.run_cnn dev                  # elegir configuración con validación
python -m src.run_cnn cv --config A        # 5 pliegues × 3 semillas   (≈ 72 min en MPS)
python -m src.save_model                   # guarda los modelos finales en models/final/
python -m src.infer models/final/cnn_logmel_all_seed0.pt audio.wav   # clasificar un audio
```
Los notebooks `01`, `02`, `02b`, `03` se ejecutan de principio a fin y muestran las tablas y figuras de `results/`.

## 7. Qué falta
1. Terminar la CV de la LSTM (y guardar su modelo).
2. Aumento de datos para la CNN y/o la LSTM.
3. (Opcional) transfer learning con una CNN preentrenada.
4. Comparación final CNN vs LSTM con 5 pliegues × 3 semillas y prueba de que la diferencia supera el ruido.
5. Análisis de errores y conclusiones en `report/`.
6. Decisiones abiertas: framework (PyTorch vs Keras), clase «taladro» y reparto de trabajo.
