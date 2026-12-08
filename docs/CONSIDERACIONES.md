# Consideraciones

- **Fuga de datos:** usar SIEMPRE los pliegues oficiales (`fold`). Clips de la misma grabación original (`src_file`) comparten pliegue, salvo 4 de 1 524 grabaciones (9 clips, 0.45 %; en esas la grabación contiene dos clases distintas: clock_tick/clock_alarm y hen/rooster) → fuga despreciable. Partir al azar sí infla las métricas.
- **Pocos datos:** 40 clips por clase (32 de entrenamiento por pliegue de prueba, menos si se aparta validación). Riesgo alto de sobreajuste → aumento de datos, modelos pequeños, regularización.
- **Varianza:** con 400 clips de prueba por pliegue, un clip ≈ 0.25 %. Reportar media ± desv. entre pliegues y entre semillas.
- **Clase "taladro":** no existe en ESC-50 (sí en UrbanSound8K). Aclarar con el profesor.
- **Licencia:** ESC-50 es CC BY-NC; uso académico OK, no se redistribuye el audio.
- **Silencio:** 404 clips (20.2 %) tienen más del 10 % de silencio exacto y 216 (10.8 %) más del 50 % (relleno hasta 5 s); ninguno es totalmente silencioso. `car_horn` es la clase urbana con más relleno (24 % en media). Hay que decidir si se recorta o se deja; si se deja, el modelo podría aprender «cuánto silencio hay» en vez del sonido.
- **Framework:** los esqueletos del repo (`KERAS_BACKEND=torch`, `.gitignore` con `*.keras`/`*.h5`) sugieren Keras 3 con backend PyTorch; el plan inicial asumía PyTorch puro. **Decidir en equipo antes de escribir modelos.**
- **Reproducibilidad:** semilla fija, versiones en `requirements.txt`, modelo + `.json` con configuración.
- **Cómputo limitado:** si no hay GPU, entrenar menos y decirlo (la rúbrica no penaliza si se documenta).
- **Tamaño:** GitHub limita archivos a 100 MB; modelos grandes → LFS o Releases.

## Consideraciones acumuladas (actualizado tras CNN y desarrollo de la LSTM)

### Datos y evaluación
- **Pliegues oficiales siempre.** Prueba = pliegue k; validación = k−1 (cíclico); entrenamiento = los otros 3. Para el resultado final se reentrena con los 4 pliegues y se evalúa **una sola vez** en prueba. Todos los modelos usan este mismo protocolo (`src/train.py`).
- **Ruido entre pliegues ≈ 2–3 puntos** (desviación de la exactitud entre los 5 pliegues) y ≈ 1.2 puntos entre semillas. Una diferencia entre modelos solo se considera real si es mayor que eso y tiene el mismo signo en los 5 pliegues.
- **Subconjuntos pequeños = números ruidosos.** La exactitud sobre clips urbanos o ESC-10 usa solo 80 clips por pliegue (desv. entre pliegues ≈ 6–12 puntos). Sirve para orientar, no para declarar diferencias.
- **Sesgo de la receta.** Las configuraciones se eligieron con el pliegue 5 como validación (prueba pliegue 1 intacto). Ese pliegue es de prueba en otra iteración, así que hay un sesgo optimista pequeño (las configuraciones comparadas eran casi iguales). Se usa el mismo esquema para la CNN y la LSTM, de modo que la comparación entre ambas es justa aunque el nivel absoluto pueda ser levemente optimista.
- **Control de fuga hecho:** entrenar con etiquetas permutadas da 2.3 % en prueba (azar 2 %). La fuga por grabaciones compartidas entre pliegues es de 9 clips (0.45 %), con clases distintas.
- **Los números de 'humanos 81.3 %' y de otros trabajos** vienen del README de ESC-50 y usan otros protocolos; son contexto, no una comparación exacta.

### Preprocesamiento
- 22.05 kHz mono, 5 s, normalización por pico (reduce la variación de nivel entre clips de 10 a 6.5 dB, no la elimina); log-mel 128×216 (CNN) y MFCC 40 + Δ + ΔΔ = 120×216 (LSTM). Mismo audio preprocesado para ambos.
- El **silencio de relleno** (20 % de los clips con > 10 % de silencio exacto) se dejó. Experimento pendiente: recortarlo y ver si cambia el resultado (riesgo: que el modelo use «cuánto silencio hay»).
- Normalización por media/desv.: **siempre con estadísticas de entrenamiento** (escalar para el log-mel; por canal para la secuencia MFCC).

### Cómputo y reproducibilidad
- MPS (Mac) funciona bien para la CNN (≈ 5–7 s/época) y la LSTM pequeña (≈ 4 s/época); la LSTM grande y la GRU son lentas. **No es determinista bit a bit**: reentrenar el mismo modelo y semilla da ±1–2 puntos (p. ej. el modelo guardado del pliegue 1: 79.0 % vs 78.7 % de la media de 3 semillas).
- La receta de cada modelo está en el código (`src/run_cnn.py`, `src/run_lstm.py`); los `.json` de `models/final/` guardan la configuración, la normalización, las clases y el commit.
- Setup en Mac con Python de Homebrew dañado: `uv venv --python 3.12 --managed-python` (ver README).

### Modelos guardados
- `models/final/cnn_logmel_fold1_seed0` (prueba honesta en el pliegue 1: 79.0 %) y `cnn_logmel_all_seed0` (entrenado con todo; sin prueba propia, esperada ≈ 81 %). Solo se usan los **primeros 5 s** del audio. La LSTM aún no tiene modelo guardado.

### Pendientes que requieren decisión del equipo
- **Framework:** PyTorch (lo que hay implementado) vs Keras 3 con backend PyTorch (lo que sugieren los esqueletos del repo).
- **Clase «taladro»:** no existe en ESC-50 (sí en UrbanSound8K). Confirmar con el profesor.
- **Reparto de trabajo** para no duplicar (LSTM, aumento de datos, transfer learning, informe).

