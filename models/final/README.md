# Modelos entrenados

Solo van los **modelos finales** que el equipo necesita usar (pesos `.pt` + un `.json` con configuración y métricas).

Reglas:
- Nombre: `<arquitectura>_<descripcion>_fold<K>_seed<N>.pt` (ej. `cnn_logmel_fold1_seed0.pt`).
- Cada `.pt` lleva un `.json` hermano: hiperparámetros, semilla, pliegue, lista de clases, métricas, commit del código.
- Si pesa más de 50 MB: Git LFS o Releases de GitHub, y se deja el enlace aquí.
- No subir checkpoints intermedios.

| Modelo | Pliegue | Seed | Exactitud (pliegue de prueba) | Archivo |
|---|---|---|---|---|
| CNN log-mel (1.2 M parám.), entrenada con pliegues 2–5 | 1 | 0 | **79.0 %** (prueba honesta; la media de la CV de 3 semillas en este pliegue es 78.7 %) | `cnn_logmel_fold1_seed0.pt` |
| CNN log-mel, entrenada con los 2 000 clips | — | 0 | sin prueba propia; esperada ≈ **81.2 ± 1.8 %** (validación cruzada) | `cnn_logmel_all_seed0.pt` |

## Uso
```bash
python -m src.infer models/final/cnn_logmel_all_seed0.pt ruta/al/audio.wav     # top-5 clases
```
```python
from src.infer import predict_file
predict_file("models/final/cnn_logmel_all_seed0.pt", "audio.wav", k=3)         # [(clase, prob), ...]
```
Cada `.json` guarda la normalización (media/desv.), la lista de las 50 clases, la configuración, el commit y la semilla. Se reproducen con `python -m src.save_model`. Un clip de más de 5 s usa solo los primeros 5 s.
