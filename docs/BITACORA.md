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
