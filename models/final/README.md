# Modelos entrenados

Solo van los **modelos finales** que el equipo necesita usar (pesos `.pt` + un `.json` con configuración y métricas).

Reglas:
- Nombre: `<arquitectura>_<descripcion>_fold<K>_seed<N>.pt` (ej. `cnn_logmel_fold1_seed0.pt`).
- Cada `.pt` lleva un `.json` hermano: hiperparámetros, semilla, pliegue, lista de clases, métricas, commit del código.
- Si pesa más de 50 MB: Git LFS o Releases de GitHub, y se deja el enlace aquí.
- No subir checkpoints intermedios.

| Modelo | Pliegue | Seed | Exactitud (pliegue de prueba) | Archivo |
|---|---|---|---|---|
| _(vacío)_ | | | | |
