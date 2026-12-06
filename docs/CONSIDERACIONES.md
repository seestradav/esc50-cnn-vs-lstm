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
