# Consideraciones

- **Fuga de datos:** usar SIEMPRE los pliegues oficiales (`fold`). Clips de la misma grabación original (`src_file`) comparten pliegue; partir al azar infla las métricas.
- **Pocos datos:** 40 clips por clase (32 de entrenamiento por pliegue de prueba, menos si se aparta validación). Riesgo alto de sobreajuste → aumento de datos, modelos pequeños, regularización.
- **Varianza:** con 400 clips de prueba por pliegue, un clip ≈ 0.25 %. Reportar media ± desv. entre pliegues y entre semillas.
- **Clase "taladro":** no existe en ESC-50 (sí en UrbanSound8K). Aclarar con el profesor.
- **Licencia:** ESC-50 es CC BY-NC; uso académico OK, no se redistribuye el audio.
- **Silencio:** muchos clips están rellenados con silencio digital (los clips se extrajeron y se completaron hasta 5 s); revisar en el EDA y decidir si se tratan.
- **Reproducibilidad:** semilla fija, versiones en `requirements.txt`, modelo + `.json` con configuración.
- **Cómputo limitado:** si no hay GPU, entrenar menos y decirlo (la rúbrica no penaliza si se documenta).
- **Tamaño:** GitHub limita archivos a 100 MB; modelos grandes → LFS o Releases.
