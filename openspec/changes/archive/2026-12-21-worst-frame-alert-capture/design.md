# Design: Peor fotograma del episodio

- `evaluate_posture` calcula `severity = max(valor / umbral)` sobre las reglas evaluadas (con suelo `1.0` para reglas binarias como `tensed_shoulders` / `thoracic_slump`) en modos `oblicua`, `frontal` y `lateral`, calibrados o no, respetando la histéresis `HYSTERESIS_EXIT_FACTOR = 0.85`.
- En cada fotograma de `advertencia` o `alerta`, `_track_worst_frame` evalúa las métricas **sin retraso EMA** (ya suavizadas por One Euro Filter) y llama a `WorstFrameTracker.observe`.
- La clave de comparación es `(not is_good, severity)`, de modo que cualquier fotograma instantáneo malo supera siempre a un fotograma de recuperación. Solo se copian `frame_bgr` y `landmarks` cuando el candidato mejora el máximo actual (~1 fotograma en RAM).
- Al disparar `should_alert`, `pop_best` devuelve la terna `(frame, landmarks, evaluation)` coincidente y vacía el búfer para la siguiente ventana de cooldown. También se limpia al recuperarse (`ok` con `bad_elapsed == 0`), al pausar y al calibrar.
- Mantiene compatibilidad total con `calibracion.json` existentes.
