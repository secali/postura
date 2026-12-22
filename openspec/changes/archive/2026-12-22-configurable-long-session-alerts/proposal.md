# Proposal: Ajustes configurables de avisos para sesiones largas

## Motivación

En sesiones de teletrabajo de varias horas, repetir notificación + timbre + voz cada 60 s con una gracia fija de 30 s provoca fatiga de alarma y falsos positivos (especialmente en hombros subidos/tensos al cambiar de prenda o moverse con naturalidad). Además, una recuperación breve de 2 s permitía saltar el cooldown global.

## Alcance

- `posture_core.py`: añadir `ALERT_PROFILES` (`frecuente`, `jornada`, `relajado`), ampliar `UserPreferences` con saneamiento estricto (rechazando `bool` en campos numéricos), añadir `shoulder_margin_scale`, `combined_enabled` y `combined_sum_threshold` opcionales en `evaluate_posture`, implementar cooldown global estricto, backoff exponencial, gracia ponderada por severidad, primer aviso suave (`alert_level = "suave"`) y `apply_preferences()` en `PostureMonitorState`.
- `postura.py`: añadir modal `Ajustes (A)` con perfiles rápidos, controles numéricos, casillas, resumen en vivo y persistencia en `configuracion.json`; hacer que el primer aviso suave suene solo con timbre (+ notificación, sin voz) y los sucesivos con timbre + voz; actualizar defaults CLI (`--grace 60`, `--cooldown 180`).
- `test_posture.py`: actualizar tests de temporización/preferencias y añadir tests de cooldown global/backoff, gracia por severidad, aviso suave, márgenes configurables y `apply_preferences`.
- `README.md` y `openspec/specs/`: documentar los nuevos parámetros y el atajo `A`.

## Compatibilidad

`calibracion.json` y `configuracion.json` previos siguen siendo 100 % compatibles. `evaluate_posture` conserva sus valores por defecto originales (`shoulder_margin_scale=1.0`, `combined_enabled=True`, `combined_sum_threshold=1.48`).
