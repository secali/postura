# Design: Intervalo por defecto de pausa activa

- Se cambia `break_interval_seconds` por defecto de `1800.0` s (30 min) a `2400.0` s (40 min) en `PostureMonitorState`.
- Se alinea el flag CLI `--break-minutes` y el fallback de la interfaz Tkinter a `40.0` min (`Pausa 40m`).
- El tiempo de ausencia para reiniciar el contador (`break_reset_absence_seconds = 45.0` s) no cambia.
