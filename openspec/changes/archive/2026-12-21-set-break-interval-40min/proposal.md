# Proposal: Cambiar pausa activa por defecto a 40 minutos

## Motivación

Ajustar el intervalo por defecto del recordatorio de pausa activa de 30 minutos a 40 minutos para adaptarse mejor al ritmo de trabajo del usuario sin perder el recordatorio periódico de movilidad.

## Alcance

- `posture_core.py`: `PostureMonitorState.__init__` (`break_interval_seconds = 2400.0`).
- `postura.py`: valor por defecto de `--break-minutes`, etiqueta `Pausa 40m` y fallback al reactivar la casilla.
- `README.md`: documentación de uso y opciones CLI.
- `openspec/specs/calibration-and-monitoring/spec.md`: especificación vigente.
- `test_posture.py`: verificación de valor por defecto `2400.0` s.

## Compatibilidad

El argumento `--break-minutes` sigue permitiendo elegir cualquier intervalo o `0` para desactivar el recordatorio.
