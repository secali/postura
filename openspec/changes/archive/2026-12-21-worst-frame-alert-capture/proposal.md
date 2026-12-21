# Proposal: Capturar el peor fotograma del episodio al disparar alerta

## Motivación

Anteriormente la captura anotada se tomaba en el instante exacto en que el acumulador cruzaba los 30 s (`should_alert = True`). Debido al retraso del suavizado EMA (`ema_alpha = 0.35`) y la histéresis de salida (`0.85`), si el usuario se estaba enderezando justo al segundo 30, la captura podía mostrar una postura casi correcta. Guardar el peor fotograma instantáneo del episodio garantiza que la foto refleje claramente el motivo real del aviso.

## Alcance

- `posture_core.py`: añadir `severity: float = 0.0` a `PostureEvaluation` y exponer la propiedad `neutral_anchor` en `PostureMonitorState`.
- `captures.py`: añadir `WorstFrame` y `WorstFrameTracker` para retener únicamente un fotograma en memoria.
- `postura.py`: integrar `_track_worst_frame(...)` en la GUI y en `--headless`.
- `test_posture.py`: pruebas de severidad monotónica, selección del peor fotograma y fallback seguro.
- `openspec/specs/posture-evaluation/spec.md` y `openspec/specs/notifications-and-ai-review/spec.md`: especificaciones actualizadas.

## Compatibilidad

`PostureEvaluation.severity` tiene valor por defecto `0.0`; no altera `calibracion.json` ni `historial.json` existentes.
