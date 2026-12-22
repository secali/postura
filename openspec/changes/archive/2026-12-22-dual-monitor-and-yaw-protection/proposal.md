# Proposal: Calibración dual para 2 monitores y protección ante giro horizontal

## Motivación

Al trabajar con dos monitores colocados uno al lado del otro, girar la cabeza o cambiar entre vista `oblicua` y `frontal` provoca falsos positivos por perspectiva (salto de pivote 70/30↔50/50, cambio de fórmula de `head_pitch_deg`, `head_tilt_deg` aparente y cambio en el ancho proyectado de hombros).

## Alcance

- `posture_core.py`: añadir `YAW_TURN_TOLERANCE = 0.35`, `MONITOR_SWITCH_HYSTERESIS = 0.12`, protección `yaw_turned` / `torso_turned` en ramas `oblicua` y `frontal` de `evaluate_posture`, y soporte de calibración secundaria (`secondary_calibration`, `active_monitor`, `active_calibration`, `select_calibration`, `clear_secondary_calibration` y `neutral_anchors` independientes por monitor) en `PostureMonitorState`.
- `postura.py`: persistencia en `calibracion_m2.json`, atajo `2`, bloque «Segundo monitor (2 pantallas)» en `Ajustes (A)`, indicador en vivo de `M1`/`M2` activo y sincronización de `_track_worst_frame`, `draw_overlay` y `run_headless`.
- `.gitignore`: excluir `calibracion_m2.json`.
- `test_posture.py`: tests para `yaw_turned` y cambio dual con histéresis.
- `README.md` y `openspec/specs/`: documentar el uso de 2 monitores y la protección de giro.

## Compatibilidad

Las calibraciones existentes (`calibracion.json`) y las calibraciones legadas oblicuas con `yaw_asymmetry == 0.0` mantienen total compatibilidad.
