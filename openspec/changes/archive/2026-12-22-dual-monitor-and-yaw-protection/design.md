# Design: Selección dual de monitor y tolerancia a giro horizontal

## Geometría y cambio de referencia

- **Tolerancia a giro horizontal (`yaw_turned`)**: se activa cuando `|yaw_asymmetry - calibration.yaw_asymmetry| >= 0.35` (omitiendo la comprobación en calibraciones oblicuas legadas con `yaw_asymmetry == 0.0`) o cuando `metrics.mode != calibration.mode`.
- **Reglas suprimidas vs activas durante `yaw_turned`**: se suprimen métricas sensibles a perspectiva (cabeza adelantada, extensión, inclinación lateral de cabeza, desplazamiento lateral, hombros tensos/adelantados, inclinación hacia pantalla); si además `shoulder_width_norm` varía `> 8 %` (`torso_turned`), se suprime caída vertical; la flexión abajo pasa a `head_pitch_ratio` con margen `1.25×`. Permanecen siempre activos `"Espalda escurrida en la silla"` y `"Hombros desnivelados"`.
- **Selección dual con histéresis**: `select_calibration` evalúa métricas crudas (sin retraso EMA), prefiere la familia de modo coincidente (`TWO_SHOULDER_MODES`) y conmuta entre Monitor 1 y Monitor 2 solo si la diferencia de distancia supera `MONITOR_SWITCH_HYSTERESIS = 0.12`. Al conmutar reinicia `_smoothed` y `_active_issues`, manteniendo un `neutral_anchor` independiente por monitor.
