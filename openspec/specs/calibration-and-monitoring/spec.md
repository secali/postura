# Calibration and Monitoring

## Purpose

Definir el filtrado antitemblor, la calibración robusta y retrocompatible, la auditoría de calidad de referencia, la gestión temporal de alertas con integrador con fuga y los recordatorios de pausa activa en `posture_core.py`.

## Requirements

### Requirement: Suavizado antitemblor con One Euro Filter y EMA

The system SHALL apply independent One Euro filters (`OneEuroFilter` / `LandmarkSmoother`) on tracked upper-body landmarks and exponential moving average (`ema_alpha = 0.35` by default) on extracted `PostureMetrics` to suppress frame-to-frame jitter without introducing excessive lag.

#### Scenario: Ruido pequeño en reposo y movimiento rápido
- **WHEN** se procesa una serie temporal con jitter de ±0.004 seguido de un desplazamiento rápido
- **THEN** el filtro amortigua el ruido en reposo y sigue el desplazamiento rápido sin reiniciarse a 1 FPS

### Requirement: Calibración robusta y retrocompatibilidad

The system SHALL aggregate calibration samples using `_robust_center` (20% trimmed mean for samples of size >= 5) and persist them to `calibracion.json`. Loading a legacy `calibracion.json` missing newer fields MUST preserve full compatibility, loading `head_pitch_deg` as `None` and `head_scale_norm` as `0.0`.

#### Scenario: Carga de calibración heredada sin campos nuevos
- **WHEN** `CalibrationData.from_dict` lee un JSON sin `head_pitch_deg` ni `head_scale_norm`
- **THEN** asigna `head_pitch_deg = None` y `head_scale_norm = 0.0` sin lanzar errores

### Requirement: Auditoría de calibración

The system SHALL audit newly calibrated references via `audit_calibration` and return Spanish warnings for uneven shoulders (`> 5.0°`), tilted head (`> 6.0°`), forward neck in oblique mode (`> 16.0°`), off-center head in frontal mode (`> 0.16`), downward gaze (`head_pitch_deg > 18.0°` in oblique with `head_pitch_deg` or `head_pitch_ratio > 0.12`), and raised head (`head_pitch_deg < -5.0°` in oblique with `head_pitch_deg` or `head_pitch_ratio < -0.025`).

#### Scenario: Referencia calibrada con cabeza levantada
- **WHEN** `audit_calibration` evalúa una calibración oblicua con `head_pitch_deg = -6.5°` o una calibración heredada con `head_pitch_ratio = -0.04`
- **THEN** devuelve la advertencia `"Cabeza algo levantada al calibrar"`

### Requirement: Integrador con fuga, histéresis y tiempos de alerta

The system SHALL accumulate bad posture time in `PostureMonitorState` with configurable defaults tuned for multi-hour sessions (`grace_seconds = 60.0`, `recovery_seconds = 6.0`, `cooldown_seconds = 180.0`, `cooldown_max_seconds = 600.0`, `backoff_enabled = True`, `severity_weighted_grace = True`, `soft_first_alert = True`), and leaky decay `decay_rate = 2.0` on isolated good frames. When `severity_weighted_grace` is enabled, accumulation speed SHALL scale monotonically with `evaluation.severity` in `[0.65, 1.6]`. The global cooldown MUST always be enforced across alerts even after a brief recovery, and repeated alerts within the same episode SHALL apply exponential backoff (`×2` capped at `cooldown_max_seconds`) when `backoff_enabled` is `True`. When `soft_first_alert` is `True`, the first alert of each episode SHALL emit `alert_level = "suave"` (visual notification and chime only, no voice), escalating to `"completo"` on subsequent alerts. When no person is detected (`status = "sin_persona"`), accumulation SHALL pause without firing alerts.

#### Scenario: Fotograma bueno aislado durante una mala postura sostenida
- **WHEN** ocurre un único fotograma bueno de ~85 ms tras 28.5 s acumulados de mala postura
- **THEN** el contador no se resetea a cero y la alerta se dispara al retomar la mala postura

#### Scenario: Cooldown global y backoff exponencial en el mismo episodio
- **WHEN** el usuario mantiene mala postura tras un aviso con `cooldown_seconds = 180.0` y `cooldown_max_seconds = 600.0`
- **THEN** el segundo aviso exige 180 s, el tercero 360 s y los siguientes se limitan a 600 s, sin saltarse nunca los 180 s globales tras una recuperación breve

#### Scenario: Primer aviso solo con timbre y escalado
- **WHEN** `soft_first_alert` está activo y salta el primer aviso del episodio seguido de una persistencia
- **THEN** el primer aviso emite `alert_level = "suave"` (timbre + notificación, sin voz) y el segundo `alert_level = "completo"` (timbre + voz)

### Requirement: Recordatorio de pausa activa

The system SHALL emit `should_break_remind = True` when continuous seated time reaches `break_interval_seconds` (default `2400.0` s = 40 min) and SHALL reset the seated timer only after an absence of at least `break_reset_absence_seconds` (default `45.0` s).

#### Scenario: Ausencia breve vs ausencia larga
- **WHEN** el usuario se ausenta 10 s frente a 50 s
- **THEN** la ausencia de 10 s conserva el tiempo sentado acumulado y la de 50 s lo reinicia

### Requirement: Cancelación segura de calibración en curso

The system SHALL expose `PostureMonitorState.cancel_calibration()` so cancelling a calibration countdown or capture aborts sample collection and MUST preserve the previous `CalibrationData` reference without overwriting `calibracion.json`.

#### Scenario: Cancelación durante la captura
- **WHEN** se inicia una calibración con una referencia previa cargada y se llama a `cancel_calibration()`
- **THEN** `is_calibrating` pasa a `False` y `calibration` conserva exactamente la referencia anterior

### Requirement: Persistencia de preferencias de usuario

The system SHALL persist GUI and alerting preferences (`voice`, `sound`, `ai_on_cal`, `break_enabled`, `sensitivity`, `analysis_fps`, `show_video`, `grace_seconds`, `cooldown_seconds`, `recovery_seconds`, `backoff_enabled`, `cooldown_max_seconds`, `severity_weighted_grace`, `soft_first_alert`, `shoulder_margin_scale`, `combined_enabled`, `combined_sum_threshold`, `break_minutes`) locally in `configuracion.json` (excluded from Git) via `UserPreferences`, rejecting boolean values in numeric fields, clamping every numeric field to safe bounds, guaranteeing `cooldown_max_seconds >= cooldown_seconds`, and providing backward compatibility with legacy files. Explicit CLI flags passed to `parse_args` MUST override the corresponding saved preferences without discarding the rest. The GUI SHALL expose these alerting parameters inside an `Ajustes (A)` modal with quick profiles (`frecuente`, `jornada`, `relajado`).

#### Scenario: Persistencia y saneamiento de preferencias
- **WHEN** se guarda un `UserPreferences` válido y posteriormente se carga desde disco, o se lee un archivo corrupto o con valores fuera de rango
- **THEN** el caso válido recupera exactamente las preferencias guardadas, un archivo corrupto devuelve valores por defecto seguros y `analysis_fps` se recorta al rango `[0.5, 15.0]`

#### Scenario: Prioridad de flags explícitos en CLI
- **WHEN** `parse_args` recibe `["--sensitivity=alta", "--no-voice"]`
- **THEN** `_cli_flags` contiene `"--sensitivity"` y `"--no-voice"`, pero no `"--sound"`, permitiendo que las opciones no especificadas se tomen de `configuracion.json`

### Requirement: Interfaz gráfica accesible basada en las 11 heurísticas

The Tkinter GUI (`postura.py`) SHALL implement: status progress bar and live seated-time badge; non-color symbol prefixes (`✓`, `⚠`, `!`, `●`, `○`, `⏸`) with WCAG AA contrast and visible keyboard focus rings; primary visual hierarchy for `Calibrar (C)` (switching to `Cancelar (Esc)` while calibrating); confirmation dialog before clearing captures; disabled `Revisar con IA (R)` button when no frame is available or a review is running; hover tooltips and a shortcut legend (`C`, `A`, `P`, `V`, `R`, `←/→`, `Esc`, `Tab`); click-to-zoom thumbnail and keyboard navigation inside a single reusable zoom modal; an `Ajustes (A)` modal for multi-hour alerting tuning; and a quick-help modal (`?`) documenting calibration, status legend, privacy, and shortcuts.

#### Scenario: Escape con prioridad contextual
- **WHEN** el usuario pulsa `Esc` con un modal abierto o durante una calibración activa
- **THEN** cierra primero el modal o cancela la calibración en lugar de cerrar la aplicación completa

### Requirement: Calibración dual para dos monitores

The system SHALL support an optional secondary calibration (`calibracion_m2.json`, excluded from Git) via `PostureMonitorState.start_calibration(..., slot=2)`, shortcut `2`, and the `Ajustes (A)` modal. On every frame, `select_calibration` SHALL choose the closest reference by `yaw_asymmetry` (preferring matching `TWO_SHOULDER_MODES` family) with hysteresis `MONITOR_SWITCH_HYSTERESIS = 0.12`, reset EMA smoothing and active issues on monitor switches, maintain an independent `neutral_anchor` per monitor, and report `active_monitor` in `MonitorUpdate`.

#### Scenario: Cambio automático entre monitor 1 y monitor 2 con histéresis
- **WHEN** existen calibraciones para Monitor 1 (`oblicua`) y Monitor 2 (`frontal`) y el usuario alterna su mirada entre ambas pantallas
- **THEN** `PostureMonitorState.update` selecciona automáticamente el monitor correspondiente sin falsos positivos, mantiene el monitor activo dentro del margen de histéresis `0.12` cerca del punto medio y detecta desvíos reales respecto a la referencia de cada pantalla
