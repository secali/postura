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

The system SHALL accumulate bad posture time in `PostureMonitorState` with defaults `grace_seconds = 30.0`, `recovery_seconds = 2.0`, `cooldown_seconds = 60.0`, and leaky decay `decay_rate = 2.0` on isolated good frames. When no person is detected (`status = "sin_persona"`), accumulation SHALL pause without firing alerts.

#### Scenario: Fotograma bueno aislado durante una mala postura sostenida
- **WHEN** ocurre un único fotograma bueno de ~85 ms tras 28.6 s acumulados de mala postura
- **THEN** el contador no se resetea a cero y la alerta se dispara al retomar la mala postura

### Requirement: Recordatorio de pausa activa

The system SHALL emit `should_break_remind = True` when continuous seated time reaches `break_interval_seconds` (default `2400.0` s = 40 min) and SHALL reset the seated timer only after an absence of at least `break_reset_absence_seconds` (default `45.0` s).

#### Scenario: Ausencia breve vs ausencia larga
- **WHEN** el usuario se ausenta 10 s frente a 50 s
- **THEN** la ausencia de 10 s conserva el tiempo sentado acumulado y la de 50 s lo reinicia
