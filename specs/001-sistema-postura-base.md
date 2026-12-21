# Spec 001: Sistema base de monitorización postural

- **Estado:** Implementada
- **Fecha:** 2026-12-21
- **Módulos:** `posture_core.py`, `postura.py`, `tts_engine.py`, `captures.py`, `ai_reviewer.py`, `test_posture.py`

## Objetivo

Monitorizar en local y en tiempo real la postura de tren superior (cuello, cervical, cabeza y hombros) usando webcam y **MediaPipe Pose Landmarker**, avisando únicamente ante mala postura sostenida con notificación de escritorio, voz local y registro de capturas.

## Arquitectura por módulos

- **`posture_core.py`**: lógica pura de extracción de métricas (`extract_metrics`), evaluación con umbrales por preset e histéresis (`evaluate_posture`), auditoría de calibración (`audit_calibration`), suavizado (`OneEuroFilter`, `LandmarkSmoother`) y máquina de estados temporal (`PostureMonitorState`).
- **`postura.py`**: interfaz Tkinter, captura de vídeo, overlay visual, atajos de teclado (`C`, `P`, `Q`/`Esc`), integración con alertas, historial de capturas y revisión puntual con IA.
- **`tts_engine.py`**: mapeo de etiquetas de aviso a frases naturales (`SPOKEN_ISSUE_MAP`), síntesis local con Piper TTS y caché WAV (con fallback a `spd-say` / `espeak-ng`).
- **`captures.py`**: guardado de fotogramas anotados en `capturas/` en búfer circular (hasta 20 entradas en `historial.json`).
- **`ai_reviewer.py`**: revisión puntual de una captura limpia usando Antigravity CLI (`agy -p`) con salida JSON estructurada (`calidad`, `resumen`, `consejos`).

## Modos de cámara y métricas clave

- **`oblicua`**: cámara lateral-frontal (~30°), detectada por `|yaw_asymmetry| >= OBLIQUE_YAW_THRESHOLD` (`0.18`). Ancla el pivote cervical un 70% a la oreja cercana y 30% a la lejana.
- **`frontal`**: ambos hombros visibles y `|yaw_asymmetry| < 0.18`.
- **`lateral`**: solo un par (oreja, hombro) visible del mismo lado (`cva_offset_deg`).

Métricas principales normalizadas (invariantes a posición de silla y distancia):

- `ear_height_ratio`, `nose_height_ratio`, `eye_shoulder_ratio`.
- `shoulder_tilt_deg`, `head_tilt_deg`, `head_shift_ratio`, `cervical_shift_ratio`.
- `neck_angle_deg`, `cva_offset_deg`, `head_pitch_ratio`.
- Ratios con escala rígida de cráneo (`neck_h_head`, `left_neck_head`, `right_neck_head`, `near_sh_ear_head_fwd`).

## Filtrado, histéresis y gestión temporal

- **Filtro 1€** (`OneEuroFilter` / `LandmarkSmoother`) sobre puntos clave de cabeza y hombros.
- **EMA** (`ema_alpha = 0.35` por defecto) sobre métricas extraídas.
- **Integrador con fuga**: acumula tiempo en mala postura; los fotogramas buenos aislados descuentan con `decay_rate = 2.0` en lugar de resetear al instante.
- **Histéresis de salida**: `HYSTERESIS_EXIT_FACTOR = 0.85` para avisos ya activos.
- **Presets de sensibilidad**: `alta < media-alta < normal < baja` en todos los campos de `SensitivityPreset`.

## Calibración, alertas y pausa activa

- La calibración guarda la referencia en `calibracion.json` usando `_robust_center` (media recortada al 20% en muestras grandes).
- `audit_calibration` comprueba desnivel de hombros, inclinación de cabeza, adelantamiento cervical, mirada baja y descentrado en la referencia.
- Alertas con tiempo de gracia (`grace_seconds = 30.0`), recuperación (`recovery_seconds = 2.0`) y enfriamiento (`cooldown_seconds = 60.0`).
- Recordatorio de pausa activa cada `break_interval_seconds = 1800.0` (30 min), que se reinicia si la persona se ausenta al menos `break_reset_absence_seconds = 45.0`.
