# Notifications and AI Review

## Purpose

Definir el comportamiento de las notificaciones por voz local (Piper TTS), el almacenamiento circular de capturas anotadas y la revisión fisioterapéutica puntual con Antigravity CLI (`agy`).

## Requirements

### Requirement: Síntesis de voz local en español con lenguaje ergonómico seguro

The system SHALL map every posture issue label to a concise, natural Spanish phrase in `SPOKEN_ISSUE_MAP` (`tts_engine.py`), synthesize audio locally via Piper TTS with WAV caching (plus one-shot mode without cache pollution), and avoid recommending forced chin tucks or rigid military posture.

#### Scenario: Mensajes de voz para nuevas detecciones
- **WHEN** se llama a `format_spoken_message` con `"Cuello extendido / mirando arriba"`, `"Inclinado hacia la pantalla"` o `"Espalda escurrida en la silla"`
- **THEN** devuelve respectivamente:
  - `"Tienes la cabeza muy levantada, baja ligeramente la mirada."`
  - `"Te estás inclinando hacia la pantalla, apóyate en el respaldo."`
  - `"Te estás escurriendo en la silla, recoloca la espalda en el respaldo."`

### Requirement: Historial circular de capturas anotadas y peor fotograma

The system SHALL save annotated alert snapshots locally in `capturas/` and track them in `historial.json` (newest first) enforcing a ring buffer of at most `MAX_CAPTURES = 20` entries, deleting evicted JPEG files automatically and providing `clear_captures`. During each bad-posture episode (`advertencia` / `alerta`), `WorstFrameTracker` SHALL retain only the single highest-severity candidate frame evaluated on raw (non-EMA-lagged) metrics using `(not is_good, severity)` ordering, copy the frame and landmarks only when beaten, save that frame (with matching landmarks and evaluation) when `should_alert` triggers, and clear the buffer after alert, full recovery, pause, or calibration.

#### Scenario: Límite del búfer circular
- **WHEN** se guardan 4 capturas con `max_captures = 3`
- **THEN** permanecen únicamente las 3 más recientes y el archivo más antiguo se elimina del disco

#### Scenario: Selección del peor fotograma ante recuperación por retraso EMA
- **WHEN** se observa un fotograma con `is_good = False, severity = 1.85` seguido de un fotograma de recuperación con `is_good = True, severity = 0.45`
- **THEN** `pop_best` devuelve el fotograma de `severity = 1.85` y limpia el estado para la siguiente ventana de alerta

#### Scenario: Fallback seguro cuando no hay fotograma malo instantáneo
- **WHEN** el búfer solo contiene fotogramas `is_good = True` o está vacío al disparar la alerta
- **THEN** `pop_best` devuelve el fotograma actual y la evaluación `upd.evaluation` de la alerta

### Requirement: Revisión fisioterapéutica puntual con Antigravity CLI

The system SHALL run on-demand posture reviews using `agy -p --output-format json --json-schema` (`ai_reviewer.py`) with default model `DEFAULT_AI_MODEL = "gemini-helium-low"` (overridable via `--ai-model`) on a temporary clean frame that MUST be deleted immediately after the call. The metrics summary built in `postura.py` SHALL include `inclinacion_mirada` and `pitch_cabeza` (`+abajo/-arriba`) in oblique mode, and the prompt SHALL instruct evaluating forward head, cervical flexion/extension, shoulder tension/protraction, leaning toward the screen, and chair slouching while respecting cervical straightening.

#### Scenario: Respuesta estructurada y limpieza temporal
- **WHEN** `parse_agy_json` procesa una salida JSON válida de `agy`
- **THEN** devuelve `AIReviewResult` con `ok = True`, `calidad`, `resumen` y `consejos`, y el archivo `.tmp_ai_review_*.jpg` se elimina tras finalizar

#### Scenario: Modelo por defecto configurado
- **WHEN** se consulta `DEFAULT_AI_MODEL` en `ai_reviewer.py`
- **THEN** su valor es `"gemini-helium-low"`

### Requirement: Compatibilidad multiplataforma Linux y Windows

The system SHALL run natively on both Linux and Windows without extra third-party dependencies for OS integration: using `CAP_V4L2` on Linux and `CAP_DSHOW`/`CAP_MSMF`/`CAP_ANY` fallback with sequential index probing on Windows; `notify-send` on Linux and PowerShell Toast (with `NotifyIcon` fallback) on Windows; `pw-play`/`paplay`/`aplay` on Linux and `winsound` (with `MessageBeep` fallback) on Windows; Piper TTS (resolving `piper.exe` on Windows and `piper` on Linux) with fallback to `spd-say`/`espeak-ng` on Linux and PowerShell SAPI (`System.Speech`) on Windows; and Unicode-safe image/model loading (`cv2.imencode`/`cv2.imdecode` in `captures.py` and `BaseOptions(model_asset_buffer=...)` in `postura.py`). All Windows subprocess invocations MUST pass user-derived text via environment variables and use `CREATE_NO_WINDOW`.

#### Scenario: E/S de imágenes y fallback de audio/notificaciones en Windows
- **WHEN** el sistema se ejecuta con `sys.platform == "win32"` y guarda/lee capturas en rutas Unicode, reproduce timbre/voz sin Piper o envía una notificación de escritorio
- **THEN** codifica/decodifica JPEG en memoria, usa `winsound` (con fallback `MessageBeep`), invoca PowerShell con `CREATE_NO_WINDOW` y variables de entorno (`POSTURA_TTS_TEXT`, `POSTURA_NOTIFY_TITLE`, `POSTURA_NOTIFY_BODY`) y sondea índices de webcam secuenciales cuando no existe `/sys/class/video4linux`
