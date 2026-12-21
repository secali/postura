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

### Requirement: Historial circular de capturas anotadas

The system SHALL save annotated alert snapshots locally in `capturas/` and track them in `historial.json` (newest first) enforcing a ring buffer of at most `MAX_CAPTURES = 20` entries, deleting evicted JPEG files automatically and providing `clear_captures`.

#### Scenario: Límite del búfer circular
- **WHEN** se guardan 4 capturas con `max_captures = 3`
- **THEN** permanecen únicamente las 3 más recientes y el archivo más antiguo se elimina del disco

### Requirement: Revisión fisioterapéutica puntual con Antigravity CLI

The system SHALL run on-demand posture reviews using `agy -p --output-format json --json-schema` (`ai_reviewer.py`) on a temporary clean frame that MUST be deleted immediately after the call. The metrics summary built in `postura.py` SHALL include `inclinacion_mirada` and `pitch_cabeza` (`+abajo/-arriba`) in oblique mode, and the prompt SHALL instruct evaluating forward head, cervical flexion/extension, shoulder tension/protraction, leaning toward the screen, and chair slouching while respecting cervical straightening.

#### Scenario: Respuesta estructurada y limpieza temporal
- **WHEN** `parse_agy_json` procesa una salida JSON válida de `agy`
- **THEN** devuelve `AIReviewResult` con `ok = True`, `calidad`, `resumen` y `consejos`, y el archivo `.tmp_ai_review_*.jpg` se elimina tras finalizar
