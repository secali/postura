# Spec 002: Detección de cuello extendido / mirando arriba

- **Estado:** Implementada
- **Fecha:** 2026-12-21
- **Módulos afectados:** `posture_core.py`, `tts_engine.py`, `postura.py`, `ai_reviewer.py`, `README.md`, `test_posture.py`

## Motivación

Mantener la cabeza levantada (extensión cervical sostenida / barbilla elevada) también es perjudicial en teletrabajo:

- Sobrecarga de forma continua la musculatura suboccipital y las facetas cervicales posteriores, asociándose a rigidez en la nuca y cefaleas cervicogénicas.
- No corrige la rectificación cervical; simplemente comprime la zona posterior.
- Favorece fatiga y sequedad ocular al mantener una apertura palpebral mayor.

Actualmente el sistema ya calcula `head_pitch_ratio` con signo, pero solo evalúa el lado positivo (`Cuello flexionado / mirando abajo`).

## Diseño geométrico

Se reutiliza la métrica existente en `posture_core.py`:

```python
head_pitch_ratio = (nose[1] - cervical_y) / shoulder_width
```

- Valores **más positivos** que la calibración indican nariz baja respecto al eje auricular (flexión / mirando abajo).
- Valores **más negativos** que la calibración (o negativos por debajo de un umbral absoluto sin calibrar) indican nariz elevada respecto al eje auricular (extensión / mirando arriba).

No se añaden nuevos campos a `CalibrationData` ni a `calibracion.json`, manteniendo compatibilidad total con calibraciones existentes.

## Etiqueta oficial

```text
"Cuello extendido / mirando arriba"
```

## Umbrales en `SensitivityPreset`

Respetando estrictamente `alta < media-alta < normal < baja` en todos los campos:

| Campo | Condición | `alta` | `media-alta` | `normal` | `baja` |
| --- | --- | ---: | ---: | ---: | ---: |
| `head_pitch_up_delta` | `calibration.head_pitch_ratio - metrics.head_pitch_ratio > thr * scale` | `0.060` | `0.072` | `0.085` | `0.115` |
| `uncal_head_pitch_up` | `-metrics.head_pitch_ratio > thr * scale` | `0.070` | `0.085` | `0.100` | `0.140` |

## Ámbito de evaluación

- Modos `oblicua` y `frontal`, tanto **con calibración** como **sin calibración**.
- Se aplica histéresis de salida mediante `hscale("Cuello extendido / mirando arriba")` (`HYSTERESIS_EXIT_FACTOR = 0.85`).
- En el `summary` del modo `frontal`, se añade `"inclinacion_cabeza": round(metrics.head_pitch_ratio, 2)` como **última clave** para no alterar las 3 primeras claves que muestra el HUD en `postura.py`.

## Auditoría de calibración (`audit_calibration`)

En modos `TWO_SHOULDER_MODES`:

- Si `cal.head_pitch_ratio > 0.12`: `"Mirada algo baja al calibrar"` (existente).
- Si `cal.head_pitch_ratio < -0.08`: `"Cabeza algo levantada al calibrar"` (nuevo).

## Prevención de falsos positivos

- En `_check_raised_shoulders`, `level_head` pasa a ser bilateral para que levantar la cabeza hacia arriba no dispare falsamente `"Hombros tensos / subidos"`:
  ```python
  level_head = (
      pitch_delta <= thr.head_pitch_delta * 0.7
      and -pitch_delta <= thr.head_pitch_up_delta * 0.7
  )
  ```
- Reclinarse en el respaldo mirando al monitor, mover la silla o girar la cabeza en horizontal (yaw) no deben disparar falsos avisos.

## Voz (TTS), métricas para IA y documentación

- **`tts_engine.py` (`SPOKEN_ISSUE_MAP`)**:
  ```python
  "Cuello extendido / mirando arriba": "Tienes la cabeza muy levantada, baja ligeramente la mirada"
  ```
  (Sin recomendar retracción forzada de barbilla ni postura militar rígida.)
- **`postura.py` (`_metrics_brief`)**: sustituir `mirada_abajo={m.head_pitch_ratio:.2f}` por `inclinacion_mirada={m.head_pitch_ratio:+.2f} (+abajo/-arriba)`.
- **`ai_reviewer.py` (`review_posture_image`)**: actualizar el prompt para valorar también extensión / cabeza demasiado levantada hacia arriba.
- **`README.md`**: listar la nueva detección en "Qué detecta" y enlazar el flujo SDD en `specs/README.md`.

## Criterios de aceptación

- **CA-1:** Detección en modo `oblicua` calibrado y sin calibrar con histéresis de salida (`0.85`).
- **CA-2:** Detección en modo `frontal` calibrado y sin calibrar, incluyendo `"inclinacion_cabeza"` en `evaluation.summary`.
- **CA-3:** Presets estrictamente ordenados `alta < media-alta < normal < baja` para `head_pitch_up_delta` y `uncal_head_pitch_up`.
- **CA-4:** Sin falso positivo de `"Hombros tensos / subidos"` cuando solo se levanta la cabeza, ni falso positivo de extensión al reclinarse o mover la silla.
- **CA-5:** `audit_calibration` devuelve `"Cabeza algo levantada al calibrar"` cuando `head_pitch_ratio < -0.08`.
- **CA-6:** `format_spoken_message(["Cuello extendido / mirando arriba"])` devuelve `"Tienes la cabeza muy levantada, baja ligeramente la mirada."`.
- **CA-7:** Compatibilidad total con `calibracion.json` existente y los 27 tests previos sin regresiones.
