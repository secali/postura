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

## Problema observado en captura real (refinamiento)

En pruebas reales con cámara oblicua (~30°) mirando visiblemente hacia arriba:

- `cervical_y` mezcla un 30% de la oreja lejana ocluida tras la cara, que MediaPipe puede estimar ~13 px más alta que la oreja cercana visible. Eso amortigua casi a la mitad el cambio vertical de la nariz (`-4.9 px` frente a `-8.8 px` reales respecto a la oreja visible).
- Dividir entre `shoulder_width` produce deltas pequeños (`0.062` en una extensión clara) que quedaban por debajo de los umbrales iniciales (`0.072` en `media-alta`, `0.085` en `normal`), y `uncal_head_pitch_up = 0.100` era demasiado permisivo sin calibrar (`-0.025` en extensión visible).

## Diseño geométrico

Se mantienen dos métricas complementarias:

1. **`head_pitch_ratio`** (existente, para modo frontal y fallback de calibraciones heredadas sin `head_pitch_deg`):
   ```python
   head_pitch_ratio = (nose[1] - cervical_y) / shoulder_width
   ```
   - Valores **más positivos** indican nariz baja (flexión / mirando abajo).
   - Valores **más negativos** indican nariz elevada (extensión / mirando arriba).

2. **`head_pitch_deg`** (nuevo campo `float = 0.0` en `PostureMetrics` y `Optional[float] = None` en `CalibrationData`, retrocompatible con `calibracion.json` existentes):
   - En vista **`oblicua`** con ambas orejas visibles (`is_oblique and both_ears`), usa **solo la oreja cercana visible** (libre de oclusión y de cambios en ancho de hombros):
     ```python
     head_pitch_deg = math.degrees(
         math.atan2(nose[1] - near_ear[1], max(10.0, abs(nose[0] - near_ear[0])))
     )
     ```
   - En modo **`frontal`** o sin ambas orejas:
     ```python
     head_pitch_deg = math.degrees(
         math.atan2(nose[1] - cervical_y, max(10.0, rigid_head_scale))
     )
     ```

## Etiqueta oficial

```text
"Cuello extendido / mirando arriba"
```

## Umbrales en `SensitivityPreset`

Respetando estrictamente `alta < media-alta < normal < baja` en todos los campos:

| Campo | Condición | `alta` | `media-alta` | `normal` | `baja` |
| --- | --- | ---: | ---: | ---: | ---: |
| `head_pitch_up_delta` | Frontal y fallback oblicua sin `head_pitch_deg`: `cal.head_pitch_ratio - cur.head_pitch_ratio > thr * scale` | `0.036` | `0.044` | `0.052` | `0.072` |
| `uncal_head_pitch_up` | Frontal sin calibrar: `-cur.head_pitch_ratio > thr * scale` | `0.014` | `0.018` | `0.022` | `0.036` |
| `head_pitch_up_deg` | Oblicua calibrada con `head_pitch_deg`: `cal.head_pitch_deg - cur.head_pitch_deg > thr * scale` | `7.0°` | `8.5°` | `10.0°` | `13.5°` |
| `uncal_head_pitch_up_deg` | Oblicua sin calibrar: `-cur.head_pitch_deg > thr * scale` | `4.0°` | `5.0°` | `6.0°` | `9.0°` |

## Ámbito de evaluación

- Modos `oblicua` y `frontal`, tanto **con calibración** como **sin calibración**.
- Se aplica histéresis de salida mediante `hscale("Cuello extendido / mirando arriba")` (`HYSTERESIS_EXIT_FACTOR = 0.85`).
- En el `summary` del modo `oblicua`, se añade `"pitch_deg": round(metrics.head_pitch_deg, 1)` como **última clave**.
- En el `summary` del modo `frontal`, se añade `"inclinacion_cabeza": round(metrics.head_pitch_ratio, 2)` como **última clave** para no alterar las 3 primeras claves que muestra el HUD en `postura.py`.

## Auditoría de calibración (`audit_calibration`)

En modos `TWO_SHOULDER_MODES`:

- Si `cal.head_pitch_ratio > 0.12`: `"Mirada algo baja al calibrar"` (existente).
- Si `cal.mode == "oblicua" and cal.head_pitch_deg is not None` y `cal.head_pitch_deg < -5.0`: `"Cabeza algo levantada al calibrar"`.
- En otro caso, si `cal.head_pitch_ratio < -0.025`: `"Cabeza algo levantada al calibrar"`.

## Prevención de falsos positivos

- En `_check_raised_shoulders`, `level_head` es bilateral y en vista oblicua con `head_pitch_deg` disponible compara en grados:
  ```python
  if calibration.head_pitch_deg is not None and metrics.mode == "oblicua":
      not_looking_up = (
          calibration.head_pitch_deg - metrics.head_pitch_deg
          <= thr.head_pitch_up_deg * 0.7
      )
  else:
      not_looking_up = -pitch_delta <= thr.head_pitch_up_delta * 0.7
  level_head = pitch_delta <= thr.head_pitch_delta * 0.7 and not_looking_up
  ```
- Reclinarse en el respaldo mirando al monitor, mover la silla o girar la cabeza en horizontal (yaw) no deben disparar falsos avisos.

## Voz (TTS), métricas para IA y documentación

- **`tts_engine.py` (`SPOKEN_ISSUE_MAP`)**:
  ```python
  "Cuello extendido / mirando arriba": "Tienes la cabeza muy levantada, baja ligeramente la mirada"
  ```
  (Sin recomendar retracción forzada de barbilla ni postura militar rígida.)
- **`postura.py` (`_metrics_brief`)**: en vista oblicua incluir `inclinacion_mirada={m.head_pitch_ratio:+.2f}, pitch_cabeza={m.head_pitch_deg:+.1f}° (+abajo/-arriba)`.
- **`ai_reviewer.py` (`review_posture_image`)**: valorar también extensión / cabeza demasiado levantada hacia arriba.
- **`README.md`**: listar la nueva detección en "Qué detecta" y enlazar el flujo SDD en `specs/README.md`.

## Criterios de aceptación

- **CA-1:** Detección en modo `oblicua` calibrado y sin calibrar con histéresis de salida (`0.85`).
- **CA-2:** Detección en modo `frontal` calibrado y sin calibrar, incluyendo `"inclinacion_cabeza"` en `evaluation.summary`.
- **CA-3:** Presets estrictamente ordenados `alta < media-alta < normal < baja` para `head_pitch_up_delta`, `uncal_head_pitch_up`, `head_pitch_up_deg` y `uncal_head_pitch_up_deg`.
- **CA-4:** Sin falso positivo de `"Hombros tensos / subidos"` cuando solo se levanta la cabeza, ni falso positivo de extensión al reclinarse o mover la silla.
- **CA-5:** `audit_calibration` devuelve `"Cabeza algo levantada al calibrar"` tanto con `head_pitch_deg < -5.0` (oblicua) como con `head_pitch_ratio < -0.025` (frontal / heredada).
- **CA-6:** `format_spoken_message(["Cuello extendido / mirando arriba"])` devuelve `"Tienes la cabeza muy levantada, baja ligeramente la mirada."`.
- **CA-7:** Compatibilidad total con `calibracion.json` existente (`head_pitch_deg=None`) y los tests previos sin regresiones.
- **CA-8:** Detección en geometría real de captura mirando arriba tanto con calibración heredada (`head_pitch_deg=None`), con calibración nueva (`head_pitch_deg` poblado) y sin calibración, en sensibilidad `normal` y `media-alta`.
- **CA-9:** Sin falsos positivos en reclinación, giro yaw ni en calibración neutra.
