# Spec 003: Detección postural integral, flexión angular y evaluación combinada

- **Estado:** Implementada
- **Fecha:** 2026-12-21
- **Módulos afectados:** `posture_core.py`, `tts_engine.py`, `ai_reviewer.py`, `README.md`, `test_posture.py`

## Motivación

Una auditoría en modo `media-alta` sobre la geometría real (~30° oblicua, `~6.5 px/cm` en `640×480`) detectó 5 huecos importantes:

1. **`Cuello flexionado / mirando abajo`** seguía usando `head_pitch_ratio` (contaminado en un 30% por la oreja lejana ocluida y dividido entre `shoulder_width`), saltando hacia ~14° en vez de ~10–11°.
2. **`shoulder_tilt_deg` (`7.0°` ≈ 5 cm de desnivel) y `head_tilt_deg` (`8.75°`)** eran demasiado permisivos; además, en vista oblicua el cabeceo vertical (`pitch`) proyecta una inclinación aparente en la línea de ojos.
3. **Acercarse / inclinarse en bloque hacia la pantalla** en vista oblicua era un punto ciego (el zoom de cabeza no se evaluaba en `oblicua`).
4. **Escurrirse hacia abajo en la silla** (cabeza y hombros bajando juntos ≥7–9 cm) era un punto ciego.
5. **Mala postura combinada moderada** ("un poco de todo": ≥2 factores distintos al 70–95% de su umbral sin cruzar el 100% individualmente) devolvía falsamente `POSTURA OK`.

## Modelo y métricas

- Se añade **`head_scale_norm: float = 0.0`** (`rigid_head_scale / width`) a `PostureMetrics` y `CalibrationData`.
- Compatibilidad hacia atrás con `calibracion.json` previos: si `head_scale_norm == 0.0`, se usa el fallback:
  ```python
  calibration.shoulder_width_norm / calibration.sh_to_ear_nose_ratio
  ```
  cuando ambos valores son `> 0`.

## Umbrales en `SensitivityPreset`

Respetando estrictamente `alta < media-alta < normal < baja` en todos los campos:

| Campo | `alta` | `media-alta` | `normal` | `baja` |
| --- | ---: | ---: | ---: | ---: |
| `shoulder_tilt_deg` (°) | `4.5` | `5.5` | `6.5` | `9.0` |
| `head_tilt_deg` (°) | `6.0` | `7.2` | `8.5` | `11.5` |
| `neck_forward_deg` (°) | `5.0` | `5.8` | `6.8` | `9.5` |
| `head_pitch_down_deg` (°) | `9.0` | `10.5` | `12.5` | `16.5` |
| `uncal_head_pitch_down_deg` (°) | `16.0` | `18.5` | `21.0` | `27.0` |
| `lean_closer_pct` (fracción) | `0.11` | `0.13` | `0.16` | `0.21` |
| `chair_slouch_drop` (fracción alto frame) | `0.085` | `0.100` | `0.120` | `0.155` |

## Reglas ergonómicas

### 1. Flexión cervical angular en vista oblicua
- Calibrada con `calibration.head_pitch_deg is not None`:
  `metrics.head_pitch_deg - calibration.head_pitch_deg > thr.head_pitch_down_deg * s_pitch`
- Calibrada heredada (`head_pitch_deg is None`): fallback a `head_pitch_ratio`.
- Sin calibrar:
  `metrics.head_pitch_deg > thr.uncal_head_pitch_down_deg * s_pitch`
- En `_check_raised_shoulders`, `not_looking_down` y `not_looking_up` usan `head_pitch_deg` en oblicua cuando está disponible.

### 2. Compensación de perspectiva en `head_tilt_deg` (oblicua)
Cuando `abs(metrics.yaw_asymmetry) > 0.35`, se añade al umbral efectivo de `head_tilt_deg` un margen `abs(pitch_deg_delta) * 0.28` (`pitch_deg_delta` respecto a calibración o a `5.5°` sin calibrar) para evitar falsos avisos de `"Cabeza inclinada lateralmente"` cuando solo se mira arriba o abajo.

### 3. Inclinación / acercamiento en bloque (`"Inclinado hacia la pantalla"`)
En modos `oblicua` y `frontal` calibrados, si `ref_head_scale > 0` y `metrics.head_scale_norm > 0`:
```python
(metrics.head_scale_norm - ref_head_scale) / ref_head_scale > thr.lean_closer_pct * s_lean
```

### 4. Escurrimiento en la silla (`"Espalda escurrida en la silla"`)
En modos `oblicua` y `frontal` calibrados, si `ear_y_norm` y `shoulder_y_norm` están disponibles en calibración y medición:
```python
min(metrics.ear_y_norm - calibration.ear_y_norm,
    metrics.shoulder_y_norm - calibration.shoulder_y_norm) > thr.chair_slouch_drop * s_slouch
```

### 5. Evaluación combinada multipunto
En modos `oblicua` y `frontal` calibrados, cuando ninguna regla individual cruza el `100%` (`len(issues) == 0`), se recogen los ratios normalizados (`valor / umbral`) de factores ortogonales independientes:
- Cabeza adelantada
- Flexión o extensión cervical (solo el mayor de ambos)
- Protracción de hombros
- Caída vertical de cuello/hombros (sin duplicar elevación vs caída)
- Cabeza inclinada lateralmente (ya compensada por perspectiva)
- Hombros desnivelados
- Inclinado hacia la pantalla
- Espalda escurrida en la silla

Con histéresis de salida `s_combo = HYSTERESIS_EXIT_FACTOR` si `len(active) >= 2` (en otro caso `1.0`), si hay al menos **2 factores distintos** con `ratio >= 0.68 * s_combo` y `top1 + top2 >= 1.48 * s_combo`, se emiten las etiquetas concretas de los 2 factores principales.

### 6. Auditoría de calibración (`audit_calibration`)
Si `cal.mode == "oblicua" and cal.head_pitch_deg is not None`:
- `"Mirada algo baja al calibrar"` si `cal.head_pitch_deg > 18.0 or cal.head_pitch_ratio > 0.12`.
- `"Cabeza algo levantada al calibrar"` si `cal.head_pitch_deg < -5.0`.
En otro caso: `cal.head_pitch_ratio > 0.12` / `cal.head_pitch_ratio < -0.025`.

## Voz (TTS), IA y documentación

- **`tts_engine.py`**:
  - `"Inclinado hacia la pantalla"`: `"Te estás inclinando hacia la pantalla, apóyate en el respaldo"`
  - `"Espalda escurrida en la silla"`: `"Te estás escurriendo en la silla, recoloca la espalda en el respaldo"`
- **`ai_reviewer.py`**: valorar también inclinación hacia la pantalla y escurrimiento en la silla.
- **`README.md`**: documentar las nuevas detecciones y la evaluación combinada multipunto.

## Criterios de aceptación

- **CA-1:** Flexión moderada (~12° en `media-alta`) dispara `"Cuello flexionado / mirando abajo"` usando `head_pitch_deg` en vista oblicua.
- **CA-2:** En la captura real mirando arriba en `media-alta` y `normal` se detecta `"Cuello extendido / mirando arriba"` sin falso positivo de `"Cabeza inclinada lateralmente"`.
- **CA-3:** Acercarse en bloque (~16%) dispara `"Inclinado hacia la pantalla"` con calibración nueva o heredada, sin falsos avisos al mover la silla lateralmente o reclinarse.
- **CA-4:** Escurrirse en la silla (`dy = +0.11`) dispara `"Espalda escurrida en la silla"` en `media-alta`, sin falsos avisos por ajustes pequeños (`dy = +0.05`) ni por sentarse más erguido (`dy = -0.08`).
- **CA-5:** Combos moderados multipunto (reposabrazos o slouch moderado) se detectan con las 2 etiquetas principales e histéresis de salida; un solo factor moderado aislado sigue siendo `is_good=True`.
- **CA-6:** Todos los campos de `SensitivityPreset` cumplen estrictamente `alta < media-alta < normal < baja`.
- **CA-7:** `format_spoken_message` devuelve las frases naturales para las 2 etiquetas nuevas.
- **CA-8:** Compatibilidad total con `calibracion.json` existente y toda la suite de tests en verde sin regresiones.
