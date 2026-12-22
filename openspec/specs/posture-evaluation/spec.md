# Posture Evaluation

## Purpose

Definir la evaluación ergonómica pura en `posture_core.py` para el tren superior (cuello, cervical, cabeza y hombros) en modos de cámara `oblicua`, `frontal` y `lateral`, utilizando métricas normalizadas invariantes a la posición de la silla, presets de sensibilidad ordenados, compensación de perspectiva e histéresis de salida.

## Requirements

### Requirement: Modos de vista y métricas normalizadas

The system SHALL classify each valid pose frame into `frontal`, `oblicua` (`|yaw_asymmetry| >= OBLIQUE_YAW_THRESHOLD = 0.18`), or `lateral` mode, and SHALL compute normalized geometric metrics independent of chair position. In `oblicua` mode with both ears visible, the cervical pivot SHALL anchor 70% to the near visible ear and 30% to the occluded far ear, while `head_pitch_deg` SHALL be computed solely from the near visible ear (`atan2(nose_y - near_ear_y, max(10.0, abs(nose_x - near_ear_x)))`). The system SHALL also compute rigid skull scale `head_scale_norm = rigid_head_scale / width`.

#### Scenario: Cámara oblicua con oreja lejana ocluida
- **WHEN** `extract_metrics` procesa una postura con `|yaw_asymmetry| >= 0.18` y ambas orejas visibles
- **THEN** clasifica `mode = "oblicua"`, calcula `cervical_y` con ponderación 70/30 y calcula `head_pitch_deg` únicamente respecto a la oreja cercana visible

#### Scenario: Modo frontal o lateral
- **WHEN** ambos hombros están visibles con `|yaw_asymmetry| < 0.18` o solo un par (oreja, hombro) es visible
- **THEN** clasifica `mode = "frontal"` o `mode = "lateral"` (`cva_offset_deg`) respectivamente

### Requirement: Presets de sensibilidad ordenados

The system SHALL define four `SensitivityPreset` profiles (`alta`, `media-alta`, `normal`, `baja`) where every numeric threshold field strictly satisfies `alta < media-alta < normal < baja`.

| Campo | `alta` | `media-alta` | `normal` | `baja` |
| --- | ---: | ---: | ---: | ---: |
| `shoulder_tilt_deg` (°) | `4.5` | `5.5` | `6.5` | `9.0` |
| `head_tilt_deg` (°) | `6.0` | `7.2` | `8.5` | `11.5` |
| `neck_forward_deg` (°) | `5.0` | `5.8` | `6.8` | `9.5` |
| `head_pitch_up_delta` | `0.036` | `0.044` | `0.052` | `0.072` |
| `uncal_head_pitch_up` | `0.014` | `0.018` | `0.022` | `0.036` |
| `head_pitch_up_deg` (°) | `7.0` | `8.5` | `10.0` | `13.5` |
| `uncal_head_pitch_up_deg` (°) | `4.0` | `5.0` | `6.0` | `9.0` |
| `head_pitch_down_deg` (°) | `9.0` | `10.5` | `12.5` | `16.5` |
| `uncal_head_pitch_down_deg` (°) | `16.0` | `18.5` | `21.0` | `27.0` |
| `lean_closer_pct` | `0.11` | `0.13` | `0.16` | `0.21` |
| `chair_slouch_drop` | `0.085` | `0.100` | `0.120` | `0.155` |

#### Scenario: Verificación de orden estricto entre presets
- **WHEN** se comparan todos los campos de `PRESETS`
- **THEN** cada valor cumple `PRESETS["alta"] < PRESETS["media-alta"] < PRESETS["normal"] < PRESETS["baja"]`

### Requirement: Detección de extensión y flexión cervical

The system SHALL detect sustained upward head extension (`"Cuello extendido / mirando arriba"`) and downward cervical flexion (`"Cuello flexionado / mirando abajo"`) in both `oblicua` and `frontal` modes (calibrated and uncalibrated) with exit hysteresis factor `HYSTERESIS_EXIT_FACTOR = 0.85`. In `oblicua` mode, when `calibration.head_pitch_deg` is available, the system SHALL evaluate pitch deltas in degrees using `head_pitch_deg` and fall back to `head_pitch_ratio` only for legacy calibrations where `head_pitch_deg is None`. When `|yaw_asymmetry| > 0.35`, the system SHALL add perspective compensation `abs(pitch_deg_delta) * 0.28` to the effective `head_tilt_deg` threshold to prevent false head-tilt alerts caused by vertical pitch.

#### Scenario: Extensión cervical real en vista oblicua
- **WHEN** la cabeza está visiblemente levantada (`pitch_deg = -7.4°`) frente a calibración neutra (`+3.8°` / `head_pitch_ratio = +0.038`) en `media-alta` o `normal`
- **THEN** el evaluador emite `"Cuello extendido / mirando arriba"` sin emitir falsamente `"Cabeza inclinada lateralmente"` ni `"Hombros tensos / subidos"`

#### Scenario: Flexión cervical angular moderada en vista oblicua
- **WHEN** el usuario flexiona la cabeza ~12° hacia abajo respecto a su calibración en modo `media-alta`
- **THEN** el evaluador emite `"Cuello flexionado / mirando abajo"` usando `head_pitch_deg`

#### Scenario: Histéresis de salida en pitch
- **WHEN** el cambio de pitch está entre `0.85 * umbral` y `umbral`
- **THEN** no activa el aviso desde estado limpio, pero lo mantiene si ya estaba en `active_issues`

### Requirement: Detección de cabeza adelantada y hombros

The system SHALL detect forward head (`"Cabeza adelantada (cervical)"` / `"Cabeza adelantada hacia la pantalla"` / `"Cuello adelantado (vista lateral)"`), raised shoulders (`"Hombros tensos / subidos"`), protracted/rounded shoulders (`"Hombros adelantados / encorvados"`), and vertical neck/torso drop (`"Cuello caído o hombros encogidos"`). In `_check_raised_shoulders`, the system SHALL enforce a bilateral `level_head` check (using `head_pitch_deg` in `oblicua` when available), accept an optional `shoulder_margin_scale` (default `1.0` in `evaluate_posture`, `1.5` in `PostureMonitorState` / `jornada` profile) to tolerate minor clothing/movement variations, and SHALL distinguish healthy chair reclining, pure horizontal yaw turns, and thoracic slump from shoulder faults.

#### Scenario: Reclinación sana o giro horizontal de cabeza
- **WHEN** el usuario se reclina hacia el respaldo o gira la cabeza horizontalmente (yaw) en vista oblicua
- **THEN** el evaluador no dispara falsos avisos de `"Hombros adelantados / encorvados"` ni `"Cabeza adelantada (cervical)"`

#### Scenario: Hundimiento torácico vs hombros tensos
- **WHEN** cabeza y orejas bajan respecto al ancla neutra con hombros inmóviles
- **THEN** el evaluador emite `"Cuello caído o hombros encogidos"` y no `"Hombros tensos / subidos"`

### Requirement: Detección de inclinación hacia la pantalla y escurrimiento en la silla

The system SHALL detect sustained forward leaning as a block (`"Inclinado hacia la pantalla"`) in calibrated `oblicua` and `frontal` modes when `head_scale_norm` increases over the reference scale by more than `lean_closer_pct` (falling back to `shoulder_width_norm / sh_to_ear_nose_ratio` for legacy calibrations) and `|yaw_asymmetry - calibration.yaw_asymmetry| < 0.24`. The system SHALL also detect chair slouching (`"Espalda escurrida en la silla"`) when both `ear_y_norm` and `shoulder_y_norm` drop simultaneously by more than `chair_slouch_drop`.

#### Scenario: Acercarse en bloque a la pantalla
- **WHEN** el usuario se acerca ~16% en bloque hacia la webcam sin girar la cabeza
- **THEN** el evaluador emite `"Inclinado hacia la pantalla"` tanto con calibración nueva como con calibración heredada

#### Scenario: Escurrirse en la silla vs ajustes pequeños
- **WHEN** cabeza y hombros caen juntos `dy = +0.11` respecto a calibración en `media-alta`
- **THEN** el evaluador emite `"Espalda escurrida en la silla"`, mientras un ajuste `dy = +0.05` o sentarse más erguido (`dy = -0.08`) permanece `is_good = True`

### Requirement: Evaluación combinada multipunto

The system SHALL evaluate orthogonal normalized posture ratios (`value / threshold`) in calibrated `oblicua` and `frontal` modes when no single rule crosses `100%` and `combined_enabled` is `True`. If at least two distinct orthogonal factors meet `ratio >= 0.68 * s_combo` and the sum of the top two satisfies `top1 + top2 >= combined_sum_threshold * s_combo` (with `combined_sum_threshold` defaulting to `1.48` in `evaluate_posture` and `1.65` in `PostureMonitorState` / `jornada` profile, and `s_combo = 0.85` if `len(active) >= 2`, else `1.0`), the system SHALL emit the top two issue labels. Opposing or same-axis metrics (flexion vs extension; raised vs dropped) MUST NOT be counted as two separate factors.

#### Scenario: Dos desvíos moderados simultáneos (reposabrazos o slouch multipunto)
- **WHEN** hombro caído ~4.8° y cabeza ladeada ~6.2° ocurren juntos en modo `media-alta`
- **THEN** el evaluador marca `is_good = False` y devuelve `"Hombros desnivelados"` y `"Cabeza inclinada lateralmente"`

#### Scenario: Un único desvío moderado aislado
- **WHEN** únicamente el hombro cae ~4.8° y el resto de métricas están en rango neutro
- **THEN** el evaluador mantiene `is_good = True` para evitar alertas innecesarias

### Requirement: Puntuación de severidad normalizada

The system SHALL return a non-negative `severity` ratio (`value / threshold`, rounded to 4 decimals) on every `PostureEvaluation` across `oblicua`, `frontal`, and `lateral` modes (calibrated and uncalibrated) so downstream monitoring can rank frames objectively by deviation magnitude.

#### Scenario: Escalado monotónico de severidad
- **WHEN** se evalúan una postura neutra, un desvío leve de hombros y un desvío más marcado en modo frontal calibrado
- **THEN** `severity` es `< 0.1` en postura neutra, `> 1.0` en desvío leve y estrictamente mayor en el desvío marcado

### Requirement: Tolerancia a giro horizontal entre monitores

The system SHALL treat a frame as horizontally turned (`yaw_turned`) in calibrated `oblicua` and `frontal` modes when `|yaw_asymmetry - calibration.yaw_asymmetry| >= YAW_TURN_TOLERANCE` (`0.35`, skipping the yaw delta check on legacy oblique calibrations where `yaw_asymmetry == 0.0`) or when `metrics.mode != calibration.mode`. While `yaw_turned` is active, perspective-sensitive rules (forward head, upward extension, head tilt, lateral head shift, raised shoulders, forward lean, and protracted shoulders) MUST be suppressed, downward flexion SHALL be evaluated using `head_pitch_ratio` with a `1.25×` margin, and vertical torso-drop rules SHALL be suppressed when projected shoulder width also changes by more than `8%`. Posture-invariant checks (`"Espalda escurrida en la silla"` and `"Hombros desnivelados"`) SHALL remain active.

#### Scenario: Giro de cabeza hacia un monitor lateral sin falsos positivos
- **WHEN** el usuario está calibrado en vista `oblicua` y gira hacia vista `frontal` o supera `YAW_TURN_TOLERANCE` con la espalda erguida
- **THEN** no se emiten falsos positivos de cabeza adelantada, extensión, inclinación lateral ni hombros tensos, mientras `"Espalda escurrida en la silla"` y `"Hombros desnivelados"` siguen activos
