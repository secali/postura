## ADDED Requirements

### Requirement: Detección de inclinación hacia la pantalla y escurrimiento en la silla

The system SHALL detect leaning forward as a block (`"Inclinado hacia la pantalla"`) via `head_scale_norm` (with yaw guard `|Δyaw| < 0.24` and legacy fallback) and chair slouching (`"Espalda escurrida en la silla"`) via simultaneous vertical drop of ears and shoulders.

#### Scenario: Acercamiento en bloque y escurrimiento en silla
- **WHEN** el usuario se acerca ~16% hacia la pantalla o cae `dy = +0.11` en cabeza y hombros
- **THEN** el evaluador emite `"Inclinado hacia la pantalla"` o `"Espalda escurrida en la silla"` respectivamente

### Requirement: Evaluación combinada multipunto

The system SHALL emit the top two orthogonal issue labels when no single rule crosses `100%` but at least two orthogonal factors reach `>= 0.68 * s_combo` and `top1 + top2 >= 1.48 * s_combo`.

#### Scenario: Mala postura combinada moderada
- **WHEN** un hombro cae ~4.8° y la cabeza se ladea ~6.2° en modo `media-alta`
- **THEN** el evaluador devuelve `"Hombros desnivelados"` y `"Cabeza inclinada lateralmente"`

## MODIFIED Requirements

### Requirement: Flexión cervical angular y compensación de perspectiva en vista oblicua

The system SHALL evaluate downward flexion in `oblicua` mode using `head_pitch_deg` when available and SHALL compensate `head_tilt_deg` threshold by `abs(pitch_deg_delta) * 0.28` when `|yaw_asymmetry| > 0.35`.

#### Scenario: Flexión moderada sin falso aviso de inclinación lateral
- **WHEN** el usuario flexiona la cabeza ~12° hacia abajo en vista oblicua (`media-alta`)
- **THEN** emite `"Cuello flexionado / mirando abajo"` sin falso aviso de `"Cabeza inclinada lateralmente"`
