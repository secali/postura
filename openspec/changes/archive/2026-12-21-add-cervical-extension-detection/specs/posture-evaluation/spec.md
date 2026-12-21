## ADDED Requirements

### Requirement: Detección de extensión cervical / mirando arriba

The system SHALL detect sustained upward head extension (`"Cuello extendido / mirando arriba"`) in both `oblicua` and `frontal` modes (calibrated and uncalibrated) using near-ear `head_pitch_deg` in `oblicua` mode (with `head_pitch_ratio` fallback when `calibration.head_pitch_deg is None`) and applying exit hysteresis `0.85`.

#### Scenario: Captura real mirando arriba en vista oblicua
- **WHEN** el usuario mantiene `pitch_deg = -7.4°` respecto a una calibración neutra en sensibilidad `media-alta` o `normal`
- **THEN** el sistema emite `"Cuello extendido / mirando arriba"` y no emite `"Hombros tensos / subidos"`
