## ADDED Requirements

### Requirement: Tolerancia a giro horizontal entre monitores

The system SHALL treat a frame as horizontally turned (`yaw_turned`) in calibrated `oblicua` and `frontal` modes when `|yaw_asymmetry - calibration.yaw_asymmetry| >= YAW_TURN_TOLERANCE` (`0.35`, skipping the delta on legacy oblique calibrations where `yaw_asymmetry == 0.0`) or when `metrics.mode != calibration.mode`, suppressing perspective-sensitive false positives while keeping `"Espalda escurrida en la silla"` and `"Hombros desnivelados"` active.

#### Scenario: Giro de cabeza hacia un monitor lateral sin falsos positivos
- **WHEN** el usuario está calibrado en vista `oblicua` y gira hacia vista `frontal` o supera `YAW_TURN_TOLERANCE` con la espalda erguida
- **THEN** no se emiten falsos positivos sensibles a perspectiva, mientras `"Espalda escurrida en la silla"` y `"Hombros desnivelados"` siguen activos
