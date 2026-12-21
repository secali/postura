## ADDED Requirements

### Requirement: Puntuación de severidad normalizada

The system SHALL return a non-negative `severity` ratio (`value / threshold`, rounded to 4 decimals) on every `PostureEvaluation` across `oblicua`, `frontal`, and `lateral` modes (calibrated and uncalibrated).

#### Scenario: Escalado monotónico de severidad
- **WHEN** se evalúan una postura neutra, un desvío leve de hombros y un desvío más marcado en modo frontal calibrado
- **THEN** `severity` es `< 0.1` en postura neutra, `> 1.0` en desvío leve y estrictamente mayor en el desvío marcado
