## MODIFIED Requirements

### Requirement: Detección de cabeza adelantada y hombros

The system SHALL accept an optional `shoulder_margin_scale` in `_check_raised_shoulders` and `evaluate_posture` (default `1.0` in `evaluate_posture`, `1.5` in `PostureMonitorState` / `jornada` profile) to tolerate minor clothing or movement variations without missing clear shoulder elevation.

#### Scenario: Margen configurable para hombros tensos
- **WHEN** se evalúa una subida leve (~8,6 %) con `shoulder_margin_scale = 1.5` frente a `1.0`
- **THEN** `1.0` emite `"Hombros tensos / subidos"` y `1.5` la ignora, mientras una subida clara (~18 %) sigue detectándose

### Requirement: Evaluación combinada multipunto

The system SHALL make multipoint combined evaluation configurable via `combined_enabled` and `combined_sum_threshold` (default `True` and `1.48` in `evaluate_posture`, `1.65` in `PostureMonitorState` / `jornada` profile).

#### Scenario: Ajuste del umbral combinado
- **WHEN** se evalúan dos desvíos moderados simultáneos con `combined_enabled = False` o `combined_sum_threshold = 1.80`
- **THEN** la postura permanece `is_good = True`
