## MODIFIED Requirements

### Requirement: Historial circular de capturas anotadas y peor fotograma

The system SHALL retain only the single highest-severity raw frame `(not is_good, severity)` during each bad-posture episode in `WorstFrameTracker` and save that frame (with matching landmarks and evaluation) when `should_alert` triggers, clearing the buffer afterwards.

#### Scenario: Selección del peor fotograma ante recuperación por retraso EMA
- **WHEN** se observa un fotograma con `is_good = False, severity = 1.85` seguido de un fotograma de recuperación con `is_good = True, severity = 0.45`
- **THEN** `pop_best` devuelve el fotograma de `severity = 1.85` y limpia el estado para la siguiente ventana de alerta
