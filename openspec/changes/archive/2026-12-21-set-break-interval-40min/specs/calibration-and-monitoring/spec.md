## MODIFIED Requirements

### Requirement: Recordatorio de pausa activa

The system SHALL emit `should_break_remind = True` when continuous seated time reaches `break_interval_seconds` (default `2400.0` s = 40 min) and SHALL reset the seated timer only after an absence of at least `break_reset_absence_seconds` (default `45.0` s).

#### Scenario: Intervalo por defecto de 40 minutos
- **WHEN** se instancia `PostureMonitorState()` sin indicar `break_interval_seconds`
- **THEN** `break_interval_seconds` vale `2400.0` segundos (40 minutos)
