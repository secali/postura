## ADDED Requirements

### Requirement: Cancelación segura de calibración en curso

The system SHALL expose `PostureMonitorState.cancel_calibration()` preserving the previous `CalibrationData` reference without overwriting `calibracion.json`.

#### Scenario: Cancelación durante la captura
- **WHEN** se llama a `cancel_calibration()` con una calibración activa y referencia previa
- **THEN** `is_calibrating` es `False` y `calibration` permanece intacta

### Requirement: Persistencia de preferencias de usuario

The system SHALL persist GUI preferences locally in `configuracion.json` via `UserPreferences`, sanitizing corrupt or out-of-range values, and SHALL let explicit CLI flags override saved preferences.

#### Scenario: Prioridad de flags explícitos en CLI
- **WHEN** `parse_args` recibe `["--sensitivity=alta", "--no-voice"]`
- **THEN** `_cli_flags` incluye `"--sensitivity"` y `"--no-voice"` sin incluir `"--sound"`

### Requirement: Interfaz gráfica accesible basada en las 11 heurísticas

The Tkinter GUI SHALL provide status progress bar, seated-time badge, non-color symbol prefixes with WCAG AA contrast and focus rings, contextual `Esc`, clear-captures confirmation, disabled AI button without frame, tooltips, shortcut legend, click-to-zoom modal with arrow navigation, and quick-help modal (`?`).

#### Scenario: Escape con prioridad contextual
- **WHEN** el usuario pulsa `Esc` con un modal abierto o durante una calibración activa
- **THEN** cierra el modal o cancela la calibración en vez de salir de la aplicación
