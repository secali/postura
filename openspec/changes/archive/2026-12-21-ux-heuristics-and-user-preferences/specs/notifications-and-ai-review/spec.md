## MODIFIED Requirements

### Requirement: Revisión fisioterapéutica puntual con Antigravity CLI

The system SHALL use `DEFAULT_AI_MODEL = "gemini-helium-low"` as the default model for on-demand reviews via `agy` (overridable with `--ai-model`).

#### Scenario: Modelo por defecto configurado
- **WHEN** se consulta `DEFAULT_AI_MODEL` en `ai_reviewer.py`
- **THEN** su valor es `"gemini-helium-low"`
