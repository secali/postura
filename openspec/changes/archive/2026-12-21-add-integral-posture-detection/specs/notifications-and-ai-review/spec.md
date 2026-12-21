## MODIFIED Requirements

### Requirement: Mensajes de voz y prompt IA para detección integral

The system SHALL map `"Inclinado hacia la pantalla"` and `"Espalda escurrida en la silla"` in `SPOKEN_ISSUE_MAP` (`tts_engine.py`) and SHALL mention both factors in the `ai_reviewer.py` physiotherapy prompt.

#### Scenario: Frase de voz para nuevas etiquetas
- **WHEN** se llama a `format_spoken_message` con `"Inclinado hacia la pantalla"` o `"Espalda escurrida en la silla"`
- **THEN** devuelve la indicación breve en español priorizando apoyo en el respaldo sin rigidez
