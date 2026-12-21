# Proposal: Mejoras UX/UI (11 heurísticas), modelo gemini-helium-low y persistencia de preferencias

## Motivación

Mejorar la claridad, accesibilidad y control de la interfaz Tkinter aplicando las 11 heurísticas de usabilidad (10 de Nielsen + accesibilidad/diseño inclusivo), recordar automáticamente las opciones elegidas por el usuario entre reinicios y cambiar el modelo por defecto de validación IA a `gemini-helium-low` (más adecuado a las preferencias del usuario).

## Alcance

- `ai_reviewer.py`: cambiar `DEFAULT_AI_MODEL` a `"gemini-helium-low"`.
- `posture_core.py`: añadir `cancel_calibration()` en `PostureMonitorState` y `UserPreferences` para persistencia saneada en `configuracion.json`.
- `postura.py`: rediseño UX/UI según las 11 heurísticas (barra de progreso, badge de tiempo sentado, símbolos + contraste WCAG AA, foco visible, tooltips, confirmación al limpiar capturas, `Esc` contextual, modal único de zoom con `←/→`, ayuda integrada `?`, deshabilitar botón IA sin imagen) y carga/guardado automático de `configuracion.json` respetando flags CLI explícitos.
- `.gitignore`: excluir `configuracion.json`.
- `README.md`: actualizar ejemplo `--ai-model` y lista de atajos.
- `test_posture.py`: tests para `cancel_calibration()` y `UserPreferences`.
- `openspec/specs/`: actualizar especificaciones vigentes.

## Compatibilidad

`calibracion.json` existentes siguen siendo 100 % compatibles. Los flags explícitos de CLI (`--sensitivity`, `--analysis-fps`, `--voice`, `--no-voice`, `--sound`, `--no-sound`, `--break-minutes`) prevalecen sobre `configuracion.json`.
