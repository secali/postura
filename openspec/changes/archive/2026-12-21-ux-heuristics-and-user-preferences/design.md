# Design: UX/UI accesible, cancelación de calibración y preferencias persistentes

- **Cancelación de calibración:** `PostureMonitorState.cancel_calibration()` limpia `_cal_active`, `_cal_end_ts` y `_cal_samples` sin tocar `self.calibration` ni `calibracion.json`.
- **Preferencias persistentes:** `UserPreferences.from_dict` valida tipos booleanos, verifica `sensitivity in PRESETS` y recorta `analysis_fps` finito al rango `[0.5, 15.0]`. `parse_args` registra los flags explícitos en `ns._cli_flags` para combinar `defaults -> configuracion.json -> CLI`.
- **Accesibilidad e inclusión:** paleta oscura de alto contraste (`#0d1117` / `#161b22` / `#30363d` / `#f0f6fc`), prefijos simbólicos (`✓`, `⚠`, `!`, `●`, `○`, `⏸`) para no depender solo del color y bordes de foco (`#58a6ff`) al navegar con `Tab`.
- **Revisión IA:** `DEFAULT_AI_MODEL` apunta a `gemini-helium-low` (confirmado en `agy models`).
- No modifica las fórmulas geométricas ni la histéresis postural ni `calibracion.json`.
