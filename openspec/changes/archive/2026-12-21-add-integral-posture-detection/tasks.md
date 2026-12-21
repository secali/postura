# Tasks

- [x] Añadir `head_scale_norm`, `head_pitch_down_deg`, `uncal_head_pitch_down_deg`, `lean_closer_pct` y `chair_slouch_drop` en `posture_core.py`.
- [x] Usar `head_pitch_deg` para flexión cervical en vista oblicua y añadir compensación de perspectiva en `head_tilt_deg`.
- [x] Implementar `"Inclinado hacia la pantalla"` (con guardia de yaw), `"Espalda escurrida en la silla"` y `_apply_combined_issues`.
- [x] Actualizar `tts_engine.py`, `ai_reviewer.py` y `README.md`.
- [x] Actualizar y añadir pruebas en `test_posture.py`.
- [x] Ejecutar `.venv/bin/python -m unittest discover -v` (33/33 OK).
- [x] Verificar simulación en `media-alta` y captura real mirando arriba.
