# Proposal: Detección postural integral, flexión angular y evaluación combinada

## Motivación

La simulación de posturas reales en modo `media-alta` (~30° oblicua, `~6.5 px/cm` en `640×480`) reveló 5 huecos:

1. `Cuello flexionado / mirando abajo` aún usaba `head_pitch_ratio` (saltaba hacia ~14°).
2. `shoulder_tilt_deg` (`7.0°` ≈ 5 cm) y `head_tilt_deg` (`8.75°`) eran permisivos; además el cabeceo vertical en oblicua proyectaba inclinación lateral aparente.
3. Acercarse en bloque hacia la pantalla era un punto ciego en vista oblicua.
4. Escurrirse hacia abajo en la silla era un punto ciego.
5. Las malas posturas combinadas moderadas devolvían falsamente `POSTURA OK`.

## Alcance

- `posture_core.py`: `head_scale_norm`, flexión angular con `head_pitch_deg`, compensación de perspectiva en `head_tilt_deg`, `"Inclinado hacia la pantalla"`, `"Espalda escurrida en la silla"`, `_apply_combined_issues` y umbrales afinados.
- `tts_engine.py`: frases de voz para las 2 nuevas etiquetas.
- `ai_reviewer.py` y `README.md`: actualización de prompt y documentación.
- `test_posture.py`: pruebas de flexión angular, perspectiva, acercamiento, escurrimiento y combos moderados.
