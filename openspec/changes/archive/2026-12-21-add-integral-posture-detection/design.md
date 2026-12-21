# Design: Flexión angular, escala rígida y evaluación combinada

## Cambios principales

- **`head_scale_norm = rigid_head_scale / width`** con fallback `_ref_head_scale(cal)` a `shoulder_width_norm / sh_to_ear_nose_ratio` y guardia de giro horizontal `|Δyaw| < 0.24` para que un giro yaw puro no parezca acercamiento.
- **`chair_slouch_drop`**: detecta deslizamiento en bloque cuando `min(ear_y_norm - cal.ear_y_norm, shoulder_y_norm - cal.shoulder_y_norm)` supera el umbral.
- **Compensación de perspectiva en `head_tilt_deg`**: en oblicua con `|yaw_asymmetry| > 0.35`, añade `abs(pitch_deg_delta) * 0.28` al umbral efectivo de inclinación lateral.
- **`_apply_combined_issues`**: cuando `issues` está vacío, si ≥2 factores ortogonales alcanzan `>= 0.68 * s_combo` y `top1 + top2 >= 1.48 * s_combo` (histéresis `s_combo = 0.85` si `len(active) >= 2`), emite las 2 etiquetas principales.
