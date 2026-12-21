# Proposal: Detección de extensión cervical / mirando arriba

## Motivación

Mantener la cabeza levantada (extensión cervical sostenida / barbilla elevada) sobrecarga la musculatura suboccipital y las facetas cervicales posteriores, no corrige la rectificación cervical y aumenta la fatiga y sequedad ocular. Anteriormente el sistema solo evaluaba el lado positivo de `head_pitch_ratio` (mirando abajo).

Además, en pruebas reales con cámara oblicua (~30°) mirando visiblemente hacia arriba se comprobó que `cervical_y` mezclaba un 30% de la oreja lejana ocluida (estimada ~13 px más alta), amortiguando la señal casi a la mitad.

## Alcance

- `posture_core.py`: `head_pitch_deg` con oreja cercana visible en oblicua, umbrales `head_pitch_up_delta`, `uncal_head_pitch_up`, `head_pitch_up_deg` y `uncal_head_pitch_up_deg`, `level_head` bilateral y auditoría de calibración.
- `tts_engine.py`: frase de voz ergonómica para `"Cuello extendido / mirando arriba"`.
- `postura.py`: resumen de métricas con `inclinacion_mirada` y `pitch_cabeza`.
- `ai_reviewer.py`: inclusión de extensión cervical en el prompt fisioterapéutico.
- `test_posture.py`: pruebas en oblicua/frontal, histéresis, auditoría, TTS y geometría real.

## Compatibilidad

`CalibrationData.head_pitch_deg` se define como `Optional[float] = None`; los `calibracion.json` existentes siguen funcionando mediante fallback a `head_pitch_ratio`.
