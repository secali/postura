# Design: Extensión cervical con pitch de oreja cercana

## Geometría

En vista `oblicua` con ambas orejas visibles, `head_pitch_deg` se calcula solo con la oreja cercana visible para eliminar el ruido de oclusión de la oreja lejana y la dependencia de `shoulder_width`:

```python
head_pitch_deg = math.degrees(
    math.atan2(nose[1] - near_ear[1], max(10.0, abs(nose[0] - near_ear[0])))
)
```

En modo `frontal` o sin ambas orejas se usa `rigid_head_scale` como denominador horizontal.

## Umbrales

- `head_pitch_up_deg`: `7.0° / 8.5° / 10.0° / 13.5°` (`alta / media-alta / normal / baja`)
- `uncal_head_pitch_up_deg`: `4.0° / 5.0° / 6.0° / 9.0°`
- `head_pitch_up_delta` (frontal y fallback heredado): `0.036 / 0.044 / 0.052 / 0.072`
- `uncal_head_pitch_up` (frontal sin calibrar): `0.014 / 0.018 / 0.022 / 0.036`

## Histéresis y prevención de falsos positivos

- Se aplica `HYSTERESIS_EXIT_FACTOR = 0.85` mediante `hscale("Cuello extendido / mirando arriba")`.
- En `_check_raised_shoulders`, `level_head` pasa a ser bilateral para que levantar la cabeza no dispare falsamente `"Hombros tensos / subidos"`.
