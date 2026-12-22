# Design: Ritmo de avisos configurable y escalado suave

## Fórmulas y temporización

- **Gracia ponderada por severidad** (`severity_weighted_grace=True`):
  `rate = min(1.6, max(0.65, 0.65 + (max(1.0, severity) - 1.0) * 1.1875))`
  Acumula `dt * rate`; con gracia `60 s`, un desvío leve (`1.0`) tarda ~92 s y uno marcado (`>=1.8`) ~37,5 s.
- **Cooldown global estricto + backoff progresivo**:
  El primer aviso del episodio siempre respeta `now - _last_alert_ts >= cooldown_seconds`, incluso tras una recuperación breve. Las repeticiones del mismo episodio aplican `min(cooldown_max_seconds, cooldown_seconds * 2**(count - 1))` (p. ej. `180 → 360 → 600 s`).
- **Primer aviso suave**:
  Con `soft_first_alert=True`, el primer aviso del episodio emite `alert_level = "suave"` (timbre + notificación, sin voz) y los siguientes `"completo"` (timbre + voz).
- **Márgenes configurables**:
  `shoulder_margin_scale` escala únicamente la caída porcentual de cuello en `_check_raised_shoulders` (`1.5×` en perfil `jornada`). `combined_enabled` y `combined_sum_threshold` (`1.65` en `jornada`) controlan `_apply_combined_issues`.

## Compatibilidad

`UserPreferences.from_dict` completa campos ausentes con el perfil `jornada`, rechaza booleanos en campos numéricos y garantiza `cooldown_max_seconds >= cooldown_seconds`.
