## MODIFIED Requirements

### Requirement: Integrador con fuga, histéresis y tiempos de alerta

The system SHALL accumulate bad posture time in `PostureMonitorState` with configurable defaults tuned for multi-hour sessions (`grace_seconds = 60.0`, `recovery_seconds = 6.0`, `cooldown_seconds = 180.0`, `cooldown_max_seconds = 600.0`, `backoff_enabled = True`, `severity_weighted_grace = True`, `soft_first_alert = True`), enforce global cooldown even after brief recovery, apply exponential backoff (`×2` capped at `cooldown_max_seconds`) within the same episode, and emit `alert_level = "suave"` (chime + notification, no voice) on the first alert of an episode when `soft_first_alert` is enabled.

#### Scenario: Cooldown global y backoff exponencial en el mismo episodio
- **WHEN** el usuario mantiene mala postura tras un aviso con `cooldown_seconds = 180.0` y `cooldown_max_seconds = 600.0`
- **THEN** el segundo aviso exige 180 s, el tercero 360 s y los siguientes se limitan a 600 s, sin saltarse los 180 s globales tras una recuperación breve

#### Scenario: Primer aviso solo con timbre y escalado
- **WHEN** `soft_first_alert` está activo y salta el primer aviso seguido de una persistencia
- **THEN** el primer aviso emite `alert_level = "suave"` (timbre + notificación, sin voz) y el segundo `alert_level = "completo"` (timbre + voz)

### Requirement: Persistencia de preferencias de usuario

The system SHALL persist alerting preferences (`grace_seconds`, `cooldown_seconds`, `recovery_seconds`, `backoff_enabled`, `cooldown_max_seconds`, `severity_weighted_grace`, `soft_first_alert`, `shoulder_margin_scale`, `combined_enabled`, `combined_sum_threshold`, `break_minutes`) in `configuracion.json`, rejecting booleans in numeric fields and exposing them in the `Ajustes (A)` modal with quick profiles (`frecuente`, `jornada`, `relajado`).

#### Scenario: Saneamiento y compatibilidad con preferencias previas
- **WHEN** se carga un `configuracion.json` legado sin los nuevos campos o con booleanos en campos numéricos
- **THEN** los campos ausentes o inválidos toman los valores por defecto seguros del perfil `jornada`
