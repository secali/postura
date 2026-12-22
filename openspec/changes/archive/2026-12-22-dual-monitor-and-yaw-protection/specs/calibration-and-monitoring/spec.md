## ADDED Requirements

### Requirement: Calibración dual para dos monitores

The system SHALL support an optional secondary calibration (`calibracion_m2.json`, excluded from Git) via `PostureMonitorState.start_calibration(..., slot=2)`, shortcut `2`, and the `Ajustes (A)` modal. On every frame, `select_calibration` SHALL choose the closest reference by `yaw_asymmetry` with hysteresis `MONITOR_SWITCH_HYSTERESIS = 0.12`, reset EMA smoothing and active issues on switches, maintain an independent `neutral_anchor` per monitor, and report `active_monitor` in `MonitorUpdate`.

#### Scenario: Cambio automático entre monitor 1 y monitor 2 con histéresis
- **WHEN** existen calibraciones para Monitor 1 (`oblicua`) y Monitor 2 (`frontal`) y el usuario alterna su mirada entre ambas pantallas
- **THEN** selecciona automáticamente el monitor correspondiente sin falsos positivos, mantiene histéresis `0.12` cerca del punto medio y detecta desvíos reales respecto a cada pantalla
