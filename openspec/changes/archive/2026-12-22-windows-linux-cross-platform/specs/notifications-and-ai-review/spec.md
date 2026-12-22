## ADDED Requirements

### Requirement: Compatibilidad multiplataforma Linux y Windows

The system SHALL run natively on both Linux and Windows without extra third-party dependencies for OS integration: using `CAP_V4L2` on Linux and `CAP_DSHOW`/`CAP_MSMF`/`CAP_ANY` fallback with sequential index probing on Windows; `notify-send` on Linux and PowerShell Toast (with `NotifyIcon` fallback) on Windows; `pw-play`/`paplay`/`aplay` on Linux and `winsound` (with `MessageBeep` fallback) on Windows; Piper TTS with fallback to `spd-say`/`espeak-ng` on Linux and PowerShell SAPI on Windows; and Unicode-safe image/model loading (`cv2.imencode`/`cv2.imdecode` and `model_asset_buffer`).

#### Scenario: E/S de imágenes y fallback de audio/notificaciones en Windows
- **WHEN** el sistema se ejecuta con `sys.platform == "win32"` y guarda/lee capturas en rutas Unicode, reproduce timbre/voz sin Piper o envía una notificación
- **THEN** codifica/decodifica JPEG en memoria, usa `winsound` (con fallback `MessageBeep`), invoca PowerShell con `CREATE_NO_WINDOW` y variables de entorno, precarga `Windows.Data.Xml.Dom.XmlDocument` en el Toast y sondea índices de webcam con `CAP_DSHOW` primero
