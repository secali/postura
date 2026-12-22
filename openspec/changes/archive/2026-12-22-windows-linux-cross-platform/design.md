# Design: Integración multiplataforma Linux y Windows

## Estrategia

- **Evaluación dinámica de plataforma**: comprobar `sys.platform == "win32"` dentro de las funciones (no congelado al importar) para permitir pruebas unitarias simulando Windows en Linux.
- **Seguridad en subprocesos Windows**: pasar siempre textos variables mediante variables de entorno (`POSTURA_TTS_TEXT`, `POSTURA_NOTIFY_TITLE`, `POSTURA_NOTIFY_BODY`), localizar `powershell.exe` con fallback a `%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe` y aplicar `CREATE_NO_WINDOW`.
- **Toast WinRT y fallback**: precargar explícitamente `ToastNotificationManager`, `ToastNotification` y `Windows.Data.Xml.Dom.XmlDocument` antes de crear el XML; en el `catch` (`NotifyIcon.ShowBalloonTip`) mantener 6 s antes de ocultar y liberar el icono.
- **Rutas Unicode y cámara**: `cv2.imencode`/`cv2.imdecode` para JPEG, `model_asset_buffer` para MediaPipe, y en Windows sondear índices `0..3` con `CAP_DSHOW` (hasta 3 lecturas por apertura) antes de recurrir a `CAP_MSMF`/`CAP_ANY`.
