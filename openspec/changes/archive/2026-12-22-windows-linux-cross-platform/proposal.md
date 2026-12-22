# Proposal: Compatibilidad nativa Linux y Windows

## Motivación

Permitir ejecutar el Monitor de Postura de forma nativa, ligera y sin dependencias extra de sistema tanto en Linux como en Windows 10/11 (notificaciones, timbre, voz TTS en español, apertura rápida de webcam, rutas Unicode y lanzador sin consola).

## Alcance

- `tts_engine.py`: añadir `find_windows_powershell()`, `find_system_chime()`, `resolve_piper_bin()`, `play_chime_blocking()`, soporte `winsound` (con fallback `MessageBeep`), fallback de voz española SAPI (`System.Speech`) con `POSTURA_TTS_TEXT` y `CREATE_NO_WINDOW`, y borrado seguro de temporales.
- `captures.py`: añadir helpers `write_jpeg` y `read_image_bgr` en memoria (`cv2.imencode`/`cv2.imdecode`) para rutas con tildes/Unicode.
- `ai_reviewer.py`: rutas de `agy` en Windows, `encoding="utf-8", errors="replace"`, `CREATE_NO_WINDOW`, `write_jpeg` y borrado seguro de temporales.
- `postura.py`: `UI_FONT` nativo (`Segoe UI`/`Sans`), notificación Toast WinRT precargando `XmlDocument` y `ToastNotification` (con fallback `NotifyIcon` de 6 s), sondeo de webcam `CAP_DSHOW`→`CAP_MSMF`/`CAP_ANY` con 3 lecturas iniciales, `BaseOptions(model_asset_buffer=...)` y `read_image_bgr`.
- `ejecutar.bat` y `requirements.txt`: lanzador Windows (`pythonw.exe` en GUI, `python.exe` en `--headless`/`--help`) y archivo de dependencias.
- `test_posture.py`, `README.md` y `openspec/specs/`: test multiplataforma con mocks y documentación Linux/Windows.

## Compatibilidad

El comportamiento en Linux permanece intacto.
