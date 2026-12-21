# Monitor de Postura (cuello, cervical, cabeza y hombros)

Programa local y ligero que usa tu webcam, **MediaPipe Pose Landmarker (`full`)** con **Filtro 1€** antitemblor e integrador temporal con histéresis para detectar mala postura sostenida en tiempo real y avisarte con una notificación de escritorio y **voz local en español (Piper TTS neural)**.

Todo el procesamiento continuo ocurre en tu equipo; no se guarda ni se envía ninguna imagen durante la vigilancia normal. Solo si activas **Validar cal. con IA** o pulsas **Revisar con IA**, se envía una única captura puntual a Antigravity CLI (`agy`) y la foto temporal se borra inmediatamente.

## Ejecutar

```bash
cd /var/home/PC/Proyectos/postura
./ejecutar.sh
```

## Uso rápido

1. Siéntate cómodo y apoyado en el respaldo, con los brazos sobre teclado/ratón, hombros sueltos y mirando a tu monitor.
2. Pulsa **Calibrar (C)**: tras 2 s guardará tu referencia en `calibracion.json`, hará una comprobación rápida local y (si tienes marcada **Validar cal. con IA**) pedirá a `agy` una valoración fisioterapéutica de esa captura.
3. Si mantienes una mala postura sostenida durante más de **30 s** seguidos, recibirás una notificación (`notify-send`) y un aviso por voz natural (por ejemplo: *"Tienes los hombros adelantados, llévalos atrás."*). Los audios se cachean en `tts/cache/`.
4. Cada **30 min** sentado sin levantarte recibirás un recordatorio suave de **pausa activa** (se reinicia automáticamente si te levantas ~45 s; puedes activarlo/desactivarlo con la casilla **Pausa 30m**). Al minimizar la ventana, la vista previa se pausa sola para bajar el consumo al mínimo.
5. Cada vez que salta un aviso de mala postura, se guarda automáticamente una **captura anotada** en `capturas/` (hasta las 20 más recientes) y puedes verla en el panel lateral **Capturas de avisos** (`◀` / `▶`, **Ampliar**, **Limpiar**).
6. Usa **Revisar con IA** en cualquier momento para una valoración puntual, o **Probar aviso** para escuchar la voz.

## Atajos de teclado

- `C`: Calibrar postura erguida
- `P`: Pausar / Reanudar
- `Q` o `Esc`: Salir

## Opciones de línea de comandos

```bash
./ejecutar.sh --headless              # Ejecutar sin ventana (segundo plano)
./ejecutar.sh --camera 1              # Elegir una webcam concreta (/dev/video1)
./ejecutar.sh --sensitivity alta      # baja | normal | media-alta | alta
./ejecutar.sh --analysis-fps 2        # Análisis MediaPipe por segundo (defecto: 2 FPS; vista previa ~10 FPS, pausada al minimizar)
./ejecutar.sh --grace 30              # Segundos antes de avisar (defecto: 30)
./ejecutar.sh --cooldown 60           # Segundos entre avisos (defecto: 60)
./ejecutar.sh --break-minutes 30      # Recordatorio de pausa activa (0 desactiva; defecto: 30)
./ejecutar.sh --lite                  # Usar modelo lite en vez de full
./ejecutar.sh --ai-model gemini-4-hydrogen-low  # Modelo de agy para revisión IA
./ejecutar.sh --no-voice              # Desactivar voz Piper TTS
./ejecutar.sh --sound                 # Activar timbre antes de la voz
./ejecutar.sh --no-notify             # Sin notificación visual
```

## Qué detecta

- **Hombros tensos / subidos** (subida de uno o ambos hombros con acortamiento cuello–hombro; requiere calibrar con `C`)
- **Hombros adelantados / encorvados** (hombros hacia delante o cerrados respecto a tu referencia; requiere calibrar con `C`)
- **Cuello caído o hombros encogidos** (pérdida de altura orejas/nariz respecto a hombros)
- **Cabeza adelantada (cervical)** (en vista oblicua ~30° y frontal con calibración)
- **Cuello flexionado / mirando abajo**
- **Cuello extendido / mirando arriba** (extensión cervical sostenida por mirada o barbilla demasiado elevada)
- **Inclinado hacia la pantalla** (acercamiento sostenido en bloque hacia el monitor)
- **Espalda escurrida en la silla** (deslizamiento marcado hacia abajo en el asiento)
- **Evaluación combinada multipunto** (avisa cuando varios desvíos moderados se acumulan a la vez)
- **Cabeza inclinada lateralmente**
- **Hombros desnivelados**
- **Cabeza desplazada a un lado** (solo modo frontal)
- **Cuello adelantado en vista lateral** (ángulo oreja–hombro respecto a la vertical)

## Desarrollo guiado por especificaciones (OpenSpec)

Este repositorio usa **OpenSpec** (`schema: spec-driven`):

- [`openspec/config.yaml`](openspec/config.yaml): contexto del proyecto, restricciones ergonómicas y reglas por artefacto.
- [`openspec/specs/`](openspec/specs/): especificaciones vigentes (fuente de verdad): `posture-evaluation`, `calibration-and-monitoring` y `notifications-and-ai-review`.
- `openspec/changes/`: propuestas de cambio activas (cada cambio en su carpeta con `proposal.md`, `specs/`, `design.md` y `tasks.md`).
- [`openspec/changes/archive/`](openspec/changes/archive/): historial de cambios ya implementados y archivados.
