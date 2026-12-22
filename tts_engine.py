"""Motor de síntesis de voz local (Piper TTS) con caché WAV y fallback ligero."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

BASE_DIR = Path(__file__).resolve().parent
TTS_DIR = BASE_DIR / "tts"
PIPER_BIN = TTS_DIR / "piper" / ("piper.exe" if sys.platform == "win32" else "piper")
VOICE_MODEL = TTS_DIR / "es_ES-davefx-medium.onnx"
CACHE_DIR = TTS_DIR / "cache"

LINUX_SOUND_CANDIDATES = (
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
    "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
    "/usr/share/sounds/freedesktop/stereo/complete.oga",
)
WINDOWS_SOUND_NAMES = (
    "Windows Notify System Generic.wav",
    "Windows Notify.wav",
    "chimes.wav",
    "notify.wav",
)

SPOKEN_ISSUE_MAP: dict[str, str] = {
    "Hombros tensos / subidos": "Tienes los hombros tensos o subidos, relájalos",
    "Hombros adelantados / encorvados": "Tienes los hombros adelantados, llévalos atrás",
    "Cabeza adelantada (cervical)": "Tienes la cabeza adelantada",
    "Cabeza adelantada hacia la pantalla": "Tienes la cabeza adelantada hacia la pantalla",
    "Cuello flexionado / mirando abajo": "Estás mirando hacia abajo, levanta el cuello",
    "Cuello extendido / mirando arriba": "Tienes la cabeza muy levantada, baja ligeramente la mirada",
    "Inclinado hacia la pantalla": "Te estás inclinando hacia la pantalla, apóyate en el respaldo",
    "Espalda escurrida en la silla": "Te estás escurriendo en la silla, recoloca la espalda en el respaldo",
    "Cuello caído o hombros encogidos": "Tienes la espalda o el cuello hundidos, enderézate",
    "Cabeza inclinada lateralmente": "Tienes la cabeza inclinada hacia un lado",
    "Hombros desnivelados": "Tienes los hombros desnivelados",
    "Cabeza desplazada a un lado": "Tienes la cabeza desplazada hacia un lado",
    "Cuello adelantado (vista lateral)": "Tienes el cuello adelantado",
    "Pausa activa": "Llevas un rato en la misma postura. Mueve los hombros y estira un poco",
}

_AUDIO_LOCK = threading.Lock()


def format_spoken_message(issues: Sequence[str], max_issues: int = 2) -> str:
    """Convierte la lista de problemas en una frase breve y natural para TTS."""
    phrases: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        cleaned = issue.strip()
        if not cleaned:
            continue
        phrase = SPOKEN_ISSUE_MAP.get(cleaned, cleaned)
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
        if len(phrases) >= max_issues:
            break
    if not phrases:
        return "Revisa tu postura."
    return ". ".join(phrases) + "."


def _subprocess_kwargs() -> dict[str, object]:
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags} if flags else {}
    return {}


def resolve_piper_bin(piper_bin: Optional[Path] = None) -> Optional[Path]:
    """Localiza el ejecutable de Piper en Linux o Windows (local o en PATH)."""
    target = PIPER_BIN if piper_bin is None else Path(piper_bin)
    if target.is_file():
        return target
    if sys.platform == "win32" and not target.suffix:
        exe = target.with_suffix(".exe")
        if exe.is_file():
            return exe
    if piper_bin is None or target == PIPER_BIN:
        found = shutil.which("piper")
        if found:
            return Path(found)
    return None


def find_system_chime() -> Optional[str]:
    """Devuelve la ruta al sonido de aviso nativo del sistema operativo si existe."""
    if sys.platform == "win32":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        media_dir = sys_root / "Media"
        for name in WINDOWS_SOUND_NAMES:
            candidate = media_dir / name
            if candidate.is_file():
                return str(candidate)
        return None
    return next((p for p in LINUX_SOUND_CANDIDATES if os.path.isfile(p)), None)


def _audio_player() -> Optional[str]:
    return shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")


def play_wav_blocking(wav_path: Path | str) -> bool:
    """Reproduce un archivo de audio (WAV/OGA) de forma síncrona."""
    path_str = str(wav_path)
    if not os.path.isfile(path_str):
        return False
    if sys.platform == "win32":
        try:
            import winsound  # type: ignore[import-not-found]

            winsound.PlaySound(path_str, winsound.SND_FILENAME)
            return True
        except Exception:
            return False
    player = _audio_player()
    if not player:
        return False
    try:
        subprocess.run(
            [player, path_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=20,
            **_subprocess_kwargs(),
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def play_chime_blocking(sound_file: Optional[str] = None) -> bool:
    """Reproduce el timbre del sistema (archivo o fallback MessageBeep en Windows)."""
    if sound_file and os.path.isfile(sound_file):
        if sys.platform != "win32" or sound_file.lower().endswith(".wav"):
            if play_wav_blocking(sound_file):
                return True
    if sys.platform == "win32":
        try:
            import winsound  # type: ignore[import-not-found]

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
            return True
        except Exception:
            return False
    return False


def find_windows_powershell() -> Optional[str]:
    """Localiza powershell.exe en PATH o en su ruta estándar de %SystemRoot%."""
    found = shutil.which("powershell")
    if found:
        return found
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    candidate = sys_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if candidate.is_file():
        return str(candidate)
    return None


def _speak_windows_sapi(text: str) -> bool:
    """Fallback nativo en Windows usando SAPI (System.Speech) sin dependencias extra."""
    ps = find_windows_powershell()
    if not ps:
        return False
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$v = $s.GetInstalledVoices() | Where-Object { "
        "$_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'es' "
        "} | Select-Object -First 1; "
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
        "$s.Speak($env:POSTURA_TTS_TEXT)"
    )
    env = dict(os.environ)
    env["POSTURA_TTS_TEXT"] = text
    try:
        res = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=20,
            **_subprocess_kwargs(),
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def synthesize_to_wav(
    text: str,
    piper_bin: Path = PIPER_BIN,
    model_path: Path = VOICE_MODEL,
    cache_dir: Path = CACHE_DIR,
) -> Optional[Path]:
    """Sintetiza texto en español con Piper y reutiliza el WAV cacheado."""
    cleaned = text.strip()
    if not cleaned:
        return None
    resolved_piper = resolve_piper_bin(piper_bin)
    if not (resolved_piper is not None and model_path.is_file()):
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{model_path.name}:{cleaned}".encode("utf-8")).hexdigest()[:16]
    wav_path = cache_dir / f"{digest}.wav"
    if wav_path.is_file() and wav_path.stat().st_size > 1000:
        return wav_path

    tmp_path = cache_dir / f"{digest}.{os.getpid()}.tmp.wav"
    try:
        res = subprocess.run(
            [
                str(resolved_piper),
                "--model",
                str(model_path),
                "--output_file",
                str(tmp_path),
            ],
            input=cleaned.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=15,
            **_subprocess_kwargs(),
        )
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 1000:
            tmp_path.unlink(missing_ok=True)
            return None
        tmp_path.replace(wav_path)
        return wav_path
    except (OSError, subprocess.SubprocessError):
        tmp_path.unlink(missing_ok=True)
        return None


def speak_blocking(
    text: str,
    piper_bin: Path = PIPER_BIN,
    model_path: Path = VOICE_MODEL,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
) -> bool:
    """Reproduce un mensaje con Piper TTS (o voz nativa del sistema como fallback)."""
    resolved_piper = resolve_piper_bin(piper_bin)
    if use_cache:
        wav_path = synthesize_to_wav(
            text,
            piper_bin=resolved_piper or piper_bin,
            model_path=model_path,
            cache_dir=cache_dir,
        )
        if wav_path is not None and play_wav_blocking(wav_path):
            return True
    elif resolved_piper is not None and model_path.is_file() and text.strip():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav = cache_dir / f".oneshot_{os.getpid()}_{threading.get_ident()}.wav"
        try:
            res = subprocess.run(
                [
                    str(resolved_piper),
                    "--model",
                    str(model_path),
                    "--output_file",
                    str(tmp_wav),
                ],
                input=text.strip().encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=15,
                **_subprocess_kwargs(),
            )
            if res.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 1000:
                if play_wav_blocking(tmp_wav):
                    return True
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            try:
                tmp_wav.unlink(missing_ok=True)
            except OSError:
                pass

    if sys.platform == "win32":
        return _speak_windows_sapi(text)

    if shutil.which("spd-say"):
        cmd = ["spd-say", "-w", "-l", "es", text]
    elif shutil.which("espeak-ng"):
        cmd = ["espeak-ng", "-v", "es", text]
    else:
        return False
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=15,
            **_subprocess_kwargs(),
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def speak_text_async(text: str, use_cache: bool = False) -> None:
    """Lee una frase puntual en segundo plano sin llenar la caché de WAVs."""
    cleaned = text.strip()
    if not cleaned:
        return
    if not _AUDIO_LOCK.acquire(blocking=False):
        return

    def _worker() -> None:
        try:
            speak_blocking(cleaned, use_cache=use_cache)
        finally:
            _AUDIO_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()


def play_alert_audio_async(
    issues: Sequence[str],
    use_voice: bool = True,
    use_sound: bool = False,
    sound_file: Optional[str] = None,
) -> None:
    """Lanza timbre y/o voz en un hilo en segundo plano sin solapar avisos."""
    can_chime = use_sound and (bool(sound_file) or sys.platform == "win32")
    if not use_voice and not can_chime:
        return
    if not _AUDIO_LOCK.acquire(blocking=False):
        return

    spoken_text = format_spoken_message(issues) if use_voice else ""

    def _worker() -> None:
        try:
            if can_chime:
                play_chime_blocking(sound_file)
            if use_voice and spoken_text:
                speak_blocking(spoken_text)
        finally:
            _AUDIO_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
