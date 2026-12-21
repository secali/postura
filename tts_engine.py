"""Motor de síntesis de voz local (Piper TTS) con caché WAV y fallback ligero."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional, Sequence

BASE_DIR = Path(__file__).resolve().parent
TTS_DIR = BASE_DIR / "tts"
PIPER_BIN = TTS_DIR / "piper" / "piper"
VOICE_MODEL = TTS_DIR / "es_ES-davefx-medium.onnx"
CACHE_DIR = TTS_DIR / "cache"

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


def _audio_player() -> Optional[str]:
    return shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")


def play_wav_blocking(wav_path: Path | str) -> bool:
    """Reproduce un archivo de audio (WAV/OGA) de forma síncrona."""
    player = _audio_player()
    if not player or not os.path.isfile(wav_path):
        return False
    try:
        subprocess.run(
            [player, str(wav_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=20,
        )
        return True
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
    if not (piper_bin.is_file() and model_path.is_file()):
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
                str(piper_bin),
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
    """Reproduce un mensaje con Piper TTS; si use_cache=False borra el WAV temporal al acabar."""
    if use_cache:
        wav_path = synthesize_to_wav(
            text,
            piper_bin=piper_bin,
            model_path=model_path,
            cache_dir=cache_dir,
        )
        if wav_path is not None and play_wav_blocking(wav_path):
            return True
    elif piper_bin.is_file() and model_path.is_file() and text.strip():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav = cache_dir / f".oneshot_{os.getpid()}_{threading.get_ident()}.wav"
        try:
            res = subprocess.run(
                [
                    str(piper_bin),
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
            )
            if res.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 1000:
                if play_wav_blocking(tmp_wav):
                    return True
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            tmp_wav.unlink(missing_ok=True)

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
    if not use_voice and not (use_sound and sound_file):
        return
    if not _AUDIO_LOCK.acquire(blocking=False):
        return

    spoken_text = format_spoken_message(issues) if use_voice else ""

    def _worker() -> None:
        try:
            if use_sound and sound_file:
                play_wav_blocking(sound_file)
            if use_voice and spoken_text:
                speak_blocking(spoken_text)
        finally:
            _AUDIO_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
