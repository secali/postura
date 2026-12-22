"""Revisión puntual de postura y calibración con Antigravity CLI (`agy`)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from captures import write_jpeg

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_AI_MODEL = "gemini-helium-low"

REVIEW_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "calidad": {
                "type": "string",
                "enum": ["buena", "mejorable", "incorrecta"],
            },
            "resumen": {"type": "string"},
            "consejos": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["calidad", "resumen", "consejos"],
    },
    ensure_ascii=False,
)

_REVIEW_LOCK = threading.Lock()


@dataclass
class AIReviewResult:
    """Resultado estructurado de la evaluación de postura con IA."""

    ok: bool
    calidad: str  # "buena", "mejorable", "incorrecta", "error"
    resumen: str
    consejos: list[str] = field(default_factory=list)
    error: str = ""


def find_agy_bin() -> Optional[str]:
    found = shutil.which("agy")
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / ("agy.exe" if sys.platform == "win32" else "agy"),
    ]
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "npm" / "agy.cmd")
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            candidates.append(Path(local_appdata) / "Programs" / "agy" / "agy.exe")
    for candidate in candidates:
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return str(candidate)
    return None


def parse_agy_json(stdout: str) -> AIReviewResult:
    """Parsea la salida JSON de `agy -p --output-format json --json-schema`."""
    payload = None
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                payload = json.loads(s)
                break
            except json.JSONDecodeError:
                continue

    if payload is None:
        start = stdout.find("{")
        end = stdout.rfind("}")
        if start != -1 and end > start:
            try:
                payload = json.loads(stdout[start : end + 1])
            except json.JSONDecodeError:
                payload = None

    if not isinstance(payload, dict):
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="No se pudo interpretar la respuesta de Antigravity CLI.",
            error=stdout.strip()[:240],
        )

    if payload.get("status") not in (None, "SUCCESS"):
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="La revisión con IA no se completó correctamente.",
            error=str(payload.get("error") or payload.get("status")),
        )

    structured = payload.get("structured_output")
    if not isinstance(structured, dict):
        raw_resp = payload.get("response")
        if isinstance(raw_resp, str):
            try:
                structured = json.loads(raw_resp.strip())
            except json.JSONDecodeError:
                structured = None

    if not isinstance(structured, dict):
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="Antigravity CLI no devolvió datos estructurados.",
            error=str(payload.get("response", ""))[:240],
        )

    calidad = str(structured.get("calidad", "mejorable")).strip().lower()
    if calidad not in ("buena", "mejorable", "incorrecta"):
        calidad = "mejorable"
    resumen = str(structured.get("resumen", "")).strip()
    raw_consejos = structured.get("consejos")
    consejos = (
        [str(c).strip() for c in raw_consejos if str(c).strip()][:3]
        if isinstance(raw_consejos, list)
        else []
    )
    if not resumen:
        resumen = "Evaluación completada."

    return AIReviewResult(
        ok=True,
        calidad=calidad,
        resumen=resumen,
        consejos=consejos,
    )


def review_posture_image(
    image_path: Path | str,
    metrics_summary: str = "",
    mode: str = "oblicua",
    is_calibration: bool = True,
    model: str = DEFAULT_AI_MODEL,
    timeout_s: int = 45,
) -> AIReviewResult:
    """Evalúa una captura limpia usando `agy -p` como fisioterapeuta de teletrabajo."""
    agy_bin = find_agy_bin()
    if not agy_bin:
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="No se encontró el comando 'agy' en el sistema.",
            error="agy no encontrado",
        )

    img = Path(image_path).resolve()
    if not img.is_file():
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="No hay imagen disponible para analizar.",
            error=f"No existe {img}",
        )

    contexto = (
        "esta captura corresponde a la POSTURA DE CALIBRACIÓN (referencia base)"
        if is_calibration
        else "esta captura corresponde a una revisión puntual de postura trabajando"
    )
    metrics_block = f" Métricas locales medidas ({mode}): {metrics_summary}." if metrics_summary else ""
    prompt = (
        f"Eres un fisioterapeuta experto en salud musculoesquelética y teletrabajo basado en evidencia. "
        f"Usa read_file para ver la imagen {img}. "
        f"Ten en cuenta que {contexto} y que la cámara puede estar colocada de forma oblicua (~30°), "
        f"así que no confundas el ángulo de cámara con cabeza ladeada.{metrics_block} "
        f"Valora cuello/cervical (cabeza adelantada, flexión excesiva hacia abajo o extensión/cabeza demasiado levantada hacia arriba), hombros (tensión/elevación o "
        f"protracción/redondeo hacia delante), inclinación hacia la pantalla, escurrimiento en la silla y naturalidad: el usuario tiene cierto grado de rectificación "
        f"cervical, así que NO recomiendes retracciones forzadas de barbilla ni postura militar rígida; "
        f"prioriza mirada horizontal cómoda, ausencia de flexión cervical sostenida, hombros sueltos, "
        f"apoyo en respaldo y pausas breves de movilidad. "
        f"Responde en español siguiendo el esquema JSON: 'resumen' debe ser breve y natural (1-2 frases, "
        f"apto para leerse en voz alta) y 'consejos' 1 a 2 indicaciones concretas y prácticas."
    )

    cmd = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--disable-slash-commands",
        "--output-format",
        "json",
        "--json-schema",
        REVIEW_SCHEMA,
        "--print-timeout",
        f"{int(timeout_s)}s",
        "--add-dir",
        str(img.parent),
    ]

    sub_kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            sub_kwargs["creationflags"] = flags

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(img.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout_s + 10,
            **sub_kwargs,
        )
    except subprocess.TimeoutExpired:
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="La revisión con IA agotó el tiempo de espera.",
            error="timeout",
        )
    except OSError as exc:
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="Error al ejecutar Antigravity CLI.",
            error=str(exc),
        )

    if proc.returncode != 0 and not proc.stdout.strip():
        return AIReviewResult(
            ok=False,
            calidad="error",
            resumen="Antigravity CLI devolvió un error.",
            error=(proc.stderr or f"exit {proc.returncode}").strip()[:240],
        )

    return parse_agy_json(proc.stdout)


def review_frame_async(
    frame_bgr: np.ndarray,
    metrics_summary: str,
    mode: str,
    callback: Callable[[AIReviewResult], None],
    is_calibration: bool = True,
    model: str = DEFAULT_AI_MODEL,
) -> bool:
    """Guarda temporalmente un fotograma limpio, lo analiza con `agy` y borra la foto al terminar."""
    if not _REVIEW_LOCK.acquire(blocking=False):
        return False

    frame_copy = frame_bgr.copy()

    def _worker() -> None:
        tmp_img = BASE_DIR / f".tmp_ai_review_{os.getpid()}.jpg"
        try:
            ok = write_jpeg(tmp_img, frame_copy, quality=88)
            if not ok:
                result = AIReviewResult(
                    ok=False,
                    calidad="error",
                    resumen="No se pudo preparar la imagen temporal.",
                    error="write_jpeg failed",
                )
            else:
                result = review_posture_image(
                    tmp_img,
                    metrics_summary=metrics_summary,
                    mode=mode,
                    is_calibration=is_calibration,
                    model=model,
                )
        finally:
            try:
                tmp_img.unlink(missing_ok=True)
            except OSError:
                pass
            _REVIEW_LOCK.release()

        callback(result)

    threading.Thread(target=_worker, daemon=True).start()
    return True
