"""Gestión local de capturas de pantalla (fotogramas anotados) al saltar avisos de postura."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from posture_core import PostureEvaluation

BASE_DIR = Path(__file__).resolve().parent
CAPTURES_DIR = BASE_DIR / "capturas"
HISTORY_FILENAME = "historial.json"
MAX_CAPTURES = 20


@dataclass
class CaptureEntry:
    """Registro de una captura guardada al saltar un aviso de mala postura."""

    filename: str
    timestamp: str
    issues: list[str] = field(default_factory=list)


def _history_path(captures_dir: Path) -> Path:
    return captures_dir / HISTORY_FILENAME


def _write_history(captures_dir: Path, entries: Sequence[CaptureEntry]) -> None:
    captures_dir.mkdir(parents=True, exist_ok=True)
    _history_path(captures_dir).write_text(
        json.dumps([asdict(e) for e in entries], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_capture_history(captures_dir: Path = CAPTURES_DIR) -> list[CaptureEntry]:
    """Carga el historial de capturas (más recientes primero) omitiendo archivos ausentes."""
    hp = _history_path(captures_dir)
    if not hp.is_file():
        return []
    try:
        raw = json.loads(hp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []

    entries: list[CaptureEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename", "")).strip()
        if not filename or "/" in filename or "\\" in filename:
            continue
        if not (captures_dir / filename).is_file():
            continue
        ts = str(item.get("timestamp", "")).strip()
        raw_issues = item.get("issues")
        issues = (
            [str(x).strip() for x in raw_issues if str(x).strip()]
            if isinstance(raw_issues, list)
            else []
        )
        entries.append(CaptureEntry(filename=filename, timestamp=ts, issues=issues))
    return entries


def write_jpeg(path: Path | str, frame_bgr: np.ndarray, quality: int = 88) -> bool:
    """Guarda una imagen JPEG soportando rutas con tildes/Unicode en Windows y Linux."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    target = Path(path)
    try:
        target.write_bytes(buf.tobytes())
        return True
    except OSError:
        target.unlink(missing_ok=True)
        return False


def read_image_bgr(path: Path | str) -> Optional[np.ndarray]:
    """Lee una imagen BGR soportando rutas con tildes/Unicode en Windows y Linux."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_alert_capture(
    frame_bgr: np.ndarray,
    issues: Sequence[str],
    captures_dir: Path = CAPTURES_DIR,
    max_captures: int = MAX_CAPTURES,
) -> Optional[CaptureEntry]:
    """Guarda el fotograma anotado como JPEG y recorta el historial a `max_captures`."""
    captures_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    base_name = now.strftime("alerta_%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{base_name}.jpg"
    counter = 1
    while (captures_dir / filename).exists():
        filename = f"{base_name}_{counter}.jpg"
        counter += 1

    target = captures_dir / filename
    if not write_jpeg(target, frame_bgr, quality=88):
        target.unlink(missing_ok=True)
        return None

    entry = CaptureEntry(
        filename=filename,
        timestamp=now.strftime("%Y-%m-%d %H:%M:%S"),
        issues=[str(x).strip() for x in issues if str(x).strip()],
    )
    entries = load_capture_history(captures_dir)
    entries.insert(0, entry)

    limit = max(1, int(max_captures))
    kept = entries[:limit]
    evicted = entries[limit:]
    for old in evicted:
        (captures_dir / old.filename).unlink(missing_ok=True)

    _write_history(captures_dir, kept)
    return entry


@dataclass
class WorstFrame:
    """Fotograma con mayor desvío postural observado durante un episodio."""

    frame_bgr: np.ndarray
    landmarks: Optional[list[object]]
    evaluation: PostureEvaluation
    severity: float
    is_bad_raw: bool


class WorstFrameTracker:
    """Mantiene en memoria únicamente el peor fotograma del episodio actual."""

    def __init__(self) -> None:
        self._best: Optional[WorstFrame] = None

    def clear(self) -> None:
        self._best = None

    def observe(
        self,
        frame_bgr: np.ndarray,
        landmarks: Optional[Sequence[object]],
        evaluation: PostureEvaluation,
    ) -> None:
        is_bad_raw = not evaluation.is_good
        candidate_key = (is_bad_raw, float(evaluation.severity))
        if self._best is not None:
            best_key = (self._best.is_bad_raw, self._best.severity)
            if candidate_key <= best_key:
                return
        self._best = WorstFrame(
            frame_bgr=frame_bgr.copy(),
            landmarks=list(landmarks) if landmarks is not None else None,
            evaluation=evaluation,
            severity=float(evaluation.severity),
            is_bad_raw=is_bad_raw,
        )

    def pop_best(
        self,
        fallback_frame: np.ndarray,
        fallback_landmarks: Optional[Sequence[object]],
        fallback_eval: PostureEvaluation,
    ) -> tuple[np.ndarray, Optional[Sequence[object]], PostureEvaluation]:
        best = self._best
        self._best = None
        if best is not None and best.is_bad_raw:
            return (best.frame_bgr, best.landmarks, best.evaluation)
        return (fallback_frame, fallback_landmarks, fallback_eval)


def clear_captures(captures_dir: Path = CAPTURES_DIR) -> None:
    """Elimina todas las capturas guardadas y vacía el historial."""
    if captures_dir.is_dir():
        for entry in load_capture_history(captures_dir):
            (captures_dir / entry.filename).unlink(missing_ok=True)
        for leftover in captures_dir.glob("alerta_*.jpg"):
            leftover.unlink(missing_ok=True)
    _write_history(captures_dir, [])
