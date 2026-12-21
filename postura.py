#!/usr/bin/env python3
"""Monitor local de postura de cuello, cervical, cabeza y hombros mediante webcam."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from ai_reviewer import DEFAULT_AI_MODEL, AIReviewResult, review_frame_async
from captures import (
    CAPTURES_DIR,
    CaptureEntry,
    WorstFrameTracker,
    clear_captures,
    load_capture_history,
    save_alert_capture,
)
from posture_core import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_SHOULDER,
    NOSE,
    OBLIQUE_YAW_THRESHOLD,
    PRESETS,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_SHOULDER,
    CalibrationData,
    LandmarkSmoother,
    PostureEvaluation,
    PostureMetrics,
    PostureMonitorState,
    audit_calibration,
    evaluate_posture,
    extract_metrics,
)
from tts_engine import play_alert_audio_async, speak_text_async

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_VARIANTS: dict[str, tuple[Path, str]] = {
    "full": (
        MODEL_DIR / "pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    ),
    "lite": (
        MODEL_DIR / "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
}
MODEL_PATH, MODEL_URL = MODEL_VARIANTS["full"]
CALIBRATION_PATH = BASE_DIR / "calibracion.json"

SOUND_CANDIDATES = (
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
    "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
    "/usr/share/sounds/freedesktop/stereo/complete.oga",
)

PREVIEW_WIDTH = 480
PREVIEW_HEIGHT = 360
PREVIEW_INTERVAL_MS = 100  # ~10 FPS fluidos en previsualización (menor consumo de CPU)
DEFAULT_ANALYSIS_FPS = 2.0  # 2 análisis de MediaPipe por segundo en vigilancia normal
ANALYSIS_FPS_CHOICES = ("1", "2", "4")


def resolve_model(variant: str = "full") -> tuple[Path, str]:
    return MODEL_VARIANTS.get(variant, MODEL_VARIANTS["full"])


def ensure_model(model_path: Path = MODEL_PATH, model_url: Optional[str] = None) -> Path:
    """Descarga el modelo PoseLandmarker indicado si no existe todavía."""
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path
    url = model_url
    if url is None:
        for candidate_path, candidate_url in MODEL_VARIANTS.values():
            if candidate_path.name == model_path.name:
                url = candidate_url
                break
        else:
            url = MODEL_URL
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando modelo MediaPipe en {model_path}...")
    tmp_path = model_path.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(model_path)
    print("Modelo descargado correctamente.")
    return model_path


def ppm_from_rgb(rgb: np.ndarray) -> bytes:
    """Codifica un array RGB uint8 (H, W, 3) como PPM binario P6 para tk.PhotoImage."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Se esperaba un array RGB con forma (H, W, 3).")
    if rgb.dtype != np.uint8:
        rgb = np.asarray(rgb, dtype=np.uint8)
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    header = f"P6 {w} {h} 255\n".encode("ascii")
    return header + rgb.tobytes()


def list_video_devices() -> list[tuple[int, str]]:
    """Lista los dispositivos /dev/videoN disponibles con su nombre."""
    devices: list[tuple[int, str]] = []
    v4l_dir = Path("/sys/class/video4linux")
    if v4l_dir.is_dir():
        for entry in sorted(v4l_dir.iterdir()):
            if not entry.name.startswith("video"):
                continue
            suffix = entry.name[len("video") :]
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            name_file = entry / "name"
            name = name_file.read_text(encoding="utf-8", errors="replace").strip() if name_file.is_file() else entry.name
            devices.append((idx, name))
    return devices


def is_virtual_camera_name(name: str) -> bool:
    low = name.lower()
    return "virtual" in low or "obs" in low or "loopback" in low


def has_physical_camera() -> bool:
    return any(not is_virtual_camera_name(name) for _, name in list_video_devices())


def pick_default_camera() -> int:
    """Elige automáticamente una webcam real si hay varias; si no, usa índice 0."""
    devices = list_video_devices()
    if not devices:
        return 0
    real = [idx for idx, name in devices if not is_virtual_camera_name(name)]
    return real[0] if real else devices[0][0]


def _open_v4l2_index(idx: int) -> Optional[cv2.VideoCapture]:
    """Abre un nodo V4L2 sin fallback a FFMPEG y verifica que entregue fotogramas reales."""
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        cap.release()
        return None
    return cap


def read_camera_frame(
    cap: cv2.VideoCapture, drain_stale: bool = False
) -> tuple[bool, Optional[np.ndarray]]:
    """Lee un fotograma; si el muestreo es lento (1-2 FPS sin vídeo), descarta 1 buffer viejo."""
    if drain_stale:
        cap.grab()
    ok, frame = cap.read()
    if not ok or frame is None:
        return False, None
    return True, frame


def open_camera(camera_index: Optional[int]) -> tuple[Optional[cv2.VideoCapture], int, str]:
    """Intenta abrir la webcam indicada o autodetectada (priorizando webcams físicas y nodos válidos)."""
    devices = list_video_devices()
    dev_map = dict(devices)

    if camera_index is not None:
        name = dev_map.get(camera_index, f"Cámara {camera_index}")
        cap = _open_v4l2_index(camera_index)
        return cap, camera_index, name

    if not devices:
        cap = _open_v4l2_index(0)
        return cap, 0, "Cámara 0"

    ordered = [d for d in devices if not is_virtual_camera_name(d[1])] + [
        d for d in devices if is_virtual_camera_name(d[1])
    ]
    for idx, name in ordered:
        cap = _open_v4l2_index(idx)
        if cap is not None:
            return cap, idx, name

    first_idx, first_name = ordered[0]
    return None, first_idx, first_name


def send_alert(
    issues: Sequence[str],
    use_notify: bool = True,
    use_sound: bool = False,
    use_voice: bool = True,
) -> None:
    """Envía aviso de escritorio, timbre y/o voz neural sin bloquear el bucle principal."""
    text = " • ".join(issues) if issues else "Corrige tu postura de cuello, cabeza y hombros."

    if use_notify and shutil.which("notify-send"):
        try:
            subprocess.Popen(
                [
                    "notify-send",
                    "-a",
                    "Monitor de Postura",
                    "-u",
                    "normal",
                    "-i",
                    "dialog-warning",
                    "-h",
                    "string:x-canonical-private-synchronous:postura",
                    "Revisa tu postura",
                    text,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass

    sound_file = next((p for p in SOUND_CANDIDATES if os.path.isfile(p)), None)
    play_alert_audio_async(
        issues,
        use_voice=use_voice,
        use_sound=use_sound,
        sound_file=sound_file,
    )


class PostureDetector:
    """Envoltorio de MediaPipe PoseLandmarker con One Euro Filter sobre los puntos 2D."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        ensure_model(model_path)
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._smoother = LandmarkSmoother()
        self._last_ts = 0

    def detect(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> Optional[list]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t_sec = time.monotonic() if now is None else float(now)
        ts = max(int(t_sec * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.pose_landmarks:
            self._smoother.reset()
            return None
        return self._smoother.smooth(result.pose_landmarks[0], t_sec)

    def close(self) -> None:
        self._landmarker.close()


def _status_bgr(status: str) -> tuple[int, int, int]:
    if status == "ok":
        return (92, 200, 80)  # verde
    if status == "advertencia":
        return (60, 185, 245)  # ámbar
    if status == "alerta":
        return (75, 75, 235)  # rojo
    if status == "calibrando":
        return (235, 175, 65)  # azul claro
    return (160, 160, 160)  # gris


def draw_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[object]],
    evaluation: Optional[PostureEvaluation],
    status: str,
    calibration: Optional[CalibrationData] = None,
) -> np.ndarray:
    """Dibuja líneas de referencia de hombros, cuello y cabeza sobre el fotograma."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    color = _status_bgr(status)

    if landmarks and len(landmarks) > RIGHT_SHOULDER:
        def pt(idx: int) -> tuple[int, int]:
            lm = landmarks[idx]
            return (int(lm.x * w), int(lm.y * h))

        def vis(idx: int) -> bool:
            v = getattr(landmarks[idx], "visibility", None)
            return True if v is None else float(v) >= 0.45

        if vis(LEFT_SHOULDER) and vis(RIGHT_SHOULDER):
            ls = pt(LEFT_SHOULDER)
            rs = pt(RIGHT_SHOULDER)
            cv2.line(canvas, ls, rs, color, 2, cv2.LINE_AA)
            mid_sh = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
            cv2.circle(canvas, ls, 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, rs, 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, mid_sh, 4, (255, 255, 255), -1, cv2.LINE_AA)

            if vis(LEFT_EAR) and vis(RIGHT_EAR):
                lear, rear = pt(LEFT_EAR), pt(RIGHT_EAR)
                ear_l, ear_r = (lear, rear) if lear[0] <= rear[0] else (rear, lear)
                raw_mid_x = (lear[0] + rear[0]) / 2.0
                span_x = max(10.0, float(abs(lear[0] - rear[0])))
                if vis(NOSE):
                    yaw = (pt(NOSE)[0] - raw_mid_x) / span_x
                else:
                    yaw = 0.0
                if abs(yaw) >= OBLIQUE_YAW_THRESHOLD:
                    near_e, far_e = (ear_r, ear_l) if yaw < 0 else (ear_l, ear_r)
                    mid_head = (
                        int(0.70 * near_e[0] + 0.30 * far_e[0]),
                        int(0.70 * near_e[1] + 0.30 * far_e[1]),
                    )
                else:
                    mid_head = ((lear[0] + rear[0]) // 2, (lear[1] + rear[1]) // 2)
                ref_top_y = max(0, mid_head[1] - 12)
                cv2.line(canvas, mid_sh, (mid_sh[0], ref_top_y), (110, 115, 125), 1, cv2.LINE_AA)
                cv2.line(canvas, lear, rear, color, 2, cv2.LINE_AA)
                cv2.line(canvas, mid_sh, mid_head, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, lear, 4, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, rear, 4, color, -1, cv2.LINE_AA)
            elif vis(NOSE):
                nose_p = pt(NOSE)
                ref_top_y = max(0, nose_p[1] - 12)
                cv2.line(canvas, mid_sh, (mid_sh[0], ref_top_y), (110, 115, 125), 1, cv2.LINE_AA)
                cv2.line(canvas, mid_sh, nose_p, color, 2, cv2.LINE_AA)

        if vis(LEFT_EYE) and vis(RIGHT_EYE):
            le, re = pt(LEFT_EYE), pt(RIGHT_EYE)
            cv2.line(canvas, le, re, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, le, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, re, 3, color, -1, cv2.LINE_AA)

        if vis(NOSE):
            cv2.circle(canvas, pt(NOSE), 4, (255, 255, 255), -1, cv2.LINE_AA)

        # Si es vista lateral, conectar oreja y hombro visibles
        if not (vis(LEFT_SHOULDER) and vis(RIGHT_SHOULDER)):
            for ear_i, sh_i in ((LEFT_EAR, LEFT_SHOULDER), (RIGHT_EAR, RIGHT_SHOULDER)):
                if vis(ear_i) and vis(sh_i):
                    ep, sp = pt(ear_i), pt(sh_i)
                    cv2.line(canvas, sp, ep, color, 3, cv2.LINE_AA)
                    cv2.circle(canvas, sp, 5, color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, ep, 5, color, -1, cv2.LINE_AA)
                    break

    badge_labels = {
        "ok": "POSTURA OK",
        "advertencia": "ATENCION",
        "alerta": "REVISA POSTURA",
        "sin_persona": "SIN PERSONA",
        "calibrando": "CALIBRANDO...",
    }
    label = badge_labels.get(status, status.upper())
    cv2.rectangle(canvas, (8, 8), (195, 36), (20, 22, 26), -1)
    cv2.rectangle(canvas, (8, 8), (195, 36), color, 1)
    cv2.putText(
        canvas,
        label,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )

    if evaluation and evaluation.summary:
        parts = [f"{k}: {v}" for k, v in list(evaluation.summary.items())[:3]]
        metric_text = " | ".join(parts)
        cv2.rectangle(canvas, (8, h - 30), (w - 8, h - 6), (20, 22, 26), -1)
        cv2.putText(
            canvas,
            metric_text,
            (14, h - 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 230, 235),
            1,
            cv2.LINE_AA,
        )

    return canvas


def _track_worst_frame(
    tracker: WorstFrameTracker,
    monitor: PostureMonitorState,
    upd: object,
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[object]],
    metrics: Optional[PostureMetrics],
) -> None:
    """Actualiza el peor fotograma del episodio o limpia el búfer tras recuperarse."""
    status = getattr(upd, "status", "")
    bad_elapsed = float(getattr(upd, "bad_elapsed", 0.0))
    evaluation = getattr(upd, "evaluation", None)
    if status in ("advertencia", "alerta") and metrics is not None:
        raw_eval = evaluate_posture(
            metrics,
            calibration=monitor.calibration,
            sensitivity=monitor.sensitivity,
            active_issues=evaluation.issues if evaluation is not None else None,
            neutral_anchor=monitor.neutral_anchor,
        )
        tracker.observe(frame_bgr, landmarks, raw_eval)
    elif status == "ok" and bad_elapsed == 0.0:
        tracker.clear()


def run_headless(args: argparse.Namespace) -> int:
    """Modo sin ventana gráfica: muestra estado en consola y envía avisos nativos."""
    calibration = CalibrationData.load(CALIBRATION_PATH)
    monitor = PostureMonitorState(
        grace_seconds=args.grace,
        cooldown_seconds=args.cooldown,
        sensitivity=args.sensitivity,
        calibration=calibration,
        break_interval_seconds=max(0.0, args.break_minutes * 60.0),
    )
    model_variant = "lite" if args.lite else args.model_variant
    sel_model_path, sel_model_url = resolve_model(model_variant)
    ensure_model(sel_model_path, sel_model_url)
    detector = PostureDetector(sel_model_path)
    worst_tracker = WorstFrameTracker()
    cap: Optional[cv2.VideoCapture] = None
    cam_idx = -1
    cam_name = ""
    last_print = 0.0
    next_retry = 0.0
    next_phys_check = 0.0

    analysis_fps = min(15.0, max(0.5, float(args.analysis_fps)))
    analysis_interval = 1.0 / analysis_fps

    print(
        f"Monitor de postura iniciado en modo sin ventana (--headless, análisis a {analysis_fps:g} FPS). "
        "Pulsa Ctrl+C para salir."
    )
    if calibration:
        print(f"Calibración cargada ({calibration.mode}) desde {CALIBRATION_PATH}.")
    else:
        print("Sin calibración previa: usando valores ergonómicos por defecto.")

    try:
        while True:
            now = time.monotonic()
            if (
                cap is not None
                and args.camera is None
                and is_virtual_camera_name(cam_name)
                and now >= next_phys_check
            ):
                next_phys_check = now + 4.0
                if has_physical_camera():
                    print("Detectada webcam física: cambiando automáticamente...")
                    cap.release()
                    cap = None

            if cap is None:
                if now < next_retry:
                    time.sleep(0.25)
                    continue
                cap, cam_idx, cam_name = open_camera(args.camera)
                if cap is None:
                    print(f"No se pudo abrir la cámara {cam_idx} ({cam_name}). Reintentando en 3 s...")
                    next_retry = now + 3.0
                    continue
                print(f"Usando cámara {cam_idx}: {cam_name}")

            ok, frame = read_camera_frame(cap, drain_stale=analysis_interval >= 0.25)
            if not ok or frame is None:
                print(f"Sin señal en {cam_name}. Reintentando en 2 s...")
                cap.release()
                cap = None
                next_retry = now + 2.0
                continue

            frame = cv2.flip(frame, 1)
            landmarks = detector.detect(frame, now)
            h, w = frame.shape[:2]
            metrics = extract_metrics(landmarks, w, h)
            upd = monitor.update(metrics, now)
            _track_worst_frame(worst_tracker, monitor, upd, frame, landmarks, metrics)

            if upd.should_alert and upd.evaluation:
                cap_frame, cap_landmarks, cap_eval = worst_tracker.pop_best(
                    frame, landmarks, upd.evaluation
                )
                alert_frame = draw_overlay(
                    cap_frame,
                    cap_landmarks,
                    cap_eval,
                    "alerta",
                    calibration=monitor.calibration,
                )
                save_alert_capture(alert_frame, cap_eval.issues)
                send_alert(
                    cap_eval.issues,
                    use_notify=not args.no_notify,
                    use_sound=args.sound and not args.no_sound,
                    use_voice=not args.no_voice,
                )
                print(f"[AVISO] {' | '.join(cap_eval.issues)}")

            if upd.should_break_remind:
                send_alert(
                    ["Pausa activa"],
                    use_notify=not args.no_notify,
                    use_sound=args.sound and not args.no_sound,
                    use_voice=not args.no_voice,
                )
                print("[PAUSA] Llevas un rato en la misma postura: mueve hombros y estira un poco.")

            if now - last_print >= 2.0:
                last_print = now
                if upd.status == "ok":
                    print("[OK] Postura correcta.")
                elif upd.status == "sin_persona":
                    print("[...] No se detecta persona frente a la cámara.")
                elif upd.status == "advertencia" and upd.evaluation:
                    print(
                        f"[ATENCIÓN {upd.grace_remaining:.0f}s] {' | '.join(upd.evaluation.issues)}"
                    )
                elif upd.status == "alerta" and upd.evaluation:
                    print(f"[ALERTA] {' | '.join(upd.evaluation.issues)}")

            elapsed = time.monotonic() - now
            time.sleep(max(0.05, analysis_interval - elapsed))
    except KeyboardInterrupt:
        print("\nCerrando monitor de postura.")
    finally:
        if cap is not None:
            cap.release()
        detector.close()
    return 0


def run_gui(args: argparse.Namespace) -> int:
    """Interfaz gráfica ligera con Tkinter."""
    import tkinter as tk

    class PostureApp:
        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.root.title("Monitor de Postura")
            self.root.configure(bg="#181b20")
            self.root.resizable(False, False)

            self.calibration = CalibrationData.load(CALIBRATION_PATH)
            self.break_minutes = max(0.0, float(args.break_minutes))
            self.ai_model = args.ai_model
            self.analysis_fps = min(15.0, max(0.5, float(args.analysis_fps)))
            self.monitor = PostureMonitorState(
                grace_seconds=args.grace,
                cooldown_seconds=args.cooldown,
                sensitivity=args.sensitivity,
                calibration=self.calibration,
                break_interval_seconds=self.break_minutes * 60.0,
            )
            model_variant = "lite" if args.lite else args.model_variant
            sel_model_path, sel_model_url = resolve_model(model_variant)
            ensure_model(sel_model_path, sel_model_url)
            self.detector = PostureDetector(sel_model_path)

            self.cap: Optional[cv2.VideoCapture] = None
            self.cam_idx = -1
            self.cam_name = ""
            self.next_cam_retry = 0.0
            self.next_phys_check = 0.0
            self.paused = False
            self.show_video = True
            self.window_visible = True
            self.cal_countdown_end: Optional[float] = None
            self.closed = False
            self._photo_ref: Optional[tk.PhotoImage] = None
            self._thumb_photo_ref: Optional[tk.PhotoImage] = None
            self._zoom_photo_ref: Optional[tk.PhotoImage] = None
            self._after_id: Optional[str] = None
            self._last_clean_frame: Optional[np.ndarray] = None
            self._last_metrics: Optional[PostureMetrics] = None
            self._last_analysis_ts: float = 0.0
            self._cached_landmarks: Optional[list] = None
            self._cached_eval: Optional[PostureEvaluation] = None
            self._cached_status: str = "sin_persona"
            self.captures: list[CaptureEntry] = load_capture_history()
            self.capture_idx: int = 0
            self.worst_tracker = WorstFrameTracker()

            self.voice_var = tk.BooleanVar(value=not args.no_voice)
            self.sound_var = tk.BooleanVar(value=args.sound and not args.no_sound)
            self.ai_on_cal_var = tk.BooleanVar(value=True)
            self.break_var = tk.BooleanVar(value=self.break_minutes > 0)
            self.notify_enabled = not args.no_notify
            self.sens_var = tk.StringVar(value=self.monitor.sensitivity)
            fps_label = f"{self.analysis_fps:g}"
            self.fps_var = tk.StringVar(
                value=fps_label if fps_label in ANALYSIS_FPS_CHOICES else "2"
            )

            self._build_ui()
            self._refresh_capture_panel()
            if self.calibration is not None:
                init_warns = audit_calibration(self.calibration)
                if init_warns:
                    self._set_ai_box(
                        "#3f3216",
                        "#ffe3a3",
                        "Aviso en calibración guardada: "
                        + " • ".join(init_warns)
                        + ". Siéntate recto y pulsa C para recalibrar.",
                    )
            self._bind_keys()
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self._tick()

        def _build_ui(self) -> None:
            bg = "#181b20"
            surface = "#23272f"
            fg = "#e6edf3"
            muted = "#9da7b3"

            self.status_frame = tk.Frame(self.root, bg="#30363d", padx=12, pady=10)
            self.status_frame.pack(fill="x", padx=12, pady=(12, 8))

            self.status_title = tk.Label(
                self.status_frame,
                text="Iniciando cámara...",
                font=("Sans", 13, "bold"),
                bg="#30363d",
                fg=fg,
                anchor="w",
            )
            self.status_title.pack(fill="x")

            self.status_detail = tk.Label(
                self.status_frame,
                text="Sitúate frente a la webcam (hombros y cabeza visibles).",
                font=("Sans", 9),
                bg="#30363d",
                fg="#d0d7de",
                anchor="w",
                wraplength=460,
                justify="left",
            )
            self.status_detail.pack(fill="x", pady=(2, 0))

            self.media_row = tk.Frame(self.root, bg=bg)
            self.media_row.pack(fill="x", padx=12, pady=4)

            self.video_container = tk.Frame(self.media_row, bg=surface, bd=1, relief="solid")
            self.video_container.pack(side="left")

            self.canvas = tk.Canvas(
                self.video_container,
                width=PREVIEW_WIDTH,
                height=PREVIEW_HEIGHT,
                bg="#101318",
                highlightthickness=0,
            )
            self.canvas.pack()
            self._canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
            self._canvas_msg_id = self.canvas.create_text(
                PREVIEW_WIDTH // 2,
                PREVIEW_HEIGHT // 2,
                text="Buscando webcam...",
                fill=muted,
                font=("Sans", 11),
                width=PREVIEW_WIDTH - 40,
                justify="center",
            )

            # Sección lateral de capturas de avisos de mala postura
            self.capture_panel = tk.Frame(
                self.media_row,
                bg=surface,
                bd=1,
                relief="solid",
                padx=8,
                pady=8,
                width=238,
                height=PREVIEW_HEIGHT,
            )
            self.capture_panel.pack(side="left", fill="y", padx=(10, 0))
            self.capture_panel.pack_propagate(False)

            self.cap_header = tk.Label(
                self.capture_panel,
                text="Capturas de avisos (0)",
                bg=surface,
                fg=fg,
                font=("Sans", 9, "bold"),
                anchor="w",
            )
            self.cap_header.pack(fill="x", pady=(0, 6))

            self.cap_canvas = tk.Canvas(
                self.capture_panel,
                width=220,
                height=165,
                bg="#101318",
                highlightthickness=0,
            )
            self.cap_canvas.pack()
            self._cap_img_id = self.cap_canvas.create_image(0, 0, anchor="nw")
            self._cap_msg_id = self.cap_canvas.create_text(
                110,
                82,
                text="Aún no hay capturas.\nSe guardarán aquí\ncuando salte un aviso.",
                fill=muted,
                font=("Sans", 8),
                width=200,
                justify="center",
            )

            self.cap_info = tk.Label(
                self.capture_panel,
                text="—",
                bg=surface,
                fg="#d0d7de",
                font=("Sans", 8),
                anchor="nw",
                justify="left",
                wraplength=218,
                height=4,
            )
            self.cap_info.pack(fill="x", pady=(6, 4))

            cap_nav = tk.Frame(self.capture_panel, bg=surface)
            cap_nav.pack(fill="x", side="bottom")
            sm_btn = {
                "bg": "#2d333b",
                "fg": fg,
                "activebackground": "#3c444d",
                "activeforeground": fg,
                "relief": "flat",
                "padx": 6,
                "pady": 3,
                "font": ("Sans", 8, "bold"),
                "cursor": "hand2",
            }
            self.cap_prev_btn = tk.Button(
                cap_nav, text="◀", command=self.prev_capture, **sm_btn
            )
            self.cap_prev_btn.pack(side="left")

            self.cap_counter = tk.Label(
                cap_nav, text="0/0", bg=surface, fg=muted, font=("Sans", 8), width=6
            )
            self.cap_counter.pack(side="left")

            self.cap_next_btn = tk.Button(
                cap_nav, text="▶", command=self.next_capture, **sm_btn
            )
            self.cap_next_btn.pack(side="left")

            self.cap_clear_btn = tk.Button(
                cap_nav, text="Limpiar", command=self.clear_all_captures, **sm_btn
            )
            self.cap_clear_btn.pack(side="right")

            self.cap_zoom_btn = tk.Button(
                cap_nav, text="Ampliar", command=self.zoom_capture, **sm_btn
            )
            self.cap_zoom_btn.pack(side="right", padx=(0, 4))

            controls = tk.Frame(self.root, bg=bg)
            controls.pack(fill="x", padx=12, pady=(8, 4))

            btn_style = {
                "bg": "#2d333b",
                "fg": fg,
                "activebackground": "#3c444d",
                "activeforeground": fg,
                "relief": "flat",
                "padx": 10,
                "pady": 6,
                "font": ("Sans", 9, "bold"),
                "cursor": "hand2",
            }

            self.cal_btn = tk.Button(
                controls, text="Calibrar (C)", command=self.start_calibration, **btn_style
            )
            self.cal_btn.pack(side="left", padx=(0, 5))

            self.pause_btn = tk.Button(
                controls, text="Pausar (P)", command=self.toggle_pause, **btn_style
            )
            self.pause_btn.pack(side="left", padx=(0, 5))

            self.video_btn = tk.Button(
                controls,
                text="Ocultar vídeo",
                command=self.toggle_video,
                **btn_style,
            )
            self.video_btn.pack(side="left", padx=(0, 5))

            self.ai_btn = tk.Button(
                controls,
                text="Revisar con IA",
                command=self.review_now_with_ai,
                **btn_style,
            )
            self.ai_btn.pack(side="left", padx=(0, 5))

            self.test_btn = tk.Button(
                controls, text="Probar aviso", command=self.test_alert, **btn_style
            )
            self.test_btn.pack(side="right")

            options = tk.Frame(self.root, bg=bg)
            options.pack(fill="x", padx=12, pady=(4, 2))

            chk_style = {
                "bg": bg,
                "fg": fg,
                "selectcolor": surface,
                "activebackground": bg,
                "activeforeground": fg,
                "font": ("Sans", 9),
            }

            tk.Checkbutton(options, text="Voz", variable=self.voice_var, **chk_style).pack(
                side="left"
            )
            tk.Checkbutton(options, text="Timbre", variable=self.sound_var, **chk_style).pack(
                side="left", padx=(6, 0)
            )
            tk.Checkbutton(
                options,
                text="Validar cal. con IA",
                variable=self.ai_on_cal_var,
                **chk_style,
            ).pack(side="left", padx=(8, 0))
            break_lbl = f"Pausa {int(self.break_minutes) if self.break_minutes > 0 else 40}m"
            tk.Checkbutton(
                options,
                text=break_lbl,
                variable=self.break_var,
                command=self.toggle_break_reminder,
                **chk_style,
            ).pack(side="left", padx=(8, 0))

            options2 = tk.Frame(self.root, bg=bg)
            options2.pack(fill="x", padx=12, pady=(2, 6))

            tk.Label(
                options2, text="Sensibilidad:", bg=bg, fg=muted, font=("Sans", 9)
            ).pack(side="left", padx=(0, 4))

            sens_menu = tk.OptionMenu(
                options2, self.sens_var, *PRESETS.keys(), command=self.change_sensitivity
            )
            sens_menu.configure(
                bg=surface,
                fg=fg,
                activebackground="#3c444d",
                activeforeground=fg,
                relief="flat",
                highlightthickness=0,
                font=("Sans", 9),
            )
            sens_menu["menu"].configure(bg=surface, fg=fg)
            sens_menu.pack(side="left")

            tk.Label(
                options2, text="  Análisis:", bg=bg, fg=muted, font=("Sans", 9)
            ).pack(side="left", padx=(8, 4))

            fps_menu = tk.OptionMenu(
                options2,
                self.fps_var,
                *ANALYSIS_FPS_CHOICES,
                command=self.change_analysis_fps,
            )
            fps_menu.configure(
                bg=surface,
                fg=fg,
                activebackground="#3c444d",
                activeforeground=fg,
                relief="flat",
                highlightthickness=0,
                font=("Sans", 9),
            )
            fps_menu["menu"].configure(bg=surface, fg=fg)
            fps_menu.pack(side="left")
            tk.Label(options2, text="fps", bg=bg, fg=muted, font=("Sans", 8)).pack(
                side="left", padx=(2, 0)
            )

            self.info_label = tk.Label(
                options2,
                text=self._info_text(),
                bg=bg,
                fg=muted,
                font=("Sans", 8),
                anchor="e",
            )
            self.info_label.pack(side="right")

            self.ai_frame = tk.Frame(self.root, bg=surface, padx=10, pady=7)
            self.ai_frame.pack(fill="x", padx=12, pady=(0, 10))
            self.ai_label = tk.Label(
                self.ai_frame,
                text="IA (agy): pulsa 'Revisar con IA' o calibra (C) para validar tu postura.",
                bg=surface,
                fg=muted,
                font=("Sans", 8),
                anchor="w",
                justify="left",
                wraplength=465,
            )
            self.ai_label.pack(fill="x")

        def _info_text(self, mode: Optional[str] = None) -> str:
            if self.monitor.calibration:
                cal_txt = f"Calibrado ({self.monitor.calibration.mode})"
            elif mode == "oblicua":
                cal_txt = "Vista oblicua (~30°) • pulsa C para calibrar"
            elif mode == "lateral":
                cal_txt = "Vista lateral • pulsa C para calibrar"
            else:
                cal_txt = "Sin calibrar (pulsa C)"
            cam_txt = self.cam_name if self.cam_name else "sin cámara"
            return f"{cal_txt} • {cam_txt}"

        def _bind_keys(self) -> None:
            self.root.bind("c", lambda _e: self.start_calibration())
            self.root.bind("C", lambda _e: self.start_calibration())
            self.root.bind("p", lambda _e: self.toggle_pause())
            self.root.bind("P", lambda _e: self.toggle_pause())
            self.root.bind("q", lambda _e: self.close())
            self.root.bind("Q", lambda _e: self.close())
            self.root.bind("<Escape>", lambda _e: self.close())
            self.root.bind("<Unmap>", self._on_unmap)
            self.root.bind("<Map>", self._on_map)

        def _on_unmap(self, event: object) -> None:
            if getattr(event, "widget", None) is self.root:
                self.window_visible = False

        def _on_map(self, event: object) -> None:
            if getattr(event, "widget", None) is self.root:
                self.window_visible = True

        def _set_banner(self, bg_color: str, title: str, detail: str) -> None:
            self.status_frame.configure(bg=bg_color)
            self.status_title.configure(bg=bg_color, text=title)
            self.status_detail.configure(bg=bg_color, text=detail)

        def start_calibration(self) -> None:
            if self.paused:
                self.paused = False
                self.pause_btn.configure(text="Pausar (P)")
            self.worst_tracker.clear()
            self.cal_countdown_end = time.monotonic() + 2.0
            self._set_banner(
                "#1f4f7a",
                "Preparando calibración...",
                "Siéntate erguido mirando al frente en 2 segundos.",
            )

        def toggle_pause(self) -> None:
            self.paused = not self.paused
            if self.paused:
                self.cal_countdown_end = None
                self.monitor.reset_timers()
                self.worst_tracker.clear()
                self.pause_btn.configure(text="Reanudar (P)")
                self._set_banner("#30363d", "En pausa", "Pulsa P o Reanudar para seguir.")
            else:
                self.pause_btn.configure(text="Pausar (P)")
                self._set_banner("#30363d", "Reanudando...", "Analizando postura...")

        def toggle_video(self) -> None:
            self.show_video = not self.show_video
            if self.show_video:
                self.media_row.pack(fill="x", padx=12, pady=4, before=self.cal_btn.master)
                self.video_btn.configure(text="Ocultar vídeo")
            else:
                self.media_row.pack_forget()
                self.video_btn.configure(text="Mostrar vídeo")

        def _refresh_capture_panel(self) -> None:
            total = len(self.captures)
            self.cap_header.configure(text=f"Capturas de avisos ({total})")
            if total == 0:
                self.capture_idx = 0
                self.cap_canvas.itemconfigure(self._cap_img_id, image="")
                self._thumb_photo_ref = None
                self.cap_canvas.itemconfigure(
                    self._cap_msg_id,
                    text="Aún no hay capturas.\nSe guardarán aquí\ncuando salte un aviso.",
                )
                self.cap_info.configure(text="—")
                self.cap_counter.configure(text="0/0")
                self.cap_prev_btn.configure(state="disabled")
                self.cap_next_btn.configure(state="disabled")
                self.cap_zoom_btn.configure(state="disabled")
                self.cap_clear_btn.configure(state="disabled")
                return

            self.capture_idx = max(0, min(self.capture_idx, total - 1))
            entry = self.captures[self.capture_idx]
            img_path = CAPTURES_DIR / entry.filename
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                thumb = cv2.resize(bgr, (220, 165), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                photo = tk.PhotoImage(data=ppm_from_rgb(rgb))
                self._thumb_photo_ref = photo
                self.cap_canvas.itemconfigure(self._cap_img_id, image=photo)
                self.cap_canvas.itemconfigure(self._cap_msg_id, text="")
            else:
                self.cap_canvas.itemconfigure(self._cap_img_id, image="")
                self._thumb_photo_ref = None
                self.cap_canvas.itemconfigure(self._cap_msg_id, text="Imagen no disponible")

            issue_txt = " • ".join(entry.issues) if entry.issues else "Mala postura detectada"
            self.cap_info.configure(text=f"{entry.timestamp}\n{issue_txt}")
            self.cap_counter.configure(text=f"{self.capture_idx + 1}/{total}")
            self.cap_prev_btn.configure(state="normal" if self.capture_idx > 0 else "disabled")
            self.cap_next_btn.configure(
                state="normal" if self.capture_idx < total - 1 else "disabled"
            )
            self.cap_zoom_btn.configure(state="normal")
            self.cap_clear_btn.configure(state="normal")

        def prev_capture(self) -> None:
            if self.capture_idx > 0:
                self.capture_idx -= 1
                self._refresh_capture_panel()

        def next_capture(self) -> None:
            if self.capture_idx < len(self.captures) - 1:
                self.capture_idx += 1
                self._refresh_capture_panel()

        def clear_all_captures(self) -> None:
            clear_captures()
            self.captures = []
            self.capture_idx = 0
            self._refresh_capture_panel()

        def zoom_capture(self) -> None:
            if not self.captures:
                return
            entry = self.captures[self.capture_idx]
            img_path = CAPTURES_DIR / entry.filename
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                return
            h, w = bgr.shape[:2]
            if w > 800:
                scale = 800 / w
                bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            photo = tk.PhotoImage(data=ppm_from_rgb(rgb))
            self._zoom_photo_ref = photo

            win = tk.Toplevel(self.root)
            win.title(f"Captura de aviso — {entry.timestamp}")
            win.configure(bg="#181b20")
            lbl = tk.Label(win, image=photo, bg="#101318")
            lbl.image = photo  # type: ignore[attr-defined]
            lbl.pack(padx=10, pady=(10, 6))
            issue_txt = " • ".join(entry.issues) if entry.issues else "Mala postura detectada"
            tk.Label(
                win,
                text=f"{entry.timestamp}  |  {issue_txt}",
                bg="#181b20",
                fg="#e6edf3",
                font=("Sans", 10),
                wraplength=max(400, rgb.shape[1]),
            ).pack(padx=10, pady=(0, 10))

        def toggle_break_reminder(self) -> None:
            mins = self.break_minutes if self.break_minutes > 0 else 40.0
            self.monitor.break_interval_seconds = mins * 60.0 if self.break_var.get() else 0.0

        def _set_ai_box(self, bg_color: str, fg_color: str, text: str) -> None:
            self.ai_frame.configure(bg=bg_color)
            self.ai_label.configure(bg=bg_color, fg=fg_color, text=text)

        def _metrics_brief(self, m: Optional[PostureMetrics]) -> tuple[str, str]:
            if m is None:
                return "desconocida", ""
            if m.mode == "oblicua":
                sign = m.facing_sign if m.facing_sign != 0 else 1
                summary = (
                    f"cuello={m.neck_angle_deg * sign:.1f}°, "
                    f"hombros={m.shoulder_tilt_deg:.1f}°, "
                    f"cabeza={m.head_tilt_deg:.1f}°, "
                    f"cuello_ratio={m.ear_height_ratio:.2f}, "
                    f"inclinacion_mirada={m.head_pitch_ratio:+.2f}, "
                    f"pitch_cabeza={m.head_pitch_deg:+.1f}° (+abajo/-arriba)"
                )
            elif m.mode == "frontal":
                summary = (
                    f"hombros={m.shoulder_tilt_deg:.1f}°, "
                    f"cabeza={m.head_tilt_deg:.1f}°, "
                    f"cuello_ratio={m.ear_height_ratio:.2f}, "
                    f"inclinacion_mirada={m.head_pitch_ratio:+.2f} (+abajo/-arriba)"
                )
            else:
                summary = f"cervical_lateral={m.cva_offset_deg:.1f}°"
            return m.mode, summary

        def _trigger_ai_review(self, is_calibration: bool) -> None:
            if self._last_clean_frame is None:
                self._set_ai_box(
                    "#3b2e1a", "#f2cc8f", "IA (agy): todavía no hay imagen de la cámara."
                )
                return
            mode, summary = self._metrics_brief(self._last_metrics)
            started = review_frame_async(
                self._last_clean_frame,
                metrics_summary=summary,
                mode=mode,
                callback=lambda res, is_cal=is_calibration: (
                    None
                    if self.closed
                    else self.root.after(0, lambda r=res, c=is_cal: self._on_ai_review(r, c))
                ),
                is_calibration=is_calibration,
                model=self.ai_model,
            )
            if started:
                self.ai_btn.configure(state="disabled")
                self._set_ai_box(
                    "#1b2d42",
                    "#cfe4ff",
                    "IA (agy): analizando tu postura con ojos de fisioterapeuta (~5-10 s)...",
                )

        def review_now_with_ai(self) -> None:
            self._trigger_ai_review(is_calibration=False)

        def _on_ai_review(self, result: AIReviewResult, is_calibration: bool = False) -> None:
            if self.closed:
                return
            self.ai_btn.configure(state="normal")
            palette = {
                "buena": ("#1b3b28", "#c8f5d6", "BUENA"),
                "mejorable": ("#3f3216", "#ffe3a3", "MEJORABLE"),
                "incorrecta": ("#451c1c", "#ffcccc", "INCORRECTA"),
                "error": ("#30363d", "#d0d7de", "ERROR"),
            }
            bg_c, fg_c, tag = palette.get(result.calidad, palette["error"])
            tips = (" • " + " ".join(result.consejos[:2])) if result.consejos else ""
            self._set_ai_box(bg_c, fg_c, f"IA [{tag}]: {result.resumen}{tips}")
            if result.ok and not is_calibration and self.voice_var.get():
                speak_text_async(result.resumen)

        def change_sensitivity(self, value: str) -> None:
            if value in PRESETS:
                self.monitor.sensitivity = value

        def change_analysis_fps(self, value: str) -> None:
            try:
                self.analysis_fps = min(15.0, max(0.5, float(value)))
            except ValueError:
                pass

        def test_alert(self) -> None:
            send_alert(
                ["Hombros adelantados / encorvados"],
                use_notify=self.notify_enabled,
                use_sound=self.sound_var.get(),
                use_voice=self.voice_var.get(),
            )

        def _render_frame(self, frame_bgr: np.ndarray) -> None:
            resized = cv2.resize(
                frame_bgr, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            photo = tk.PhotoImage(data=ppm_from_rgb(rgb))
            self._photo_ref = photo
            self.canvas.itemconfigure(self._canvas_img_id, image=photo)
            self.canvas.itemconfigure(self._canvas_msg_id, text="")

        def _show_canvas_message(self, message: str) -> None:
            self.canvas.itemconfigure(self._canvas_img_id, image="")
            self._photo_ref = None
            self.canvas.itemconfigure(self._canvas_msg_id, text=message)

        def _ensure_camera(self, now: float) -> bool:
            if (
                self.cap is not None
                and args.camera is None
                and is_virtual_camera_name(self.cam_name)
                and now >= self.next_phys_check
            ):
                self.next_phys_check = now + 4.0
                if has_physical_camera():
                    self.cap.release()
                    self.cap = None

            if self.cap is not None:
                return True
            if now < self.next_cam_retry:
                return False
            cap, idx, name = open_camera(args.camera)
            self.cam_idx = idx
            self.cam_name = name
            self.info_label.configure(text=self._info_text())
            if cap is None:
                self.next_cam_retry = now + 3.0
                self._set_banner(
                    "#30363d",
                    "Sin webcam disponible",
                    f"No hay señal de vídeo en /dev/video{idx} ({name}). Conecta tu webcam...",
                )
                if self.show_video:
                    self._show_canvas_message(
                        f"Esperando webcam física (/dev/video{idx}: {name}).\n"
                        "En cuanto la conectes se activará automáticamente."
                    )
                return False
            self.cap = cap
            return True

        def _tick(self) -> None:
            if self.closed:
                return

            now = time.monotonic()
            calibrating_flow = (
                self.cal_countdown_end is not None or self.monitor.is_calibrating
            )
            render_video = self.show_video and self.window_visible
            analysis_interval = 0.10 if calibrating_flow else (1.0 / self.analysis_fps)
            if render_video:
                delay_ms = PREVIEW_INTERVAL_MS
            else:
                delay_ms = max(100, int(analysis_interval * 1000))

            if not self.paused and self._ensure_camera(now):
                assert self.cap is not None
                drain = (not render_video) and analysis_interval >= 0.25
                ok, frame = read_camera_frame(self.cap, drain_stale=drain)
                if not ok or frame is None:
                    self.cap.release()
                    self.cap = None
                    self.next_cam_retry = now + 2.0
                    self._set_banner(
                        "#30363d",
                        "Esperando imagen de la cámara...",
                        f"No llegan fotogramas desde {self.cam_name}. Reintentando...",
                    )
                    if render_video:
                        self._show_canvas_message(
                            f"Sin fotogramas desde {self.cam_name}.\nReintentando conexión..."
                        )
                else:
                    frame = cv2.flip(frame, 1)
                    self._last_clean_frame = frame
                    need_analysis = (
                        calibrating_flow
                        or (now - self._last_analysis_ts) >= analysis_interval
                    )

                    if not need_analysis:
                        # Previsualización fluida (~10 FPS) solo cuando la ventana es visible
                        if render_video:
                            self._render_frame(
                                draw_overlay(
                                    frame,
                                    self._cached_landmarks,
                                    self._cached_eval,
                                    self._cached_status,
                                    calibration=self.monitor.calibration,
                                )
                            )
                        self._after_id = self.root.after(delay_ms, self._tick)
                        return

                    self._last_analysis_ts = now
                    landmarks = self.detector.detect(frame, now)
                    self._cached_landmarks = landmarks
                    h, w = frame.shape[:2]
                    metrics = extract_metrics(landmarks, w, h)
                    if metrics is not None:
                        self._last_metrics = metrics

                    if self.cal_countdown_end is not None:
                        rem = self.cal_countdown_end - now
                        if rem > 0:
                            self._cached_status = "calibrando"
                            self._cached_eval = None
                            self._set_banner(
                                "#1f4f7a",
                                f"Calibrando en {rem:.1f} s...",
                                "Mantén la espalda cómoda, hombros relajados y mira a tu monitor.",
                            )
                            if render_video:
                                self._render_frame(
                                    draw_overlay(frame, landmarks, None, "calibrando")
                                )
                            self._after_id = self.root.after(delay_ms, self._tick)
                            return
                        self.cal_countdown_end = None
                        self.monitor.start_calibration(now, duration=2.0)

                    if self.monitor.is_calibrating:
                        self._cached_status = "calibrando"
                        self._cached_eval = None
                        self.monitor.add_calibration_sample(metrics)
                        rem = self.monitor.calibration_remaining(now)
                        if rem <= 0:
                            cal = self.monitor.finish_calibration()
                            if cal is not None:
                                cal.save(CALIBRATION_PATH)
                                cal_warns = audit_calibration(cal)
                                if cal_warns:
                                    self._set_banner(
                                        "#7a5812",
                                        "Calibración guardada (revisar)",
                                        " • ".join(cal_warns),
                                    )
                                else:
                                    self._set_banner(
                                        "#1e5e38",
                                        "Calibración guardada",
                                        f"Referencia registrada en modo {cal.mode}.",
                                    )
                                if self.ai_on_cal_var.get():
                                    self._trigger_ai_review(is_calibration=True)
                            else:
                                self._set_banner(
                                    "#7a4d12",
                                    "No se pudo calibrar",
                                    "No se detectaron hombros/cabeza. Inténtalo de nuevo (C).",
                                )
                            self.info_label.configure(text=self._info_text())
                        else:
                            self._set_banner(
                                "#1f4f7a",
                                f"Capturando postura erguida ({rem:.1f} s)...",
                                "No te muevas durante un momento.",
                            )
                        if render_video:
                            self._render_frame(
                                draw_overlay(frame, landmarks, None, "calibrando")
                            )
                    else:
                        upd = self.monitor.update(metrics, now)
                        _track_worst_frame(
                            self.worst_tracker,
                            self.monitor,
                            upd,
                            frame,
                            landmarks,
                            metrics,
                        )
                        self._cached_status = upd.status
                        self._cached_eval = upd.evaluation
                        if upd.metrics is not None and not self.monitor.calibration:
                            self.info_label.configure(text=self._info_text(upd.metrics.mode))
                        if upd.status == "ok":
                            self._set_banner(
                                "#1e5e38",
                                "Postura correcta",
                                "Cuello, cabeza y hombros bien alineados.",
                            )
                        elif upd.status == "sin_persona":
                            self._set_banner(
                                "#30363d",
                                "Sin persona detectada",
                                "Asegúrate de que tus hombros y cabeza aparezcan en cámara.",
                            )
                        elif upd.status == "advertencia" and upd.evaluation:
                            self._set_banner(
                                "#7a5812",
                                f"Atención — aviso en {upd.grace_remaining:.0f} s",
                                " • ".join(upd.evaluation.issues),
                            )
                        elif upd.status == "alerta" and upd.evaluation:
                            self._set_banner(
                                "#7d2323",
                                "Revisa tu postura",
                                " • ".join(upd.evaluation.issues),
                            )

                        if upd.should_alert and upd.evaluation:
                            cap_frame, cap_landmarks, cap_eval = self.worst_tracker.pop_best(
                                frame, landmarks, upd.evaluation
                            )
                            alert_frame = draw_overlay(
                                cap_frame,
                                cap_landmarks,
                                cap_eval,
                                "alerta",
                                calibration=self.monitor.calibration,
                            )
                            saved = save_alert_capture(alert_frame, cap_eval.issues)
                            if saved is not None:
                                self.captures = load_capture_history()
                                self.capture_idx = 0
                                self._refresh_capture_panel()
                            send_alert(
                                cap_eval.issues,
                                use_notify=self.notify_enabled,
                                use_sound=self.sound_var.get(),
                                use_voice=self.voice_var.get(),
                            )

                        if upd.should_break_remind:
                            send_alert(
                                ["Pausa activa"],
                                use_notify=self.notify_enabled,
                                use_sound=self.sound_var.get(),
                                use_voice=self.voice_var.get(),
                            )

                        if render_video:
                            self._render_frame(
                                draw_overlay(
                                    frame,
                                    landmarks,
                                    upd.evaluation,
                                    upd.status,
                                    calibration=self.monitor.calibration,
                                )
                            )

            self._after_id = self.root.after(delay_ms, self._tick)

        def close(self) -> None:
            if self.closed:
                return
            self.closed = True
            if self._after_id is not None:
                try:
                    self.root.after_cancel(self._after_id)
                except tk.TclError:
                    pass
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.detector.close()
            self.root.destroy()

    root = tk.Tk()
    PostureApp(root)
    root.mainloop()
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor sencillo y local de postura cervical/cuello/cabeza/hombros con webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Índice de la webcam (por defecto se detecta automáticamente).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Ejecuta sin ventana gráfica (solo consola + notificaciones/sonido).",
    )
    parser.add_argument(
        "--grace",
        type=float,
        default=30.0,
        help="Segundos seguidos de mala postura antes de avisar (por defecto: 30).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=60.0,
        help="Segundos mínimos entre avisos repetidos (por defecto: 60).",
    )
    parser.add_argument(
        "--break-minutes",
        type=float,
        default=40.0,
        help="Minutos sentado sin levantarse antes de sugerir pausa activa (0 desactiva; defecto: 40).",
    )
    parser.add_argument(
        "--ai-model",
        type=str,
        default=DEFAULT_AI_MODEL,
        help=f"Modelo de Antigravity CLI para revisar postura/calibración (defecto: {DEFAULT_AI_MODEL}).",
    )
    parser.add_argument(
        "--analysis-fps",
        type=float,
        default=DEFAULT_ANALYSIS_FPS,
        help=f"Análisis de postura por segundo con MediaPipe (defecto: {DEFAULT_ANALYSIS_FPS:g} FPS; la vista previa va a ~10 FPS y se pausa al minimizar).",
    )
    parser.add_argument(
        "--model-variant",
        choices=("full", "lite"),
        default="full",
        help="Variante del modelo MediaPipe Pose (defecto: full; lite consume aún menos CPU).",
    )
    parser.add_argument(
        "--lite",
        action="store_true",
        help="Atajo para usar pose_landmarker_lite.task en vez de full.",
    )
    parser.add_argument(
        "--sensitivity",
        choices=tuple(PRESETS.keys()),
        default="normal",
        help="Sensibilidad de detección (por defecto: normal).",
    )
    parser.add_argument(
        "--sound",
        action="store_true",
        help="Activa el timbre previo al aviso.",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Desactiva el timbre al dar un aviso (por defecto ya va desactivado).",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Desactiva las notificaciones del sistema (notify-send).",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Mantiene el aviso por voz en español activo (valor por defecto).",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Desactiva el aviso por voz en español (Piper TTS).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.headless:
        return run_headless(args)
    return run_gui(args)


if __name__ == "__main__":
    sys.exit(main())
