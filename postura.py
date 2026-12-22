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
    read_image_bgr,
    save_alert_capture,
)
from posture_core import (
    ALERT_PROFILES,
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
    UserPreferences,
    audit_calibration,
    evaluate_posture,
    extract_metrics,
)
from tts_engine import (
    find_system_chime,
    find_windows_powershell,
    play_alert_audio_async,
    speak_text_async,
)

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
CALIBRATION_M2_PATH = BASE_DIR / "calibracion_m2.json"
CONFIG_PATH = BASE_DIR / "configuracion.json"

UI_FONT = "Segoe UI" if sys.platform == "win32" else "Sans"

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


def _camera_label(idx: int, name: str) -> str:
    if sys.platform.startswith("linux"):
        return f"/dev/video{idx} ({name})"
    return name or f"Cámara {idx}"


def _open_camera_index(
    idx: int, backends: Optional[Sequence[int]] = None
) -> Optional[cv2.VideoCapture]:
    """Abre una webcam usando el backend óptimo en Linux (V4L2) o Windows (DirectShow/MSMF)."""
    if backends is None:
        if sys.platform.startswith("linux"):
            backends = [cv2.CAP_V4L2]
        elif sys.platform == "win32":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap
        cap.release()
    return None


def _open_v4l2_index(idx: int) -> Optional[cv2.VideoCapture]:
    """Alias retrocompatible de `_open_camera_index`."""
    return _open_camera_index(idx)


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
        if sys.platform == "win32":
            for idx in range(4):
                cap = _open_camera_index(idx, backends=[cv2.CAP_DSHOW])
                if cap is not None:
                    return cap, idx, f"Cámara {idx}"
            for idx in range(4):
                cap = _open_camera_index(idx, backends=[cv2.CAP_MSMF, cv2.CAP_ANY])
                if cap is not None:
                    return cap, idx, f"Cámara {idx}"
        else:
            for idx in range(4):
                cap = _open_camera_index(idx)
                if cap is not None:
                    return cap, idx, f"Cámara {idx}"
        return None, 0, "Cámara 0"

    ordered = [d for d in devices if not is_virtual_camera_name(d[1])] + [
        d for d in devices if is_virtual_camera_name(d[1])
    ]
    for idx, name in ordered:
        cap = _open_v4l2_index(idx)
        if cap is not None:
            return cap, idx, name

    first_idx, first_name = ordered[0]
    return None, first_idx, first_name


def _send_windows_notification(title: str, body: str) -> None:
    """Muestra una notificación Toast nativa en Windows (con fallback a balloon tip)."""
    ps = find_windows_powershell()
    if not ps:
        return
    script = (
        "$t = $env:POSTURA_NOTIFY_TITLE; $b = $env:POSTURA_NOTIFY_BODY; "
        "try { "
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
        "[Windows.UI.Notifications.ToastNotification, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null; "
        "$et = [System.Security.SecurityElement]::Escape($t); "
        "$eb = [System.Security.SecurityElement]::Escape($b); "
        "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        "$xml.LoadXml(\"<toast><visual><binding template='ToastText02'><text id='1'>$et</text><text id='2'>$eb</text></binding></visual></toast>\"); "
        "$toast = New-Object Windows.UI.Notifications.ToastNotification $xml; "
        "$appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'; "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast); "
        "} catch { "
        "Add-Type -AssemblyName System.Windows.Forms, System.Drawing; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Warning; "
        "$n.Visible = $true; "
        "$n.ShowBalloonTip(5000, $t, $b, [System.Windows.Forms.ToolTipIcon]::Warning); "
        "Start-Sleep -Seconds 6; $n.Visible = $false; $n.Dispose(); "
        "}"
    )
    env = dict(os.environ)
    env["POSTURA_NOTIFY_TITLE"] = title
    env["POSTURA_NOTIFY_BODY"] = body
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    kwargs: dict[str, object] = {"creationflags": flags} if flags else {}
    try:
        subprocess.Popen(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
    except OSError:
        pass


def send_alert(
    issues: Sequence[str],
    use_notify: bool = True,
    use_sound: bool = False,
    use_voice: bool = True,
) -> None:
    """Envía aviso de escritorio, timbre y/o voz sin bloquear el bucle principal."""
    text = " • ".join(issues) if issues else "Corrige tu postura de cuello, cabeza y hombros."

    if use_notify:
        if sys.platform == "win32":
            _send_windows_notification("Revisa tu postura", text)
        elif shutil.which("notify-send"):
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

    sound_file = find_system_chime()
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
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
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
            calibration=monitor.active_calibration,
            sensitivity=monitor.sensitivity,
            active_issues=evaluation.issues if evaluation is not None else None,
            neutral_anchor=monitor.neutral_anchor,
            shoulder_margin_scale=monitor.shoulder_margin_scale,
            combined_enabled=monitor.combined_enabled,
            combined_sum_threshold=monitor.combined_sum_threshold,
        )
        tracker.observe(frame_bgr, landmarks, raw_eval)
    elif status == "ok" and bad_elapsed == 0.0:
        tracker.clear()


def run_headless(args: argparse.Namespace) -> int:
    """Modo sin ventana gráfica: muestra estado en consola y envía avisos nativos."""
    calibration = CalibrationData.load(CALIBRATION_PATH)
    calibration_m2 = CalibrationData.load(CALIBRATION_M2_PATH)
    prefs = UserPreferences.load(CONFIG_PATH)
    cli_flags = getattr(args, "_cli_flags", set())

    eff_grace = args.grace if "--grace" in cli_flags else prefs.grace_seconds
    eff_cooldown = args.cooldown if "--cooldown" in cli_flags else prefs.cooldown_seconds
    eff_sensitivity = args.sensitivity if "--sensitivity" in cli_flags else prefs.sensitivity
    eff_break_mins = (
        max(0.0, float(args.break_minutes))
        if "--break-minutes" in cli_flags
        else (prefs.break_minutes if prefs.break_enabled else 0.0)
    )
    eff_analysis_fps = (
        args.analysis_fps if "--analysis-fps" in cli_flags else prefs.analysis_fps
    )
    eff_sound = (
        (args.sound and not args.no_sound)
        if ("--sound" in cli_flags or "--no-sound" in cli_flags)
        else prefs.sound
    )
    eff_voice = (
        (not args.no_voice)
        if ("--voice" in cli_flags or "--no-voice" in cli_flags)
        else prefs.voice
    )

    monitor = PostureMonitorState(
        grace_seconds=eff_grace,
        recovery_seconds=prefs.recovery_seconds,
        cooldown_seconds=eff_cooldown,
        sensitivity=eff_sensitivity,
        calibration=calibration,
        secondary_calibration=calibration_m2,
        break_interval_seconds=max(0.0, eff_break_mins * 60.0),
        backoff_enabled=prefs.backoff_enabled,
        cooldown_max_seconds=max(eff_cooldown, prefs.cooldown_max_seconds),
        severity_weighted_grace=prefs.severity_weighted_grace,
        soft_first_alert=prefs.soft_first_alert,
        shoulder_margin_scale=prefs.shoulder_margin_scale,
        combined_enabled=prefs.combined_enabled,
        combined_sum_threshold=prefs.combined_sum_threshold,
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

    analysis_fps = min(15.0, max(0.5, float(eff_analysis_fps)))
    analysis_interval = 1.0 / analysis_fps

    print(
        f"Monitor de postura iniciado en modo sin ventana (--headless, análisis a {analysis_fps:g} FPS). "
        "Pulsa Ctrl+C para salir."
    )
    if calibration:
        print(f"Calibración M1 cargada ({calibration.mode}) desde {CALIBRATION_PATH}.")
    else:
        print("Sin calibración previa: usando valores ergonómicos por defecto.")
    if calibration_m2:
        print(f"Calibración M2 cargada ({calibration_m2.mode}) desde {CALIBRATION_M2_PATH}.")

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
                    calibration=monitor.active_calibration,
                )
                save_alert_capture(alert_frame, cap_eval.issues)
                is_soft = upd.alert_level == "suave"
                send_alert(
                    cap_eval.issues,
                    use_notify=not args.no_notify,
                    use_sound=(not args.no_sound) if is_soft else eff_sound,
                    use_voice=False if is_soft else eff_voice,
                )
                tag = "[AVISO suave]" if is_soft else "[AVISO]"
                print(f"{tag} {' | '.join(cap_eval.issues)}")

            if upd.should_break_remind:
                send_alert(
                    ["Pausa activa"],
                    use_notify=not args.no_notify,
                    use_sound=eff_sound,
                    use_voice=eff_voice,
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
    """Interfaz gráfica ligera con Tkinter diseñada según las 11 heurísticas de usabilidad."""
    import tkinter as tk
    from tkinter import messagebox

    class _Tooltip:
        """Tooltip discreto al pasar el ratón por un control (heurística 6)."""

        def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 450) -> None:
            self.widget = widget
            self.text = text
            self.delay_ms = delay_ms
            self._after_id: Optional[str] = None
            self._win: Optional[tk.Toplevel] = None
            widget.bind("<Enter>", self._schedule, add="+")
            widget.bind("<Leave>", self._hide, add="+")
            widget.bind("<ButtonPress>", self._hide, add="+")

        def _schedule(self, _event: object = None) -> None:
            self._cancel()
            self._after_id = self.widget.after(self.delay_ms, self._show)

        def _cancel(self) -> None:
            if self._after_id is not None:
                try:
                    self.widget.after_cancel(self._after_id)
                except tk.TclError:
                    pass
                self._after_id = None

        def _show(self) -> None:
            if self._win is not None or not self.widget.winfo_exists():
                return
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
            win = tk.Toplevel(self.widget)
            win.wm_overrideredirect(True)
            win.wm_geometry(f"+{x}+{y}")
            win.configure(bg="#30363d")
            lbl = tk.Label(
                win,
                text=self.text,
                bg="#21262d",
                fg="#f0f6fc",
                font=(UI_FONT, 8),
                padx=8,
                pady=4,
                wraplength=260,
                justify="left",
                relief="solid",
                bd=1,
            )
            lbl.pack()
            self._win = win

        def _hide(self, _event: object = None) -> None:
            self._cancel()
            if self._win is not None:
                try:
                    self._win.destroy()
                except tk.TclError:
                    pass
                self._win = None

    def _format_seated(seconds: float, break_minutes: float) -> str:
        mins = int(max(0.0, seconds) // 60)
        secs = int(max(0.0, seconds) % 60)
        if break_minutes > 0:
            return f"Sentado: {mins}:{secs:02d} / {int(break_minutes)} min"
        return f"Sentado: {mins}:{secs:02d} • pausa off"

    class PostureApp:
        # Paleta oscura con alto contraste (WCAG AA)
        BG = "#0d1117"
        SURFACE = "#161b22"
        BORDER = "#30363d"
        FG = "#f0f6fc"
        FG_SOFT = "#d2dae3"
        MUTED = "#9eaab6"
        ACCENT = "#1f6feb"
        ACCENT_HOVER = "#388bfd"
        FOCUS_RING = "#58a6ff"

        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.root.title("Monitor de Postura")
            self.root.configure(bg=self.BG)
            self.root.resizable(False, False)

            self.calibration = CalibrationData.load(CALIBRATION_PATH)
            self.calibration_m2 = CalibrationData.load(CALIBRATION_M2_PATH)
            self.prefs = UserPreferences.load(CONFIG_PATH)
            cli_flags = getattr(args, "_cli_flags", set())

            self.ai_model = args.ai_model

            if "--analysis-fps" in cli_flags:
                self.analysis_fps = min(15.0, max(0.5, float(args.analysis_fps)))
            else:
                self.analysis_fps = self.prefs.analysis_fps

            eff_sensitivity = (
                args.sensitivity if "--sensitivity" in cli_flags else self.prefs.sensitivity
            )
            eff_grace = (
                args.grace if "--grace" in cli_flags else self.prefs.grace_seconds
            )
            eff_cooldown = (
                args.cooldown if "--cooldown" in cli_flags else self.prefs.cooldown_seconds
            )
            if "--break-minutes" in cli_flags:
                self.break_minutes = max(0.0, float(args.break_minutes))
                eff_break_enabled = self.break_minutes > 0
            else:
                self.break_minutes = max(0.0, float(self.prefs.break_minutes))
                eff_break_enabled = self.prefs.break_enabled and self.break_minutes > 0
            eff_voice = (
                (not args.no_voice)
                if ("--voice" in cli_flags or "--no-voice" in cli_flags)
                else self.prefs.voice
            )
            eff_sound = (
                (args.sound and not args.no_sound)
                if ("--sound" in cli_flags or "--no-sound" in cli_flags)
                else self.prefs.sound
            )

            self.monitor = PostureMonitorState(
                grace_seconds=eff_grace,
                recovery_seconds=self.prefs.recovery_seconds,
                cooldown_seconds=eff_cooldown,
                sensitivity=eff_sensitivity,
                calibration=self.calibration,
                secondary_calibration=self.calibration_m2,
                break_interval_seconds=(self.break_minutes * 60.0) if eff_break_enabled else 0.0,
                backoff_enabled=self.prefs.backoff_enabled,
                cooldown_max_seconds=max(eff_cooldown, self.prefs.cooldown_max_seconds),
                severity_weighted_grace=self.prefs.severity_weighted_grace,
                soft_first_alert=self.prefs.soft_first_alert,
                shoulder_margin_scale=self.prefs.shoulder_margin_scale,
                combined_enabled=self.prefs.combined_enabled,
                combined_sum_threshold=self.prefs.combined_sum_threshold,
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
            self.show_video = bool(self.prefs.show_video)
            self.window_visible = True
            self.cal_countdown_end: Optional[float] = None
            self.cal_total_countdown = 2.0
            self.cal_total_capture = 2.0
            self._pending_cal_slot: int = 1
            self._last_active_monitor: int = self.monitor.active_monitor
            self.ai_busy = False
            self.closed = False
            self._photo_ref: Optional[tk.PhotoImage] = None
            self._thumb_photo_ref: Optional[tk.PhotoImage] = None
            self._zoom_photo_ref: Optional[tk.PhotoImage] = None
            self._zoom_win: Optional[tk.Toplevel] = None
            self._zoom_img_lbl: Optional[tk.Label] = None
            self._zoom_info_lbl: Optional[tk.Label] = None
            self._zoom_counter_lbl: Optional[tk.Label] = None
            self._zoom_prev_btn: Optional[tk.Button] = None
            self._zoom_next_btn: Optional[tk.Button] = None
            self._help_win: Optional[tk.Toplevel] = None
            self._settings_win: Optional[tk.Toplevel] = None
            self._after_id: Optional[str] = None
            self._last_clean_frame: Optional[np.ndarray] = None
            self._last_metrics: Optional[PostureMetrics] = None
            self._last_analysis_ts: float = 0.0
            self._cached_landmarks: Optional[list] = None
            self._cached_eval: Optional[PostureEvaluation] = None
            self._cached_status: str = "sin_persona"
            self._last_seated_seconds: float = 0.0
            self._progress_value: float = 0.0
            self._progress_color: str = "#6e7681"
            self._tooltips: list[_Tooltip] = []
            self.captures: list[CaptureEntry] = load_capture_history()
            self.capture_idx: int = 0
            self.worst_tracker = WorstFrameTracker()

            self.voice_var = tk.BooleanVar(value=eff_voice)
            self.sound_var = tk.BooleanVar(value=eff_sound)
            self.ai_on_cal_var = tk.BooleanVar(value=self.prefs.ai_on_cal)
            self.break_var = tk.BooleanVar(value=eff_break_enabled)
            self.notify_enabled = not args.no_notify
            self.sens_var = tk.StringVar(value=self.monitor.sensitivity)
            fps_label = f"{self.analysis_fps:g}"
            self.fps_var = tk.StringVar(
                value=fps_label if fps_label in ANALYSIS_FPS_CHOICES else "2"
            )

            self._build_ui()
            if not self.show_video:
                self.media_row.pack_forget()
                self.video_btn.configure(text="Mostrar vídeo (V)")
            self._refresh_capture_panel()
            self._update_ai_button_state()
            if self.calibration is not None:
                init_warns = audit_calibration(self.calibration)
                if init_warns:
                    self._set_ai_box(
                        "#3b2e12",
                        "#ffe3a3",
                        "⚠  Calibración guardada (revisar): "
                        + " • ".join(init_warns)
                        + ". Siéntate cómodo con la mirada horizontal y pulsa C para recalibrar.",
                    )
            self._bind_keys()
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self._tick()

        def _tip(self, widget: tk.Widget, text: str) -> None:
            self._tooltips.append(_Tooltip(widget, text))

        def _build_ui(self) -> None:
            bg = self.BG
            surface = self.SURFACE
            border = self.BORDER
            fg = self.FG
            muted = self.MUTED

            # 1) Tarjeta de estado + contador de pausa activa + barra de progreso (H1, H4, H11)
            self.status_frame = tk.Frame(
                self.root,
                bg="#21262d",
                padx=14,
                pady=10,
                highlightthickness=1,
                highlightbackground=border,
            )
            self.status_frame.pack(fill="x", padx=12, pady=(12, 8))

            status_top = tk.Frame(self.status_frame, bg="#21262d")
            status_top.pack(fill="x")
            self._status_top = status_top

            self.status_title = tk.Label(
                status_top,
                text="○  Iniciando cámara...",
                font=(UI_FONT, 13, "bold"),
                bg="#21262d",
                fg=fg,
                anchor="w",
            )
            self.status_title.pack(side="left", fill="x", expand=True)

            self.seated_label = tk.Label(
                status_top,
                text=_format_seated(0.0, self.break_minutes if self.break_var.get() else 0.0),
                font=(UI_FONT, 8, "bold"),
                bg="#161b22",
                fg=self.FG_SOFT,
                padx=8,
                pady=3,
                highlightthickness=1,
                highlightbackground=border,
            )
            self.seated_label.pack(side="right", padx=(8, 0))
            self._tip(
                self.seated_label,
                "Tiempo seguido sentado. Se reinicia tras ~45 s fuera de cámara.",
            )

            self.status_detail = tk.Label(
                self.status_frame,
                text="Sitúate frente a la webcam con hombros y cabeza visibles.",
                font=(UI_FONT, 9),
                bg="#21262d",
                fg=self.FG_SOFT,
                anchor="w",
                wraplength=690,
                justify="left",
            )
            self.status_detail.pack(fill="x", pady=(3, 6))

            self.progress_canvas = tk.Canvas(
                self.status_frame,
                height=6,
                bg="#0d1117",
                highlightthickness=0,
            )
            self.progress_canvas.pack(fill="x")
            self._progress_bar_id = self.progress_canvas.create_rectangle(
                0, 0, 0, 6, fill="#6e7681", width=0
            )
            self.progress_canvas.bind("<Configure>", lambda _e: self._draw_progress())

            # 2) Área multimedia (vista previa + historial de capturas) (H7, H8)
            self.media_row = tk.Frame(self.root, bg=bg)
            self.media_row.pack(fill="x", padx=12, pady=2)

            self.video_container = tk.Frame(
                self.media_row,
                bg=surface,
                highlightthickness=1,
                highlightbackground=border,
            )
            self.video_container.pack(side="left")

            self.canvas = tk.Canvas(
                self.video_container,
                width=PREVIEW_WIDTH,
                height=PREVIEW_HEIGHT,
                bg="#0a0d12",
                highlightthickness=0,
            )
            self.canvas.pack()
            self._canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
            self._canvas_msg_id = self.canvas.create_text(
                PREVIEW_WIDTH // 2,
                PREVIEW_HEIGHT // 2,
                text="Buscando webcam...",
                fill=muted,
                font=(UI_FONT, 11),
                width=PREVIEW_WIDTH - 48,
                justify="center",
            )

            self.capture_panel = tk.Frame(
                self.media_row,
                bg=surface,
                highlightthickness=1,
                highlightbackground=border,
                padx=8,
                pady=8,
                width=238,
                height=PREVIEW_HEIGHT + 2,
            )
            self.capture_panel.pack(side="left", fill="y", padx=(10, 0))
            self.capture_panel.pack_propagate(False)

            self.cap_header = tk.Label(
                self.capture_panel,
                text="Capturas de avisos (0)",
                bg=surface,
                fg=fg,
                font=(UI_FONT, 9, "bold"),
                anchor="w",
            )
            self.cap_header.pack(fill="x")

            self.cap_sub = tk.Label(
                self.capture_panel,
                text="Peor momento de cada aviso",
                bg=surface,
                fg=muted,
                font=(UI_FONT, 7),
                anchor="w",
            )
            self.cap_sub.pack(fill="x", pady=(0, 5))

            self.cap_canvas = tk.Canvas(
                self.capture_panel,
                width=220,
                height=165,
                bg="#0a0d12",
                highlightthickness=1,
                highlightbackground=border,
                cursor="hand2",
            )
            self.cap_canvas.pack()
            self.cap_canvas.bind("<Button-1>", lambda _e: self.zoom_capture())
            self._tip(
                self.cap_canvas,
                "Haz clic para ampliar la captura actual (o usa ←/→ para navegar).",
            )
            self._cap_img_id = self.cap_canvas.create_image(0, 0, anchor="nw")
            self._cap_msg_id = self.cap_canvas.create_text(
                110,
                82,
                text="Aún no hay capturas.\nSe guardará el peor momento\ncuando salte un aviso.",
                fill=muted,
                font=(UI_FONT, 8),
                width=200,
                justify="center",
            )

            self.cap_info = tk.Label(
                self.capture_panel,
                text="—",
                bg=surface,
                fg=self.FG_SOFT,
                font=(UI_FONT, 8),
                anchor="nw",
                justify="left",
                wraplength=218,
                height=4,
            )
            self.cap_info.pack(fill="x", pady=(6, 4))

            cap_nav = tk.Frame(self.capture_panel, bg=surface)
            cap_nav.pack(fill="x", side="bottom")
            sm_btn = {
                "bg": "#21262d",
                "fg": fg,
                "activebackground": "#30363d",
                "activeforeground": fg,
                "disabledforeground": "#5c6670",
                "relief": "flat",
                "bd": 0,
                "highlightthickness": 1,
                "highlightbackground": border,
                "highlightcolor": self.FOCUS_RING,
                "padx": 6,
                "pady": 3,
                "font": (UI_FONT, 8, "bold"),
                "cursor": "hand2",
            }
            self.cap_prev_btn = tk.Button(
                cap_nav, text="◀", command=self.prev_capture, **sm_btn
            )
            self.cap_prev_btn.pack(side="left")
            self._tip(self.cap_prev_btn, "Captura más reciente (tecla ←)")

            self.cap_counter = tk.Label(
                cap_nav, text="0/0", bg=surface, fg=muted, font=(UI_FONT, 8), width=5
            )
            self.cap_counter.pack(side="left")

            self.cap_next_btn = tk.Button(
                cap_nav, text="▶", command=self.next_capture, **sm_btn
            )
            self.cap_next_btn.pack(side="left")
            self._tip(self.cap_next_btn, "Captura anterior (tecla →)")

            self.cap_clear_btn = tk.Button(
                cap_nav,
                text="Limpiar",
                command=self.clear_all_captures,
                bg="#21262d",
                fg="#ff9b96",
                activebackground="#4c1f1f",
                activeforeground="#ffd8d6",
                disabledforeground="#5c6670",
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=border,
                highlightcolor="#f85149",
                padx=6,
                pady=3,
                font=(UI_FONT, 8, "bold"),
                cursor="hand2",
            )
            self.cap_clear_btn.pack(side="right")
            self._tip(self.cap_clear_btn, "Borra todas las capturas guardadas (pide confirmación).")

            self.cap_zoom_btn = tk.Button(
                cap_nav, text="Ampliar", command=self.zoom_capture, **sm_btn
            )
            self.cap_zoom_btn.pack(side="right", padx=(0, 4))
            self._tip(self.cap_zoom_btn, "Abrir la captura actual en grande.")

            # 3) Barra de acciones principales con jerarquía visual clara (H4, H5, H6, H10)
            controls = tk.Frame(self.root, bg=bg)
            controls.pack(fill="x", padx=12, pady=(8, 6))
            self._controls_row = controls

            btn_style = {
                "bg": "#21262d",
                "fg": fg,
                "activebackground": "#30363d",
                "activeforeground": fg,
                "disabledforeground": "#66707a",
                "relief": "flat",
                "bd": 0,
                "highlightthickness": 1,
                "highlightbackground": border,
                "highlightcolor": self.FOCUS_RING,
                "padx": 10,
                "pady": 6,
                "font": (UI_FONT, 9, "bold"),
                "cursor": "hand2",
            }

            self.cal_btn = tk.Button(
                controls,
                text="Calibrar (C)",
                command=self.on_calibrate_button,
                bg=self.ACCENT,
                fg="#ffffff",
                activebackground=self.ACCENT_HOVER,
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=self.ACCENT_HOVER,
                highlightcolor="#ffffff",
                padx=12,
                pady=6,
                font=(UI_FONT, 9, "bold"),
                cursor="hand2",
            )
            self.cal_btn.pack(side="left", padx=(0, 6))
            self._tip(
                self.cal_btn,
                "Guarda tu postura neutra de referencia (atajo: C). Mientras calibra, pulsa para cancelar.",
            )

            self.pause_btn = tk.Button(
                controls, text="Pausar (P)", command=self.toggle_pause, **btn_style
            )
            self.pause_btn.pack(side="left", padx=(0, 6))
            self._tip(self.pause_btn, "Pausa o reanuda la vigilancia y libera la cámara (atajo: P).")

            self.video_btn = tk.Button(
                controls,
                text="Ocultar vídeo (V)",
                command=self.toggle_video,
                **btn_style,
            )
            self.video_btn.pack(side="left", padx=(0, 6))
            self._tip(
                self.video_btn,
                "Oculta o muestra la vista previa para ahorrar espacio y CPU; la detección sigue activa (V).",
            )

            self.ai_btn = tk.Button(
                controls,
                text="Revisar con IA (R)",
                command=self.review_now_with_ai,
                **btn_style,
            )
            self.ai_btn.pack(side="left", padx=(0, 6))
            self._tip(
                self.ai_btn,
                f"Envía una captura puntual a Antigravity CLI ({self.ai_model}) para valoración ergonómica (R).",
            )

            self.help_btn = tk.Button(
                controls, text="?", command=self.show_help, width=2, **btn_style
            )
            self.help_btn.pack(side="right")
            self._tip(self.help_btn, "Guía rápida, leyenda de colores, atajos y privacidad.")

            self.settings_btn = tk.Button(
                controls, text="Ajustes (A)", command=self.open_settings, **btn_style
            )
            self.settings_btn.pack(side="right", padx=(0, 6))
            self._tip(
                self.settings_btn,
                "Configura ritmo de avisos, backoff progresivo, primer aviso solo con timbre y márgenes (A).",
            )

            self.test_btn = tk.Button(
                controls, text="Probar aviso", command=self.test_alert, **btn_style
            )
            self.test_btn.pack(side="right", padx=(0, 6))
            self._tip(self.test_btn, "Simula un aviso para comprobar notificación, timbre y voz.")

            # 4) Tarjeta de ajustes agrupados (avisos + detección) (H2, H6, H8)
            settings_card = tk.Frame(
                self.root,
                bg=surface,
                padx=10,
                pady=6,
                highlightthickness=1,
                highlightbackground=border,
            )
            settings_card.pack(fill="x", padx=12, pady=(0, 6))

            options = tk.Frame(settings_card, bg=surface)
            options.pack(fill="x", pady=(0, 4))

            chk_style = {
                "bg": surface,
                "fg": fg,
                "selectcolor": "#0d1117",
                "activebackground": surface,
                "activeforeground": fg,
                "highlightthickness": 1,
                "highlightbackground": surface,
                "highlightcolor": self.FOCUS_RING,
                "font": (UI_FONT, 9),
                "cursor": "hand2",
            }

            tk.Label(
                options, text="Avisos:", bg=surface, fg=muted, font=(UI_FONT, 8, "bold")
            ).pack(side="left", padx=(0, 6))

            chk_voice = tk.Checkbutton(
                options,
                text="Voz",
                variable=self.voice_var,
                command=self._save_preferences,
                **chk_style,
            )
            chk_voice.pack(side="left")
            self._tip(chk_voice, "Lee el aviso en voz alta en español (síntesis local).")

            chk_sound = tk.Checkbutton(
                options,
                text="Timbre",
                variable=self.sound_var,
                command=self._save_preferences,
                **chk_style,
            )
            chk_sound.pack(side="left", padx=(8, 0))
            self._tip(chk_sound, "Reproduce un sonido breve antes del aviso de voz.")

            chk_ai_cal = tk.Checkbutton(
                options,
                text="Validar cal. con IA",
                variable=self.ai_on_cal_var,
                command=self._save_preferences,
                **chk_style,
            )
            chk_ai_cal.pack(side="left", padx=(8, 0))
            self._tip(
                chk_ai_cal,
                "Al guardar una calibración, pide una revisión puntual al modelo IA configurado.",
            )

            break_lbl = f"Pausa {int(self.break_minutes) if self.break_minutes > 0 else 40}m"
            self.break_chk = tk.Checkbutton(
                options,
                text=break_lbl,
                variable=self.break_var,
                command=self.toggle_break_reminder,
                **chk_style,
            )
            self.break_chk.pack(side="left", padx=(8, 0))
            self._tip(
                self.break_chk,
                "Recuerda hacer una pausa breve tras llevar este tiempo sentado de forma continua.",
            )

            options2 = tk.Frame(settings_card, bg=surface)
            options2.pack(fill="x", pady=(2, 0))

            tk.Label(
                options2, text="Sensibilidad:", bg=surface, fg=muted, font=(UI_FONT, 9)
            ).pack(side="left", padx=(0, 4))

            sens_menu = tk.OptionMenu(
                options2, self.sens_var, *PRESETS.keys(), command=self.change_sensitivity
            )
            sens_menu.configure(
                bg="#21262d",
                fg=fg,
                activebackground="#30363d",
                activeforeground=fg,
                relief="flat",
                highlightthickness=1,
                highlightbackground=border,
                highlightcolor=self.FOCUS_RING,
                font=(UI_FONT, 9),
                cursor="hand2",
            )
            sens_menu["menu"].configure(bg="#21262d", fg=fg)
            sens_menu.pack(side="left")
            self._tip(
                sens_menu,
                "alta: detecta desvíos leves • normal: equilibrada • baja: solo desvíos marcados.",
            )

            tk.Label(
                options2, text="Frecuencia:", bg=surface, fg=muted, font=(UI_FONT, 9)
            ).pack(side="left", padx=(12, 4))

            fps_menu = tk.OptionMenu(
                options2,
                self.fps_var,
                *ANALYSIS_FPS_CHOICES,
                command=self.change_analysis_fps,
            )
            fps_menu.configure(
                bg="#21262d",
                fg=fg,
                activebackground="#30363d",
                activeforeground=fg,
                relief="flat",
                highlightthickness=1,
                highlightbackground=border,
                highlightcolor=self.FOCUS_RING,
                font=(UI_FONT, 9),
                cursor="hand2",
            )
            fps_menu["menu"].configure(bg="#21262d", fg=fg)
            fps_menu.pack(side="left")
            self._tip(
                fps_menu,
                "Veces por segundo que se analiza tu postura (2 fps es ideal y gasta muy poco).",
            )
            tk.Label(options2, text="veces/s", bg=surface, fg=muted, font=(UI_FONT, 8)).pack(
                side="left", padx=(3, 0)
            )

            self.info_label = tk.Label(
                options2,
                text=self._info_text(),
                bg=surface,
                fg=muted,
                font=(UI_FONT, 8),
                anchor="e",
            )
            self.info_label.pack(side="right")

            # 5) Tarjeta de revisión ergonómica IA (ancho completo) (H2, H4, H8)
            self.ai_frame = tk.Frame(
                self.root,
                bg=surface,
                padx=12,
                pady=8,
                highlightthickness=1,
                highlightbackground=border,
            )
            self.ai_frame.pack(fill="x", padx=12, pady=(0, 6))
            self.ai_label = tk.Label(
                self.ai_frame,
                text="IA · Revisión ergonómica: pulsa «Revisar con IA (R)» o calibra (C) para valorar tu postura.",
                bg=surface,
                fg=muted,
                font=(UI_FONT, 8),
                anchor="w",
                justify="left",
                wraplength=690,
            )
            self.ai_label.pack(fill="x")

            # 6) Leyenda discreta de atajos de teclado (H6, H7)
            footer = tk.Label(
                self.root,
                text="Atajos:  C Calibrar  ·  2 Cal. M2  ·  A Ajustes  ·  P Pausar  ·  V Vídeo  ·  R Revisar IA  ·  ←/→ Capturas  ·  Esc Salir",
                bg=bg,
                fg=muted,
                font=(UI_FONT, 7),
                anchor="center",
            )
            footer.pack(fill="x", padx=12, pady=(0, 8))

        def _info_text(self, mode: Optional[str] = None) -> str:
            c1 = self.monitor.calibration
            c2 = self.monitor.secondary_calibration
            if c1 and c2:
                cal_txt = f"M{self.monitor.active_monitor} activo (M1 {c1.mode} · M2 {c2.mode})"
            elif c1:
                cal_txt = f"Calibrado ({c1.mode})"
            elif c2:
                cal_txt = f"Monitor 2 ({c2.mode})"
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
            self.root.bind("p", lambda _e: self._on_pause_key())
            self.root.bind("P", lambda _e: self._on_pause_key())
            self.root.bind("v", lambda _e: self.toggle_video())
            self.root.bind("V", lambda _e: self.toggle_video())
            self.root.bind("r", lambda _e: self.review_now_with_ai())
            self.root.bind("R", lambda _e: self.review_now_with_ai())
            self.root.bind("a", lambda _e: self.open_settings())
            self.root.bind("A", lambda _e: self.open_settings())
            self.root.bind("2", lambda _e: self.start_calibration(slot=2))
            self.root.bind("<Left>", lambda _e: self.prev_capture())
            self.root.bind("<Right>", lambda _e: self.next_capture())
            self.root.bind("q", lambda _e: self.close())
            self.root.bind("Q", lambda _e: self.close())
            self.root.bind("<Escape>", lambda _e: self._on_escape())
            self.root.bind("<Unmap>", self._on_unmap)
            self.root.bind("<Map>", self._on_map)

        def _on_unmap(self, event: object) -> None:
            if getattr(event, "widget", None) is self.root:
                self.window_visible = False

        def _on_map(self, event: object) -> None:
            if getattr(event, "widget", None) is self.root:
                self.window_visible = True

        def _is_calibrating_any(self) -> bool:
            return self.cal_countdown_end is not None or self.monitor.is_calibrating

        def _on_pause_key(self) -> None:
            if self._is_calibrating_any():
                self.cancel_calibration()
            else:
                self.toggle_pause()

        def _on_escape(self) -> None:
            if self._settings_win is not None and self._settings_win.winfo_exists():
                self._settings_win.destroy()
                self._settings_win = None
                return
            if self._help_win is not None and self._help_win.winfo_exists():
                self._help_win.destroy()
                self._help_win = None
                return
            if self._zoom_win is not None and self._zoom_win.winfo_exists():
                self._zoom_win.destroy()
                self._zoom_win = None
                return
            if self._is_calibrating_any():
                self.cancel_calibration()
                return
            self.close()

        def _draw_progress(self) -> None:
            w = max(1, self.progress_canvas.winfo_width())
            bar_w = int(w * max(0.0, min(1.0, self._progress_value)))
            self.progress_canvas.coords(self._progress_bar_id, 0, 0, bar_w, 6)
            self.progress_canvas.itemconfigure(self._progress_bar_id, fill=self._progress_color)

        def _set_banner(
            self,
            bg_color: str,
            title: str,
            detail: str,
            progress: float = 0.0,
            bar_color: str = "#6e7681",
        ) -> None:
            self.status_frame.configure(bg=bg_color)
            self._status_top.configure(bg=bg_color)
            self.status_title.configure(bg=bg_color, text=title)
            self.status_detail.configure(bg=bg_color, text=detail)
            self._progress_value = max(0.0, min(1.0, progress))
            self._progress_color = bar_color
            self._draw_progress()

        def _update_seated_badge(self, seated_seconds: float) -> None:
            self._last_seated_seconds = seated_seconds
            active_mins = (
                self.monitor.break_interval_seconds / 60.0
                if self.monitor.break_interval_seconds > 0
                else 0.0
            )
            self.seated_label.configure(text=_format_seated(seated_seconds, active_mins))

        def _update_ai_button_state(self) -> None:
            can_review = self._last_clean_frame is not None and not self.ai_busy
            self.ai_btn.configure(state="normal" if can_review else "disabled")

        def _set_cal_button_active(self, active: bool) -> None:
            if active:
                self.cal_btn.configure(
                    text="Cancelar (Esc)",
                    bg="#6e4012",
                    activebackground="#8c541a",
                    highlightbackground="#d29922",
                )
            else:
                self.cal_btn.configure(
                    text="Calibrar (C)",
                    bg=self.ACCENT,
                    activebackground=self.ACCENT_HOVER,
                    highlightbackground=self.ACCENT_HOVER,
                )

        def on_calibrate_button(self) -> None:
            if self._is_calibrating_any():
                self.cancel_calibration()
            else:
                self.start_calibration()

        def start_calibration(self, slot: int = 1) -> None:
            if self._is_calibrating_any():
                return
            if self.paused:
                self.paused = False
                self.pause_btn.configure(text="Pausar (P)")
            self._pending_cal_slot = 2 if slot == 2 else 1
            self.worst_tracker.clear()
            self.cal_countdown_end = time.monotonic() + self.cal_total_countdown
            self._set_cal_button_active(True)
            if self._pending_cal_slot == 2:
                title = "●  Preparando calibración (monitor 2)..."
                detail = "Mira cómodamente a tu segundo monitor con hombros sueltos (pulsa Esc para cancelar)."
            else:
                title = "●  Preparando calibración..."
                detail = "Siéntate cómodo, con la mirada horizontal y hombros sueltos (pulsa Esc para cancelar)."
            self._set_banner(
                "#153e66",
                title,
                detail,
                progress=0.05,
                bar_color="#58a6ff",
            )

        def clear_secondary_calibration(self) -> None:
            try:
                CALIBRATION_M2_PATH.unlink(missing_ok=True)
            except OSError:
                pass
            self.calibration_m2 = None
            self.monitor.clear_secondary_calibration()
            self._last_active_monitor = self.monitor.active_monitor
            self.info_label.configure(text=self._info_text())

        def cancel_calibration(self) -> None:
            self.cal_countdown_end = None
            if self.monitor.is_calibrating:
                self.monitor.cancel_calibration()
            self._set_cal_button_active(False)
            self._set_banner(
                "#21262d",
                "○  Calibración cancelada",
                "Se mantiene tu referencia anterior.",
                progress=0.0,
            )

        def toggle_pause(self) -> None:
            self.paused = not self.paused
            if self.paused:
                self.cal_countdown_end = None
                if self.monitor.is_calibrating:
                    self.monitor.cancel_calibration()
                self._set_cal_button_active(False)
                self.monitor.reset_timers()
                self.worst_tracker.clear()
                self.pause_btn.configure(text="Reanudar (P)")
                self._set_banner(
                    "#21262d",
                    "⏸  En pausa",
                    "Pulsa P o Reanudar para seguir vigilando tu postura.",
                )
            else:
                self.pause_btn.configure(text="Pausar (P)")
                self._set_banner("#21262d", "○  Reanudando...", "Analizando postura...")

        def _save_preferences(self) -> None:
            self.prefs = UserPreferences(
                voice=bool(self.voice_var.get()),
                sound=bool(self.sound_var.get()),
                ai_on_cal=bool(self.ai_on_cal_var.get()),
                break_enabled=bool(self.break_var.get()),
                sensitivity=self.monitor.sensitivity,
                analysis_fps=self.analysis_fps,
                show_video=bool(self.show_video),
                grace_seconds=self.monitor.grace_seconds,
                cooldown_seconds=self.monitor.cooldown_seconds,
                recovery_seconds=self.monitor.recovery_seconds,
                backoff_enabled=self.monitor.backoff_enabled,
                cooldown_max_seconds=self.monitor.cooldown_max_seconds,
                severity_weighted_grace=self.monitor.severity_weighted_grace,
                soft_first_alert=self.monitor.soft_first_alert,
                shoulder_margin_scale=self.monitor.shoulder_margin_scale,
                combined_enabled=self.monitor.combined_enabled,
                combined_sum_threshold=self.monitor.combined_sum_threshold,
                break_minutes=self.break_minutes,
            )
            try:
                self.prefs.save(CONFIG_PATH)
            except OSError:
                pass

        def toggle_video(self) -> None:
            self.show_video = not self.show_video
            if self.show_video:
                self.media_row.pack(fill="x", padx=12, pady=2, before=self._controls_row)
                self.video_btn.configure(text="Ocultar vídeo (V)")
            else:
                self.media_row.pack_forget()
                self.video_btn.configure(text="Mostrar vídeo (V)")
            self._save_preferences()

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
            bgr = read_image_bgr(img_path)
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
                self._refresh_zoom_content()

        def next_capture(self) -> None:
            if self.capture_idx < len(self.captures) - 1:
                self.capture_idx += 1
                self._refresh_capture_panel()
                self._refresh_zoom_content()

        def clear_all_captures(self) -> None:
            total = len(self.captures)
            if total == 0:
                return
            confirmed = messagebox.askyesno(
                "Limpiar capturas",
                f"¿Eliminar las {total} capturas de avisos guardadas?\nEsta acción no se puede deshacer.",
                parent=self.root,
            )
            if not confirmed:
                return
            clear_captures()
            self.captures = []
            self.capture_idx = 0
            if self._zoom_win is not None and self._zoom_win.winfo_exists():
                self._zoom_win.destroy()
                self._zoom_win = None
            self._refresh_capture_panel()

        def _refresh_zoom_content(self) -> None:
            if self._zoom_win is None or not self._zoom_win.winfo_exists():
                return
            if not self.captures:
                self._zoom_win.destroy()
                self._zoom_win = None
                return
            entry = self.captures[self.capture_idx]
            img_path = CAPTURES_DIR / entry.filename
            bgr = read_image_bgr(img_path)
            if bgr is None:
                if self._zoom_img_lbl is not None:
                    self._zoom_img_lbl.configure(image="", text="Imagen no disponible")
                return
            h, w = bgr.shape[:2]
            if w > 800:
                scale = 800 / w
                bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            photo = tk.PhotoImage(data=ppm_from_rgb(rgb))
            self._zoom_photo_ref = photo
            self._zoom_win.title(f"Captura de aviso — {entry.timestamp}")
            if self._zoom_img_lbl is not None:
                self._zoom_img_lbl.configure(image=photo, text="")
                self._zoom_img_lbl.image = photo  # type: ignore[attr-defined]
            issue_txt = " • ".join(entry.issues) if entry.issues else "Mala postura detectada"
            if self._zoom_info_lbl is not None:
                self._zoom_info_lbl.configure(
                    text=f"{entry.timestamp}  |  {issue_txt}",
                    wraplength=max(400, rgb.shape[1]),
                )
            total = len(self.captures)
            if self._zoom_counter_lbl is not None:
                self._zoom_counter_lbl.configure(text=f"{self.capture_idx + 1} / {total}")
            if self._zoom_prev_btn is not None:
                self._zoom_prev_btn.configure(state="normal" if self.capture_idx > 0 else "disabled")
            if self._zoom_next_btn is not None:
                self._zoom_next_btn.configure(
                    state="normal" if self.capture_idx < total - 1 else "disabled"
                )

        def zoom_capture(self) -> None:
            if not self.captures:
                return
            if self._zoom_win is not None and self._zoom_win.winfo_exists():
                self._zoom_win.lift()
                self._zoom_win.focus_force()
                self._refresh_zoom_content()
                return

            win = tk.Toplevel(self.root)
            win.configure(bg=self.BG)
            win.bind("<Escape>", lambda _e: self._on_escape())
            win.bind("<Left>", lambda _e: self.prev_capture())
            win.bind("<Right>", lambda _e: self.next_capture())
            self._zoom_win = win

            self._zoom_img_lbl = tk.Label(win, bg="#0a0d12", fg=self.MUTED, font=(UI_FONT, 10))
            self._zoom_img_lbl.pack(padx=10, pady=(10, 6))

            self._zoom_info_lbl = tk.Label(
                win,
                bg=self.BG,
                fg=self.FG,
                font=(UI_FONT, 10),
                justify="center",
            )
            self._zoom_info_lbl.pack(padx=10, pady=(0, 8))

            nav = tk.Frame(win, bg=self.BG)
            nav.pack(fill="x", padx=10, pady=(0, 10))
            zbtn = {
                "bg": "#21262d",
                "fg": self.FG,
                "activebackground": "#30363d",
                "activeforeground": self.FG,
                "disabledforeground": "#5c6670",
                "relief": "flat",
                "highlightthickness": 1,
                "highlightbackground": self.BORDER,
                "padx": 10,
                "pady": 4,
                "font": (UI_FONT, 9, "bold"),
                "cursor": "hand2",
            }
            self._zoom_prev_btn = tk.Button(nav, text="◀ Más reciente", command=self.prev_capture, **zbtn)
            self._zoom_prev_btn.pack(side="left")
            self._zoom_counter_lbl = tk.Label(nav, bg=self.BG, fg=self.MUTED, font=(UI_FONT, 9))
            self._zoom_counter_lbl.pack(side="left", expand=True)
            self._zoom_next_btn = tk.Button(nav, text="Anterior ▶", command=self.next_capture, **zbtn)
            self._zoom_next_btn.pack(side="right")

            self._refresh_zoom_content()

        def open_settings(self) -> None:
            if self._settings_win is not None and self._settings_win.winfo_exists():
                self._settings_win.lift()
                self._settings_win.focus_force()
                return

            win = tk.Toplevel(self.root)
            win.title("Ajustes de avisos — Monitor de Postura")
            win.configure(bg=self.BG)
            win.resizable(False, False)
            win.bind("<Escape>", lambda _e: self._on_escape())
            self._settings_win = win

            def _close_win() -> None:
                if self._settings_win is not None and self._settings_win.winfo_exists():
                    self._settings_win.destroy()
                self._settings_win = None

            win.protocol("WM_DELETE_WINDOW", _close_win)

            body = tk.Frame(
                win,
                bg=self.SURFACE,
                padx=16,
                pady=14,
                highlightthickness=1,
                highlightbackground=self.BORDER,
            )
            body.pack(padx=12, pady=12, fill="both", expand=True)

            tk.Label(
                body,
                text="Ajustes de avisos y detección",
                bg=self.SURFACE,
                fg=self.FG,
                font=(UI_FONT, 12, "bold"),
                anchor="w",
            ).pack(fill="x", pady=(0, 2))
            tk.Label(
                body,
                text="Pensado para usar el monitor durante horas sin fatiga de alarmas. Los cambios se guardan en configuracion.json.",
                bg=self.SURFACE,
                fg=self.MUTED,
                font=(UI_FONT, 8),
                anchor="w",
                wraplength=490,
                justify="left",
            ).pack(fill="x", pady=(0, 10))

            # Variables locales del modal
            grace_var = tk.StringVar(value=f"{self.monitor.grace_seconds:.0f}")
            cooldown_var = tk.StringVar(value=f"{self.monitor.cooldown_seconds:.0f}")
            recovery_var = tk.StringVar(value=f"{self.monitor.recovery_seconds:.0f}")
            backoff_var = tk.BooleanVar(value=self.monitor.backoff_enabled)
            cooldown_max_var = tk.StringVar(value=f"{self.monitor.cooldown_max_seconds:.0f}")
            break_min_var = tk.StringVar(value=f"{self.break_minutes:.0f}")
            sev_grace_var = tk.BooleanVar(value=self.monitor.severity_weighted_grace)
            soft_first_var = tk.BooleanVar(value=self.monitor.soft_first_alert)
            sh_margin_var = tk.StringVar(value=f"{self.monitor.shoulder_margin_scale:.1f}")
            combined_var = tk.BooleanVar(value=self.monitor.combined_enabled)
            combined_sum_var = tk.StringVar(value=f"{self.monitor.combined_sum_threshold:.2f}")

            spin_style = {
                "bg": "#0d1117",
                "fg": self.FG,
                "buttonbackground": "#21262d",
                "insertbackground": self.FG,
                "relief": "flat",
                "highlightthickness": 1,
                "highlightbackground": self.BORDER,
                "highlightcolor": self.FOCUS_RING,
                "disabledbackground": "#161b22",
                "disabledforeground": "#5c6670",
                "font": (UI_FONT, 9),
                "width": 7,
                "justify": "right",
            }
            chk_style = {
                "bg": self.SURFACE,
                "fg": self.FG_SOFT,
                "selectcolor": "#0d1117",
                "activebackground": self.SURFACE,
                "activeforeground": self.FG,
                "highlightthickness": 1,
                "highlightbackground": self.SURFACE,
                "highlightcolor": self.FOCUS_RING,
                "font": (UI_FONT, 9),
                "cursor": "hand2",
                "anchor": "w",
            }
            pbtn_style = {
                "bg": "#21262d",
                "fg": self.FG,
                "activebackground": "#30363d",
                "activeforeground": self.FG,
                "relief": "flat",
                "highlightthickness": 1,
                "highlightbackground": self.BORDER,
                "highlightcolor": self.FOCUS_RING,
                "padx": 10,
                "pady": 4,
                "font": (UI_FONT, 8, "bold"),
                "cursor": "hand2",
            }

            def _safe_float(raw: str, fallback: float) -> float:
                try:
                    return float(str(raw).replace(",", ".").strip())
                except ValueError:
                    return fallback

            def _update_summary() -> None:
                cmax_spin.configure(state="normal" if backoff_var.get() else "disabled")
                comb_spin.configure(state="normal" if combined_var.get() else "disabled")

                margin = max(1.0, min(2.5, _safe_float(sh_margin_var.get(), self.monitor.shoulder_margin_scale)))
                preset = PRESETS.get(self.monitor.sensitivity, PRESETS["normal"])
                eff_sh_pct = preset.shrug_neck_drop_pct * margin * 100.0
                sh_hint_lbl.configure(
                    text=f"→ {eff_sh_pct:.1f}% en «{self.monitor.sensitivity}»"
                )

                g = max(5.0, _safe_float(grace_var.get(), self.monitor.grace_seconds))
                cd = max(15.0, _safe_float(cooldown_var.get(), self.monitor.cooldown_seconds))
                cmax = max(cd, _safe_float(cooldown_max_var.get(), self.monitor.cooldown_max_seconds))
                mode_txt = "solo timbre" if soft_first_var.get() else "aviso completo"
                sev_txt = " (ajustado por severidad)" if sev_grace_var.get() else ""
                if backoff_var.get() and cmax > cd:
                    steps = [cd]
                    cur = cd
                    while cur < cmax and len(steps) < 3:
                        cur = min(cmax, cur * 2.0)
                        steps.append(cur)
                    seq = " → ".join(f"{s / 60.0:.0f} min" if s >= 60 else f"{s:.0f} s" for s in steps)
                    cd_txt = f"espera progresiva ({seq})"
                else:
                    cd_label = f"{cd / 60.0:.1f} min" if cd >= 60 else f"{cd:.0f} s"
                    cd_txt = f"repetición cada {cd_label}"
                summary_lbl.configure(
                    text=f"Resumen: 1.º {mode_txt} a los ~{g:.0f} s{sev_txt}; luego {cd_txt}."
                )

            def _apply_profile(name: str) -> None:
                prof = ALERT_PROFILES.get(name)
                if not prof:
                    return
                grace_var.set(f"{float(prof['grace_seconds']):.0f}")
                cooldown_var.set(f"{float(prof['cooldown_seconds']):.0f}")
                recovery_var.set(f"{float(prof['recovery_seconds']):.0f}")
                backoff_var.set(bool(prof["backoff_enabled"]))
                cooldown_max_var.set(f"{float(prof['cooldown_max_seconds']):.0f}")
                sev_grace_var.set(bool(prof["severity_weighted_grace"]))
                soft_first_var.set(bool(prof["soft_first_alert"]))
                sh_margin_var.set(f"{float(prof['shoulder_margin_scale']):.1f}")
                combined_var.set(bool(prof["combined_enabled"]))
                combined_sum_var.set(f"{float(prof['combined_sum_threshold']):.2f}")
                _update_summary()

            # 1) Perfiles rápidos
            tk.Label(
                body, text="Perfil rápido de avisos", bg=self.SURFACE, fg="#58a6ff",
                font=(UI_FONT, 9, "bold"), anchor="w"
            ).pack(fill="x", pady=(0, 4))
            prof_row = tk.Frame(body, bg=self.SURFACE)
            prof_row.pack(fill="x", pady=(0, 10))
            tk.Button(
                prof_row, text="Pruebas / Frecuente",
                command=lambda: _apply_profile("frecuente"), **pbtn_style
            ).pack(side="left", padx=(0, 6))
            tk.Button(
                prof_row, text="Jornada (recomendado)",
                command=lambda: _apply_profile("jornada"),
                bg="#153e66", fg="#d2e9ff", activebackground="#1f5388", activeforeground="#ffffff",
                relief="flat", highlightthickness=1, highlightbackground="#388bfd",
                padx=10, pady=4, font=(UI_FONT, 8, "bold"), cursor="hand2",
            ).pack(side="left", padx=(0, 6))
            tk.Button(
                prof_row, text="Muy relajado",
                command=lambda: _apply_profile("relajado"), **pbtn_style
            ).pack(side="left")

            # 2) Ritmo de avisos
            tk.Label(
                body, text="Ritmo de avisos", bg=self.SURFACE, fg="#58a6ff",
                font=(UI_FONT, 9, "bold"), anchor="w"
            ).pack(fill="x", pady=(2, 4))
            grid1 = tk.Frame(body, bg=self.SURFACE)
            grid1.pack(fill="x", pady=(0, 6))

            def _row_spin(parent: tk.Frame, row: int, label: str, var: tk.StringVar,
                          lo: float, hi: float, inc: float, fmt: str = "") -> tk.Spinbox:
                tk.Label(
                    parent, text=label, bg=self.SURFACE, fg=self.FG_SOFT,
                    font=(UI_FONT, 9), anchor="w"
                ).grid(row=row, column=0, sticky="w", pady=2, padx=(0, 12))
                kw: dict[str, object] = {
                    "from_": lo, "to": hi, "increment": inc, "textvariable": var,
                    "command": _update_summary, **spin_style
                }
                if fmt:
                    kw["format"] = fmt
                sp = tk.Spinbox(parent, **kw)
                sp.grid(row=row, column=1, sticky="e", pady=2)
                sp.bind("<KeyRelease>", lambda _e: _update_summary())
                return sp

            _row_spin(grid1, 0, "Tiempo de gracia antes del aviso (s):", grace_var, 5, 600, 5)
            _row_spin(grid1, 1, "Espera mínima global entre avisos (s):", cooldown_var, 15, 3600, 15)
            _row_spin(grid1, 2, "Recuperación para reiniciar episodio (s):", recovery_var, 1, 60, 1)
            _row_spin(grid1, 3, "Recordatorio de pausa activa (min, 0=off):", break_min_var, 0, 180, 5)
            grid1.columnconfigure(0, weight=1)

            bk_row = tk.Frame(body, bg=self.SURFACE)
            bk_row.pack(fill="x", pady=(0, 8))
            tk.Checkbutton(
                bk_row,
                text="Espaciado progresivo si persiste (backoff ×2)",
                variable=backoff_var,
                command=_update_summary,
                **chk_style,
            ).pack(side="left")
            tk.Label(
                bk_row, text="Tope (s):", bg=self.SURFACE, fg=self.MUTED, font=(UI_FONT, 8)
            ).pack(side="right", padx=(6, 0))
            cmax_spin = tk.Spinbox(
                bk_row, from_=60, to=7200, increment=60,
                textvariable=cooldown_max_var, command=_update_summary, **spin_style
            )
            cmax_spin.pack(side="right")
            cmax_spin.bind("<KeyRelease>", lambda _e: _update_summary())

            # 3) Escalado e intensidad
            tk.Label(
                body, text="Escalado e intensidad", bg=self.SURFACE, fg="#58a6ff",
                font=(UI_FONT, 9, "bold"), anchor="w"
            ).pack(fill="x", pady=(2, 4))
            tk.Checkbutton(
                body,
                text="Adaptar gracia a la severidad (leve tarda más, marcado antes)",
                variable=sev_grace_var,
                command=_update_summary,
                **chk_style,
            ).pack(fill="x", pady=1)
            tk.Checkbutton(
                body,
                text="Primer aviso del episodio solo con timbre (sin voz)",
                variable=soft_first_var,
                command=_update_summary,
                **chk_style,
            ).pack(fill="x", pady=(1, 8))

            # 4) Márgenes de detección
            tk.Label(
                body, text="Márgenes de detección (movimiento natural)", bg=self.SURFACE, fg="#58a6ff",
                font=(UI_FONT, 9, "bold"), anchor="w"
            ).pack(fill="x", pady=(2, 4))
            sh_row = tk.Frame(body, bg=self.SURFACE)
            sh_row.pack(fill="x", pady=2)
            tk.Label(
                sh_row, text="Margen para «Hombros tensos / subidos» (×):",
                bg=self.SURFACE, fg=self.FG_SOFT, font=(UI_FONT, 9), anchor="w"
            ).pack(side="left")
            sh_hint_lbl = tk.Label(
                sh_row, text="", bg=self.SURFACE, fg=self.MUTED, font=(UI_FONT, 8)
            )
            sh_hint_lbl.pack(side="right", padx=(8, 0))
            sh_spin = tk.Spinbox(
                sh_row, from_=1.0, to=2.5, increment=0.1, format="%.1f",
                textvariable=sh_margin_var, command=_update_summary, **spin_style
            )
            sh_spin.pack(side="right")
            sh_spin.bind("<KeyRelease>", lambda _e: _update_summary())

            comb_row = tk.Frame(body, bg=self.SURFACE)
            comb_row.pack(fill="x", pady=(2, 8))
            tk.Checkbutton(
                comb_row,
                text="Evaluación combinada multipunto",
                variable=combined_var,
                command=_update_summary,
                **chk_style,
            ).pack(side="left")
            comb_spin = tk.Spinbox(
                comb_row, from_=1.40, to=2.20, increment=0.05, format="%.2f",
                textvariable=combined_sum_var, command=_update_summary, **spin_style
            )
            comb_spin.pack(side="right")
            comb_spin.bind("<KeyRelease>", lambda _e: _update_summary())
            tk.Label(
                comb_row, text="Umbral:", bg=self.SURFACE, fg=self.MUTED, font=(UI_FONT, 8)
            ).pack(side="right", padx=(6, 4))

            # 5) Segundo monitor (2 pantallas)
            tk.Label(
                body, text="Segundo monitor (2 pantallas)", bg=self.SURFACE, fg="#58a6ff",
                font=(UI_FONT, 9, "bold"), anchor="w"
            ).pack(fill="x", pady=(2, 4))
            m2_row = tk.Frame(body, bg=self.SURFACE)
            m2_row.pack(fill="x", pady=(0, 8))
            m2_status_lbl = tk.Label(
                m2_row, text="", bg=self.SURFACE, fg=self.FG_SOFT, font=(UI_FONT, 9), anchor="w"
            )
            m2_status_lbl.pack(side="left", fill="x", expand=True)

            def _refresh_m2_row() -> None:
                c2 = self.monitor.secondary_calibration
                if c2 is not None:
                    m2_status_lbl.configure(text=f"Monitor 2: calibrado ({c2.mode})")
                    m2_del_btn.configure(state="normal")
                else:
                    m2_status_lbl.configure(text="Monitor 2: sin calibrar")
                    m2_del_btn.configure(state="disabled")

            def _cal_m2() -> None:
                _close_win()
                self.start_calibration(slot=2)

            def _del_m2() -> None:
                self.clear_secondary_calibration()
                _refresh_m2_row()

            m2_del_btn = tk.Button(
                m2_row,
                text="Borrar monitor 2",
                command=_del_m2,
                bg="#21262d",
                fg="#ff9b96",
                activebackground="#4c1f1f",
                activeforeground="#ffd8d6",
                disabledforeground="#5c6670",
                relief="flat",
                highlightthickness=1,
                highlightbackground=self.BORDER,
                highlightcolor="#f85149",
                padx=8,
                pady=4,
                font=(UI_FONT, 8, "bold"),
                cursor="hand2",
            )
            m2_del_btn.pack(side="right")
            tk.Button(
                m2_row,
                text="Calibrar monitor 2 (2)",
                command=_cal_m2,
                **pbtn_style,
            ).pack(side="right", padx=(0, 6))
            _refresh_m2_row()

            # 6) Resumen en vivo
            summary_lbl = tk.Label(
                body,
                text="",
                bg="#0d1117",
                fg="#d2e9ff",
                font=(UI_FONT, 8),
                anchor="w",
                justify="left",
                wraplength=480,
                padx=10,
                pady=7,
                highlightthickness=1,
                highlightbackground="#1f3b5c",
            )
            summary_lbl.pack(fill="x", pady=(2, 12))

            def _apply_and_save() -> None:
                raw = {
                    "voice": bool(self.voice_var.get()),
                    "sound": bool(self.sound_var.get()),
                    "ai_on_cal": bool(self.ai_on_cal_var.get()),
                    "sensitivity": self.monitor.sensitivity,
                    "analysis_fps": self.analysis_fps,
                    "show_video": bool(self.show_video),
                    "grace_seconds": _safe_float(grace_var.get(), self.monitor.grace_seconds),
                    "cooldown_seconds": _safe_float(cooldown_var.get(), self.monitor.cooldown_seconds),
                    "recovery_seconds": _safe_float(recovery_var.get(), self.monitor.recovery_seconds),
                    "backoff_enabled": bool(backoff_var.get()),
                    "cooldown_max_seconds": _safe_float(cooldown_max_var.get(), self.monitor.cooldown_max_seconds),
                    "severity_weighted_grace": bool(sev_grace_var.get()),
                    "soft_first_alert": bool(soft_first_var.get()),
                    "shoulder_margin_scale": _safe_float(sh_margin_var.get(), self.monitor.shoulder_margin_scale),
                    "combined_enabled": bool(combined_var.get()),
                    "combined_sum_threshold": _safe_float(combined_sum_var.get(), self.monitor.combined_sum_threshold),
                    "break_minutes": _safe_float(break_min_var.get(), self.break_minutes),
                    "break_enabled": bool(self.break_var.get()) and _safe_float(break_min_var.get(), self.break_minutes) > 0,
                }
                new_prefs = UserPreferences.from_dict(raw)
                self.break_minutes = new_prefs.break_minutes
                self.break_var.set(new_prefs.break_enabled)
                self.break_chk.configure(
                    text=f"Pausa {int(self.break_minutes) if self.break_minutes > 0 else 40}m"
                )
                self.monitor.apply_preferences(new_prefs)
                self._update_seated_badge(self._last_seated_seconds)
                self.info_label.configure(text=self._info_text())
                self._save_preferences()
                _close_win()

            # 6) Botones inferiores
            btn_row = tk.Frame(body, bg=self.SURFACE)
            btn_row.pack(fill="x")
            tk.Button(
                btn_row,
                text="Restablecer recomendados",
                command=lambda: _apply_profile("jornada"),
                **pbtn_style,
            ).pack(side="left")
            tk.Button(
                btn_row,
                text="Aplicar y guardar",
                command=_apply_and_save,
                bg=self.ACCENT,
                fg="#ffffff",
                activebackground=self.ACCENT_HOVER,
                activeforeground="#ffffff",
                relief="flat",
                highlightthickness=1,
                highlightbackground=self.ACCENT_HOVER,
                padx=12,
                pady=5,
                font=(UI_FONT, 9, "bold"),
                cursor="hand2",
            ).pack(side="right")
            tk.Button(
                btn_row,
                text="Cancelar (Esc)",
                command=_close_win,
                **pbtn_style,
            ).pack(side="right", padx=(0, 6))

            _update_summary()

        def show_help(self) -> None:
            if self._help_win is not None and self._help_win.winfo_exists():
                self._help_win.lift()
                self._help_win.focus_force()
                return
            win = tk.Toplevel(self.root)
            win.title("Ayuda — Monitor de Postura")
            win.configure(bg=self.BG)
            win.resizable(False, False)
            win.bind("<Escape>", lambda _e: self._on_escape())
            self._help_win = win

            body = tk.Frame(win, bg=self.SURFACE, padx=16, pady=14, highlightthickness=1, highlightbackground=self.BORDER)
            body.pack(padx=12, pady=12, fill="both", expand=True)

            tk.Label(
                body, text="Guía rápida", bg=self.SURFACE, fg=self.FG, font=(UI_FONT, 12, "bold"), anchor="w"
            ).pack(fill="x", pady=(0, 8))

            sections = [
                ("Cómo calibrar (C)",
                 "Siéntate cómodo apoyado en el respaldo, hombros sueltos y mirada horizontal al monitor. Pulsa C y quédate quieto unos segundos."),
                ("Colores y símbolos de estado",
                 "✓ Verde: postura correcta  ·  ⚠ Ámbar: atención (acumulando tiempo hacia el aviso)  ·  ! Rojo: aviso activo  ·  ● Azul: calibrando  ·  ○/⏸ Gris: sin persona o pausa."),
                ("Capturas y avisos",
                 f"El tiempo de gracia ({int(self.monitor.grace_seconds)} s), la espera mínima ({int(self.monitor.cooldown_seconds)} s), el backoff progresivo y el primer aviso solo con timbre se configuran en Ajustes (A). Al avisar se guarda el peor momento del episodio (hasta 20 recientes)."),
                ("Privacidad",
                 "La vigilancia continua ocurre 100 % en tu equipo. Solo se envía una foto temporal a la IA si activas «Validar cal. con IA» o pulsas «Revisar con IA (R)», y se borra al instante."),
                ("Atajos de teclado",
                 "C Calibrar · 2 Calibrar monitor 2 · A Ajustes · P Pausar/Reanudar · V Ocultar/Mostrar vídeo · R Revisar IA · ←/→ Navegar capturas · Esc Cerrar/Salir · Tab Navegar controles."),
            ]
            for title, text in sections:
                tk.Label(
                    body, text=title, bg=self.SURFACE, fg="#58a6ff", font=(UI_FONT, 9, "bold"), anchor="w"
                ).pack(fill="x", pady=(6, 1))
                tk.Label(
                    body, text=text, bg=self.SURFACE, fg=self.FG_SOFT, font=(UI_FONT, 9),
                    anchor="w", justify="left", wraplength=440,
                ).pack(fill="x")

            tk.Button(
                body, text="Cerrar (Esc)", command=win.destroy,
                bg="#21262d", fg=self.FG, activebackground="#30363d", activeforeground=self.FG,
                relief="flat", highlightthickness=1, highlightbackground=self.BORDER,
                padx=14, pady=5, font=(UI_FONT, 9, "bold"), cursor="hand2",
            ).pack(anchor="e", pady=(12, 0))

        def toggle_break_reminder(self) -> None:
            mins = self.break_minutes if self.break_minutes > 0 else 40.0
            self.monitor.break_interval_seconds = mins * 60.0 if self.break_var.get() else 0.0
            self._update_seated_badge(self._last_seated_seconds)
            self._save_preferences()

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
                    "#3b2e12",
                    "#ffe3a3",
                    "⚠  IA: todavía no hay imagen de la cámara. Espera un instante y vuelve a intentarlo.",
                )
                return
            if self.ai_busy:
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
                self.ai_busy = True
                self._update_ai_button_state()
                self._set_ai_box(
                    "#153e66",
                    "#d2e9ff",
                    "●  IA · Analizando tu postura con enfoque ergonómico (~5–10 s)...",
                )

        def review_now_with_ai(self) -> None:
            if self._last_clean_frame is None or self.ai_busy:
                return
            self._trigger_ai_review(is_calibration=False)

        def _on_ai_review(self, result: AIReviewResult, is_calibration: bool = False) -> None:
            if self.closed:
                return
            self.ai_busy = False
            self._update_ai_button_state()
            palette = {
                "buena": ("#14462a", "#d2f7dc", "✓ BUENA"),
                "mejorable": ("#3b2e12", "#ffe3a3", "⚠ MEJORABLE"),
                "incorrecta": ("#4c1f1f", "#ffd8d6", "! INCORRECTA"),
                "error": ("#21262d", "#d2dae3", "○ ERROR"),
            }
            bg_c, fg_c, tag = palette.get(result.calidad, palette["error"])
            tips = (" • " + " ".join(result.consejos[:2])) if result.consejos else ""
            self._set_ai_box(bg_c, fg_c, f"IA [{tag}]: {result.resumen}{tips}")
            if result.ok and not is_calibration and self.voice_var.get():
                speak_text_async(result.resumen)

        def change_sensitivity(self, value: str) -> None:
            if value in PRESETS:
                self.monitor.sensitivity = value
                self._save_preferences()

        def change_analysis_fps(self, value: str) -> None:
            try:
                self.analysis_fps = min(15.0, max(0.5, float(value)))
            except ValueError:
                return
            self._save_preferences()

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
                cam_lbl = _camera_label(idx, name)
                self._set_banner(
                    "#21262d",
                    "○  Sin webcam disponible",
                    f"No hay señal en {cam_lbl}. Conecta tu webcam o comprueba permisos.",
                )
                if self.show_video:
                    self._show_canvas_message(
                        f"Esperando webcam física ({cam_lbl}).\n"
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
                        "#21262d",
                        "○  Esperando imagen de la cámara...",
                        f"No llegan fotogramas desde {self.cam_name}. Comprueba que no esté en uso y reintentando...",
                    )
                    if render_video:
                        self._show_canvas_message(
                            f"Sin fotogramas desde {self.cam_name}.\nReintentando conexión..."
                        )
                else:
                    frame = cv2.flip(frame, 1)
                    self._last_clean_frame = frame
                    self._update_ai_button_state()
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
                                    calibration=self.monitor.active_calibration,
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
                            pct = 0.5 * (1.0 - rem / max(0.1, self.cal_total_countdown))
                            slot_lbl = " (monitor 2)" if self._pending_cal_slot == 2 else ""
                            cal_hint = (
                                "Mira cómodamente a tu segundo monitor con hombros sueltos (Esc cancela)."
                                if self._pending_cal_slot == 2
                                else "Mantén la espalda cómoda, hombros sueltos y mirada horizontal (Esc cancela)."
                            )
                            self._set_banner(
                                "#153e66",
                                f"●  Calibrando{slot_lbl} en {rem:.1f} s...",
                                cal_hint,
                                progress=pct,
                                bar_color="#58a6ff",
                            )
                            if render_video:
                                self._render_frame(
                                    draw_overlay(frame, landmarks, None, "calibrando")
                                )
                            self._after_id = self.root.after(delay_ms, self._tick)
                            return
                        self.cal_countdown_end = None
                        self.monitor.start_calibration(
                            now,
                            duration=self.cal_total_capture,
                            slot=self._pending_cal_slot,
                        )

                    if self.monitor.is_calibrating:
                        self._cached_status = "calibrando"
                        self._cached_eval = None
                        self.monitor.add_calibration_sample(metrics)
                        rem = self.monitor.calibration_remaining(now)
                        slot = self.monitor.calibrating_slot
                        if rem <= 0:
                            cal = self.monitor.finish_calibration()
                            self._set_cal_button_active(False)
                            if cal is not None:
                                if slot == 2:
                                    cal.save(CALIBRATION_M2_PATH)
                                    self.calibration_m2 = cal
                                    ok_title = "✓  Calibración de monitor 2 guardada"
                                    warn_title = "⚠  Calibración de monitor 2 guardada (con avisos)"
                                else:
                                    cal.save(CALIBRATION_PATH)
                                    self.calibration = cal
                                    ok_title = "✓  Calibración guardada"
                                    warn_title = "⚠  Calibración guardada (con avisos)"
                                self._last_active_monitor = self.monitor.active_monitor
                                cal_warns = audit_calibration(cal)
                                if cal_warns:
                                    self._set_banner(
                                        "#5c4308",
                                        warn_title,
                                        " • ".join(cal_warns)
                                        + (" — pulsa 2 si quieres repetirla." if slot == 2 else " — pulsa C si quieres repetirla."),
                                        progress=1.0,
                                        bar_color="#d29922",
                                    )
                                else:
                                    self._set_banner(
                                        "#14462a",
                                        ok_title,
                                        f"Referencia registrada en modo {cal.mode}.",
                                        progress=1.0,
                                        bar_color="#3fb950",
                                    )
                                if self.ai_on_cal_var.get():
                                    self._trigger_ai_review(is_calibration=True)
                            else:
                                retry_key = "2" if slot == 2 else "C"
                                self._set_banner(
                                    "#5c4308",
                                    "⚠  No se pudo calibrar",
                                    f"No se detectaron hombros/cabeza. Mejora la luz y vuelve a pulsar {retry_key}.",
                                )
                            self.info_label.configure(text=self._info_text())
                        else:
                            pct = 0.5 + 0.5 * (1.0 - rem / max(0.1, self.cal_total_capture))
                            slot_lbl = "monitor 2" if slot == 2 else "postura de referencia"
                            self._set_banner(
                                "#153e66",
                                f"●  Capturando {slot_lbl} ({rem:.1f} s)...",
                                "Quédate quieto un momento (pulsa Esc para cancelar).",
                                progress=pct,
                                bar_color="#58a6ff",
                            )
                        if render_video:
                            self._render_frame(
                                draw_overlay(frame, landmarks, None, "calibrando")
                            )
                    else:
                        upd = self.monitor.update(metrics, now)
                        self._update_seated_badge(upd.seated_seconds)
                        if upd.active_monitor != self._last_active_monitor:
                            self._last_active_monitor = upd.active_monitor
                            self.info_label.configure(text=self._info_text())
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
                        if upd.metrics is not None and not self.monitor.active_calibration:
                            self.info_label.configure(text=self._info_text(upd.metrics.mode))
                        if upd.status == "ok":
                            self._set_banner(
                                "#14462a",
                                "✓  Postura correcta",
                                "Cuello, cabeza y hombros bien alineados.",
                                progress=0.0,
                                bar_color="#3fb950",
                            )
                        elif upd.status == "sin_persona":
                            self._set_banner(
                                "#21262d",
                                "○  Sin persona detectada",
                                "Asegúrate de que tus hombros y cabeza aparezcan bien iluminados en cámara.",
                                progress=0.0,
                            )
                        elif upd.status == "advertencia" and upd.evaluation:
                            pct = upd.bad_elapsed / max(0.5, self.monitor.grace_seconds)
                            self._set_banner(
                                "#5c4308",
                                f"⚠  Atención — aviso en {upd.grace_remaining:.0f} s",
                                " • ".join(upd.evaluation.issues),
                                progress=pct,
                                bar_color="#d29922",
                            )
                        elif upd.status == "alerta" and upd.evaluation:
                            self._set_banner(
                                "#5e1d1d",
                                "!  Revisa tu postura",
                                " • ".join(upd.evaluation.issues),
                                progress=1.0,
                                bar_color="#f85149",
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
                                calibration=self.monitor.active_calibration,
                            )
                            saved = save_alert_capture(alert_frame, cap_eval.issues)
                            if saved is not None:
                                self.captures = load_capture_history()
                                self.capture_idx = 0
                                self._refresh_capture_panel()
                            is_soft = upd.alert_level == "suave"
                            send_alert(
                                cap_eval.issues,
                                use_notify=self.notify_enabled,
                                use_sound=True if is_soft else self.sound_var.get(),
                                use_voice=False if is_soft else self.voice_var.get(),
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
                                    calibration=self.monitor.active_calibration,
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
        default=60.0,
        help="Segundos seguidos de mala postura antes de avisar (por defecto: 60).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=180.0,
        help="Segundos mínimos globales entre avisos (por defecto: 180).",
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
        help="Desactiva las notificaciones del sistema.",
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
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    ns = parser.parse_args(raw_argv)
    cli_flags: set[str] = set()
    for token in raw_argv:
        if token.startswith("--"):
            cli_flags.add(token.split("=", 1)[0])
    ns._cli_flags = cli_flags  # type: ignore[attr-defined]
    return ns


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.headless:
        return run_headless(args)
    return run_gui(args)


if __name__ == "__main__":
    sys.exit(main())
