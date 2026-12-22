"""Lógica pura de evaluación ergonómica de postura (cuello/cervical/cabeza/hombros)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

# Índices de MediaPipe Pose Landmarker (33 puntos)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

MIN_VISIBILITY = 0.45
MIN_SHOULDER_WIDTH_PX = 20.0
MIN_FRONTAL_SHOULDER_DX_FRAC = 0.08
MIN_HEAD_TILT_SPAN_PX = 12.0
OBLIQUE_YAW_THRESHOLD = 0.18
YAW_TURN_TOLERANCE = 0.35
MONITOR_SWITCH_HYSTERESIS = 0.12
TWO_SHOULDER_MODES = ("frontal", "oblicua")

# Valores ergonómicos por defecto cuando no hay calibración guardada (modo frontal/oblicua)
DEFAULT_MIN_EAR_HEIGHT_RATIO = 0.30
DEFAULT_MIN_NOSE_HEIGHT_RATIO = 0.32
HYSTERESIS_EXIT_FACTOR = 0.85

# Perfiles rápidos de ritmo de avisos configurables por el usuario
ALERT_PROFILES: dict[str, dict[str, object]] = {
    "frecuente": {
        "grace_seconds": 30.0,
        "cooldown_seconds": 60.0,
        "recovery_seconds": 2.0,
        "backoff_enabled": False,
        "cooldown_max_seconds": 60.0,
        "severity_weighted_grace": False,
        "soft_first_alert": False,
        "shoulder_margin_scale": 1.0,
        "combined_enabled": True,
        "combined_sum_threshold": 1.48,
    },
    "jornada": {
        "grace_seconds": 60.0,
        "cooldown_seconds": 180.0,
        "recovery_seconds": 6.0,
        "backoff_enabled": True,
        "cooldown_max_seconds": 600.0,
        "severity_weighted_grace": True,
        "soft_first_alert": True,
        "shoulder_margin_scale": 1.5,
        "combined_enabled": True,
        "combined_sum_threshold": 1.65,
    },
    "relajado": {
        "grace_seconds": 90.0,
        "cooldown_seconds": 300.0,
        "recovery_seconds": 8.0,
        "backoff_enabled": True,
        "cooldown_max_seconds": 900.0,
        "severity_weighted_grace": True,
        "soft_first_alert": True,
        "shoulder_margin_scale": 1.8,
        "combined_enabled": True,
        "combined_sum_threshold": 1.80,
    },
}


class OneEuroFilter:
    """One Euro Filter (Casiez et al., CHI 2012) para eliminar jitter sin añadir retardo."""

    def __init__(
        self,
        min_cutoff: float = 0.85,
        beta: float = 4.5,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: Optional[float] = None
        self._dx: float = 0.0
        self._last_t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._last_t = None

    def filter(self, value: float, t: float) -> float:
        if self._x is None or self._last_t is None or t <= self._last_t or (t - self._last_t) > 3.5:
            self._x = float(value)
            self._dx = 0.0
            self._last_t = float(t)
            return self._x

        dt = t - self._last_t
        self._last_t = float(t)
        raw_dx = (float(value) - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * raw_dx + (1.0 - a_d) * self._dx

        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * float(value) + (1.0 - a) * self._x
        return self._x


@dataclass
class FilteredLandmark:
    """Punto 2D suavizado compatible con la interfaz de MediaPipe."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


class LandmarkSmoother:
    """Aplica instancias independientes de One Euro Filter a los puntos clave del tren superior."""

    TRACKED_INDICES = (
        NOSE,
        LEFT_EYE,
        RIGHT_EYE,
        LEFT_EAR,
        RIGHT_EAR,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
    )

    def __init__(self, min_cutoff: float = 0.85, beta: float = 4.5) -> None:
        self._filters: dict[int, tuple[OneEuroFilter, OneEuroFilter]] = {
            idx: (
                OneEuroFilter(min_cutoff=min_cutoff, beta=beta),
                OneEuroFilter(min_cutoff=min_cutoff, beta=beta),
            )
            for idx in self.TRACKED_INDICES
        }

    def reset(self) -> None:
        for fx, fy in self._filters.values():
            fx.reset()
            fy.reset()

    def smooth(
        self, landmarks: Optional[Sequence[object]], t: float
    ) -> Optional[list[object]]:
        if not landmarks or len(landmarks) <= RIGHT_SHOULDER:
            self.reset()
            return None
        out = list(landmarks)
        for idx, (fx, fy) in self._filters.items():
            lm = landmarks[idx]
            vis = _vis(lm)
            if vis < MIN_VISIBILITY:
                fx.reset()
                fy.reset()
                continue
            out[idx] = FilteredLandmark(
                x=fx.filter(float(lm.x), t),
                y=fy.filter(float(lm.y), t),
                z=float(getattr(lm, "z", 0.0) or 0.0),
                visibility=vis,
            )
        return out


def _robust_center(values: Sequence[float]) -> float:
    """Media recortada al 20% (o mediana/media en muestras pequeñas) inmune a valores atípicos."""
    if not values:
        return 0.0
    n = len(values)
    if n <= 2:
        return sum(values) / n
    ordered = sorted(float(v) for v in values)
    if n < 5:
        mid = n // 2
        return ordered[mid] if n % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])
    trim = max(1, int(n * 0.2))
    core = ordered[trim : n - trim]
    return sum(core) / len(core)


@dataclass(frozen=True)
class SensitivityPreset:
    """Umbrales de tolerancia postural."""

    shoulder_tilt_deg: float
    head_tilt_deg: float
    neck_drop_pct: float
    forward_head_pct: float
    head_shift_ratio: float
    cva_offset_deg: float
    cva_delta_deg: float
    neck_forward_deg: float
    nose_forward_delta: float
    oblique_uncal_neck_deg: float
    head_pitch_delta: float
    uncal_head_pitch: float
    head_pitch_up_delta: float
    uncal_head_pitch_up: float
    head_pitch_up_deg: float
    uncal_head_pitch_up_deg: float
    head_pitch_down_deg: float
    uncal_head_pitch_down_deg: float
    lean_closer_pct: float
    chair_slouch_drop: float
    shrug_neck_drop_pct: float
    single_shrug_drop_pct: float
    near_sh_ear_fwd_delta: float
    shoulder_protract_pct: float
    frontal_protract_width_pct: float


PRESETS: dict[str, SensitivityPreset] = {
    "alta": SensitivityPreset(
        shoulder_tilt_deg=4.5,
        head_tilt_deg=6.0,
        neck_drop_pct=0.13,
        forward_head_pct=0.13,
        head_shift_ratio=0.16,
        cva_offset_deg=18.0,
        cva_delta_deg=7.5,
        neck_forward_deg=5.0,
        nose_forward_delta=0.10,
        oblique_uncal_neck_deg=16.0,
        head_pitch_delta=0.07,
        uncal_head_pitch=0.13,
        head_pitch_up_delta=0.036,
        uncal_head_pitch_up=0.014,
        head_pitch_up_deg=7.0,
        uncal_head_pitch_up_deg=4.0,
        head_pitch_down_deg=9.0,
        uncal_head_pitch_down_deg=16.0,
        lean_closer_pct=0.11,
        chair_slouch_drop=0.085,
        shrug_neck_drop_pct=0.055,
        single_shrug_drop_pct=0.065,
        near_sh_ear_fwd_delta=0.14,
        shoulder_protract_pct=0.075,
        frontal_protract_width_pct=0.075,
    ),
    "media-alta": SensitivityPreset(
        shoulder_tilt_deg=5.5,
        head_tilt_deg=7.2,
        neck_drop_pct=0.155,
        forward_head_pct=0.155,
        head_shift_ratio=0.19,
        cva_offset_deg=21.0,
        cva_delta_deg=8.75,
        neck_forward_deg=5.8,
        nose_forward_delta=0.12,
        oblique_uncal_neck_deg=18.0,
        head_pitch_delta=0.082,
        uncal_head_pitch=0.145,
        head_pitch_up_delta=0.044,
        uncal_head_pitch_up=0.018,
        head_pitch_up_deg=8.5,
        uncal_head_pitch_up_deg=5.0,
        head_pitch_down_deg=10.5,
        uncal_head_pitch_down_deg=18.5,
        lean_closer_pct=0.13,
        chair_slouch_drop=0.100,
        shrug_neck_drop_pct=0.065,
        single_shrug_drop_pct=0.075,
        near_sh_ear_fwd_delta=0.17,
        shoulder_protract_pct=0.088,
        frontal_protract_width_pct=0.088,
    ),
    "normal": SensitivityPreset(
        shoulder_tilt_deg=6.5,
        head_tilt_deg=8.5,
        neck_drop_pct=0.18,
        forward_head_pct=0.18,
        head_shift_ratio=0.22,
        cva_offset_deg=24.0,
        cva_delta_deg=10.0,
        neck_forward_deg=6.8,
        nose_forward_delta=0.14,
        oblique_uncal_neck_deg=20.0,
        head_pitch_delta=0.095,
        uncal_head_pitch=0.16,
        head_pitch_up_delta=0.052,
        uncal_head_pitch_up=0.022,
        head_pitch_up_deg=10.0,
        uncal_head_pitch_up_deg=6.0,
        head_pitch_down_deg=12.5,
        uncal_head_pitch_down_deg=21.0,
        lean_closer_pct=0.16,
        chair_slouch_drop=0.120,
        shrug_neck_drop_pct=0.075,
        single_shrug_drop_pct=0.088,
        near_sh_ear_fwd_delta=0.20,
        shoulder_protract_pct=0.10,
        frontal_protract_width_pct=0.10,
    ),
    "baja": SensitivityPreset(
        shoulder_tilt_deg=9.0,
        head_tilt_deg=11.5,
        neck_drop_pct=0.24,
        forward_head_pct=0.24,
        head_shift_ratio=0.30,
        cva_offset_deg=32.0,
        cva_delta_deg=13.5,
        neck_forward_deg=9.5,
        nose_forward_delta=0.19,
        oblique_uncal_neck_deg=25.0,
        head_pitch_delta=0.13,
        uncal_head_pitch=0.21,
        head_pitch_up_delta=0.072,
        uncal_head_pitch_up=0.036,
        head_pitch_up_deg=13.5,
        uncal_head_pitch_up_deg=9.0,
        head_pitch_down_deg=16.5,
        uncal_head_pitch_down_deg=27.0,
        lean_closer_pct=0.21,
        chair_slouch_drop=0.155,
        shrug_neck_drop_pct=0.10,
        single_shrug_drop_pct=0.115,
        near_sh_ear_fwd_delta=0.26,
        shoulder_protract_pct=0.135,
        frontal_protract_width_pct=0.14,
    ),
}


@dataclass
class CalibrationData:
    """Línea base de la postura erguida del usuario."""

    mode: str  # "frontal", "oblicua" o "lateral"
    nose_height_ratio: float = 0.0
    ear_height_ratio: float = 0.0
    eye_shoulder_ratio: float = 0.0
    shoulder_tilt_deg: float = 0.0
    head_tilt_deg: float = 0.0
    head_shift_ratio: float = 0.0
    cva_offset_deg: float = 0.0
    neck_angle_deg: float = 0.0
    head_pitch_ratio: float = 0.0
    head_pitch_deg: Optional[float] = None
    facing_sign: int = 0
    yaw_asymmetry: float = 0.0
    left_neck_ratio: float = 0.0
    right_neck_ratio: float = 0.0
    near_sh_ear_fwd: float = 0.0
    sh_to_ear_nose_ratio: float = 0.0
    shoulder_width_norm: float = 0.0
    eye_width_norm: float = 0.0
    head_scale_norm: float = 0.0
    cervical_shift_ratio: float = 0.0
    ear_y_norm: float = 0.0
    ear_x_norm: float = 0.0
    neck_h_head: float = 0.0
    left_neck_head: float = 0.0
    right_neck_head: float = 0.0
    near_sh_ear_head_fwd: float = 0.0
    # Campos heredados para compatibilidad con archivos JSON previos
    shoulder_x_norm: float = 0.0
    shoulder_y_norm: float = 0.0
    left_shoulder_y_norm: float = 0.0
    right_shoulder_y_norm: float = 0.0
    shoulder_width_y_norm: float = 0.0
    near_shoulder_x_norm: float = 0.0

    def to_dict(self) -> dict[str, Optional[float | int | str]]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationData":
        mode = str(data.get("mode", "frontal"))
        if mode not in ("frontal", "oblicua", "lateral"):
            mode = "frontal"
        raw_pitch_deg = data.get("head_pitch_deg")
        head_pitch_deg = float(raw_pitch_deg) if raw_pitch_deg is not None else None
        return cls(
            mode=mode,
            nose_height_ratio=float(data.get("nose_height_ratio", 0.0)),
            ear_height_ratio=float(data.get("ear_height_ratio", 0.0)),
            eye_shoulder_ratio=float(data.get("eye_shoulder_ratio", 0.0)),
            shoulder_tilt_deg=float(data.get("shoulder_tilt_deg", 0.0)),
            head_tilt_deg=float(data.get("head_tilt_deg", 0.0)),
            head_shift_ratio=float(data.get("head_shift_ratio", 0.0)),
            cva_offset_deg=float(data.get("cva_offset_deg", 0.0)),
            neck_angle_deg=float(data.get("neck_angle_deg", 0.0)),
            head_pitch_ratio=float(data.get("head_pitch_ratio", 0.0)),
            head_pitch_deg=head_pitch_deg,
            facing_sign=int(data.get("facing_sign", 0)),
            yaw_asymmetry=float(data.get("yaw_asymmetry", 0.0)),
            left_neck_ratio=float(data.get("left_neck_ratio", 0.0)),
            right_neck_ratio=float(data.get("right_neck_ratio", 0.0)),
            near_sh_ear_fwd=float(data.get("near_sh_ear_fwd", 0.0)),
            sh_to_ear_nose_ratio=float(data.get("sh_to_ear_nose_ratio", 0.0)),
            shoulder_width_norm=float(data.get("shoulder_width_norm", 0.0)),
            eye_width_norm=float(data.get("eye_width_norm", 0.0)),
            head_scale_norm=float(data.get("head_scale_norm", 0.0)),
            cervical_shift_ratio=float(data.get("cervical_shift_ratio", 0.0)),
            ear_y_norm=float(data.get("ear_y_norm", 0.0)),
            ear_x_norm=float(data.get("ear_x_norm", 0.0)),
            neck_h_head=float(data.get("neck_h_head", 0.0)),
            left_neck_head=float(data.get("left_neck_head", 0.0)),
            right_neck_head=float(data.get("right_neck_head", 0.0)),
            near_sh_ear_head_fwd=float(data.get("near_sh_ear_head_fwd", 0.0)),
            shoulder_x_norm=float(data.get("shoulder_x_norm", 0.0)),
            shoulder_y_norm=float(data.get("shoulder_y_norm", 0.0)),
            left_shoulder_y_norm=float(data.get("left_shoulder_y_norm", 0.0)),
            right_shoulder_y_norm=float(data.get("right_shoulder_y_norm", 0.0)),
            shoulder_width_y_norm=float(data.get("shoulder_width_y_norm", 0.0)),
            near_shoulder_x_norm=float(data.get("near_shoulder_x_norm", 0.0)),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Optional["CalibrationData"]:
        target = Path(path)
        if not target.is_file():
            return None
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        return cls.from_dict(raw)


@dataclass
class UserPreferences:
    """Preferencias de usuario persistidas localmente en configuracion.json."""

    voice: bool = True
    sound: bool = False
    ai_on_cal: bool = True
    break_enabled: bool = True
    sensitivity: str = "normal"
    analysis_fps: float = 2.0
    show_video: bool = True
    grace_seconds: float = 60.0
    cooldown_seconds: float = 180.0
    recovery_seconds: float = 6.0
    backoff_enabled: bool = True
    cooldown_max_seconds: float = 600.0
    severity_weighted_grace: bool = True
    soft_first_alert: bool = True
    shoulder_margin_scale: float = 1.5
    combined_enabled: bool = True
    combined_sum_threshold: float = 1.65
    break_minutes: float = 40.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "UserPreferences":
        raw_sens = str(data.get("sensitivity", "normal"))
        sens = raw_sens if raw_sens in PRESETS else "normal"

        def _float(key: str, default: float, lo: float, hi: float) -> float:
            val = data.get(key, default)
            if isinstance(val, bool):
                return default
            try:
                num = float(val)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(num):
                return default
            return min(hi, max(lo, num))

        def _bool(key: str, default: bool) -> bool:
            val = data.get(key, default)
            return val if isinstance(val, bool) else default

        cooldown = _float("cooldown_seconds", 180.0, 15.0, 3600.0)
        cooldown_max = max(cooldown, _float("cooldown_max_seconds", 600.0, cooldown, 7200.0))

        return cls(
            voice=_bool("voice", True),
            sound=_bool("sound", False),
            ai_on_cal=_bool("ai_on_cal", True),
            break_enabled=_bool("break_enabled", True),
            sensitivity=sens,
            analysis_fps=_float("analysis_fps", 2.0, 0.5, 15.0),
            show_video=_bool("show_video", True),
            grace_seconds=_float("grace_seconds", 60.0, 5.0, 600.0),
            cooldown_seconds=cooldown,
            recovery_seconds=_float("recovery_seconds", 6.0, 0.5, 60.0),
            backoff_enabled=_bool("backoff_enabled", True),
            cooldown_max_seconds=cooldown_max,
            severity_weighted_grace=_bool("severity_weighted_grace", True),
            soft_first_alert=_bool("soft_first_alert", True),
            shoulder_margin_scale=_float("shoulder_margin_scale", 1.5, 1.0, 2.5),
            combined_enabled=_bool("combined_enabled", True),
            combined_sum_threshold=_float("combined_sum_threshold", 1.65, 1.40, 2.20),
            break_minutes=_float("break_minutes", 40.0, 0.0, 180.0),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "UserPreferences":
        target = Path(path)
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        return cls.from_dict(raw)


@dataclass
class PostureMetrics:
    """Métricas geométricas normalizadas en píxeles."""

    mode: str  # "frontal", "oblicua" o "lateral"
    nose_height_ratio: float = 0.0
    ear_height_ratio: float = 0.0
    eye_shoulder_ratio: float = 0.0
    shoulder_tilt_deg: float = 0.0
    head_tilt_deg: float = 0.0
    head_shift_ratio: float = 0.0
    cva_offset_deg: float = 0.0
    neck_angle_deg: float = 0.0
    head_pitch_ratio: float = 0.0
    head_pitch_deg: float = 0.0
    yaw_asymmetry: float = 0.0
    facing_sign: int = 0
    left_neck_ratio: float = 0.0
    right_neck_ratio: float = 0.0
    sh_min_ear_min_dx: float = 0.0
    sh_max_ear_max_dx: float = 0.0
    near_sh_ear_fwd: float = 0.0
    sh_to_ear_nose_ratio: float = 0.0
    shoulder_width_norm: float = 0.0
    eye_width_norm: float = 0.0
    head_scale_norm: float = 0.0
    cervical_shift_ratio: float = 0.0
    shoulder_x_norm: float = 0.0
    shoulder_y_norm: float = 0.0
    ear_x_norm: float = 0.0
    ear_y_norm: float = 0.0
    neck_h_head: float = 0.0
    left_neck_head: float = 0.0
    right_neck_head: float = 0.0
    sh_min_ear_min_head_dx: float = 0.0
    sh_max_ear_max_head_dx: float = 0.0
    near_sh_ear_head_fwd: float = 0.0
    side: str = ""  # "left" o "right" en modo lateral


@dataclass
class PostureEvaluation:
    """Resultado de evaluar un conjunto de métricas."""

    is_good: bool
    issues: list[str] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)
    severity: float = 0.0


@dataclass
class MonitorUpdate:
    """Estado actualizado tras procesar un fotograma."""

    status: str  # "ok", "advertencia", "alerta", "sin_persona", "calibrando"
    evaluation: Optional[PostureEvaluation]
    metrics: Optional[PostureMetrics]
    should_alert: bool = False
    bad_elapsed: float = 0.0
    grace_remaining: float = 0.0
    should_break_remind: bool = False
    seated_seconds: float = 0.0
    alert_level: str = "none"  # "none", "suave", "completo"
    cooldown_remaining: float = 0.0
    active_monitor: int = 1


def _vis(lm: object) -> float:
    v = getattr(lm, "visibility", None)
    if v is None:
        return 1.0
    return float(v)


def _is_visible(lm: object, min_vis: float = MIN_VISIBILITY) -> bool:
    return _vis(lm) >= min_vis


def _px(lm: object, width: float, height: float) -> tuple[float, float]:
    return (float(lm.x) * width, float(lm.y) * height)


def _pair_tilt_deg(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Ángulo de inclinación respecto a la horizontal ordenando por X."""
    if p1[0] <= p2[0]:
        left, right = p1, p2
    else:
        left, right = p2, p1
    dx = max(1e-6, abs(right[0] - left[0]))
    dy = right[1] - left[1]
    return math.degrees(math.atan2(dy, dx))


def extract_metrics(
    landmarks: Optional[Sequence[object]],
    width: int,
    height: int,
    min_vis: float = MIN_VISIBILITY,
) -> Optional[PostureMetrics]:
    """Extrae métricas posturales en modo frontal o lateral a partir de los 33 puntos."""
    if not landmarks or len(landmarks) <= RIGHT_SHOULDER or width <= 0 or height <= 0:
        return None

    nose_lm = landmarks[NOSE]
    le_lm = landmarks[LEFT_EYE]
    re_lm = landmarks[RIGHT_EYE]
    lear_lm = landmarks[LEFT_EAR]
    rear_lm = landmarks[RIGHT_EAR]
    ls_lm = landmarks[LEFT_SHOULDER]
    rs_lm = landmarks[RIGHT_SHOULDER]

    ls = _px(ls_lm, width, height)
    rs = _px(rs_lm, width, height)

    both_shoulders = _is_visible(ls_lm, min_vis) and _is_visible(rs_lm, min_vis)
    shoulder_dx = abs(ls[0] - rs[0])
    shoulder_width = math.hypot(ls[0] - rs[0], ls[1] - rs[1])

    # Modo frontal u oblicuo (30°–45°): ambos hombros visibles y suficientemente separados en X
    if (
        both_shoulders
        and shoulder_dx >= MIN_FRONTAL_SHOULDER_DX_FRAC * width
        and shoulder_width >= MIN_SHOULDER_WIDTH_PX
        and _is_visible(nose_lm, min_vis)
    ):
        nose = _px(nose_lm, width, height)
        shoulder_mid_x = (ls[0] + rs[0]) / 2.0
        shoulder_mid_y = (ls[1] + rs[1]) / 2.0

        shoulder_tilt_deg = _pair_tilt_deg(ls, rs)

        both_eyes = _is_visible(le_lm, min_vis) and _is_visible(re_lm, min_vis)
        both_ears = _is_visible(lear_lm, min_vis) and _is_visible(rear_lm, min_vis)

        head_tilt_deg = 0.0
        eye_shoulder_ratio = 0.0
        eye_width_norm = 0.0
        min_eye_span = max(24.0, 0.05 * width)
        min_ear_span = max(28.0, 0.06 * width)
        if both_eyes:
            le = _px(le_lm, width, height)
            re = _px(re_lm, width, height)
            if abs(le[0] - re[0]) >= min_eye_span:
                head_tilt_deg = _pair_tilt_deg(le, re)
            elif both_ears:
                lear_t = _px(lear_lm, width, height)
                rear_t = _px(rear_lm, width, height)
                if abs(lear_t[0] - rear_t[0]) >= min_ear_span:
                    head_tilt_deg = _pair_tilt_deg(lear_t, rear_t)
            eye_span_px = math.hypot(le[0] - re[0], le[1] - re[1])
            eye_shoulder_ratio = eye_span_px / shoulder_width
            eye_width_norm = eye_span_px / width
        elif both_ears:
            lear = _px(lear_lm, width, height)
            rear = _px(rear_lm, width, height)
            if abs(lear[0] - rear[0]) >= min_ear_span:
                head_tilt_deg = _pair_tilt_deg(lear, rear)

        if both_ears:
            lear = _px(lear_lm, width, height)
            rear = _px(rear_lm, width, height)
            ear_left, ear_right = (lear, rear) if lear[0] <= rear[0] else (rear, lear)
            ear_mid_x = (lear[0] + rear[0]) / 2.0
            ear_mid_y = (lear[1] + rear[1]) / 2.0
            ear_span_x = abs(lear[0] - rear[0])
            # Oreja más alejada de la nariz en X = oreja cercana en vista oblicua
            d_left = math.hypot(ear_left[0] - nose[0], ear_left[1] - nose[1])
            d_right = math.hypot(ear_right[0] - nose[0], ear_right[1] - nose[1])
            ear_nose_scale = max(d_left, d_right)
        elif both_eyes:
            le = _px(le_lm, width, height)
            re = _px(re_lm, width, height)
            ear_left, ear_right = (le, re) if le[0] <= re[0] else (re, le)
            ear_mid_x = (le[0] + re[0]) / 2.0
            ear_mid_y = (le[1] + re[1]) / 2.0
            ear_span_x = abs(le[0] - re[0])
            ear_nose_scale = 0.0
        else:
            ear_left = nose
            ear_right = nose
            ear_mid_x = nose[0]
            ear_mid_y = nose[1]
            ear_span_x = shoulder_width * 0.35
            ear_nose_scale = 0.0

        yaw_asymmetry = (nose[0] - ear_mid_x) / max(10.0, ear_span_x)
        is_oblique = abs(yaw_asymmetry) >= OBLIQUE_YAW_THRESHOLD
        mode = "oblicua" if is_oblique else "frontal"
        facing_sign = (1 if yaw_asymmetry > 0 else -1) if is_oblique else 0

        # En vista oblicua (~30°) la oreja lejana está ocluida tras la cara:
        # anclamos el pivote cervical un 70% a la oreja cercana visible y 30% a la lejana.
        if is_oblique and both_ears:
            near_ear, far_ear = (ear_right, ear_left) if facing_sign < 0 else (ear_left, ear_right)
            cervical_x = 0.70 * near_ear[0] + 0.30 * far_ear[0]
            cervical_y = 0.70 * near_ear[1] + 0.30 * far_ear[1]
        else:
            cervical_x = ear_mid_x
            cervical_y = ear_mid_y

        # Métricas relativas al cuerpo (invariantes a posición de silla y distancia)
        sh_left, sh_right = (ls, rs) if ls[0] <= rs[0] else (rs, ls)
        left_neck_ratio = (sh_left[1] - cervical_y) / shoulder_width
        right_neck_ratio = (sh_right[1] - cervical_y) / shoulder_width
        sh_min_ear_min_dx = (sh_left[0] - ear_left[0]) / shoulder_width
        sh_max_ear_max_dx = (sh_right[0] - ear_right[0]) / shoulder_width
        if facing_sign < 0:
            near_sh_ear_fwd = -sh_max_ear_max_dx
        elif facing_sign > 0:
            near_sh_ear_fwd = sh_min_ear_min_dx
        else:
            near_sh_ear_fwd = 0.0
        sh_to_ear_nose_ratio = (
            shoulder_width / max(10.0, ear_nose_scale) if ear_nose_scale > 0 else 0.0
        )
        shoulder_width_norm = shoulder_width / width

        # Escala rígida de cráneo (NO se encoge al subir o adelantar los hombros)
        eye_px_scale = eye_width_norm * width if eye_width_norm > 0 else 0.0
        if is_oblique and ear_nose_scale > 10.0:
            rigid_head_scale = ear_nose_scale
        elif eye_px_scale > 10.0:
            rigid_head_scale = eye_px_scale
        elif ear_nose_scale > 10.0:
            rigid_head_scale = ear_nose_scale
        else:
            rigid_head_scale = shoulder_width * 0.35
        head_scale_norm = rigid_head_scale / width

        neck_h_head = (shoulder_mid_y - cervical_y) / max(10.0, rigid_head_scale)
        left_neck_head = (sh_left[1] - cervical_y) / max(10.0, rigid_head_scale)
        right_neck_head = (sh_right[1] - cervical_y) / max(10.0, rigid_head_scale)
        sh_min_ear_min_head_dx = (sh_left[0] - ear_left[0]) / max(10.0, rigid_head_scale)
        sh_max_ear_max_head_dx = (sh_right[0] - ear_right[0]) / max(10.0, rigid_head_scale)
        if facing_sign < 0:
            near_sh_ear_head_fwd = -sh_max_ear_max_head_dx
        elif facing_sign > 0:
            near_sh_ear_head_fwd = sh_min_ear_min_head_dx
        else:
            near_sh_ear_head_fwd = 0.0

        neck_angle_deg = math.degrees(
            math.atan2(cervical_x - shoulder_mid_x, max(1.0, shoulder_mid_y - cervical_y))
        )
        head_pitch_ratio = (nose[1] - cervical_y) / shoulder_width
        if is_oblique and both_ears:
            head_pitch_deg = math.degrees(
                math.atan2(nose[1] - near_ear[1], max(10.0, abs(nose[0] - near_ear[0])))
            )
        else:
            head_pitch_deg = math.degrees(
                math.atan2(nose[1] - cervical_y, max(10.0, rigid_head_scale))
            )

        nose_height_ratio = (shoulder_mid_y - nose[1]) / shoulder_width
        ear_height_ratio = (shoulder_mid_y - cervical_y) / shoulder_width
        head_shift_ratio = (nose[0] - shoulder_mid_x) / shoulder_width
        cervical_shift_ratio = (cervical_x - shoulder_mid_x) / shoulder_width
        shoulder_x_norm = shoulder_mid_x / width
        shoulder_y_norm = shoulder_mid_y / height
        ear_x_norm = cervical_x / width
        ear_y_norm = cervical_y / height

        return PostureMetrics(
            mode=mode,
            nose_height_ratio=nose_height_ratio,
            ear_height_ratio=ear_height_ratio,
            eye_shoulder_ratio=eye_shoulder_ratio,
            shoulder_tilt_deg=shoulder_tilt_deg,
            head_tilt_deg=head_tilt_deg,
            head_shift_ratio=head_shift_ratio,
            neck_angle_deg=neck_angle_deg,
            head_pitch_ratio=head_pitch_ratio,
            head_pitch_deg=head_pitch_deg,
            yaw_asymmetry=yaw_asymmetry,
            facing_sign=facing_sign,
            left_neck_ratio=left_neck_ratio,
            right_neck_ratio=right_neck_ratio,
            sh_min_ear_min_dx=sh_min_ear_min_dx,
            sh_max_ear_max_dx=sh_max_ear_max_dx,
            near_sh_ear_fwd=near_sh_ear_fwd,
            sh_to_ear_nose_ratio=sh_to_ear_nose_ratio,
            shoulder_width_norm=shoulder_width_norm,
            eye_width_norm=eye_width_norm,
            head_scale_norm=head_scale_norm,
            cervical_shift_ratio=cervical_shift_ratio,
            shoulder_x_norm=shoulder_x_norm,
            shoulder_y_norm=shoulder_y_norm,
            ear_x_norm=ear_x_norm,
            ear_y_norm=ear_y_norm,
            neck_h_head=neck_h_head,
            left_neck_head=left_neck_head,
            right_neck_head=right_neck_head,
            sh_min_ear_min_head_dx=sh_min_ear_min_head_dx,
            sh_max_ear_max_head_dx=sh_max_ear_max_head_dx,
            near_sh_ear_head_fwd=near_sh_ear_head_fwd,
        )

    # Modo lateral / perfil: mejor par (oreja, hombro) del mismo lado visible
    candidates: list[tuple[float, str, object, object]] = []
    if _is_visible(lear_lm, min_vis) and _is_visible(ls_lm, min_vis):
        candidates.append((_vis(lear_lm) + _vis(ls_lm), "left", lear_lm, ls_lm))
    if _is_visible(rear_lm, min_vis) and _is_visible(rs_lm, min_vis):
        candidates.append((_vis(rear_lm) + _vis(rs_lm), "right", rear_lm, rs_lm))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, side, ear_lm, sh_lm = candidates[0]
        ear = _px(ear_lm, width, height)
        sh = _px(sh_lm, width, height)
        vertical = max(1.0, sh[1] - ear[1])
        horizontal = abs(ear[0] - sh[0])
        cva_offset_deg = math.degrees(math.atan2(horizontal, vertical))
        return PostureMetrics(
            mode="lateral",
            cva_offset_deg=cva_offset_deg,
            side=side,
        )

    return None


def _ref_head_scale(cal: CalibrationData) -> float:
    """Devuelve la escala rígida de cabeza de referencia (con fallback para JSON previos)."""
    if cal.head_scale_norm > 0:
        return cal.head_scale_norm
    if cal.shoulder_width_norm > 0 and cal.sh_to_ear_nose_ratio > 0:
        return cal.shoulder_width_norm / cal.sh_to_ear_nose_ratio
    return 0.0


def _apply_combined_issues(
    issues: list[str],
    factor_ratios: list[tuple[str, float]],
    active: set[str],
    sum_threshold: float = 1.48,
) -> None:
    """Detecta mala postura multipunto cuando >=2 factores ortogonales se acumulan."""
    if issues:
        return
    s_combo = HYSTERESIS_EXIT_FACTOR if len(active) >= 2 else 1.0
    eligible = [
        (label, ratio)
        for label, ratio in factor_ratios
        if ratio >= 0.68 * s_combo
    ]
    if len(eligible) < 2:
        return
    eligible.sort(key=lambda item: item[1], reverse=True)
    if eligible[0][1] + eligible[1][1] >= sum_threshold * s_combo:
        issues.append(eligible[0][0])
        issues.append(eligible[1][0])


def _check_raised_shoulders(
    metrics: PostureMetrics,
    calibration: CalibrationData,
    thr: SensitivityPreset,
    scale: float = 1.0,
    neutral_anchor: Optional[tuple[float, float, float, float]] = None,
    allow_slump: bool = True,
    shoulder_margin_scale: float = 1.0,
) -> tuple[bool, bool]:
    """Distingue hombros subidos/tensados de espalda hundida usando escala rígida de cráneo.

    Devuelve `(raised_shoulders, thoracic_slump)`.
    """
    use_rigid = (
        calibration.neck_h_head > 0
        and calibration.left_neck_head > 0
        and calibration.right_neck_head > 0
        and metrics.neck_h_head > 0
        and abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry) < 0.24
    )
    if use_rigid:
        ear_drop_pct = (calibration.neck_h_head - metrics.neck_h_head) / max(
            0.25, calibration.neck_h_head
        )
        left_drop_pct = (calibration.left_neck_head - metrics.left_neck_head) / max(
            0.25, calibration.left_neck_head
        )
        right_drop_pct = (calibration.right_neck_head - metrics.right_neck_head) / max(
            0.25, calibration.right_neck_head
        )
    else:
        if (
            calibration.ear_height_ratio <= 0
            or calibration.left_neck_ratio <= 0
            or calibration.right_neck_ratio <= 0
        ):
            return False, False
        ear_drop_pct = (calibration.ear_height_ratio - metrics.ear_height_ratio) / max(
            0.10, calibration.ear_height_ratio
        )
        left_drop_pct = (calibration.left_neck_ratio - metrics.left_neck_ratio) / max(
            0.10, calibration.left_neck_ratio
        )
        right_drop_pct = (calibration.right_neck_ratio - metrics.right_neck_ratio) / max(
            0.10, calibration.right_neck_ratio
        )

    pitch_delta = metrics.head_pitch_ratio - calibration.head_pitch_ratio
    tilt_delta = abs(metrics.shoulder_tilt_deg - calibration.shoulder_tilt_deg)
    if calibration.head_pitch_deg is not None and metrics.mode == "oblicua":
        not_looking_down = (
            metrics.head_pitch_deg - calibration.head_pitch_deg
            <= thr.head_pitch_down_deg * 0.7
        )
        not_looking_up = (
            calibration.head_pitch_deg - metrics.head_pitch_deg
            <= thr.head_pitch_up_deg * 0.7
        )
    else:
        not_looking_down = pitch_delta <= thr.head_pitch_delta * 0.7
        not_looking_up = -pitch_delta <= thr.head_pitch_up_delta * 0.7
    level_head = not_looking_down and not_looking_up

    eff_scale = scale * max(1.0, float(shoulder_margin_scale))

    # Un hombro elevado asimétricamente (ej. hombro del ratón)
    one_raised = (
        max(left_drop_pct, right_drop_pct) > thr.single_shrug_drop_pct * eff_scale
        and tilt_delta > 2.8 * scale
        and level_head
    )
    if one_raised:
        return True, False

    if not (ear_drop_pct > thr.shrug_neck_drop_pct * eff_scale and level_head):
        return False, False

    # Separar subida de hombros vs hundimiento dorsal usando ancla neutra (o calibración)
    ref_sh_y, ref_ear_y = (0.0, 0.0)
    if neutral_anchor is not None:
        _, ref_sh_y, _, ref_ear_y = neutral_anchor
    elif calibration.shoulder_y_norm > 0 and calibration.ear_y_norm > 0:
        ref_sh_y, ref_ear_y = calibration.shoulder_y_norm, calibration.ear_y_norm

    if ref_sh_y > 0 and ref_ear_y > 0 and metrics.shoulder_y_norm > 0 and metrics.ear_y_norm > 0:
        sh_up = ref_sh_y - metrics.shoulder_y_norm
        ear_down = metrics.ear_y_norm - ref_ear_y
        # Si la cabeza/tronco bajaron claramente y los hombros no subieron -> espalda hundida
        # (no si el usuario se ha reclinado cómodamente hacia atrás en el respaldo)
        if ear_down > 0.022 * scale and sh_up < ear_down * 0.5:
            return False, allow_slump

    return True, False


def evaluate_posture(
    metrics: PostureMetrics,
    calibration: Optional[CalibrationData] = None,
    sensitivity: str = "normal",
    active_issues: Optional[Sequence[str]] = None,
    neutral_anchor: Optional[tuple[float, float, float, float]] = None,
    shoulder_margin_scale: float = 1.0,
    combined_enabled: bool = True,
    combined_sum_threshold: float = 1.48,
) -> PostureEvaluation:
    """Evalúa las métricas posturales (con histéresis opcional) y devuelve avisos en español."""
    thr = PRESETS.get(sensitivity, PRESETS["normal"])
    active = set(active_issues) if active_issues else set()
    issues: list[str] = []

    def hscale(label: str) -> float:
        return HYSTERESIS_EXIT_FACTOR if label in active else 1.0

    if metrics.mode in TWO_SHOULDER_MODES:
        use_cal = calibration is not None and calibration.mode in TWO_SHOULDER_MODES

        if use_cal and calibration is not None and calibration.mode == "oblicua":
            sign = calibration.facing_sign if calibration.facing_sign != 0 else metrics.facing_sign or 1
            has_yaw_ref = calibration.yaw_asymmetry != 0.0
            yaw_delta = (
                abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry)
                if has_yaw_ref
                else 0.0
            )
            yaw_turned = (yaw_delta >= YAW_TURN_TOLERANCE) or (
                metrics.mode != calibration.mode
            )
            sh_width_change = (
                abs(metrics.shoulder_width_norm - calibration.shoulder_width_norm)
                / max(0.05, calibration.shoulder_width_norm)
                if calibration.shoulder_width_norm > 0 and metrics.shoulder_width_norm > 0
                else 0.0
            )
            torso_turned = yaw_turned and sh_width_change > 0.08
            forward_angle = metrics.neck_angle_deg * sign
            forward_angle_delta = (metrics.neck_angle_deg - calibration.neck_angle_deg) * sign
            # Usamos desplazamiento del eje cervical (inmune al giro horizontal de nariz/yaw);
            # si la calibración es antigua sin cervical_shift_ratio, descontamos el giro yaw.
            if calibration.cervical_shift_ratio != 0.0:
                cervical_fwd_delta = (
                    metrics.cervical_shift_ratio - calibration.cervical_shift_ratio
                ) * sign
            else:
                raw_nose_fwd = (metrics.head_shift_ratio - calibration.head_shift_ratio) * sign
                yaw_rot = max(0.0, (metrics.yaw_asymmetry - calibration.yaw_asymmetry) * sign)
                cervical_fwd_delta = raw_nose_fwd - yaw_rot * 0.35

            summary = {
                "cuello_deg": round(forward_angle, 1),
                "hombros_deg": round(metrics.shoulder_tilt_deg, 1),
                "cabeza_deg": round(metrics.head_tilt_deg, 1),
                "cuello_ratio": round(metrics.ear_height_ratio, 2),
                "inclinacion_cabeza": round(metrics.head_pitch_ratio, 2),
                "pitch_deg": round(metrics.head_pitch_deg, 1),
            }

            combo_factors: list[tuple[str, float]] = []

            if not yaw_turned:
                s_fwd = hscale("Cabeza adelantada (cervical)")
                if (
                    forward_angle_delta > thr.neck_forward_deg * s_fwd
                    or cervical_fwd_delta > thr.nose_forward_delta * s_fwd
                ):
                    issues.append("Cabeza adelantada (cervical)")
                r_fwd = max(
                    forward_angle_delta / thr.neck_forward_deg,
                    cervical_fwd_delta / thr.nose_forward_delta,
                )
                if r_fwd > 0:
                    combo_factors.append(("Cabeza adelantada (cervical)", r_fwd))

            s_pitch = hscale("Cuello flexionado / mirando abajo")
            if (
                calibration.head_pitch_deg is not None
                and metrics.mode == "oblicua"
                and not yaw_turned
            ):
                down_delta_deg = metrics.head_pitch_deg - calibration.head_pitch_deg
                looking_down = down_delta_deg > thr.head_pitch_down_deg * s_pitch
                r_down = down_delta_deg / thr.head_pitch_down_deg
            else:
                down_delta_r = metrics.head_pitch_ratio - calibration.head_pitch_ratio
                eff_down_thr = thr.head_pitch_delta * (1.25 if yaw_turned else 1.0)
                looking_down = down_delta_r > eff_down_thr * s_pitch
                r_down = down_delta_r / eff_down_thr
            if looking_down:
                issues.append("Cuello flexionado / mirando abajo")

            if not yaw_turned:
                s_pitch_up = hscale("Cuello extendido / mirando arriba")
                if calibration.head_pitch_deg is not None:
                    up_delta_deg = calibration.head_pitch_deg - metrics.head_pitch_deg
                    looking_up = up_delta_deg > thr.head_pitch_up_deg * s_pitch_up
                    r_up = up_delta_deg / thr.head_pitch_up_deg
                else:
                    up_delta_r = calibration.head_pitch_ratio - metrics.head_pitch_ratio
                    looking_up = up_delta_r > thr.head_pitch_up_delta * s_pitch_up
                    r_up = up_delta_r / thr.head_pitch_up_delta
                if looking_up:
                    issues.append("Cuello extendido / mirando arriba")
            else:
                r_up = 0.0

            if r_down >= r_up and r_down > 0:
                combo_factors.append(("Cuello flexionado / mirando abajo", r_down))
            elif r_up > 0:
                combo_factors.append(("Cuello extendido / mirando arriba", r_up))

            has_sh_rel_cal = (
                calibration.left_neck_ratio > 0 and calibration.right_neck_ratio > 0
            )
            tensed_shoulders, thoracic_slump = (
                _check_raised_shoulders(
                    metrics,
                    calibration,
                    thr,
                    scale=hscale("Hombros tensos / subidos"),
                    neutral_anchor=neutral_anchor,
                    allow_slump=forward_angle_delta >= -3.0,
                    shoulder_margin_scale=shoulder_margin_scale,
                )
                if has_sh_rel_cal and not yaw_turned
                else (False, False)
            )
            if tensed_shoulders:
                issues.append("Hombros tensos / subidos")

            if not torso_turned:
                s_drop = hscale("Cuello caído o hombros encogidos")
                ear_floor = calibration.ear_height_ratio * (1.0 - thr.neck_drop_pct * s_drop)
                nose_floor = calibration.nose_height_ratio * (1.0 - thr.neck_drop_pct * s_drop)
                nose_dropped = (
                    calibration.nose_height_ratio > 0 and metrics.nose_height_ratio < nose_floor
                )
                ear_dropped = (
                    calibration.ear_height_ratio > 0 and metrics.ear_height_ratio < ear_floor
                )
                if (not tensed_shoulders and (ear_dropped or nose_dropped)) or thoracic_slump:
                    issues.append("Cuello caído o hombros encogidos")

                if forward_angle_delta >= -3.0 and calibration.ear_height_ratio > 0:
                    ear_drop_r = (
                        (calibration.ear_height_ratio - metrics.ear_height_ratio)
                        / max(0.10, calibration.ear_height_ratio)
                    ) / thr.neck_drop_pct
                    nose_drop_r = (
                        (
                            (calibration.nose_height_ratio - metrics.nose_height_ratio)
                            / max(0.10, calibration.nose_height_ratio)
                        )
                        / thr.neck_drop_pct
                        if calibration.nose_height_ratio > 0
                        else 0.0
                    )
                    r_vert = max(ear_drop_r, nose_drop_r)
                    if r_vert > 0:
                        combo_factors.append(("Cuello caído o hombros encogidos", r_vert))

            if (
                has_sh_rel_cal
                and not yaw_turned
                and abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry) < 0.35
            ):
                use_rigid_fwd = (
                    calibration.neck_h_head > 0
                    and metrics.neck_h_head > 0
                )
                if use_rigid_fwd:
                    cur_near_fwd = (
                        -metrics.sh_max_ear_max_head_dx
                        if sign < 0
                        else metrics.sh_min_ear_min_head_dx
                    )
                    near_sh_delta = cur_near_fwd - calibration.near_sh_ear_head_fwd
                    fwd_thr = thr.near_sh_ear_fwd_delta
                else:
                    cur_near_fwd = (
                        -metrics.sh_max_ear_max_dx if sign < 0 else metrics.sh_min_ear_min_dx
                    )
                    near_sh_delta = cur_near_fwd - calibration.near_sh_ear_fwd
                    fwd_thr = 0.13

                sh_head_drop = 0.0
                if (
                    calibration.sh_to_ear_nose_ratio > 0
                    and metrics.sh_to_ear_nose_ratio > 0
                    and abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry) < 0.24
                ):
                    sh_head_drop = (
                        calibration.sh_to_ear_nose_ratio - metrics.sh_to_ear_nose_ratio
                    ) / max(0.5, calibration.sh_to_ear_nose_ratio)

                # Distinguir reclinación sana hacia atrás vs hombros adelantados con cabeza fija
                is_reclining_back = False
                if forward_angle_delta < -3.0:
                    ref_sh_x, ref_ear_x = (0.0, 0.0)
                    if neutral_anchor is not None:
                        ref_sh_x, _, ref_ear_x, _ = neutral_anchor
                    elif calibration.shoulder_x_norm > 0 and calibration.ear_x_norm > 0:
                        ref_sh_x, ref_ear_x = calibration.shoulder_x_norm, calibration.ear_x_norm
                    if (
                        ref_sh_x > 0
                        and ref_ear_x > 0
                        and metrics.shoulder_x_norm > 0
                        and metrics.ear_x_norm > 0
                    ):
                        sh_fwd_move = (metrics.shoulder_x_norm - ref_sh_x) * sign
                        ear_back_move = (ref_ear_x - metrics.ear_x_norm) * sign
                        is_reclining_back = ear_back_move > sh_fwd_move + 0.01
                    else:
                        is_reclining_back = True

                s_sh_fwd = hscale("Hombros adelantados / encorvados")
                if (
                    (near_sh_delta > fwd_thr * s_sh_fwd and not is_reclining_back)
                    or sh_head_drop > thr.shoulder_protract_pct * s_sh_fwd
                ):
                    issues.append("Hombros adelantados / encorvados")

                if not is_reclining_back:
                    r_protract = max(
                        near_sh_delta / max(1e-3, fwd_thr),
                        sh_head_drop / thr.shoulder_protract_pct,
                    )
                    if r_protract > 0:
                        combo_factors.append(("Hombros adelantados / encorvados", r_protract))

            ref_head_scale = _ref_head_scale(calibration)
            lean_inc = (
                (metrics.head_scale_norm - ref_head_scale) / ref_head_scale
                if ref_head_scale > 0
                and metrics.head_scale_norm > 0
                and not yaw_turned
                and abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry) < 0.24
                else 0.0
            )
            s_lean = hscale("Inclinado hacia la pantalla")
            if lean_inc > thr.lean_closer_pct * s_lean:
                issues.append("Inclinado hacia la pantalla")
            if lean_inc > 0:
                combo_factors.append(("Inclinado hacia la pantalla", lean_inc / thr.lean_closer_pct))

            slouch_drop = (
                min(
                    metrics.ear_y_norm - calibration.ear_y_norm,
                    metrics.shoulder_y_norm - calibration.shoulder_y_norm,
                )
                if calibration.ear_y_norm > 0
                and calibration.shoulder_y_norm > 0
                and metrics.ear_y_norm > 0
                and metrics.shoulder_y_norm > 0
                else 0.0
            )
            s_slouch = hscale("Espalda escurrida en la silla")
            if slouch_drop > thr.chair_slouch_drop * s_slouch:
                issues.append("Espalda escurrida en la silla")
            if slouch_drop > 0:
                combo_factors.append(("Espalda escurrida en la silla", slouch_drop / thr.chair_slouch_drop))

            if not yaw_turned:
                pitch_deg_mag = (
                    abs(metrics.head_pitch_deg - calibration.head_pitch_deg)
                    if calibration.head_pitch_deg is not None
                    else abs(metrics.head_pitch_ratio - calibration.head_pitch_ratio) * 160.0
                )
                persp_margin = pitch_deg_mag * 0.28 if abs(metrics.yaw_asymmetry) > 0.35 else 0.0
                eff_head_tilt_thr = thr.head_tilt_deg + persp_margin
                head_tilt_delta = abs(metrics.head_tilt_deg - calibration.head_tilt_deg)
                s_htilt = hscale("Cabeza inclinada lateralmente")
                if head_tilt_delta > eff_head_tilt_thr * s_htilt:
                    issues.append("Cabeza inclinada lateralmente")
                if head_tilt_delta > 0:
                    combo_factors.append(
                        ("Cabeza inclinada lateralmente", head_tilt_delta / eff_head_tilt_thr)
                    )

            sh_tilt_delta = abs(metrics.shoulder_tilt_deg - calibration.shoulder_tilt_deg)
            s_stilt = hscale("Hombros desnivelados")
            if sh_tilt_delta > thr.shoulder_tilt_deg * s_stilt:
                issues.append("Hombros desnivelados")
            if sh_tilt_delta > 0:
                combo_factors.append(("Hombros desnivelados", sh_tilt_delta / thr.shoulder_tilt_deg))

            if combined_enabled:
                _apply_combined_issues(
                    issues, combo_factors, active, sum_threshold=combined_sum_threshold
                )

            severity = max((r for _, r in combo_factors), default=0.0)
            if tensed_shoulders:
                severity = max(severity, 1.0)
            if thoracic_slump:
                severity = max(severity, 1.0)
            return PostureEvaluation(
                is_good=len(issues) == 0,
                issues=issues,
                summary=summary,
                severity=round(severity, 4),
            )

        if metrics.mode == "oblicua" and not use_cal:
            sign = metrics.facing_sign if metrics.facing_sign != 0 else 1
            forward_angle = metrics.neck_angle_deg * sign
            summary = {
                "cuello_deg": round(forward_angle, 1),
                "hombros_deg": round(metrics.shoulder_tilt_deg, 1),
                "cabeza_deg": round(metrics.head_tilt_deg, 1),
                "cuello_ratio": round(metrics.ear_height_ratio, 2),
                "inclinacion_cabeza": round(metrics.head_pitch_ratio, 2),
                "pitch_deg": round(metrics.head_pitch_deg, 1),
            }

            sev_ratios: list[float] = []
            if forward_angle > 0:
                sev_ratios.append(forward_angle / thr.oblique_uncal_neck_deg)
            if forward_angle > thr.oblique_uncal_neck_deg * hscale("Cabeza adelantada (cervical)"):
                issues.append("Cabeza adelantada (cervical)")

            if metrics.head_pitch_deg > 0:
                sev_ratios.append(metrics.head_pitch_deg / thr.uncal_head_pitch_down_deg)
            if (
                metrics.head_pitch_deg
                > thr.uncal_head_pitch_down_deg * hscale("Cuello flexionado / mirando abajo")
            ):
                issues.append("Cuello flexionado / mirando abajo")

            if -metrics.head_pitch_deg > 0:
                sev_ratios.append(-metrics.head_pitch_deg / thr.uncal_head_pitch_up_deg)
            if (
                -metrics.head_pitch_deg
                > thr.uncal_head_pitch_up_deg * hscale("Cuello extendido / mirando arriba")
            ):
                issues.append("Cuello extendido / mirando arriba")

            s_drop = hscale("Cuello caído o hombros encogidos")
            if (
                metrics.ear_height_ratio < DEFAULT_MIN_EAR_HEIGHT_RATIO / max(0.5, 2.0 - s_drop)
                or metrics.nose_height_ratio < DEFAULT_MIN_NOSE_HEIGHT_RATIO / max(0.5, 2.0 - s_drop)
            ):
                issues.append("Cuello caído o hombros encogidos")
                ear_r = (DEFAULT_MIN_EAR_HEIGHT_RATIO - metrics.ear_height_ratio) / DEFAULT_MIN_EAR_HEIGHT_RATIO
                nose_r = (DEFAULT_MIN_NOSE_HEIGHT_RATIO - metrics.nose_height_ratio) / DEFAULT_MIN_NOSE_HEIGHT_RATIO
                sev_ratios.append(1.0 + max(0.0, ear_r, nose_r))

            persp_margin = (
                abs(metrics.head_pitch_deg - 5.5) * 0.28
                if abs(metrics.yaw_asymmetry) > 0.35
                else 0.0
            )
            eff_head_tilt_thr = thr.head_tilt_deg + persp_margin
            if abs(metrics.head_tilt_deg) > 0:
                sev_ratios.append(abs(metrics.head_tilt_deg) / eff_head_tilt_thr)
            if abs(metrics.head_tilt_deg) > eff_head_tilt_thr * hscale("Cabeza inclinada lateralmente"):
                issues.append("Cabeza inclinada lateralmente")

            if abs(metrics.shoulder_tilt_deg) > 0:
                sev_ratios.append(abs(metrics.shoulder_tilt_deg) / thr.shoulder_tilt_deg)
            if abs(metrics.shoulder_tilt_deg) > thr.shoulder_tilt_deg * hscale("Hombros desnivelados"):
                issues.append("Hombros desnivelados")

            return PostureEvaluation(
                is_good=len(issues) == 0,
                issues=issues,
                summary=summary,
                severity=round(max(sev_ratios, default=0.0), 4),
            )

        summary = {
            "hombros_deg": round(metrics.shoulder_tilt_deg, 1),
            "cabeza_deg": round(metrics.head_tilt_deg, 1),
            "cuello_ratio": round(metrics.ear_height_ratio, 2),
            "nariz_ratio": round(metrics.nose_height_ratio, 2),
            "ojos_hombro": round(metrics.eye_shoulder_ratio, 2),
            "desplazamiento": round(metrics.head_shift_ratio, 2),
            "inclinacion_cabeza": round(metrics.head_pitch_ratio, 2),
        }

        if use_cal and calibration is not None:
            combo_factors = []
            yaw_delta = abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry)
            yaw_turned = (yaw_delta >= YAW_TURN_TOLERANCE) or (
                metrics.mode != calibration.mode
            )
            sh_width_change = (
                abs(metrics.shoulder_width_norm - calibration.shoulder_width_norm)
                / max(0.05, calibration.shoulder_width_norm)
                if calibration.shoulder_width_norm > 0 and metrics.shoulder_width_norm > 0
                else 0.0
            )
            torso_turned = yaw_turned and sh_width_change > 0.08
            has_sh_rel_cal = (
                calibration.left_neck_ratio > 0 and calibration.right_neck_ratio > 0
            )
            tensed_shoulders, thoracic_slump = (
                _check_raised_shoulders(
                    metrics,
                    calibration,
                    thr,
                    scale=hscale("Hombros tensos / subidos"),
                    neutral_anchor=neutral_anchor,
                    shoulder_margin_scale=shoulder_margin_scale,
                )
                if has_sh_rel_cal and not yaw_turned
                else (False, False)
            )
            if tensed_shoulders:
                issues.append("Hombros tensos / subidos")

            if not torso_turned:
                s_drop = hscale("Cuello caído o hombros encogidos")
                ear_floor = calibration.ear_height_ratio * (1.0 - thr.neck_drop_pct * s_drop)
                nose_floor = calibration.nose_height_ratio * (1.0 - thr.neck_drop_pct * s_drop)
                nose_dropped = (
                    calibration.nose_height_ratio > 0 and metrics.nose_height_ratio < nose_floor
                )
                ear_dropped = (
                    calibration.ear_height_ratio > 0 and metrics.ear_height_ratio < ear_floor
                )
                if (not tensed_shoulders and (ear_dropped or nose_dropped)) or thoracic_slump:
                    issues.append("Cuello caído o hombros encogidos")
                if calibration.ear_height_ratio > 0:
                    ear_drop_r = (
                        (calibration.ear_height_ratio - metrics.ear_height_ratio)
                        / max(0.10, calibration.ear_height_ratio)
                    ) / thr.neck_drop_pct
                    if ear_drop_r > 0:
                        combo_factors.append(("Cuello caído o hombros encogidos", ear_drop_r))

            if not yaw_turned and calibration.shoulder_width_norm > 0:
                width_drop = (
                    calibration.shoulder_width_norm - metrics.shoulder_width_norm
                ) / max(0.05, calibration.shoulder_width_norm)
                if calibration.eye_width_norm > 0 and metrics.eye_width_norm > 0:
                    eye_drop = (
                        calibration.eye_width_norm - metrics.eye_width_norm
                    ) / max(0.02, calibration.eye_width_norm)
                else:
                    eye_drop = 0.0
                s_sh_fwd = hscale("Hombros adelantados / encorvados")
                if width_drop > thr.frontal_protract_width_pct * s_sh_fwd and eye_drop < width_drop * 0.5:
                    issues.append("Hombros adelantados / encorvados")
                if eye_drop < width_drop * 0.5 and width_drop > 0:
                    combo_factors.append(
                        (
                            "Hombros adelantados / encorvados",
                            width_drop / thr.frontal_protract_width_pct,
                        )
                    )

            if not yaw_turned:
                s_fwd = hscale("Cabeza adelantada hacia la pantalla")
                if (
                    calibration.eye_shoulder_ratio > 0
                    and metrics.eye_shoulder_ratio > 0
                    and metrics.eye_shoulder_ratio
                    > calibration.eye_shoulder_ratio * (1.0 + thr.forward_head_pct * s_fwd)
                ):
                    issues.append("Cabeza adelantada hacia la pantalla")
                if calibration.eye_shoulder_ratio > 0 and metrics.eye_shoulder_ratio > 0:
                    fwd_r = (
                        (metrics.eye_shoulder_ratio - calibration.eye_shoulder_ratio)
                        / calibration.eye_shoulder_ratio
                    ) / thr.forward_head_pct
                    if fwd_r > 0:
                        combo_factors.append(("Cabeza adelantada hacia la pantalla", fwd_r))

            ref_head_scale = _ref_head_scale(calibration)
            lean_inc = (
                (metrics.head_scale_norm - ref_head_scale) / ref_head_scale
                if ref_head_scale > 0
                and metrics.head_scale_norm > 0
                and not yaw_turned
                and abs(metrics.yaw_asymmetry - calibration.yaw_asymmetry) < 0.24
                else 0.0
            )
            s_lean = hscale("Inclinado hacia la pantalla")
            if lean_inc > thr.lean_closer_pct * s_lean:
                issues.append("Inclinado hacia la pantalla")
            if lean_inc > 0:
                combo_factors.append(("Inclinado hacia la pantalla", lean_inc / thr.lean_closer_pct))

            slouch_drop = (
                min(
                    metrics.ear_y_norm - calibration.ear_y_norm,
                    metrics.shoulder_y_norm - calibration.shoulder_y_norm,
                )
                if calibration.ear_y_norm > 0
                and calibration.shoulder_y_norm > 0
                and metrics.ear_y_norm > 0
                and metrics.shoulder_y_norm > 0
                else 0.0
            )
            s_slouch = hscale("Espalda escurrida en la silla")
            if slouch_drop > thr.chair_slouch_drop * s_slouch:
                issues.append("Espalda escurrida en la silla")
            if slouch_drop > 0:
                combo_factors.append(("Espalda escurrida en la silla", slouch_drop / thr.chair_slouch_drop))

            s_pitch = hscale("Cuello flexionado / mirando abajo")
            down_delta_r = metrics.head_pitch_ratio - calibration.head_pitch_ratio
            eff_down_thr = thr.head_pitch_delta * (1.25 if yaw_turned else 1.0)
            if down_delta_r > eff_down_thr * s_pitch:
                issues.append("Cuello flexionado / mirando abajo")
            r_down = down_delta_r / eff_down_thr

            if not yaw_turned:
                s_pitch_up = hscale("Cuello extendido / mirando arriba")
                up_delta_r = calibration.head_pitch_ratio - metrics.head_pitch_ratio
                if up_delta_r > thr.head_pitch_up_delta * s_pitch_up:
                    issues.append("Cuello extendido / mirando arriba")
                r_up = up_delta_r / thr.head_pitch_up_delta
            else:
                r_up = 0.0

            if r_down >= r_up and r_down > 0:
                combo_factors.append(("Cuello flexionado / mirando abajo", r_down))
            elif r_up > 0:
                combo_factors.append(("Cuello extendido / mirando arriba", r_up))

            if not yaw_turned:
                head_tilt_delta = abs(metrics.head_tilt_deg - calibration.head_tilt_deg)
                if head_tilt_delta > thr.head_tilt_deg * hscale("Cabeza inclinada lateralmente"):
                    issues.append("Cabeza inclinada lateralmente")
                if head_tilt_delta > 0:
                    combo_factors.append(
                        ("Cabeza inclinada lateralmente", head_tilt_delta / thr.head_tilt_deg)
                    )

            sh_tilt_delta = abs(metrics.shoulder_tilt_deg - calibration.shoulder_tilt_deg)
            if sh_tilt_delta > thr.shoulder_tilt_deg * hscale("Hombros desnivelados"):
                issues.append("Hombros desnivelados")
            if sh_tilt_delta > 0:
                combo_factors.append(("Hombros desnivelados", sh_tilt_delta / thr.shoulder_tilt_deg))

            if not yaw_turned:
                shift_delta = abs(metrics.head_shift_ratio - calibration.head_shift_ratio)
                if shift_delta > thr.head_shift_ratio * hscale("Cabeza desplazada a un lado"):
                    issues.append("Cabeza desplazada a un lado")
                if shift_delta > 0:
                    combo_factors.append(("Cabeza desplazada a un lado", shift_delta / thr.head_shift_ratio))

            if combined_enabled:
                _apply_combined_issues(
                    issues, combo_factors, active, sum_threshold=combined_sum_threshold
                )
            severity = max((r for _, r in combo_factors), default=0.0)
            if tensed_shoulders or thoracic_slump:
                severity = max(severity, 1.0)
        else:
            sev_ratios = []
            if (
                metrics.ear_height_ratio < DEFAULT_MIN_EAR_HEIGHT_RATIO
                or metrics.nose_height_ratio < DEFAULT_MIN_NOSE_HEIGHT_RATIO
            ):
                issues.append("Cuello caído o hombros encogidos")
                ear_r = (DEFAULT_MIN_EAR_HEIGHT_RATIO - metrics.ear_height_ratio) / DEFAULT_MIN_EAR_HEIGHT_RATIO
                nose_r = (DEFAULT_MIN_NOSE_HEIGHT_RATIO - metrics.nose_height_ratio) / DEFAULT_MIN_NOSE_HEIGHT_RATIO
                sev_ratios.append(1.0 + max(0.0, ear_r, nose_r))

            if metrics.head_pitch_ratio > 0:
                sev_ratios.append(metrics.head_pitch_ratio / thr.uncal_head_pitch)
            if metrics.head_pitch_ratio > thr.uncal_head_pitch * hscale("Cuello flexionado / mirando abajo"):
                issues.append("Cuello flexionado / mirando abajo")

            if -metrics.head_pitch_ratio > 0:
                sev_ratios.append(-metrics.head_pitch_ratio / thr.uncal_head_pitch_up)
            if (
                -metrics.head_pitch_ratio
                > thr.uncal_head_pitch_up * hscale("Cuello extendido / mirando arriba")
            ):
                issues.append("Cuello extendido / mirando arriba")

            if abs(metrics.head_tilt_deg) > 0:
                sev_ratios.append(abs(metrics.head_tilt_deg) / thr.head_tilt_deg)
            if abs(metrics.head_tilt_deg) > thr.head_tilt_deg * hscale("Cabeza inclinada lateralmente"):
                issues.append("Cabeza inclinada lateralmente")

            if abs(metrics.shoulder_tilt_deg) > 0:
                sev_ratios.append(abs(metrics.shoulder_tilt_deg) / thr.shoulder_tilt_deg)
            if abs(metrics.shoulder_tilt_deg) > thr.shoulder_tilt_deg * hscale("Hombros desnivelados"):
                issues.append("Hombros desnivelados")

            if abs(metrics.head_shift_ratio) > 0:
                sev_ratios.append(abs(metrics.head_shift_ratio) / thr.head_shift_ratio)
            if abs(metrics.head_shift_ratio) > thr.head_shift_ratio * hscale("Cabeza desplazada a un lado"):
                issues.append("Cabeza desplazada a un lado")
            severity = max(sev_ratios, default=0.0)

        return PostureEvaluation(
            is_good=len(issues) == 0,
            issues=issues,
            summary=summary,
            severity=round(severity, 4),
        )

    # Modo lateral
    use_cal = calibration is not None and calibration.mode == "lateral"
    summary = {"cervical_deg": round(metrics.cva_offset_deg, 1)}
    s_lat = hscale("Cuello adelantado (vista lateral)")
    if use_cal and calibration is not None:
        lat_delta = metrics.cva_offset_deg - calibration.cva_offset_deg
        lat_sev = max(0.0, lat_delta / thr.cva_delta_deg)
        if lat_delta > thr.cva_delta_deg * s_lat:
            issues.append("Cuello adelantado (vista lateral)")
    else:
        lat_sev = max(0.0, metrics.cva_offset_deg / thr.cva_offset_deg)
        if metrics.cva_offset_deg > thr.cva_offset_deg * s_lat:
            issues.append("Cuello adelantado (vista lateral)")

    return PostureEvaluation(
        is_good=len(issues) == 0,
        issues=issues,
        summary=summary,
        severity=round(lat_sev, 4),
    )


def audit_calibration(cal: CalibrationData) -> list[str]:
    """Comprobación rápida de sanidad postural sobre la referencia recién calibrada."""
    warnings: list[str] = []
    if cal.mode in TWO_SHOULDER_MODES:
        if abs(cal.shoulder_tilt_deg) > 5.0:
            warnings.append("Hombros algo desnivelados al calibrar")
        if abs(cal.head_tilt_deg) > 6.0:
            warnings.append("Cabeza algo inclinada al calibrar")
        if cal.mode == "oblicua":
            sign = cal.facing_sign if cal.facing_sign != 0 else 1
            if cal.neck_angle_deg * sign > 16.0:
                warnings.append("Cuello algo adelantado al calibrar")
        if cal.mode == "oblicua" and cal.head_pitch_deg is not None:
            if cal.head_pitch_deg > 18.0 or cal.head_pitch_ratio > 0.12:
                warnings.append("Mirada algo baja al calibrar")
            elif cal.head_pitch_deg < -5.0:
                warnings.append("Cabeza algo levantada al calibrar")
        elif cal.head_pitch_ratio > 0.12:
            warnings.append("Mirada algo baja al calibrar")
        elif cal.head_pitch_ratio < -0.025:
            warnings.append("Cabeza algo levantada al calibrar")
        if cal.mode == "frontal" and abs(cal.head_shift_ratio) > 0.16:
            warnings.append("Cabeza descentrada al calibrar")
    elif cal.mode == "lateral":
        if cal.cva_offset_deg > 20.0:
            warnings.append("Cuello algo adelantado en vista lateral")
    return warnings


def _blend(old: float, new: float, alpha: float) -> float:
    return alpha * new + (1.0 - alpha) * old


def _anchor_from_cal(
    calibration: Optional[CalibrationData],
) -> Optional[tuple[float, float, float, float]]:
    if (
        calibration is not None
        and calibration.shoulder_y_norm > 0
        and calibration.ear_y_norm > 0
    ):
        return (
            calibration.shoulder_x_norm,
            calibration.shoulder_y_norm,
            calibration.ear_x_norm,
            calibration.ear_y_norm,
        )
    return None


class PostureMonitorState:
    """Gestiona suavizado EMA, tiempos de gracia, cooldown de avisos y calibración."""

    def __init__(
        self,
        grace_seconds: float = 60.0,
        recovery_seconds: float = 6.0,
        cooldown_seconds: float = 180.0,
        ema_alpha: float = 0.35,
        sensitivity: str = "normal",
        calibration: Optional[CalibrationData] = None,
        secondary_calibration: Optional[CalibrationData] = None,
        break_interval_seconds: float = 2400.0,
        break_reset_absence_seconds: float = 45.0,
        backoff_enabled: bool = True,
        cooldown_max_seconds: float = 600.0,
        severity_weighted_grace: bool = True,
        soft_first_alert: bool = True,
        shoulder_margin_scale: float = 1.5,
        combined_enabled: bool = True,
        combined_sum_threshold: float = 1.65,
    ) -> None:
        self.grace_seconds = max(0.5, float(grace_seconds))
        self.recovery_seconds = max(0.1, float(recovery_seconds))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.backoff_enabled = bool(backoff_enabled)
        self.cooldown_max_seconds = max(self.cooldown_seconds, float(cooldown_max_seconds))
        self.severity_weighted_grace = bool(severity_weighted_grace)
        self.soft_first_alert = bool(soft_first_alert)
        self.shoulder_margin_scale = max(1.0, float(shoulder_margin_scale))
        self.combined_enabled = bool(combined_enabled)
        self.combined_sum_threshold = max(1.0, float(combined_sum_threshold))
        self.ema_alpha = min(1.0, max(0.05, float(ema_alpha)))
        self.sensitivity = sensitivity if sensitivity in PRESETS else "normal"
        self.calibration = calibration
        self.secondary_calibration = secondary_calibration
        self._active_monitor: int = (
            1 if (calibration is not None or secondary_calibration is None) else 2
        )
        self.break_interval_seconds = max(0.0, float(break_interval_seconds))
        self.break_reset_absence_seconds = max(5.0, float(break_reset_absence_seconds))

        self._smoothed: Optional[PostureMetrics] = None
        self._bad_accum: float = 0.0
        self._in_bad_run: bool = False
        self._active_issues: list[str] = []
        self._good_since: Optional[float] = None
        self._alerted_in_episode: bool = False
        self._episode_alert_count: int = 0
        self._last_alert_ts: float = -1e9
        self._last_seen_ts: Optional[float] = None
        self._last_person_ts: Optional[float] = None
        self._seated_since: Optional[float] = None
        self._absent_since: Optional[float] = None
        self._neutral_anchors: dict[int, Optional[tuple[float, float, float, float]]] = {
            1: _anchor_from_cal(calibration),
            2: _anchor_from_cal(secondary_calibration),
        }
        self.decay_rate: float = 2.0

        self._cal_active: bool = False
        self._cal_slot: int = 1
        self._cal_end_ts: float = 0.0
        self._cal_samples: list[PostureMetrics] = []

    def apply_preferences(self, prefs: UserPreferences) -> None:
        """Actualiza en vivo los parámetros de vigilancia y avisos desde preferencias."""
        self.grace_seconds = max(0.5, float(prefs.grace_seconds))
        self.recovery_seconds = max(0.1, float(prefs.recovery_seconds))
        self.cooldown_seconds = max(1.0, float(prefs.cooldown_seconds))
        self.backoff_enabled = bool(prefs.backoff_enabled)
        self.cooldown_max_seconds = max(self.cooldown_seconds, float(prefs.cooldown_max_seconds))
        self.severity_weighted_grace = bool(prefs.severity_weighted_grace)
        self.soft_first_alert = bool(prefs.soft_first_alert)
        self.shoulder_margin_scale = max(1.0, float(prefs.shoulder_margin_scale))
        self.combined_enabled = bool(prefs.combined_enabled)
        self.combined_sum_threshold = max(1.0, float(prefs.combined_sum_threshold))
        if prefs.sensitivity in PRESETS:
            self.sensitivity = prefs.sensitivity
        self.break_interval_seconds = (
            max(0.0, float(prefs.break_minutes) * 60.0) if prefs.break_enabled else 0.0
        )

    def reset_timers(self) -> None:
        self._bad_accum = 0.0
        self._in_bad_run = False
        self._active_issues = []
        self._good_since = None
        self._alerted_in_episode = False
        self._episode_alert_count = 0
        self._last_seen_ts = None
        self._last_person_ts = None
        self._absent_since = None

    def start_calibration(self, now: float, duration: float = 1.5, slot: int = 1) -> None:
        self._cal_active = True
        self._cal_slot = 2 if slot == 2 else 1
        self._cal_end_ts = now + max(0.3, duration)
        self._cal_samples = []

    def cancel_calibration(self) -> None:
        """Cancela una calibración en curso conservando la referencia previa."""
        self._cal_active = False
        self._cal_end_ts = 0.0
        self._cal_samples = []

    def clear_secondary_calibration(self) -> None:
        """Elimina la calibración del segundo monitor y vuelve al monitor principal."""
        self.secondary_calibration = None
        self._neutral_anchors[2] = None
        self._active_monitor = 1
        self._active_issues = []
        self._smoothed = None

    @property
    def active_monitor(self) -> int:
        return self._active_monitor

    @property
    def active_calibration(self) -> Optional[CalibrationData]:
        if self._active_monitor == 2 and self.secondary_calibration is not None:
            return self.secondary_calibration
        if self.calibration is not None:
            return self.calibration
        return self.secondary_calibration

    @property
    def calibrating_slot(self) -> int:
        return self._cal_slot

    @property
    def neutral_anchor(self) -> Optional[tuple[float, float, float, float]]:
        return self._neutral_anchors.get(self._active_monitor)

    def select_calibration(
        self, metrics: PostureMetrics
    ) -> tuple[Optional[CalibrationData], int]:
        """Elige entre monitor 1 y monitor 2 según yaw_asymmetry con histéresis."""
        cal1 = self.calibration
        cal2 = self.secondary_calibration
        if cal1 is None and cal2 is None:
            return None, 1
        if cal2 is None:
            return cal1, 1
        if cal1 is None:
            return cal2, 2

        m_two = metrics.mode in TWO_SHOULDER_MODES
        c1_match = (cal1.mode in TWO_SHOULDER_MODES) == m_two
        c2_match = (cal2.mode in TWO_SHOULDER_MODES) == m_two
        if c1_match and not c2_match:
            return cal1, 1
        if c2_match and not c1_match:
            return cal2, 2

        if m_two:
            d1 = abs(metrics.yaw_asymmetry - cal1.yaw_asymmetry)
            d2 = abs(metrics.yaw_asymmetry - cal2.yaw_asymmetry)
            if self._active_monitor == 2:
                if d1 + MONITOR_SWITCH_HYSTERESIS < d2:
                    return cal1, 1
                return cal2, 2
            if d2 + MONITOR_SWITCH_HYSTERESIS < d1:
                return cal2, 2
            return cal1, 1

        if self._active_monitor == 2:
            return cal2, 2
        return cal1, 1

    @property
    def is_calibrating(self) -> bool:
        return self._cal_active

    def calibration_remaining(self, now: float) -> float:
        if not self._cal_active:
            return 0.0
        return max(0.0, self._cal_end_ts - now)

    def add_calibration_sample(self, metrics: Optional[PostureMetrics]) -> None:
        if self._cal_active and metrics is not None:
            self._cal_samples.append(metrics)

    def finish_calibration(self) -> Optional[CalibrationData]:
        self._cal_active = False
        if not self._cal_samples:
            return None

        two_sh_samples = [m for m in self._cal_samples if m.mode in TWO_SHOULDER_MODES]
        lateral_samples = [m for m in self._cal_samples if m.mode == "lateral"]
        self._cal_samples = []

        if len(two_sh_samples) >= len(lateral_samples) and two_sh_samples:
            eye_vals = [m.eye_shoulder_ratio for m in two_sh_samples if m.eye_shoulder_ratio > 0]
            eye_w_vals = [m.eye_width_norm for m in two_sh_samples if m.eye_width_norm > 0]
            sh_en_vals = [
                m.sh_to_ear_nose_ratio for m in two_sh_samples if m.sh_to_ear_nose_ratio > 0
            ]
            mean_yaw = _robust_center([m.yaw_asymmetry for m in two_sh_samples])
            is_oblique = abs(mean_yaw) >= OBLIQUE_YAW_THRESHOLD
            facing_sign = (1 if mean_yaw > 0 else -1) if is_oblique else 0
            mean_sh_min_dx = _robust_center([m.sh_min_ear_min_dx for m in two_sh_samples])
            mean_sh_max_dx = _robust_center([m.sh_max_ear_max_dx for m in two_sh_samples])
            if facing_sign < 0:
                near_sh_ear_fwd = -mean_sh_max_dx
            elif facing_sign > 0:
                near_sh_ear_fwd = mean_sh_min_dx
            else:
                near_sh_ear_fwd = 0.0
            sh_x = _robust_center([m.shoulder_x_norm for m in two_sh_samples])
            sh_y = _robust_center([m.shoulder_y_norm for m in two_sh_samples])
            ear_x = _robust_center([m.ear_x_norm for m in two_sh_samples])
            ear_y = _robust_center([m.ear_y_norm for m in two_sh_samples])
            mean_sh_min_hdx = _robust_center([m.sh_min_ear_min_head_dx for m in two_sh_samples])
            mean_sh_max_hdx = _robust_center([m.sh_max_ear_max_head_dx for m in two_sh_samples])
            if facing_sign < 0:
                near_sh_ear_head_fwd = -mean_sh_max_hdx
            elif facing_sign > 0:
                near_sh_ear_head_fwd = mean_sh_min_hdx
            else:
                near_sh_ear_head_fwd = 0.0
            cal = CalibrationData(
                mode="oblicua" if is_oblique else "frontal",
                nose_height_ratio=_robust_center([m.nose_height_ratio for m in two_sh_samples]),
                ear_height_ratio=_robust_center([m.ear_height_ratio for m in two_sh_samples]),
                eye_shoulder_ratio=_robust_center(eye_vals) if eye_vals else 0.0,
                shoulder_tilt_deg=_robust_center([m.shoulder_tilt_deg for m in two_sh_samples]),
                head_tilt_deg=_robust_center([m.head_tilt_deg for m in two_sh_samples]),
                head_shift_ratio=_robust_center([m.head_shift_ratio for m in two_sh_samples]),
                neck_angle_deg=_robust_center([m.neck_angle_deg for m in two_sh_samples]),
                head_pitch_ratio=_robust_center([m.head_pitch_ratio for m in two_sh_samples]),
                head_pitch_deg=_robust_center([m.head_pitch_deg for m in two_sh_samples]),
                facing_sign=facing_sign,
                yaw_asymmetry=mean_yaw,
                left_neck_ratio=_robust_center([m.left_neck_ratio for m in two_sh_samples]),
                right_neck_ratio=_robust_center([m.right_neck_ratio for m in two_sh_samples]),
                near_sh_ear_fwd=near_sh_ear_fwd,
                sh_to_ear_nose_ratio=_robust_center(sh_en_vals) if sh_en_vals else 0.0,
                shoulder_width_norm=_robust_center([m.shoulder_width_norm for m in two_sh_samples]),
                eye_width_norm=_robust_center(eye_w_vals) if eye_w_vals else 0.0,
                head_scale_norm=_robust_center([m.head_scale_norm for m in two_sh_samples]),
                cervical_shift_ratio=_robust_center([m.cervical_shift_ratio for m in two_sh_samples]),
                shoulder_x_norm=sh_x,
                shoulder_y_norm=sh_y,
                ear_x_norm=ear_x,
                ear_y_norm=ear_y,
                neck_h_head=_robust_center([m.neck_h_head for m in two_sh_samples]),
                left_neck_head=_robust_center([m.left_neck_head for m in two_sh_samples]),
                right_neck_head=_robust_center([m.right_neck_head for m in two_sh_samples]),
                near_sh_ear_head_fwd=near_sh_ear_head_fwd,
            )
            if sh_y > 0 and ear_y > 0:
                anchor: Optional[tuple[float, float, float, float]] = (sh_x, sh_y, ear_x, ear_y)
            else:
                anchor = None
        else:
            cal = CalibrationData(
                mode="lateral",
                cva_offset_deg=_robust_center([m.cva_offset_deg for m in lateral_samples]),
            )
            anchor = None

        slot = self._cal_slot
        if slot == 2:
            self.secondary_calibration = cal
            self._neutral_anchors[2] = anchor
            self._active_monitor = 2
        else:
            self.calibration = cal
            self._neutral_anchors[1] = anchor
            self._active_monitor = 1
        self._smoothed = None
        self.reset_timers()
        return cal

    def _smooth(self, metrics: PostureMetrics) -> PostureMetrics:
        same_family = self._smoothed is not None and (
            self._smoothed.mode == metrics.mode
            or (
                self._smoothed.mode in TWO_SHOULDER_MODES
                and metrics.mode in TWO_SHOULDER_MODES
            )
        )
        if not same_family or self._smoothed is None:
            self._smoothed = PostureMetrics(
                mode=metrics.mode,
                nose_height_ratio=metrics.nose_height_ratio,
                ear_height_ratio=metrics.ear_height_ratio,
                eye_shoulder_ratio=metrics.eye_shoulder_ratio,
                shoulder_tilt_deg=metrics.shoulder_tilt_deg,
                head_tilt_deg=metrics.head_tilt_deg,
                head_shift_ratio=metrics.head_shift_ratio,
                cva_offset_deg=metrics.cva_offset_deg,
                neck_angle_deg=metrics.neck_angle_deg,
                head_pitch_ratio=metrics.head_pitch_ratio,
                head_pitch_deg=metrics.head_pitch_deg,
                yaw_asymmetry=metrics.yaw_asymmetry,
                facing_sign=metrics.facing_sign,
                left_neck_ratio=metrics.left_neck_ratio,
                right_neck_ratio=metrics.right_neck_ratio,
                sh_min_ear_min_dx=metrics.sh_min_ear_min_dx,
                sh_max_ear_max_dx=metrics.sh_max_ear_max_dx,
                near_sh_ear_fwd=metrics.near_sh_ear_fwd,
                sh_to_ear_nose_ratio=metrics.sh_to_ear_nose_ratio,
                shoulder_width_norm=metrics.shoulder_width_norm,
                eye_width_norm=metrics.eye_width_norm,
                head_scale_norm=metrics.head_scale_norm,
                cervical_shift_ratio=metrics.cervical_shift_ratio,
                shoulder_x_norm=metrics.shoulder_x_norm,
                shoulder_y_norm=metrics.shoulder_y_norm,
                ear_x_norm=metrics.ear_x_norm,
                ear_y_norm=metrics.ear_y_norm,
                neck_h_head=metrics.neck_h_head,
                left_neck_head=metrics.left_neck_head,
                right_neck_head=metrics.right_neck_head,
                sh_min_ear_min_head_dx=metrics.sh_min_ear_min_head_dx,
                sh_max_ear_max_head_dx=metrics.sh_max_ear_max_head_dx,
                near_sh_ear_head_fwd=metrics.near_sh_ear_head_fwd,
                side=metrics.side,
            )
            return self._smoothed

        a = self.ema_alpha
        prev = self._smoothed
        eye_val = metrics.eye_shoulder_ratio
        if prev.eye_shoulder_ratio > 0 and eye_val > 0:
            eye_smoothed = _blend(prev.eye_shoulder_ratio, eye_val, a)
        else:
            eye_smoothed = eye_val if eye_val > 0 else prev.eye_shoulder_ratio

        eye_w_val = metrics.eye_width_norm
        if prev.eye_width_norm > 0 and eye_w_val > 0:
            eye_w_smoothed = _blend(prev.eye_width_norm, eye_w_val, a)
        else:
            eye_w_smoothed = eye_w_val if eye_w_val > 0 else prev.eye_width_norm

        sh_en_val = metrics.sh_to_ear_nose_ratio
        if prev.sh_to_ear_nose_ratio > 0 and sh_en_val > 0:
            sh_en_smoothed = _blend(prev.sh_to_ear_nose_ratio, sh_en_val, a)
        else:
            sh_en_smoothed = sh_en_val if sh_en_val > 0 else prev.sh_to_ear_nose_ratio

        sh_min_dx_s = _blend(prev.sh_min_ear_min_dx, metrics.sh_min_ear_min_dx, a)
        sh_max_dx_s = _blend(prev.sh_max_ear_max_dx, metrics.sh_max_ear_max_dx, a)
        if metrics.facing_sign < 0:
            near_fwd_s = -sh_max_dx_s
        elif metrics.facing_sign > 0:
            near_fwd_s = sh_min_dx_s
        else:
            near_fwd_s = 0.0

        sh_min_hdx_s = _blend(prev.sh_min_ear_min_head_dx, metrics.sh_min_ear_min_head_dx, a)
        sh_max_hdx_s = _blend(prev.sh_max_ear_max_head_dx, metrics.sh_max_ear_max_head_dx, a)
        if metrics.facing_sign < 0:
            near_hfwd_s = -sh_max_hdx_s
        elif metrics.facing_sign > 0:
            near_hfwd_s = sh_min_hdx_s
        else:
            near_hfwd_s = 0.0

        self._smoothed = PostureMetrics(
            mode=metrics.mode,
            nose_height_ratio=_blend(prev.nose_height_ratio, metrics.nose_height_ratio, a),
            ear_height_ratio=_blend(prev.ear_height_ratio, metrics.ear_height_ratio, a),
            eye_shoulder_ratio=eye_smoothed,
            shoulder_tilt_deg=_blend(prev.shoulder_tilt_deg, metrics.shoulder_tilt_deg, a),
            head_tilt_deg=_blend(prev.head_tilt_deg, metrics.head_tilt_deg, a),
            head_shift_ratio=_blend(prev.head_shift_ratio, metrics.head_shift_ratio, a),
            cva_offset_deg=_blend(prev.cva_offset_deg, metrics.cva_offset_deg, a),
            neck_angle_deg=_blend(prev.neck_angle_deg, metrics.neck_angle_deg, a),
            head_pitch_ratio=_blend(prev.head_pitch_ratio, metrics.head_pitch_ratio, a),
            head_pitch_deg=_blend(prev.head_pitch_deg, metrics.head_pitch_deg, a),
            yaw_asymmetry=_blend(prev.yaw_asymmetry, metrics.yaw_asymmetry, a),
            facing_sign=metrics.facing_sign,
            left_neck_ratio=_blend(prev.left_neck_ratio, metrics.left_neck_ratio, a),
            right_neck_ratio=_blend(prev.right_neck_ratio, metrics.right_neck_ratio, a),
            sh_min_ear_min_dx=sh_min_dx_s,
            sh_max_ear_max_dx=sh_max_dx_s,
            near_sh_ear_fwd=near_fwd_s,
            sh_to_ear_nose_ratio=sh_en_smoothed,
            shoulder_width_norm=_blend(prev.shoulder_width_norm, metrics.shoulder_width_norm, a),
            eye_width_norm=eye_w_smoothed,
            head_scale_norm=_blend(prev.head_scale_norm, metrics.head_scale_norm, a),
            cervical_shift_ratio=_blend(prev.cervical_shift_ratio, metrics.cervical_shift_ratio, a),
            shoulder_x_norm=_blend(prev.shoulder_x_norm, metrics.shoulder_x_norm, a),
            shoulder_y_norm=_blend(prev.shoulder_y_norm, metrics.shoulder_y_norm, a),
            ear_x_norm=_blend(prev.ear_x_norm, metrics.ear_x_norm, a),
            ear_y_norm=_blend(prev.ear_y_norm, metrics.ear_y_norm, a),
            neck_h_head=_blend(prev.neck_h_head, metrics.neck_h_head, a),
            left_neck_head=_blend(prev.left_neck_head, metrics.left_neck_head, a),
            right_neck_head=_blend(prev.right_neck_head, metrics.right_neck_head, a),
            sh_min_ear_min_head_dx=sh_min_hdx_s,
            sh_max_ear_max_head_dx=sh_max_hdx_s,
            near_sh_ear_head_fwd=near_hfwd_s,
            side=metrics.side,
        )
        return self._smoothed

    def update(self, metrics: Optional[PostureMetrics], now: float) -> MonitorUpdate:
        if self._cal_active:
            self.add_calibration_sample(metrics)
            return MonitorUpdate(
                status="calibrando",
                evaluation=None,
                metrics=metrics,
                should_alert=False,
                bad_elapsed=0.0,
                grace_remaining=0.0,
                active_monitor=self._active_monitor,
            )

        if metrics is None:
            # Pausamos el acumulador cuando no se detecta persona para evitar falsos avisos.
            if self._good_since is not None and self._last_seen_ts is not None:
                self._good_since += max(0.0, now - self._last_seen_ts)
            if self._absent_since is None:
                self._absent_since = now
            elif now - self._absent_since >= self.break_reset_absence_seconds:
                self._seated_since = None
            self._last_seen_ts = now
            self._last_person_ts = now
            return MonitorUpdate(
                status="sin_persona",
                evaluation=None,
                metrics=None,
                should_alert=False,
                bad_elapsed=self._bad_accum,
                grace_remaining=max(0.0, self.grace_seconds - self._bad_accum),
                should_break_remind=False,
                seated_seconds=0.0 if self._seated_since is None else max(0.0, now - self._seated_since),
                active_monitor=self._active_monitor,
            )

        self._absent_since = None
        if self._seated_since is None:
            self._seated_since = now
        seated_seconds = max(0.0, now - self._seated_since)
        should_break_remind = False
        if self.break_interval_seconds > 0 and seated_seconds >= self.break_interval_seconds:
            should_break_remind = True
            self._seated_since = now
            seated_seconds = 0.0

        dt = (
            max(0.0, now - self._last_person_ts)
            if self._last_person_ts is not None
            else 0.0
        )
        self._last_seen_ts = now
        self._last_person_ts = now

        # Selección de monitor sobre métricas crudas (sin retraso EMA)
        active_cal, chosen_slot = self.select_calibration(metrics)
        if chosen_slot != self._active_monitor:
            self._active_monitor = chosen_slot
            self._smoothed = None
            self._active_issues = []

        smoothed = self._smooth(metrics)
        cur_anchor = self._neutral_anchors.get(self._active_monitor)
        evaluation = evaluate_posture(
            smoothed,
            calibration=active_cal,
            sensitivity=self.sensitivity,
            active_issues=self._active_issues,
            neutral_anchor=cur_anchor,
            shoulder_margin_scale=self.shoulder_margin_scale,
            combined_enabled=self.combined_enabled,
            combined_sum_threshold=self.combined_sum_threshold,
        )

        if evaluation.is_good:
            if self._good_since is None:
                self._good_since = now

            # Actualizar lentamente el ancla neutra del monitor activo mientras la postura es buena
            if smoothed.shoulder_y_norm > 0 and smoothed.ear_y_norm > 0:
                if cur_anchor is None:
                    self._neutral_anchors[self._active_monitor] = (
                        smoothed.shoulder_x_norm,
                        smoothed.shoulder_y_norm,
                        smoothed.ear_x_norm,
                        smoothed.ear_y_norm,
                    )
                else:
                    a_anc = min(1.0, max(0.02, dt / 20.0)) if dt > 0 else 0.05
                    self._neutral_anchors[self._active_monitor] = (
                        _blend(cur_anchor[0], smoothed.shoulder_x_norm, a_anc),
                        _blend(cur_anchor[1], smoothed.shoulder_y_norm, a_anc),
                        _blend(cur_anchor[2], smoothed.ear_x_norm, a_anc),
                        _blend(cur_anchor[3], smoothed.ear_y_norm, a_anc),
                    )

            # Integrador con fuga: un fotograma bueno aislado descuenta un poco en vez de borrar todo
            if self._bad_accum > 0:
                self._bad_accum = max(0.0, self._bad_accum - dt * self.decay_rate)
            if self._bad_accum == 0.0:
                self._in_bad_run = False
                self._active_issues = []

            if now - self._good_since >= self.recovery_seconds:
                self._alerted_in_episode = False
                self._episode_alert_count = 0
                self._bad_accum = 0.0
                self._in_bad_run = False
                self._active_issues = []

            return MonitorUpdate(
                status="ok",
                evaluation=evaluation,
                metrics=smoothed,
                should_alert=False,
                bad_elapsed=self._bad_accum,
                grace_remaining=0.0,
                should_break_remind=should_break_remind,
                seated_seconds=seated_seconds,
                active_monitor=self._active_monitor,
            )

        # Postura incorrecta: acumular tiempo (con tope para que recuperarse no tarde minutos)
        self._good_since = None
        self._active_issues = list(evaluation.issues)
        if self.severity_weighted_grace:
            rate = min(1.6, max(0.65, 0.65 + (max(1.0, evaluation.severity) - 1.0) * 1.1875))
        else:
            rate = 1.0
        if not self._in_bad_run:
            self._in_bad_run = True
        else:
            self._bad_accum = min(self.grace_seconds + 4.0, self._bad_accum + dt * rate)

        bad_elapsed = self._bad_accum

        if bad_elapsed < self.grace_seconds:
            return MonitorUpdate(
                status="advertencia",
                evaluation=evaluation,
                metrics=smoothed,
                should_alert=False,
                bad_elapsed=bad_elapsed,
                grace_remaining=max(0.0, (self.grace_seconds - bad_elapsed) / rate),
                should_break_remind=should_break_remind,
                seated_seconds=seated_seconds,
                active_monitor=self._active_monitor,
            )

        # Cooldown global estricto + backoff progresivo dentro del mismo episodio
        if self._episode_alert_count == 0 or not self.backoff_enabled:
            required_cooldown = self.cooldown_seconds
        else:
            exp = min(10, self._episode_alert_count - 1)
            required_cooldown = min(
                max(self.cooldown_seconds, self.cooldown_max_seconds),
                self.cooldown_seconds * (2 ** exp),
            )

        elapsed_since_last = now - self._last_alert_ts
        should_alert = False
        alert_level = "none"
        cooldown_remaining = 0.0
        if elapsed_since_last >= required_cooldown:
            should_alert = True
            alert_level = (
                "suave"
                if (self.soft_first_alert and self._episode_alert_count == 0)
                else "completo"
            )
            self._episode_alert_count += 1
            self._alerted_in_episode = True
            self._last_alert_ts = now
        else:
            cooldown_remaining = max(0.0, required_cooldown - elapsed_since_last)

        return MonitorUpdate(
            status="alerta",
            evaluation=evaluation,
            metrics=smoothed,
            should_alert=should_alert,
            bad_elapsed=bad_elapsed,
            grace_remaining=0.0,
            should_break_remind=should_break_remind,
            seated_seconds=seated_seconds,
            alert_level=alert_level,
            cooldown_remaining=cooldown_remaining,
            active_monitor=self._active_monitor,
        )
