"""Pruebas unitarias e integración básica del monitor de postura."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from posture_core import (
    LEFT_EAR,
    LEFT_EYE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_SHOULDER,
    CalibrationData,
    PostureMonitorState,
    evaluate_posture,
    extract_metrics,
)


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.99


def make_frontal_landmarks(
    nose=(0.50, 0.36),
    left_eye=(0.46, 0.32),
    right_eye=(0.54, 0.32),
    left_ear=(0.42, 0.35),
    right_ear=(0.58, 0.35),
    left_shoulder=(0.30, 0.65),
    right_shoulder=(0.70, 0.65),
) -> list[FakeLandmark]:
    lms = [FakeLandmark(0.5, 0.5, visibility=0.0) for _ in range(33)]
    lms[NOSE] = FakeLandmark(*nose)
    lms[LEFT_EYE] = FakeLandmark(*left_eye)
    lms[RIGHT_EYE] = FakeLandmark(*right_eye)
    lms[LEFT_EAR] = FakeLandmark(*left_ear)
    lms[RIGHT_EAR] = FakeLandmark(*right_ear)
    lms[LEFT_SHOULDER] = FakeLandmark(*left_shoulder)
    lms[RIGHT_SHOULDER] = FakeLandmark(*right_shoulder)
    return lms


def make_lateral_landmarks(
    ear=(0.50, 0.30),
    shoulder=(0.50, 0.62),
) -> list[FakeLandmark]:
    lms = [FakeLandmark(0.5, 0.5, visibility=0.0) for _ in range(33)]
    lms[LEFT_EAR] = FakeLandmark(*ear, visibility=0.95)
    lms[LEFT_SHOULDER] = FakeLandmark(*shoulder, visibility=0.95)
    return lms


class PostureCoreTests(unittest.TestCase):
    def test_media_alta_preset_between_alta_and_normal(self) -> None:
        from dataclasses import fields
        from posture_core import PRESETS

        self.assertIn("media-alta", PRESETS)
        alta = PRESETS["alta"]
        media_alta = PRESETS["media-alta"]
        normal = PRESETS["normal"]
        for f in fields(alta):
            v_alta = getattr(alta, f.name)
            v_mid = getattr(media_alta, f.name)
            v_norm = getattr(normal, f.name)
            self.assertLess(v_alta, v_mid, f.name)
            self.assertLess(v_mid, v_norm, f.name)

    def test_good_frontal_posture(self) -> None:
        lms = make_frontal_landmarks()
        metrics = extract_metrics(lms, 640, 480)
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertEqual(metrics.mode, "frontal")
        ev = evaluate_posture(metrics, calibration=None, sensitivity="normal")
        self.assertTrue(ev.is_good, ev.issues)
        self.assertEqual(ev.issues, [])

    def test_slouched_neck_drop_detected(self) -> None:
        base_metrics = extract_metrics(make_frontal_landmarks(), 640, 480)
        assert base_metrics is not None
        cal = CalibrationData(
            mode="frontal",
            nose_height_ratio=base_metrics.nose_height_ratio,
            ear_height_ratio=base_metrics.ear_height_ratio,
            eye_shoulder_ratio=base_metrics.eye_shoulder_ratio,
        )
        slouched = make_frontal_landmarks(
            nose=(0.50, 0.50),
            left_eye=(0.46, 0.46),
            right_eye=(0.54, 0.46),
            left_ear=(0.42, 0.49),
            right_ear=(0.58, 0.49),
        )
        metrics = extract_metrics(slouched, 640, 480)
        assert metrics is not None
        ev = evaluate_posture(metrics, calibration=cal, sensitivity="normal")
        self.assertFalse(ev.is_good)
        self.assertIn("Cuello caído o hombros encogidos", ev.issues)

    def test_forward_head_detected_with_calibration(self) -> None:
        base_metrics = extract_metrics(make_frontal_landmarks(), 640, 480)
        assert base_metrics is not None
        cal = CalibrationData(
            mode="frontal",
            nose_height_ratio=base_metrics.nose_height_ratio,
            ear_height_ratio=base_metrics.ear_height_ratio,
            eye_shoulder_ratio=base_metrics.eye_shoulder_ratio,
        )
        forward = make_frontal_landmarks(
            left_eye=(0.43, 0.32),
            right_eye=(0.57, 0.32),
        )
        metrics = extract_metrics(forward, 640, 480)
        assert metrics is not None
        ev = evaluate_posture(metrics, calibration=cal, sensitivity="normal")
        self.assertFalse(ev.is_good)
        self.assertIn("Cabeza adelantada hacia la pantalla", ev.issues)

    def test_head_tilt_detected(self) -> None:
        tilted = make_frontal_landmarks(
            left_eye=(0.46, 0.28),
            right_eye=(0.54, 0.36),
        )
        metrics = extract_metrics(tilted, 640, 480)
        assert metrics is not None
        ev = evaluate_posture(metrics, calibration=None, sensitivity="normal")
        self.assertFalse(ev.is_good)
        self.assertIn("Cabeza inclinada lateralmente", ev.issues)

    def test_uneven_shoulders_detected(self) -> None:
        uneven = make_frontal_landmarks(
            left_shoulder=(0.30, 0.58),
            right_shoulder=(0.70, 0.72),
        )
        metrics = extract_metrics(uneven, 640, 480)
        assert metrics is not None
        ev = evaluate_posture(metrics, calibration=None, sensitivity="normal")
        self.assertFalse(ev.is_good)
        self.assertIn("Hombros desnivelados", ev.issues)

    def test_lateral_forward_neck_detected(self) -> None:
        good_lat = extract_metrics(make_lateral_landmarks(ear=(0.50, 0.30), shoulder=(0.50, 0.62)), 640, 480)
        assert good_lat is not None
        self.assertEqual(good_lat.mode, "lateral")
        self.assertTrue(evaluate_posture(good_lat).is_good)

        bad_lat = extract_metrics(make_lateral_landmarks(ear=(0.66, 0.35), shoulder=(0.48, 0.62)), 640, 480)
        assert bad_lat is not None
        ev = evaluate_posture(bad_lat)
        self.assertFalse(ev.is_good)
        self.assertIn("Cuello adelantado (vista lateral)", ev.issues)

    def test_calibration_roundtrip_and_collection(self) -> None:
        monitor = PostureMonitorState()
        monitor.start_calibration(now=10.0, duration=1.5)
        sample = extract_metrics(make_frontal_landmarks(), 640, 480)
        monitor.add_calibration_sample(sample)
        monitor.add_calibration_sample(sample)
        cal = monitor.finish_calibration()
        self.assertIsNotNone(cal)
        assert cal is not None

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "calibracion.json"
            cal.save(path)
            loaded = CalibrationData.load(path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.mode, cal.mode)
            self.assertAlmostEqual(loaded.ear_height_ratio, cal.ear_height_ratio, places=5)
            self.assertAlmostEqual(loaded.eye_shoulder_ratio, cal.eye_shoulder_ratio, places=5)

    def test_monitor_grace_cooldown_recovery_and_no_person(self) -> None:
        good = extract_metrics(make_frontal_landmarks(), 640, 480)
        bad = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.56), right_shoulder=(0.70, 0.74)),
            640,
            480,
        )
        monitor = PostureMonitorState(
            grace_seconds=8.0,
            recovery_seconds=2.0,
            cooldown_seconds=30.0,
            ema_alpha=1.0,
            backoff_enabled=False,
            severity_weighted_grace=False,
            soft_first_alert=False,
        )

        # Buena postura inicial
        u = monitor.update(good, 0.0)
        self.assertEqual(u.status, "ok")
        self.assertFalse(u.should_alert)

        # Mala postura breve dentro del periodo de gracia -> no alerta
        u = monitor.update(bad, 1.0)
        self.assertEqual(u.status, "advertencia")
        self.assertFalse(u.should_alert)
        u = monitor.update(bad, 5.0)
        self.assertEqual(u.status, "advertencia")
        self.assertFalse(u.should_alert)

        # Persona ausente -> pausa el contador sin alertar
        u = monitor.update(None, 20.0)
        self.assertEqual(u.status, "sin_persona")
        self.assertFalse(u.should_alert)

        # Regresa: el tiempo de mala postura sigue en ~4 s, aún no alerta
        u = monitor.update(bad, 21.0)
        self.assertEqual(u.status, "advertencia")
        self.assertFalse(u.should_alert)

        # Sostiene mala postura hasta superar los 8 s efectivos -> dispara alerta una vez
        u = monitor.update(bad, 26.0)
        self.assertEqual(u.status, "alerta")
        self.assertTrue(u.should_alert)

        # Dentro del cooldown -> no repite alerta
        u = monitor.update(bad, 35.0)
        self.assertEqual(u.status, "alerta")
        self.assertFalse(u.should_alert)

        # Pasado el cooldown -> vuelve a avisar
        u = monitor.update(bad, 57.0)
        self.assertEqual(u.status, "alerta")
        self.assertTrue(u.should_alert)

        # Recuperación sostenida >= 2 s -> reinicia episodio
        self.assertEqual(monitor.update(good, 60.0).status, "ok")
        self.assertEqual(monitor.update(good, 62.5).status, "ok")

        # Nueva mala postura requiere nuevo periodo de gracia y respeta el cooldown global
        self.assertEqual(monitor.update(bad, 63.0).status, "advertencia")
        u_blocked = monitor.update(bad, 71.5)
        self.assertEqual(u_blocked.status, "alerta")
        self.assertFalse(u_blocked.should_alert)
        self.assertGreater(u_blocked.cooldown_remaining, 0.0)
        # Pasado el cooldown global (57 + 30 = 87 s) sí vuelve a avisar
        u_after = monitor.update(bad, 87.5)
        self.assertTrue(u_after.should_alert)
        self.assertEqual(u_after.alert_level, "completo")

    def test_oblique_upright_posture_uncalibrated(self) -> None:
        # Coordenadas reales de una cámara a ~30° (mirando hacia la izquierda en imagen espejo)
        lms = make_frontal_landmarks(
            nose=(0.380, 0.469),
            left_eye=(0.448, 0.407),
            right_eye=(0.367, 0.407),
            left_ear=(0.517, 0.445),
            right_ear=(0.365, 0.435),
            left_shoulder=(0.709, 0.892),
            right_shoulder=(0.275, 0.876),
        )
        metrics = extract_metrics(lms, 476, 330)
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertEqual(metrics.mode, "oblicua")
        self.assertEqual(metrics.facing_sign, -1)
        ev = evaluate_posture(metrics, calibration=None, sensitivity="normal")
        self.assertTrue(ev.is_good, ev.issues)
        self.assertEqual(ev.issues, [])

    def test_oblique_forward_head_and_pitch_detected(self) -> None:
        upright = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert upright is not None
        monitor = PostureMonitorState()
        monitor.start_calibration(now=1.0, duration=1.0)
        monitor.add_calibration_sample(upright)
        cal = monitor.finish_calibration()
        assert cal is not None
        self.assertEqual(cal.mode, "oblicua")
        self.assertEqual(cal.facing_sign, -1)

        # Cabeza adelantada en dirección facing_sign=-1 (más a la izquierda)
        forward_head = extract_metrics(
            make_frontal_landmarks(
                nose=(0.260, 0.480),
                left_eye=(0.328, 0.418),
                right_eye=(0.247, 0.418),
                left_ear=(0.397, 0.455),
                right_ear=(0.245, 0.445),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert forward_head is not None
        ev_fwd = evaluate_posture(forward_head, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_fwd.is_good)
        self.assertIn("Cabeza adelantada (cervical)", ev_fwd.issues)

        # Cuello flexionado / mirando abajo (nariz baja respecto a orejas)
        looking_down = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.560),
                left_eye=(0.448, 0.470),
                right_eye=(0.367, 0.470),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert looking_down is not None
        ev_down = evaluate_posture(looking_down, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_down.is_good)
        self.assertIn("Cuello flexionado / mirando abajo", ev_down.issues)

        # Compatibilidad cuando el usuario gira un momento hacia vista frontal
        brief_frontal = extract_metrics(make_frontal_landmarks(), 476, 330)
        assert brief_frontal is not None
        self.assertEqual(brief_frontal.mode, "frontal")
        ev_compat = evaluate_posture(brief_frontal, calibration=cal, sensitivity="normal")
        self.assertIsNotNone(ev_compat)

    def test_oblique_calibration_roundtrip(self) -> None:
        cal = CalibrationData(
            mode="oblicua",
            nose_height_ratio=0.66,
            ear_height_ratio=0.71,
            eye_shoulder_ratio=0.19,
            shoulder_tilt_deg=1.5,
            head_tilt_deg=-0.1,
            head_shift_ratio=-0.26,
            neck_angle_deg=-9.4,
            head_pitch_ratio=0.046,
            facing_sign=-1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "calibracion.json"
            cal.save(path)
            loaded = CalibrationData.load(path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.mode, "oblicua")
            self.assertEqual(loaded.facing_sign, -1)
            self.assertAlmostEqual(loaded.neck_angle_deg, -9.4, places=5)
            self.assertAlmostEqual(loaded.head_pitch_ratio, 0.046, places=5)

    def test_raised_and_tensed_shoulders_and_sitting_taller(self) -> None:
        base_lms = make_frontal_landmarks(
            nose=(0.380, 0.469),
            left_eye=(0.448, 0.407),
            right_eye=(0.367, 0.407),
            left_ear=(0.517, 0.445),
            right_ear=(0.365, 0.435),
            left_shoulder=(0.709, 0.892),
            right_shoulder=(0.275, 0.876),
        )
        base_m = extract_metrics(base_lms, 476, 330)
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Mover la silla entera (12% izquierda, 5% abajo) manteniendo buena postura -> SIN falso positivo
        shifted_chair = extract_metrics(
            make_frontal_landmarks(
                nose=(0.260, 0.519),
                left_eye=(0.328, 0.457),
                right_eye=(0.247, 0.457),
                left_ear=(0.397, 0.495),
                right_ear=(0.245, 0.485),
                left_shoulder=(0.589, 0.942),
                right_shoulder=(0.155, 0.926),
            ),
            476,
            330,
        )
        assert shifted_chair is not None
        ev_shift = evaluate_posture(shifted_chair, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_shift.is_good, ev_shift.issues)

        # Ambos hombros subidos/tensos (incluso con silla desplazada a otro sitio)
        both_raised = extract_metrics(
            make_frontal_landmarks(
                nose=(0.280, 0.469),
                left_eye=(0.348, 0.407),
                right_eye=(0.267, 0.407),
                left_ear=(0.417, 0.445),
                right_ear=(0.265, 0.435),
                left_shoulder=(0.609, 0.815),
                right_shoulder=(0.175, 0.800),
            ),
            476,
            330,
        )
        assert both_raised is not None
        ev_both = evaluate_posture(both_raised, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_both.is_good)
        self.assertIn("Hombros tensos / subidos", ev_both.issues)
        # No debe duplicar "Cuello caído o hombros encogidos"
        self.assertNotIn("Cuello caído o hombros encogidos", ev_both.issues)

        # Un solo hombro subido (por ejemplo, el del ratón, incluso con silla desplazada)
        one_raised = extract_metrics(
            make_frontal_landmarks(
                nose=(0.280, 0.469),
                left_eye=(0.348, 0.407),
                right_eye=(0.267, 0.407),
                left_ear=(0.417, 0.445),
                right_ear=(0.265, 0.435),
                left_shoulder=(0.609, 0.785),
                right_shoulder=(0.175, 0.876),
            ),
            476,
            330,
        )
        assert one_raised is not None
        ev_one = evaluate_posture(one_raised, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_one.is_good)
        self.assertIn("Hombros tensos / subidos", ev_one.issues)

        # Sentarse más erguido: hombros y cabeza suben juntos -> sin falso aviso
        taller = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.389),
                left_eye=(0.448, 0.327),
                right_eye=(0.367, 0.327),
                left_ear=(0.517, 0.365),
                right_ear=(0.365, 0.355),
                left_shoulder=(0.709, 0.812),
                right_shoulder=(0.275, 0.796),
            ),
            476,
            330,
        )
        assert taller is not None
        ev_taller = evaluate_posture(taller, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_taller.is_good, ev_taller.issues)

    def test_oblique_forward_and_protracted_shoulders(self) -> None:
        base_m = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Hombro cercano se enrolla hacia delante respecto a la oreja (facing_sign=-1 -> izquierda)
        protracted = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.640, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert protracted is not None
        ev_prot = evaluate_posture(protracted, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_prot.is_good)
        self.assertIn("Hombros adelantados / encorvados", ev_prot.issues)

        # Hombros cerrados hacia dentro (baja sh_to_ear_nose_ratio manteniendo cabeza fija)
        rounded = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.675, 0.892),
                right_shoulder=(0.310, 0.876),
            ),
            476,
            330,
        )
        assert rounded is not None
        ev_round = evaluate_posture(rounded, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_round.is_good)
        self.assertIn("Hombros adelantados / encorvados", ev_round.issues)

        # Apoyarse ligeramente hacia atrás (opuesto a facing_sign=-1) -> sin falso aviso
        lean_back = extract_metrics(
            make_frontal_landmarks(
                nose=(0.415, 0.469),
                left_eye=(0.483, 0.407),
                right_eye=(0.402, 0.407),
                left_ear=(0.552, 0.445),
                right_ear=(0.400, 0.435),
                left_shoulder=(0.744, 0.892),
                right_shoulder=(0.310, 0.876),
            ),
            476,
            330,
        )
        assert lean_back is not None
        ev_back = evaluate_posture(lean_back, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_back.is_good, ev_back.issues)

    def test_frontal_protracted_shoulders_vs_moving_back(self) -> None:
        base_m = extract_metrics(make_frontal_landmarks(), 640, 480)
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Ancho de hombros baja ~15% pero distancia entre ojos sigue igual -> encorvado
        protracted = extract_metrics(
            make_frontal_landmarks(
                left_shoulder=(0.33, 0.65),
                right_shoulder=(0.67, 0.65),
            ),
            640,
            480,
        )
        assert protracted is not None
        ev_prot = evaluate_posture(protracted, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_prot.is_good)
        self.assertIn("Hombros adelantados / encorvados", ev_prot.issues)

        # Alejar la silla: hombros y ojos se encogen proporcionalmente (15%) -> sin falso aviso
        moved_back = extract_metrics(
            make_frontal_landmarks(
                nose=(0.50, 0.4035),
                left_eye=(0.466, 0.3695),
                right_eye=(0.534, 0.3695),
                left_ear=(0.432, 0.395),
                right_ear=(0.568, 0.395),
                left_shoulder=(0.33, 0.65),
                right_shoulder=(0.67, 0.65),
            ),
            640,
            480,
        )
        assert moved_back is not None
        ev_back = evaluate_posture(moved_back, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_back.is_good, ev_back.issues)

    def test_calibration_shoulder_fields_and_legacy_compat(self) -> None:
        legacy_json = {
            "mode": "oblicua",
            "nose_height_ratio": 0.66,
            "ear_height_ratio": 0.71,
            "neck_angle_deg": -9.4,
            "facing_sign": -1,
        }
        legacy_cal = CalibrationData.from_dict(legacy_json)
        self.assertEqual(legacy_cal.left_neck_ratio, 0.0)
        self.assertEqual(legacy_cal.near_sh_ear_fwd, 0.0)

        cal = CalibrationData(
            mode="oblicua",
            nose_height_ratio=0.66,
            ear_height_ratio=0.71,
            neck_angle_deg=-9.4,
            facing_sign=-1,
            yaw_asymmetry=-0.40,
            left_neck_ratio=0.70,
            right_neck_ratio=0.72,
            near_sh_ear_fwd=-0.44,
            sh_to_ear_nose_ratio=3.14,
            shoulder_width_norm=0.434,
            eye_width_norm=0.081,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "calibracion.json"
            cal.save(path)
            loaded = CalibrationData.load(path)
            assert loaded is not None
            self.assertAlmostEqual(loaded.left_neck_ratio, 0.70, places=5)
            self.assertAlmostEqual(loaded.near_sh_ear_fwd, -0.44, places=5)
            self.assertAlmostEqual(loaded.sh_to_ear_nose_ratio, 3.14, places=5)

    def test_reclining_back_in_chair_is_not_flagged(self) -> None:
        base_m = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Reclinarse 15° en el respaldo (cabeza se va más atrás que hombros) -> SANO, sin aviso
        reclined = extract_metrics(
            make_frontal_landmarks(
                nose=(0.470, 0.509),
                left_eye=(0.538, 0.447),
                right_eye=(0.457, 0.447),
                left_ear=(0.607, 0.485),
                right_ear=(0.455, 0.475),
                left_shoulder=(0.739, 0.892),
                right_shoulder=(0.305, 0.876),
            ),
            476,
            330,
        )
        assert reclined is not None
        ev = evaluate_posture(reclined, calibration=cal, sensitivity="normal")
        self.assertTrue(ev.is_good, ev.issues)

    def test_audit_calibration_and_break_reminder(self) -> None:
        from posture_core import audit_calibration

        clean_cal = CalibrationData(
            mode="oblicua",
            shoulder_tilt_deg=1.5,
            head_tilt_deg=-0.5,
            neck_angle_deg=-9.5,
            facing_sign=-1,
            head_pitch_ratio=0.04,
        )
        self.assertEqual(audit_calibration(clean_cal), [])

        bad_cal = CalibrationData(
            mode="oblicua",
            shoulder_tilt_deg=7.2,
            head_tilt_deg=8.0,
            neck_angle_deg=-21.0,
            facing_sign=-1,
            head_pitch_ratio=0.16,
        )
        warns = audit_calibration(bad_cal)
        self.assertIn("Hombros algo desnivelados al calibrar", warns)
        self.assertIn("Cabeza algo inclinada al calibrar", warns)
        self.assertIn("Cuello algo adelantado al calibrar", warns)
        self.assertIn("Mirada algo baja al calibrar", warns)

        up_cal = CalibrationData(mode="oblicua", head_pitch_ratio=-0.04)
        self.assertIn("Cabeza algo levantada al calibrar", audit_calibration(up_cal))
        up_cal_deg = CalibrationData(mode="oblicua", head_pitch_deg=-6.5, head_pitch_ratio=0.01)
        self.assertIn("Cabeza algo levantada al calibrar", audit_calibration(up_cal_deg))
        neutral_deg = CalibrationData(mode="oblicua", head_pitch_deg=5.0, head_pitch_ratio=0.04)
        self.assertNotIn("Cabeza algo levantada al calibrar", audit_calibration(neutral_deg))

        self.assertEqual(PostureMonitorState().break_interval_seconds, 2400.0)
        good = extract_metrics(make_frontal_landmarks(), 640, 480)
        mon = PostureMonitorState(
            break_interval_seconds=100.0,
            break_reset_absence_seconds=45.0,
        )
        self.assertFalse(mon.update(good, 0.0).should_break_remind)
        # Breve ausencia (10 s) no reinicia el contador sentado
        self.assertFalse(mon.update(None, 50.0).should_break_remind)
        self.assertFalse(mon.update(None, 60.0).should_break_remind)
        self.assertFalse(mon.update(good, 61.0).should_break_remind)
        # Al superar 100 s dispara recordatorio de pausa activa y reinicia
        self.assertTrue(mon.update(good, 101.0).should_break_remind)
        self.assertFalse(mon.update(good, 110.0).should_break_remind)
        # Ausencia larga (>= 45 s) sí reinicia el contador de tiempo sentado
        mon.update(None, 150.0)
        mon.update(None, 200.0)
        self.assertFalse(mon.update(good, 205.0).should_break_remind)
        self.assertFalse(mon.update(good, 290.0).should_break_remind)
        self.assertTrue(mon.update(good, 306.0).should_break_remind)

    def test_leaky_integrator_and_hysteresis_survive_single_frame_noise(self) -> None:
        base_m = extract_metrics(make_frontal_landmarks(), 640, 480)
        assert base_m is not None
        mon = PostureMonitorState(
            grace_seconds=30.0,
            recovery_seconds=2.5,
            cooldown_seconds=60.0,
            ema_alpha=1.0,
            severity_weighted_grace=False,
        )
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(base_m)
        mon.finish_calibration()

        # Hombros desnivelados justo por encima del umbral (>6.5°, ~7.05°)
        borderline_bad = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.640), right_shoulder=(0.70, 0.706)),
            640,
            480,
        )
        # Fotograma con leve ruido a ~5.99° (bajo 6.5° sin histéresis, pero > 6.5*0.85=5.525° con histéresis)
        slight_dip = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.642), right_shoulder=(0.70, 0.698)),
            640,
            480,
        )
        self.assertTrue(evaluate_posture(slight_dip, mon.calibration, "normal").is_good)
        self.assertFalse(
            evaluate_posture(
                slight_dip,
                mon.calibration,
                "normal",
                active_issues=["Hombros desnivelados"],
            ).is_good
        )
        mon.update(base_m, 0.0)
        mon.update(borderline_bad, 1.0)
        u = mon.update(borderline_bad, 29.5)
        self.assertEqual(u.status, "advertencia")
        self.assertAlmostEqual(u.bad_elapsed, 28.5, places=2)

        # Histéresis mantiene estado malo ante una bajada leve por debajo del umbral de entrada
        u_dip = mon.update(slight_dip, 29.6)
        self.assertEqual(u_dip.status, "advertencia")
        self.assertGreater(u_dip.bad_elapsed, 28.5)

        # Incluso un fotograma aislado totalmente bueno (85 ms) NO borra los 28.6 s acumulados
        u_glitch = mon.update(base_m, 29.7)
        self.assertEqual(u_glitch.status, "ok")
        self.assertGreater(u_glitch.bad_elapsed, 28.0)

        # Al volver al estado malo sigue acumulando y dispara la alerta sin perder la cuenta
        u_alert = mon.update(borderline_bad, 31.8)
        self.assertEqual(u_alert.status, "alerta")
        self.assertTrue(u_alert.should_alert)

    def test_yaw_head_turn_in_oblique_does_not_false_trigger_forward_head(self) -> None:
        base_m = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Giro horizontal puro de cabeza (nariz se desplaza mucho a la izquierda, orejas siguen sobre cuello)
        pure_yaw_turn = extract_metrics(
            make_frontal_landmarks(
                nose=(0.305, 0.469),
                left_eye=(0.385, 0.407),
                right_eye=(0.320, 0.407),
                left_ear=(0.512, 0.445),
                right_ear=(0.375, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert pure_yaw_turn is not None
        ev = evaluate_posture(pure_yaw_turn, calibration=cal, sensitivity="normal")
        self.assertTrue(ev.is_good, ev.issues)

    def test_thoracic_slump_distinguished_from_raised_shoulders(self) -> None:
        base_m = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Hundirse de espalda mirando al frente: cabeza/orejas bajan en Y, hombros siguen quietos
        slumped = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.535),
                left_eye=(0.448, 0.473),
                right_eye=(0.367, 0.473),
                left_ear=(0.517, 0.511),
                right_ear=(0.365, 0.501),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert slumped is not None
        ev_slump = evaluate_posture(slumped, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_slump.is_good)
        self.assertIn("Cuello caído o hombros encogidos", ev_slump.issues)
        self.assertNotIn("Hombros tensos / subidos", ev_slump.issues)

    def test_one_euro_filter_and_robust_calibration(self) -> None:
        from posture_core import LandmarkSmoother, OneEuroFilter, _robust_center

        # _robust_center ignora valores extremos en calibraciones de >=5 muestras
        samples = [0.70, 0.71, 0.70, 0.71, 0.70, 0.71, 1.95, 0.05]
        center = _robust_center(samples)
        self.assertAlmostEqual(center, 0.705, places=2)

        # One Euro Filter amortigua ruido en reposo y sigue saltos rápidos sin quedarse atrás
        f = OneEuroFilter(min_cutoff=0.85, beta=4.5)
        vals = [f.filter(0.50 + (0.004 if i % 2 == 0 else -0.004), i * 0.08) for i in range(15)]
        jitter_std = float(np.std(vals[5:]))
        self.assertLess(jitter_std, 0.0025)
        # Movimiento rápido a 0.75
        fast = f.filter(0.75, 15 * 0.08)
        fast = f.filter(0.75, 16 * 0.08)
        self.assertGreater(fast, 0.71)

        # A 1 FPS (dt=1.0 s) el One Euro Filter sigue suavizando sin reiniciarse entre fotogramas
        f_low = OneEuroFilter(min_cutoff=0.85, beta=4.5)
        low_fps_vals = [
            f_low.filter(0.50 + (0.010 if i % 2 == 0 else -0.010), float(i))
            for i in range(8)
        ]
        self.assertLess(abs(low_fps_vals[-1] - 0.50), 0.008)

        smoother = LandmarkSmoother()
        smoothed_lms = smoother.smooth(make_frontal_landmarks(), 1.0)
        self.assertIsNotNone(smoothed_lms)

    def test_moderate_shoulder_faults_on_real_calibration_geometry(self) -> None:
        # Coordenadas 640x480 equivalentes a la calibración real del usuario (oblicua -5.9°)
        w, h = 640, 480
        base = dict(
            nose=(233.0 / w, 168.7 / h),
            left_eye=(280.0 / w, 145.0 / h),
            right_eye=(241.0 / w, 144.5 / h),
            left_ear=(323.5 / w, 157.0 / h),
            right_ear=(248.8 / w, 157.0 / h),
            left_shoulder=(430.5 / w, 349.3 / h),
            right_shoulder=(209.5 / w, 332.3 / h),
        )

        def mk(**mods):
            d = dict(base)
            for k, (dx_px, dy_px) in mods.items():
                d[k] = (d[k][0] + dx_px / w, d[k][1] + dy_px / h)
            return extract_metrics(make_frontal_landmarks(**d), w, h)

        m0 = mk()
        assert m0 is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(m0)
        cal = mon.finish_calibration()
        assert cal is not None

        # Subir ambos hombros ~2.5 cm (15 px) + estrechar 10 px
        ev = evaluate_posture(mk(left_shoulder=(-5, -15), right_shoulder=(5, -15)), cal, "normal")
        self.assertIn("Hombros tensos / subidos", ev.issues)

        # Subir solo hombro cercano ~3 cm (18 px)
        ev = evaluate_posture(mk(left_shoulder=(-4, -18)), cal, "normal")
        self.assertIn("Hombros tensos / subidos", ev.issues)

        # Subir solo hombro lejano ~3 cm (18 px)
        ev = evaluate_posture(mk(right_shoulder=(4, -18)), cal, "normal")
        self.assertIn("Hombros tensos / subidos", ev.issues)

        # Adelantar hombro cercano ~3.5 cm (22 px)
        ev = evaluate_posture(mk(left_shoulder=(-22, 0)), cal, "normal")
        self.assertIn("Hombros adelantados / encorvados", ev.issues)

        # Adelantar ambos hombros ~3.5 cm (22 px) sin mover la cabeza
        ev = evaluate_posture(mk(left_shoulder=(-22, 0), right_shoulder=(-15, 0)), cal, "normal")
        self.assertIn("Hombros adelantados / encorvados", ev.issues)

    def test_capture_history_save_ring_buffer_and_clear(self) -> None:
        from captures import clear_captures, load_capture_history, save_alert_capture

        dummy = np.zeros((120, 160, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            cap_dir = Path(tmpdir)
            entries = []
            for i in range(4):
                e = save_alert_capture(
                    dummy,
                    [f"Aviso {i}"],
                    captures_dir=cap_dir,
                    max_captures=3,
                )
                self.assertIsNotNone(e)
                assert e is not None
                entries.append(e)

            loaded = load_capture_history(cap_dir)
            self.assertEqual(len(loaded), 3)
            # Más reciente primero
            self.assertEqual(loaded[0].issues, ["Aviso 3"])
            self.assertEqual(loaded[1].issues, ["Aviso 2"])
            self.assertEqual(loaded[2].issues, ["Aviso 1"])
            # La más antigua fue eliminada del disco
            self.assertFalse((cap_dir / entries[0].filename).exists())
            self.assertTrue((cap_dir / entries[3].filename).exists())

            clear_captures(cap_dir)
            self.assertEqual(load_capture_history(cap_dir), [])
            self.assertEqual(list(cap_dir.glob("alerta_*.jpg")), [])

    def test_parse_agy_json_variants(self) -> None:
        from ai_reviewer import parse_agy_json

        stdout_ok = (
            "warning: minor notice\n"
            '{"status":"SUCCESS","structured_output":{"calidad":"buena",'
            '"resumen":"Postura equilibrada.","consejos":["Sigue así."]}}\n'
        )
        res = parse_agy_json(stdout_ok)
        self.assertTrue(res.ok)
        self.assertEqual(res.calidad, "buena")
        self.assertEqual(res.resumen, "Postura equilibrada.")
        self.assertEqual(res.consejos, ["Sigue así."])

        stdout_fallback = (
            '{"status":"SUCCESS","response":"{\\"calidad\\":\\"mejorable\\",'
            '\\"resumen\\":\\"Relaja hombros.\\",\\"consejos\\":[\\"Baja hombros.\\"]}"}'
        )
        res2 = parse_agy_json(stdout_fallback)
        self.assertTrue(res2.ok)
        self.assertEqual(res2.calidad, "mejorable")
        self.assertEqual(res2.consejos, ["Baja hombros."])

        res_err = parse_agy_json("not json at all")
        self.assertFalse(res_err.ok)
        self.assertEqual(res_err.calidad, "error")

    def test_tts_format_and_piper_synthesis(self) -> None:
        from tts_engine import (
            VOICE_MODEL,
            format_spoken_message,
            resolve_piper_bin,
            synthesize_to_wav,
        )

        self.assertEqual(
            format_spoken_message(["Hombros adelantados / encorvados"]),
            "Tienes los hombros adelantados, llévalos atrás.",
        )
        self.assertEqual(
            format_spoken_message(["Cuello extendido / mirando arriba"]),
            "Tienes la cabeza muy levantada, baja ligeramente la mirada.",
        )
        self.assertEqual(
            format_spoken_message(["Inclinado hacia la pantalla"]),
            "Te estás inclinando hacia la pantalla, apóyate en el respaldo.",
        )
        self.assertEqual(
            format_spoken_message(["Espalda escurrida en la silla"]),
            "Te estás escurriendo en la silla, recoloca la espalda en el respaldo.",
        )
        self.assertEqual(
            format_spoken_message(
                [
                    "Hombros tensos / subidos",
                    "Cabeza adelantada (cervical)",
                    "Hombros desnivelados",
                ]
            ),
            "Tienes los hombros tensos o subidos, relájalos. Tienes la cabeza adelantada.",
        )
        self.assertEqual(
            format_spoken_message(["Mensaje personalizado"]),
            "Mensaje personalizado.",
        )
        self.assertEqual(format_spoken_message([]), "Revisa tu postura.")

        if resolve_piper_bin() is not None and VOICE_MODEL.is_file():
            with tempfile.TemporaryDirectory() as tmpdir:
                cache = Path(tmpdir)
                wav1 = synthesize_to_wav(
                    "Tienes los hombros adelantados, llévalos atrás.",
                    cache_dir=cache,
                )
                self.assertIsNotNone(wav1)
                assert wav1 is not None
                self.assertTrue(wav1.is_file())
                self.assertGreater(wav1.stat().st_size, 10_000)
                self.assertEqual(wav1.read_bytes()[:4], b"RIFF")

                mtime1 = wav1.stat().st_mtime_ns
                wav2 = synthesize_to_wav(
                    "Tienes los hombros adelantados, llévalos atrás.",
                    cache_dir=cache,
                )
                self.assertEqual(wav1, wav2)
                assert wav2 is not None
                self.assertEqual(wav2.stat().st_mtime_ns, mtime1)

            # Modo one-shot (use_cache=False) no deja archivos residuales en la carpeta de caché
            with tempfile.TemporaryDirectory() as tmpdir:
                from unittest.mock import patch
                from tts_engine import speak_blocking

                cache = Path(tmpdir)
                with patch("tts_engine.play_wav_blocking", return_value=True) as mock_play:
                    ok = speak_blocking("Resumen único de IA.", cache_dir=cache, use_cache=False)
                    self.assertTrue(ok)
                    self.assertTrue(mock_play.called)
                self.assertEqual(list(cache.iterdir()), [])

    def test_oblique_looking_up_extension_detected_and_hysteresis(self) -> None:
        from dataclasses import replace

        upright = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert upright is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(upright)
        cal = mon.finish_calibration()
        assert cal is not None

        # Postura neutra sin avisos
        self.assertTrue(evaluate_posture(upright, calibration=cal, sensitivity="normal").is_good)

        # Cabeza claramente levantada (nariz arriba respecto a orejas)
        looking_up = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.365),
                left_eye=(0.448, 0.345),
                right_eye=(0.367, 0.345),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.892),
                right_shoulder=(0.275, 0.876),
            ),
            476,
            330,
        )
        assert looking_up is not None
        ev_up = evaluate_posture(looking_up, calibration=cal, sensitivity="normal")
        self.assertFalse(ev_up.is_good)
        self.assertIn("Cuello extendido / mirando arriba", ev_up.issues)
        self.assertNotIn("Hombros tensos / subidos", ev_up.issues)
        self.assertNotIn("Cuello flexionado / mirando abajo", ev_up.issues)

        # Histéresis con calibración nueva (head_pitch_deg): entre 8.5° y 10.0° en normal
        assert cal.head_pitch_deg is not None
        borderline_deg = replace(upright, head_pitch_deg=cal.head_pitch_deg - 9.2)
        ev_enter = evaluate_posture(borderline_deg, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_enter.is_good, ev_enter.issues)
        ev_keep = evaluate_posture(
            borderline_deg,
            calibration=cal,
            sensitivity="normal",
            active_issues=["Cuello extendido / mirando arriba"],
        )
        self.assertIn("Cuello extendido / mirando arriba", ev_keep.issues)

        # Histéresis con calibración heredada (head_pitch_deg=None): entre 0.85*0.052 y 0.052
        legacy_cal = replace(cal, head_pitch_deg=None)
        borderline_ratio = replace(upright, head_pitch_ratio=cal.head_pitch_ratio - 0.048)
        ev_legacy_enter = evaluate_posture(
            borderline_ratio, calibration=legacy_cal, sensitivity="normal"
        )
        self.assertTrue(ev_legacy_enter.is_good, ev_legacy_enter.issues)
        ev_legacy_keep = evaluate_posture(
            borderline_ratio,
            calibration=legacy_cal,
            sensitivity="normal",
            active_issues=["Cuello extendido / mirando arriba"],
        )
        self.assertIn("Cuello extendido / mirando arriba", ev_legacy_keep.issues)

        # Sin calibración oblicua: pitch fuertemente negativo dispara aviso
        ev_uncal = evaluate_posture(looking_up, calibration=None, sensitivity="normal")
        self.assertIn("Cuello extendido / mirando arriba", ev_uncal.issues)

    def test_oblique_real_looking_up_capture_geometry(self) -> None:
        # Geometría real medida por MediaPipe en captura mirando arriba (~30° oblicua,
        # oreja lejana ocluida 13 px más alta que la oreja cercana visible).
        w, h = 480, 360
        looking_up_real = extract_metrics(
            make_frontal_landmarks(
                nose=(200.8 / w, 126.1 / h),
                left_eye=(232.5 / w, 111.6 / h),
                right_eye=(203.6 / w, 106.5 / h),
                left_ear=(268.9 / w, 134.9 / h),
                right_ear=(219.4 / w, 121.8 / h),
                left_shoulder=(347.7 / w, 272.1 / h),
                right_shoulder=(150.0 / w, 261.4 / h),
            ),
            w,
            h,
        )
        assert looking_up_real is not None
        self.assertEqual(looking_up_real.mode, "oblicua")
        self.assertLess(looking_up_real.head_pitch_deg, -6.5)

        # Compatibilidad hacia atrás: JSON sin head_pitch_deg se carga como None
        legacy_dict = {
            "mode": "oblicua",
            "facing_sign": -1,
            "head_pitch_ratio": 0.0378,
            "neck_angle_deg": -4.0,
            "ear_height_ratio": 0.7256,
            "nose_height_ratio": 0.6878,
            "shoulder_tilt_deg": 7.9,
            "head_tilt_deg": 1.1,
        }
        legacy_cal = CalibrationData.from_dict(legacy_dict)
        self.assertIsNone(legacy_cal.head_pitch_deg)
        for sens in ("alta", "media-alta", "normal"):
            ev = evaluate_posture(looking_up_real, calibration=legacy_cal, sensitivity=sens)
            self.assertIn("Cuello extendido / mirando arriba", ev.issues, sens)

        # Calibración nueva con head_pitch_deg y roundtrip en JSON
        new_cal = CalibrationData(
            mode="oblicua",
            facing_sign=-1,
            head_pitch_ratio=0.0378,
            head_pitch_deg=6.5,
            neck_angle_deg=-4.0,
            ear_height_ratio=0.7256,
            nose_height_ratio=0.6878,
            shoulder_tilt_deg=7.9,
            head_tilt_deg=1.1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "calibracion.json"
            new_cal.save(p)
            loaded = CalibrationData.load(p)
            assert loaded is not None
            self.assertAlmostEqual(loaded.head_pitch_deg, 6.5, places=5)
        for sens in ("alta", "media-alta", "normal", "baja"):
            ev = evaluate_posture(looking_up_real, calibration=new_cal, sensitivity=sens)
            self.assertIn("Cuello extendido / mirando arriba", ev.issues, sens)

        # Sin calibración
        for sens in ("alta", "media-alta", "normal"):
            ev = evaluate_posture(looking_up_real, calibration=None, sensitivity=sens)
            self.assertIn("Cuello extendido / mirando arriba", ev.issues, sens)

    def test_frontal_looking_up_extension_detected(self) -> None:
        base_m = extract_metrics(make_frontal_landmarks(), 640, 480)
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(now=0.0, duration=1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Ligero movimiento dentro de tolerancia -> sin aviso, y summary expone inclinacion_cabeza
        slight_up = extract_metrics(
            make_frontal_landmarks(nose=(0.50, 0.34)),
            640,
            480,
        )
        assert slight_up is not None
        ev_ok = evaluate_posture(slight_up, calibration=cal, sensitivity="normal")
        self.assertTrue(ev_ok.is_good, ev_ok.issues)
        self.assertIn("inclinacion_cabeza", ev_ok.summary)

        # Nariz claramente elevada sobre la línea de las orejas (calibrado y sin calibrar)
        looking_up = extract_metrics(
            make_frontal_landmarks(
                nose=(0.50, 0.25),
                left_eye=(0.46, 0.24),
                right_eye=(0.54, 0.24),
            ),
            640,
            480,
        )
        assert looking_up is not None
        ev_cal = evaluate_posture(looking_up, calibration=cal, sensitivity="normal")
        self.assertIn("Cuello extendido / mirando arriba", ev_cal.issues)
        self.assertIn("inclinacion_cabeza", ev_cal.summary)

        ev_uncal = evaluate_posture(looking_up, calibration=None, sensitivity="normal")
        self.assertIn("Cuello extendido / mirando arriba", ev_uncal.issues)

    def test_oblique_angular_flexion_and_no_false_head_tilt_on_pitch(self) -> None:
        w, h = 640, 480
        base = dict(
            nose=(218.0 / w, 190.0 / h),
            left_eye=(264.0 / w, 166.0 / h),
            right_eye=(224.0 / w, 165.0 / h),
            left_ear=(312.0 / w, 181.0 / h),
            right_ear=(244.0 / w, 178.0 / h),
            left_shoulder=(445.0 / w, 382.0 / h),
            right_shoulder=(188.0 / w, 355.0 / h),
        )
        m0 = extract_metrics(make_frontal_landmarks(**base), w, h)
        assert m0 is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(m0)
        cal = mon.finish_calibration()
        assert cal is not None

        # Flexión moderada ~12° (debería saltar en media-alta usando head_pitch_deg)
        import math

        rad = math.radians(12.0)
        flex = dict(base)
        flex["nose"] = (218.0 / w, (190.0 + 94.0 * math.sin(rad)) / h)
        flex["left_eye"] = (264.0 / w, (166.0 + 55.0 * math.sin(rad)) / h)
        flex["right_eye"] = (224.0 / w, (165.0 + 55.0 * math.sin(rad)) / h)
        m_flex = extract_metrics(make_frontal_landmarks(**flex), w, h)
        assert m_flex is not None
        ev_flex = evaluate_posture(m_flex, cal, "media-alta")
        self.assertIn("Cuello flexionado / mirando abajo", ev_flex.issues)

        # Geometría real mirando arriba: detecta extensión sin falso positivo de cabeza ladeada
        w2, h2 = 480, 360
        looking_up_real = extract_metrics(
            make_frontal_landmarks(
                nose=(200.8 / w2, 126.1 / h2),
                left_eye=(232.5 / w2, 111.6 / h2),
                right_eye=(203.6 / w2, 106.5 / h2),
                left_ear=(268.9 / w2, 134.9 / h2),
                right_ear=(219.4 / w2, 121.8 / h2),
                left_shoulder=(347.7 / w2, 272.1 / h2),
                right_shoulder=(150.0 / w2, 261.4 / h2),
            ),
            w2,
            h2,
        )
        assert looking_up_real is not None
        legacy_cal = CalibrationData(
            mode="oblicua",
            facing_sign=-1,
            head_pitch_ratio=0.0378,
            neck_angle_deg=-4.0,
            ear_height_ratio=0.7256,
            nose_height_ratio=0.6878,
            shoulder_tilt_deg=7.9,
            head_tilt_deg=1.1,
            yaw_asymmetry=-0.87,
        )
        for sens in ("media-alta", "normal"):
            ev_up = evaluate_posture(looking_up_real, legacy_cal, sens)
            self.assertIn("Cuello extendido / mirando arriba", ev_up.issues, sens)
            self.assertNotIn("Cabeza inclinada lateralmente", ev_up.issues, sens)

    def test_lean_closer_and_chair_slouch_detected_without_false_positives(self) -> None:
        from dataclasses import replace

        w, h = 640, 480
        base = dict(
            nose=(218.0 / w, 190.0 / h),
            left_eye=(264.0 / w, 166.0 / h),
            right_eye=(224.0 / w, 165.0 / h),
            left_ear=(312.0 / w, 181.0 / h),
            right_ear=(244.0 / w, 178.0 / h),
            left_shoulder=(445.0 / w, 382.0 / h),
            right_shoulder=(188.0 / w, 355.0 / h),
        )
        m0 = extract_metrics(make_frontal_landmarks(**base), w, h)
        assert m0 is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(m0)
        cal = mon.finish_calibration()
        assert cal is not None

        # Acercarse en bloque ~16% hacia la pantalla
        s = 1.16
        cx, cy = 320.0, 260.0
        closer = {
            k: ((cx + (x * w - cx) * s) / w, (cy + (y * h - cy) * s) / h)
            for k, (x, y) in base.items()
        }
        m_closer = extract_metrics(make_frontal_landmarks(**closer), w, h)
        assert m_closer is not None
        self.assertIn(
            "Inclinado hacia la pantalla",
            evaluate_posture(m_closer, cal, "media-alta").issues,
        )
        # Fallback en calibración heredada sin head_scale_norm
        legacy_cal = replace(cal, head_scale_norm=0.0)
        self.assertIn(
            "Inclinado hacia la pantalla",
            evaluate_posture(m_closer, legacy_cal, "media-alta").issues,
        )

        # Escurrirse hacia abajo en la silla (dy = +0.11)
        slouched = {k: (x, y + 0.11) for k, (x, y) in base.items()}
        m_slouch = extract_metrics(make_frontal_landmarks(**slouched), w, h)
        assert m_slouch is not None
        self.assertIn(
            "Espalda escurrida en la silla",
            evaluate_posture(m_slouch, cal, "media-alta").issues,
        )

        # Ajuste pequeño (dy = +0.05) o sentarse más erguido (dy = -0.08) -> OK
        small_shift = {k: (x, y + 0.05) for k, (x, y) in base.items()}
        m_small = extract_metrics(make_frontal_landmarks(**small_shift), w, h)
        assert m_small is not None
        self.assertTrue(evaluate_posture(m_small, cal, "media-alta").is_good)

        taller = {k: (x, y - 0.08) for k, (x, y) in base.items()}
        m_taller = extract_metrics(make_frontal_landmarks(**taller), w, h)
        assert m_taller is not None
        self.assertTrue(evaluate_posture(m_taller, cal, "media-alta").is_good)

    def test_combined_moderate_posture_faults_detected(self) -> None:
        w, h = 640, 480
        base = dict(
            nose=(218.0 / w, 190.0 / h),
            left_eye=(264.0 / w, 166.0 / h),
            right_eye=(224.0 / w, 165.0 / h),
            left_ear=(312.0 / w, 181.0 / h),
            right_ear=(244.0 / w, 178.0 / h),
            left_shoulder=(445.0 / w, 382.0 / h),
            right_shoulder=(188.0 / w, 355.0 / h),
        )
        m0 = extract_metrics(make_frontal_landmarks(**base), w, h)
        assert m0 is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(m0)
        cal = mon.finish_calibration()
        assert cal is not None

        def mk(**mods):
            d = dict(base)
            for k, (dx_px, dy_px) in mods.items():
                d[k] = (d[k][0] + dx_px / w, d[k][1] + dy_px / h)
            return extract_metrics(make_frontal_landmarks(**d), w, h)

        # Un único factor moderado (solo hombro caído ~4.8° < 5.5°) -> sigue siendo buena postura
        single_mod = mk(right_shoulder=(0.0, 21.5))
        assert single_mod is not None
        self.assertTrue(evaluate_posture(single_mod, cal, "media-alta").is_good)

        # Caso A: apoyado en reposabrazos (hombro caído ~4.8° + cabeza ladeada ~6.2°)
        armrest = mk(
            right_shoulder=(0.0, 21.5),
            left_eye=(0.0, -2.2),
            right_eye=(0.0, 2.2),
            left_ear=(0.0, -3.5),
            right_ear=(0.0, 3.5),
        )
        assert armrest is not None
        ev_arm = evaluate_posture(armrest, cal, "media-alta")
        self.assertFalse(ev_arm.is_good)
        self.assertIn("Hombros desnivelados", ev_arm.issues)
        self.assertIn("Cabeza inclinada lateralmente", ev_arm.issues)

        # Histéresis combinada: algo menor que el umbral de entrada pero dentro de 0.85x se mantiene
        armrest_mild = mk(
            right_shoulder=(0.0, 19.0),
            left_eye=(0.0, -1.9),
            right_eye=(0.0, 1.9),
            left_ear=(0.0, -3.0),
            right_ear=(0.0, 3.0),
        )
        assert armrest_mild is not None
        self.assertTrue(evaluate_posture(armrest_mild, cal, "media-alta").is_good)
        self.assertFalse(
            evaluate_posture(
                armrest_mild,
                cal,
                "media-alta",
                active_issues=["Hombros desnivelados", "Cabeza inclinada lateralmente"],
            ).is_good
        )

        # Caso B: slouch moderado multipunto (cabeza 2.5cm adelante + hombro 2cm adelante + 10° abajo)
        px = 6.5
        slouch_combo = mk(
            nose=(-2.5 * px, 14.0),
            left_eye=(-2.5 * px, 7.0),
            right_eye=(-2.5 * px, 7.0),
            left_ear=(-2.5 * px, 0.0),
            right_ear=(-2.5 * px, 0.0),
            left_shoulder=(-2.0 * px, -1.0 * px),
            right_shoulder=(0.0, 0.0),
        )
        assert slouch_combo is not None
        ev_combo = evaluate_posture(slouch_combo, cal, "media-alta")
        self.assertFalse(ev_combo.is_good)
        self.assertGreaterEqual(len(ev_combo.issues), 2)

    def test_openspec_structure_valid(self) -> None:
        import re

        root = Path(__file__).resolve().parent
        openspec = root / "openspec"
        self.assertFalse((root / "specs").exists(), "El directorio legado specs/ debe retirarse")

        cfg = openspec / "config.yaml"
        self.assertTrue(cfg.is_file())
        cfg_txt = cfg.read_text(encoding="utf-8")
        for token in ("schema: spec-driven", "context:", "rules:"):
            self.assertIn(token, cfg_txt)

        def assert_valid_spec_md(path: Path, require_purpose: bool, delta: bool) -> None:
            text = path.read_text(encoding="utf-8")
            if require_purpose:
                self.assertIn("## Purpose", text, str(path))
                self.assertIn("## Requirements", text, str(path))
            if delta:
                self.assertTrue(
                    "## ADDED Requirements" in text or "## MODIFIED Requirements" in text,
                    str(path),
                )
            reqs = re.split(r"(?m)^### Requirement:\s*", text)[1:]
            self.assertGreaterEqual(len(reqs), 1, f"Sin requisitos en {path}")
            for req in reqs:
                body = req.split("#### Scenario:")[0]
                self.assertTrue(
                    "SHALL" in body or "MUST" in body,
                    f"Falta SHALL/MUST en requisito de {path}",
                )
                scenarios = re.split(r"(?m)^#### Scenario:\s*", req)[1:]
                self.assertGreaterEqual(len(scenarios), 1, f"Sin escenarios en {path}")
                for sc in scenarios:
                    self.assertIn("- **WHEN**", sc, str(path))
                    self.assertIn("- **THEN**", sc, str(path))

        for cap in ("posture-evaluation", "calibration-and-monitoring", "notifications-and-ai-review"):
            spec_path = openspec / "specs" / cap / "spec.md"
            self.assertTrue(spec_path.is_file(), str(spec_path))
            assert_valid_spec_md(spec_path, require_purpose=True, delta=False)

        archived = sorted((openspec / "changes" / "archive").iterdir())
        self.assertGreaterEqual(len(archived), 2)
        for ch_dir in archived:
            for artifact in ("proposal.md", "design.md", "tasks.md"):
                self.assertTrue((ch_dir / artifact).is_file(), str(ch_dir / artifact))
            deltas = list((ch_dir / "specs").glob("*/spec.md"))
            self.assertGreaterEqual(len(deltas), 1, str(ch_dir))
            for delta_path in deltas:
                assert_valid_spec_md(delta_path, require_purpose=False, delta=True)

    def test_ppm_and_detector_integration(self) -> None:
        from postura import MODEL_PATH, PostureDetector, ppm_from_rgb

        rgb = np.zeros((10, 20, 3), dtype=np.uint8)
        ppm = ppm_from_rgb(rgb)
        self.assertTrue(ppm.startswith(b"P6 20 10 255\n"))
        self.assertEqual(len(ppm), len(b"P6 20 10 255\n") + 10 * 20 * 3)

        detector = PostureDetector(MODEL_PATH)
        try:
            dummy_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
            res = detector.detect(dummy_bgr)
            self.assertIsNone(res)
        finally:
            detector.close()

    def test_worst_frame_tracker_picks_worst_bad_frame(self) -> None:
        from captures import WorstFrameTracker
        from posture_core import PostureEvaluation

        tracker = WorstFrameTracker()
        f_mild = np.full((10, 10, 3), 10, dtype=np.uint8)
        f_worst = np.full((10, 10, 3), 200, dtype=np.uint8)
        f_recover = np.full((10, 10, 3), 50, dtype=np.uint8)

        ev_mild = PostureEvaluation(
            is_good=False,
            issues=["Cabeza adelantada (cervical)"],
            severity=1.15,
        )
        ev_worst = PostureEvaluation(
            is_good=False,
            issues=["Cabeza adelantada (cervical)", "Hombros adelantados / encorvados"],
            severity=1.85,
        )
        ev_recover = PostureEvaluation(is_good=True, issues=[], severity=0.45)

        tracker.observe(f_mild, None, ev_mild)
        tracker.observe(f_worst, None, ev_worst)
        # Mutar el array original no debe afectar la copia guardada en el tracker
        f_worst[:] = 0
        # Un fotograma bueno posterior (por retraso de la EMA) no debe reemplazar al peor
        tracker.observe(f_recover, None, ev_recover)

        out_frame, out_lms, out_eval = tracker.pop_best(f_recover, None, ev_mild)
        self.assertIsNone(out_lms)
        self.assertEqual(int(out_frame[0, 0, 0]), 200)
        self.assertEqual(out_eval.severity, 1.85)
        self.assertEqual(out_eval.issues, ev_worst.issues)

        # Tras pop_best el tracker queda limpio para la siguiente ventana de alerta
        out_frame2, _, out_eval2 = tracker.pop_best(f_recover, None, ev_mild)
        self.assertEqual(int(out_frame2[0, 0, 0]), 50)
        self.assertEqual(out_eval2.issues, ev_mild.issues)

    def test_worst_frame_tracker_fallback_when_only_good_raw(self) -> None:
        from captures import WorstFrameTracker
        from posture_core import PostureEvaluation

        tracker = WorstFrameTracker()
        f_good = np.full((8, 8, 3), 30, dtype=np.uint8)
        f_alert = np.full((8, 8, 3), 90, dtype=np.uint8)
        ev_good = PostureEvaluation(is_good=True, issues=[], severity=0.6)
        ev_alert = PostureEvaluation(is_good=False, issues=["Cabeza inclinada lateralmente"], severity=1.05)

        tracker.observe(f_good, None, ev_good)
        out_frame, _, out_eval = tracker.pop_best(f_alert, None, ev_alert)
        self.assertEqual(int(out_frame[0, 0, 0]), 90)
        self.assertEqual(out_eval.issues, ev_alert.issues)

        tracker.observe(f_alert, None, ev_alert)
        tracker.clear()
        out_frame2, _, _ = tracker.pop_best(f_good, None, ev_alert)
        self.assertEqual(int(out_frame2[0, 0, 0]), 30)

    def test_evaluation_severity_scales_with_deviation(self) -> None:
        base_lms = make_frontal_landmarks()
        base_m = extract_metrics(base_lms, 640, 480)
        assert base_m is not None
        cal = CalibrationData(
            mode=base_m.mode,
            shoulder_tilt_deg=base_m.shoulder_tilt_deg,
            head_tilt_deg=base_m.head_tilt_deg,
            ear_height_ratio=base_m.ear_height_ratio,
            nose_height_ratio=base_m.nose_height_ratio,
            eye_shoulder_ratio=base_m.eye_shoulder_ratio,
            head_shift_ratio=base_m.head_shift_ratio,
            head_pitch_ratio=base_m.head_pitch_ratio,
        )
        ev_ok = evaluate_posture(base_m, cal, "normal")
        self.assertTrue(ev_ok.is_good)
        self.assertLess(ev_ok.severity, 0.1)

        mild_lms = make_frontal_landmarks(left_shoulder=(0.36, 0.56), right_shoulder=(0.64, 0.62))
        bad_lms = make_frontal_landmarks(left_shoulder=(0.36, 0.53), right_shoulder=(0.64, 0.65))
        mild_m = extract_metrics(mild_lms, 640, 480)
        bad_m = extract_metrics(bad_lms, 640, 480)
        assert mild_m is not None and bad_m is not None
        ev_mild = evaluate_posture(mild_m, cal, "normal")
        ev_bad = evaluate_posture(bad_m, cal, "normal")
        self.assertFalse(ev_mild.is_good)
        self.assertFalse(ev_bad.is_good)
        self.assertGreater(ev_bad.severity, ev_mild.severity)
        self.assertGreater(ev_mild.severity, 1.0)

    def test_cancel_calibration_preserves_previous_reference(self) -> None:
        base_lms = make_frontal_landmarks()
        base_m = extract_metrics(base_lms, 640, 480)
        assert base_m is not None
        cal = CalibrationData(
            mode=base_m.mode,
            shoulder_tilt_deg=1.5,
            head_tilt_deg=0.5,
            ear_height_ratio=base_m.ear_height_ratio,
            nose_height_ratio=base_m.nose_height_ratio,
            eye_shoulder_ratio=base_m.eye_shoulder_ratio,
            head_shift_ratio=base_m.head_shift_ratio,
            head_pitch_ratio=base_m.head_pitch_ratio,
        )
        state = PostureMonitorState(calibration=cal)
        state.start_calibration(10.0, duration=2.0)
        state.add_calibration_sample(base_m)
        self.assertTrue(state.is_calibrating)
        state.cancel_calibration()
        self.assertFalse(state.is_calibrating)
        self.assertIs(state.calibration, cal)
        self.assertEqual(state.calibration.shoulder_tilt_deg, 1.5)

    def test_user_preferences_roundtrip_and_sanitization(self) -> None:
        from postura import parse_args
        from posture_core import UserPreferences

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "configuracion.json"
            # Archivo inexistente -> valores por defecto (perfil jornada)
            dflt = UserPreferences.load(path)
            self.assertTrue(dflt.voice)
            self.assertFalse(dflt.sound)
            self.assertEqual(dflt.sensitivity, "normal")
            self.assertEqual(dflt.grace_seconds, 60.0)
            self.assertEqual(dflt.cooldown_seconds, 180.0)
            self.assertEqual(dflt.recovery_seconds, 6.0)
            self.assertTrue(dflt.backoff_enabled)
            self.assertEqual(dflt.cooldown_max_seconds, 600.0)
            self.assertTrue(dflt.severity_weighted_grace)
            self.assertTrue(dflt.soft_first_alert)
            self.assertEqual(dflt.shoulder_margin_scale, 1.5)
            self.assertTrue(dflt.combined_enabled)
            self.assertEqual(dflt.combined_sum_threshold, 1.65)
            self.assertEqual(dflt.break_minutes, 40.0)

            prefs = UserPreferences(
                voice=False,
                sound=True,
                ai_on_cal=False,
                break_enabled=False,
                sensitivity="alta",
                analysis_fps=3.0,
                show_video=False,
                grace_seconds=45.0,
                cooldown_seconds=240.0,
                recovery_seconds=8.0,
                backoff_enabled=False,
                cooldown_max_seconds=480.0,
                severity_weighted_grace=False,
                soft_first_alert=False,
                shoulder_margin_scale=1.7,
                combined_enabled=False,
                combined_sum_threshold=1.8,
                break_minutes=30.0,
            )
            prefs.save(path)
            loaded = UserPreferences.load(path)
            self.assertEqual(loaded, prefs)

            # JSON legado sin campos nuevos -> completa con valores por defecto
            path.write_text('{"voice": true, "sound": true, "sensitivity": "media-alta"}', encoding="utf-8")
            legacy = UserPreferences.load(path)
            self.assertTrue(legacy.sound)
            self.assertEqual(legacy.sensitivity, "media-alta")
            self.assertEqual(legacy.grace_seconds, 60.0)
            self.assertEqual(legacy.cooldown_seconds, 180.0)

            # Archivo corrupto o valores inválidos -> fallback seguro
            path.write_text("{corrupto", encoding="utf-8")
            self.assertEqual(UserPreferences.load(path), UserPreferences())

            bad = UserPreferences.from_dict(
                {
                    "voice": "no",
                    "sensitivity": "inventada",
                    "analysis_fps": 99.0,
                    "show_video": 123,
                    "grace_seconds": True,
                    "cooldown_seconds": 300.0,
                    "cooldown_max_seconds": 120.0,
                    "shoulder_margin_scale": 9.9,
                    "combined_sum_threshold": False,
                    "break_minutes": -5.0,
                }
            )
            self.assertTrue(bad.voice)
            self.assertEqual(bad.sensitivity, "normal")
            self.assertEqual(bad.analysis_fps, 15.0)
            self.assertTrue(bad.show_video)
            self.assertEqual(bad.grace_seconds, 60.0)
            self.assertEqual(bad.cooldown_seconds, 300.0)
            self.assertEqual(bad.cooldown_max_seconds, 300.0)
            self.assertEqual(bad.shoulder_margin_scale, 2.5)
            self.assertEqual(bad.combined_sum_threshold, 1.65)
            self.assertEqual(bad.break_minutes, 0.0)

        ns = parse_args(["--sensitivity=alta", "--no-voice"])
        self.assertIn("--sensitivity", ns._cli_flags)
        self.assertIn("--no-voice", ns._cli_flags)
        self.assertNotIn("--sound", ns._cli_flags)
        self.assertEqual(ns.grace, 60.0)
        self.assertEqual(ns.cooldown, 180.0)

    def test_monitor_global_cooldown_and_exponential_backoff(self) -> None:
        good = extract_metrics(make_frontal_landmarks(), 640, 480)
        bad = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.56), right_shoulder=(0.70, 0.74)),
            640,
            480,
        )
        mon = PostureMonitorState(
            grace_seconds=10.0,
            recovery_seconds=6.0,
            cooldown_seconds=180.0,
            cooldown_max_seconds=600.0,
            backoff_enabled=True,
            severity_weighted_grace=False,
            soft_first_alert=False,
            ema_alpha=1.0,
        )
        # 1.er aviso tras 10 s de mala postura
        mon.update(bad, 0.0)
        u1 = mon.update(bad, 10.0)
        self.assertTrue(u1.should_alert)
        self.assertEqual(u1.alert_level, "completo")

        # 2.º aviso del episodio exige 180 s (t = 190)
        self.assertFalse(mon.update(bad, 189.0).should_alert)
        u2 = mon.update(bad, 190.0)
        self.assertTrue(u2.should_alert)

        # 3.er aviso del episodio exige 360 s (180 * 2 -> t = 550)
        self.assertFalse(mon.update(bad, 370.0).should_alert)
        self.assertFalse(mon.update(bad, 549.0).should_alert)
        u3 = mon.update(bad, 550.0)
        self.assertTrue(u3.should_alert)

        # 4.º aviso del episodio se recorta al tope de 600 s (t = 1150)
        self.assertFalse(mon.update(bad, 1149.0).should_alert)
        u4 = mon.update(bad, 1150.0)
        self.assertTrue(u4.should_alert)

        # Recuperación sostenida >= 6 s reinicia el episodio (backoff vuelve a base)
        mon.update(good, 1155.0)
        mon.update(good, 1162.0)
        mon.update(bad, 1163.0)
        # Todavía no pasaron 180 s globales desde 1150 -> bloqueado
        u_early = mon.update(bad, 1175.0)
        self.assertFalse(u_early.should_alert)
        # Al llegar a 1150 + 180 = 1330 vuelve a avisar
        self.assertTrue(mon.update(bad, 1330.0).should_alert)

    def test_monitor_severity_weighted_grace_and_soft_first_alert(self) -> None:
        base_lms = make_frontal_landmarks()
        good = extract_metrics(base_lms, 640, 480)
        assert good is not None
        cal = CalibrationData(
            mode=good.mode,
            shoulder_tilt_deg=good.shoulder_tilt_deg,
            head_tilt_deg=good.head_tilt_deg,
            ear_height_ratio=good.ear_height_ratio,
            nose_height_ratio=good.nose_height_ratio,
            eye_shoulder_ratio=good.eye_shoulder_ratio,
            head_shift_ratio=good.head_shift_ratio,
            head_pitch_ratio=good.head_pitch_ratio,
        )
        # Desvío leve (~8.1° vs umbral 6.5° -> severity ~1.25)
        mild_bad = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.56), right_shoulder=(0.70, 0.617)),
            640,
            480,
        )
        # Desvío marcado (~22° vs umbral 6.5° -> severity > 1.8)
        severe_bad = extract_metrics(
            make_frontal_landmarks(left_shoulder=(0.30, 0.50), right_shoulder=(0.70, 0.68)),
            640,
            480,
        )
        mon_mild = PostureMonitorState(
            grace_seconds=60.0,
            recovery_seconds=5.0,
            cooldown_seconds=180.0,
            calibration=cal,
            severity_weighted_grace=True,
            soft_first_alert=True,
            ema_alpha=1.0,
        )
        mon_sev = PostureMonitorState(
            grace_seconds=60.0,
            recovery_seconds=5.0,
            cooldown_seconds=180.0,
            calibration=cal,
            severity_weighted_grace=True,
            soft_first_alert=True,
            ema_alpha=1.0,
        )
        mon_mild.update(mild_bad, 0.0)
        mon_sev.update(severe_bad, 0.0)
        u_mild = mon_mild.update(mild_bad, 30.0)
        u_sev = mon_sev.update(severe_bad, 30.0)
        self.assertGreater(u_sev.bad_elapsed, u_mild.bad_elapsed)

        # Primer aviso del episodio es "suave" y el segundo "completo"
        u_first = mon_sev.update(severe_bad, 45.0)
        self.assertTrue(u_first.should_alert)
        self.assertEqual(u_first.alert_level, "suave")
        u_second = mon_sev.update(severe_bad, 230.0)
        self.assertTrue(u_second.should_alert)
        self.assertEqual(u_second.alert_level, "completo")

        # Tras recuperación sostenida >= 5 s el nuevo episodio vuelve a empezar en "suave"
        mon_sev.update(good, 235.0)
        mon_sev.update(good, 241.0)
        mon_sev.update(severe_bad, 242.0)
        u_new_ep = mon_sev.update(severe_bad, 420.0)
        self.assertTrue(u_new_ep.should_alert)
        self.assertEqual(u_new_ep.alert_level, "suave")

    def test_configurable_shoulder_margin_and_combined_threshold(self) -> None:
        base_lms = make_frontal_landmarks(
            nose=(0.380, 0.469),
            left_eye=(0.448, 0.407),
            right_eye=(0.367, 0.407),
            left_ear=(0.517, 0.445),
            right_ear=(0.365, 0.435),
            left_shoulder=(0.709, 0.892),
            right_shoulder=(0.275, 0.876),
        )
        base_m = extract_metrics(base_lms, 476, 330)
        assert base_m is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(base_m)
        cal = mon.finish_calibration()
        assert cal is not None

        # Subida leve (~8.6%): dispara con margen 1.0×, se ignora con 1.5× (umbral 11.25%)
        mild_shrug = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.854),
                right_shoulder=(0.275, 0.838),
            ),
            476,
            330,
        )
        assert mild_shrug is not None
        ev_strict = evaluate_posture(mild_shrug, cal, "normal", shoulder_margin_scale=1.0)
        ev_relaxed = evaluate_posture(mild_shrug, cal, "normal", shoulder_margin_scale=1.5)
        self.assertIn("Hombros tensos / subidos", ev_strict.issues)
        self.assertNotIn("Hombros tensos / subidos", ev_relaxed.issues)

        # Subida clara (~18%): sigue detectándose incluso con 1.5×
        big_shrug = extract_metrics(
            make_frontal_landmarks(
                nose=(0.380, 0.469),
                left_eye=(0.448, 0.407),
                right_eye=(0.367, 0.407),
                left_ear=(0.517, 0.445),
                right_ear=(0.365, 0.435),
                left_shoulder=(0.709, 0.812),
                right_shoulder=(0.275, 0.796),
            ),
            476,
            330,
        )
        assert big_shrug is not None
        self.assertIn(
            "Hombros tensos / subidos",
            evaluate_posture(big_shrug, cal, "normal", shoulder_margin_scale=1.5).issues,
        )

        # Evaluación combinada configurable
        w, h = 640, 480
        cbase = dict(
            nose=(218.0 / w, 190.0 / h),
            left_eye=(264.0 / w, 166.0 / h),
            right_eye=(224.0 / w, 165.0 / h),
            left_ear=(312.0 / w, 181.0 / h),
            right_ear=(244.0 / w, 178.0 / h),
            left_shoulder=(445.0 / w, 382.0 / h),
            right_shoulder=(188.0 / w, 355.0 / h),
        )
        m0 = extract_metrics(make_frontal_landmarks(**cbase), w, h)
        assert m0 is not None
        mon2 = PostureMonitorState()
        mon2.start_calibration(0.0, 1.0)
        mon2.add_calibration_sample(m0)
        cal2 = mon2.finish_calibration()
        assert cal2 is not None
        d = dict(cbase)
        d["right_shoulder"] = (d["right_shoulder"][0], d["right_shoulder"][1] + 21.5 / h)
        d["left_eye"] = (d["left_eye"][0], d["left_eye"][1] - 2.2 / h)
        d["right_eye"] = (d["right_eye"][0], d["right_eye"][1] + 2.2 / h)
        d["left_ear"] = (d["left_ear"][0], d["left_ear"][1] - 3.5 / h)
        d["right_ear"] = (d["right_ear"][0], d["right_ear"][1] + 3.5 / h)
        armrest = extract_metrics(make_frontal_landmarks(**d), w, h)
        assert armrest is not None
        self.assertFalse(evaluate_posture(armrest, cal2, "media-alta", combined_enabled=True, combined_sum_threshold=1.48).is_good)
        self.assertTrue(evaluate_posture(armrest, cal2, "media-alta", combined_enabled=False).is_good)
        self.assertTrue(evaluate_posture(armrest, cal2, "media-alta", combined_enabled=True, combined_sum_threshold=1.80).is_good)

    def test_alert_profiles_and_apply_preferences(self) -> None:
        from posture_core import ALERT_PROFILES, UserPreferences

        for name in ("frecuente", "jornada", "relajado"):
            self.assertIn(name, ALERT_PROFILES)
            prof = ALERT_PROFILES[name]
            self.assertIn("grace_seconds", prof)
            self.assertIn("cooldown_seconds", prof)
            self.assertIn("shoulder_margin_scale", prof)

        mon = PostureMonitorState()
        prefs = UserPreferences(
            sensitivity="alta",
            grace_seconds=90.0,
            cooldown_seconds=300.0,
            recovery_seconds=8.0,
            backoff_enabled=True,
            cooldown_max_seconds=900.0,
            severity_weighted_grace=True,
            soft_first_alert=True,
            shoulder_margin_scale=1.8,
            combined_enabled=False,
            combined_sum_threshold=1.80,
            break_enabled=True,
            break_minutes=50.0,
        )
        mon.apply_preferences(prefs)
        self.assertEqual(mon.sensitivity, "alta")
        self.assertEqual(mon.grace_seconds, 90.0)
        self.assertEqual(mon.cooldown_seconds, 300.0)
        self.assertEqual(mon.recovery_seconds, 8.0)
        self.assertEqual(mon.cooldown_max_seconds, 900.0)
        self.assertEqual(mon.shoulder_margin_scale, 1.8)
        self.assertFalse(mon.combined_enabled)
        self.assertEqual(mon.combined_sum_threshold, 1.80)
        self.assertEqual(mon.break_interval_seconds, 3000.0)

    def test_yaw_turn_and_mode_change_suppresses_perspective_false_positives(self) -> None:
        from dataclasses import replace

        # Calibración realista en modo oblicuo (yaw_asymmetry ~ -0.97)
        w, h = 640, 480
        base = dict(
            nose=(233.0 / w, 168.7 / h),
            left_eye=(280.0 / w, 145.0 / h),
            right_eye=(241.0 / w, 144.5 / h),
            left_ear=(323.5 / w, 157.0 / h),
            right_ear=(248.8 / w, 157.0 / h),
            left_shoulder=(430.5 / w, 349.3 / h),
            right_shoulder=(209.5 / w, 332.3 / h),
        )
        m_cal = extract_metrics(make_frontal_landmarks(**base), w, h)
        assert m_cal is not None
        mon = PostureMonitorState()
        mon.start_calibration(0.0, 1.0)
        mon.add_calibration_sample(m_cal)
        cal = mon.finish_calibration()
        assert cal is not None
        self.assertEqual(cal.mode, "oblicua")

        # 1) Giro hacia vista frontal (cambio de modo oblicua -> frontal) con postura erguida
        turned_frontal = extract_metrics(
            make_frontal_landmarks(
                nose=(0.50, 0.36),
                left_eye=(0.46, 0.31),
                right_eye=(0.54, 0.31),
                left_ear=(0.42, 0.33),
                right_ear=(0.58, 0.33),
                left_shoulder=(0.30, 0.72),
                right_shoulder=(0.70, 0.70),
            ),
            w,
            h,
        )
        assert turned_frontal is not None
        self.assertEqual(turned_frontal.mode, "frontal")
        ev_turn = evaluate_posture(turned_frontal, cal, "normal")
        for fp in (
            "Cabeza adelantada (cervical)",
            "Cuello flexionado / mirando abajo",
            "Cuello extendido / mirando arriba",
            "Cabeza inclinada lateralmente",
            "Hombros tensos / subidos",
            "Cuello caído o hombros encogidos",
        ):
            self.assertNotIn(fp, ev_turn.issues, f"Falso positivo al girar: {ev_turn.issues}")

        # 2) Giro horizontal dentro de modo oblicua con leve cambio en ancho de hombros
        turned_yaw = replace(
            m_cal,
            yaw_asymmetry=cal.yaw_asymmetry + 0.50,
            head_tilt_deg=cal.head_tilt_deg + 14.0,
            head_pitch_deg=cal.head_pitch_deg - 15.0,
            neck_angle_deg=cal.neck_angle_deg - 12.0,
            shoulder_width_norm=cal.shoulder_width_norm * 1.15,
            ear_height_ratio=cal.ear_height_ratio * 0.75,
        )
        ev_yaw = evaluate_posture(turned_yaw, cal, "normal")
        self.assertTrue(ev_yaw.is_good, ev_yaw.issues)

        # 3) Escurrirse en la silla o desnivelar mucho los hombros SÍ se detecta aunque esté girado
        slouched_turned = replace(
            turned_yaw,
            ear_y_norm=cal.ear_y_norm + 0.16,
            shoulder_y_norm=cal.shoulder_y_norm + 0.16,
        )
        self.assertIn(
            "Espalda escurrida en la silla",
            evaluate_posture(slouched_turned, cal, "normal").issues,
        )
        tilted_sh_turned = replace(
            turned_yaw,
            shoulder_tilt_deg=cal.shoulder_tilt_deg + 10.0,
        )
        self.assertIn(
            "Hombros desnivelados",
            evaluate_posture(tilted_sh_turned, cal, "normal").issues,
        )

    def test_dual_monitor_calibration_switching_and_hysteresis(self) -> None:
        from dataclasses import replace

        # Monitor 1: vista oblicua (yaw ~ -0.9)
        m1_lms = make_frontal_landmarks(
            nose=(0.380, 0.469),
            left_eye=(0.448, 0.407),
            right_eye=(0.367, 0.407),
            left_ear=(0.517, 0.445),
            right_ear=(0.365, 0.435),
            left_shoulder=(0.709, 0.892),
            right_shoulder=(0.275, 0.876),
        )
        m1 = extract_metrics(m1_lms, 476, 330)
        assert m1 is not None

        # Monitor 2: vista frontal (yaw ~ 0.0)
        m2_lms = make_frontal_landmarks()
        m2 = extract_metrics(m2_lms, 476, 330)
        assert m2 is not None
        self.assertEqual(m1.mode, "oblicua")
        self.assertEqual(m2.mode, "frontal")

        mon = PostureMonitorState(ema_alpha=1.0)
        mon.start_calibration(0.0, 1.0, slot=1)
        mon.add_calibration_sample(m1)
        cal1 = mon.finish_calibration()
        assert cal1 is not None
        self.assertEqual(mon.active_monitor, 1)

        mon.start_calibration(2.0, 1.0, slot=2)
        mon.add_calibration_sample(m2)
        cal2 = mon.finish_calibration()
        assert cal2 is not None
        self.assertEqual(mon.active_monitor, 2)
        self.assertIs(mon.calibration, cal1)
        self.assertIs(mon.secondary_calibration, cal2)

        # Al mirar al monitor 1, cambia automáticamente a active_monitor=1 sin falsos positivos
        u1 = mon.update(m1, 5.0)
        self.assertEqual(u1.active_monitor, 1)
        self.assertEqual(u1.status, "ok")

        # Al mirar al monitor 2, cambia automáticamente a active_monitor=2 sin falsos positivos
        u2 = mon.update(m2, 6.0)
        self.assertEqual(u2.active_monitor, 2)
        self.assertEqual(u2.status, "ok")

        # Histéresis cerca del punto medio: no oscila con una diferencia pequeña
        mid_yaw = 0.5 * (cal1.yaw_asymmetry + cal2.yaw_asymmetry)
        slightly_closer_to_m1 = replace(m2, yaw_asymmetry=mid_yaw - 0.02)
        u_hyst = mon.update(slightly_closer_to_m1, 7.0)
        self.assertEqual(u_hyst.active_monitor, 2)

        # Mala postura real en monitor 2 (cabeza muy inclinada lateralmente respecto a M2) sí se detecta
        bad_m2 = extract_metrics(
            make_frontal_landmarks(left_eye=(0.45, 0.25), right_eye=(0.55, 0.36)),
            476,
            330,
        )
        assert bad_m2 is not None
        u_bad = mon.update(bad_m2, 8.0)
        self.assertEqual(u_bad.active_monitor, 2)
        self.assertEqual(u_bad.status, "advertencia")
        self.assertIn("Cabeza inclinada lateralmente", u_bad.evaluation.issues)

        # Borrar monitor 2 devuelve el estado al monitor principal
        mon.clear_secondary_calibration()
        self.assertIsNone(mon.secondary_calibration)
        self.assertEqual(mon.active_monitor, 1)
        self.assertEqual(mon.update(m1, 10.0).active_monitor, 1)

    def test_cross_platform_windows_audio_notify_camera_and_unicode_io(self) -> None:
        import sys
        import types
        from unittest.mock import MagicMock, patch

        from captures import read_image_bgr, write_jpeg
        import postura
        import tts_engine

        # 1) E/S JPEG segura con rutas Unicode (tildes/ñ)
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "señal_árbol.jpg"
            src = np.full((24, 32, 3), 120, dtype=np.uint8)
            self.assertTrue(write_jpeg(img_path, src, quality=90))
            loaded = read_image_bgr(img_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.shape, src.shape)

            # 2) Audio/timbre nativo con winsound en Windows (WAV + fallback MessageBeep)
            wav_file = Path(tmpdir) / "aviso.wav"
            wav_file.write_bytes(b"RIFFfake")
            fake_winsound = types.SimpleNamespace(
                SND_FILENAME=1,
                MB_ICONASTERISK=2,
                PlaySound=MagicMock(),
                MessageBeep=MagicMock(),
            )
            with patch.object(sys, "platform", "win32"), patch.dict(
                sys.modules, {"winsound": fake_winsound}
            ):
                self.assertTrue(tts_engine.play_wav_blocking(wav_file))
                fake_winsound.PlaySound.assert_called_once_with(str(wav_file), 1)
                self.assertTrue(tts_engine.play_chime_blocking(None))
                fake_winsound.MessageBeep.assert_called_once_with(2)

                # 3) Fallback voz SAPI en PowerShell con variable de entorno y CREATE_NO_WINDOW
                fake_proc = types.SimpleNamespace(returncode=0)
                with patch("tts_engine.resolve_piper_bin", return_value=None), patch(
                    "tts_engine.shutil.which", return_value="C:\\Windows\\powershell.exe"
                ), patch("tts_engine.subprocess.run", return_value=fake_proc) as mock_run:
                    self.assertTrue(tts_engine.speak_blocking("Revisa tu postura."))
                    self.assertTrue(mock_run.called)
                    call_env = mock_run.call_args.kwargs.get("env", {})
                    self.assertEqual(call_env.get("POSTURA_TTS_TEXT"), "Revisa tu postura.")

                # 4) Notificación Toast en Windows + audio incluso sin sound_file
                with patch(
                    "postura.find_windows_powershell", return_value="C:\\Windows\\powershell.exe"
                ), patch("postura.subprocess.Popen") as mock_popen, patch(
                    "postura.find_system_chime", return_value=None
                ), patch("postura.play_alert_audio_async") as mock_audio:
                    postura.send_alert(
                        ["Hombros tensos / subidos"],
                        use_notify=True,
                        use_sound=True,
                        use_voice=False,
                    )
                    self.assertTrue(mock_popen.called)
                    popen_cmd = mock_popen.call_args.args[0]
                    self.assertIn("Windows.Data.Xml.Dom.XmlDocument", popen_cmd[-1])
                    self.assertIn("Start-Sleep -Seconds 6", popen_cmd[-1])
                    popen_env = mock_popen.call_args.kwargs.get("env", {})
                    self.assertEqual(popen_env.get("POSTURA_NOTIFY_TITLE"), "Revisa tu postura")
                    self.assertIn("Hombros tensos / subidos", popen_env.get("POSTURA_NOTIFY_BODY", ""))
                    mock_audio.assert_called_once()

                # 5) Detección secuencial de webcam con CAP_DSHOW primero cuando no existe /sys/class/video4linux
                fake_cap = object()
                with patch("postura.list_video_devices", return_value=[]), patch(
                    "postura._open_camera_index", side_effect=[None, fake_cap]
                ) as mock_open:
                    cap, idx, name = postura.open_camera(None)
                    self.assertIs(cap, fake_cap)
                    self.assertEqual(idx, 1)
                    self.assertEqual(name, "Cámara 1")
                    self.assertEqual(mock_open.call_count, 2)
                    self.assertEqual(
                        mock_open.call_args_list[0].kwargs.get("backends"),
                        [postura.cv2.CAP_DSHOW],
                    )


if __name__ == "__main__":
    unittest.main()
