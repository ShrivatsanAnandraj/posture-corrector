"""
PostureGuard AI — Team 9's Posture Corrector
Multi-Person (1 to 40+ Students) Classroom Posture Analyzer using YOLOv8-Pose.

Features:
  - Upper-body + head validation to reject false positives (hair, clothes, chairs)
  - Off-screen hip guard so seated webcam views do not trigger false torso bends
  - Exponential Moving Average (EMA) smoothing + hysteresis/debounce per student
    so alerts never flicker between green, orange, and red
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore

# COCO 17-keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12

SENSITIVITY_PRESETS: Dict[str, Dict[str, float]] = {
    "relaxed": {
        "neck_drop_enter": 0.28,
        "neck_drop_exit": 0.33,
        "shoulder_tilt_enter": 14.0,
        "shoulder_tilt_exit": 10.5,
        "head_roll_enter": 19.0,
        "head_roll_exit": 14.0,
        "torso_lean_enter": 20.0,
        "torso_lean_exit": 15.0,
        "head_angle_enter": 24.0,
        "head_angle_exit": 18.0,
        "confirm_bad_frames": 6,
        "confirm_good_frames": 4,
    },
    "balanced": {
        "neck_drop_enter": 0.36,
        "neck_drop_exit": 0.40,
        "shoulder_tilt_enter": 9.0,
        "shoulder_tilt_exit": 6.5,
        "head_roll_enter": 13.0,
        "head_roll_exit": 9.0,
        "torso_lean_enter": 14.0,
        "torso_lean_exit": 10.0,
        "head_angle_enter": 17.0,
        "head_angle_exit": 12.5,
        "confirm_bad_frames": 4,
        "confirm_good_frames": 3,
    },
    "strict": {
        "neck_drop_enter": 0.45,
        "neck_drop_exit": 0.48,
        "shoulder_tilt_enter": 5.2,
        "shoulder_tilt_exit": 3.5,
        "head_roll_enter": 7.5,
        "head_roll_exit": 5.2,
        "torso_lean_enter": 9.5,
        "torso_lean_exit": 6.5,
        "head_angle_enter": 10.5,
        "head_angle_exit": 7.2,
        "confirm_bad_frames": 3,
        "confirm_good_frames": 3,
    },
}

EMA_ALPHA = 0.40
CONFIRM_SWITCH_FRAMES = 5
MIN_SEEN_FRAMES = 2


@dataclass
class _TrackMemory:
    neck_drop: Optional[float] = None
    shoulder_tilt: Optional[float] = None
    head_roll: Optional[float] = None
    torso_lean: Optional[float] = None
    head_angle: Optional[float] = None
    confirmed_status: str = "good"
    confirmed_reason: str = "Upright posture"
    confirmed_score: int = 94
    pending_status: str = "good"
    pending_frames: int = 0
    seen_frames: int = 0
    missed_frames: int = 0


@dataclass
class StudentPosture:
    student_id: int
    status: str  # "good" | "slouching" | "bending"
    message: str
    reason: str
    score: int
    bbox: List[float]  # [x1, y1, x2, y2] normalized 0..1
    keypoints: List[List[float]]  # [[x, y, conf], ...] normalized 0..1
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.student_id,
            "status": self.status,
            "message": self.message,
            "reason": self.reason,
            "score": self.score,
            "bbox": self.bbox,
            "keypoints": self.keypoints,
            "metrics": self.metrics,
        }


def _ema(prev: Optional[float], nxt: Optional[float], alpha: float = EMA_ALPHA) -> Optional[float]:
    if nxt is None:
        return prev
    if prev is None:
        return nxt
    return prev + alpha * (nxt - prev)


class MultiPersonPostureAnalyzer:
    """Tracks and classifies sitting posture for 1 to 40+ people in a frame."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_students: int = 50,
        conf_threshold: float = 0.45,
    ) -> None:
        self.model_name = model_name or os.getenv("YOLO_MODEL", "yolov8n-pose.pt")
        self.max_students = max_students
        self.conf_threshold = conf_threshold
        self.model = None
        self._memory: Dict[int, _TrackMemory] = {}
        self._load_model()

    def _load_model(self) -> None:
        if YOLO is None:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            )
        self.model = YOLO(self.model_name)

    @staticmethod
    def _kp_valid(kps: np.ndarray, idx: int, min_conf: float = 0.45) -> bool:
        return bool(kps[idx, 2] >= min_conf and (kps[idx, 0] > 0 or kps[idx, 1] > 0))

    @staticmethod
    def _angle_from_vertical(dx: float, dy: float) -> float:
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return 0.0
        cos_theta = max(-1.0, min(1.0, (-dy) / length))
        return math.degrees(math.acos(cos_theta))

    def _is_valid_student_pose(self, kps: np.ndarray, width: int, height: int) -> bool:
        """Reject false detections on hair, clothes, or chairs."""
        has_ls = self._kp_valid(kps, LEFT_SHOULDER, 0.48)
        has_rs = self._kp_valid(kps, RIGHT_SHOULDER, 0.48)
        has_head = (
            self._kp_valid(kps, NOSE, 0.45)
            or self._kp_valid(kps, LEFT_EAR, 0.45)
            or self._kp_valid(kps, RIGHT_EAR, 0.45)
        )
        if not ((has_ls and has_rs) or ((has_ls or has_rs) and self._kp_valid(kps, NOSE, 0.55))):
            return False
        if not has_head:
            return False
        if has_ls and has_rs:
            sh_w = math.hypot(
                float(kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0]),
                float(kps[RIGHT_SHOULDER, 1] - kps[LEFT_SHOULDER, 1]),
            )
            if sh_w < max(16.0, width * 0.03):
                return False
        return True

    def extract_metrics(
        self,
        kps: np.ndarray,
        frame_height: Optional[int] = None,
    ) -> Dict[str, Optional[float]]:
        has_ls = self._kp_valid(kps, LEFT_SHOULDER)
        has_rs = self._kp_valid(kps, RIGHT_SHOULDER)
        has_lh = self._kp_valid(kps, LEFT_HIP, 0.60)
        has_rh = self._kp_valid(kps, RIGHT_HIP, 0.60)
        has_le = self._kp_valid(kps, LEFT_EAR)
        has_re = self._kp_valid(kps, RIGHT_EAR)
        has_leye = self._kp_valid(kps, LEFT_EYE)
        has_reye = self._kp_valid(kps, RIGHT_EYE)
        has_nose = self._kp_valid(kps, NOSE)

        metrics: Dict[str, Optional[float]] = {
            "neck_drop_ratio": None,
            "shoulder_tilt_deg": None,
            "head_roll_deg": None,
            "torso_lean_deg": None,
            "head_angle_deg": None,
        }

        if not (has_ls or has_rs):
            return metrics

        if has_ls and has_rs:
            sh_x = float((kps[LEFT_SHOULDER, 0] + kps[RIGHT_SHOULDER, 0]) / 2.0)
            sh_y = float((kps[LEFT_SHOULDER, 1] + kps[RIGHT_SHOULDER, 1]) / 2.0)
            sh_width = float(
                math.hypot(
                    kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0],
                    kps[RIGHT_SHOULDER, 1] - kps[LEFT_SHOULDER, 1],
                )
            )
            dx_sh = abs(float(kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0]))
            dy_sh = abs(float(kps[RIGHT_SHOULDER, 1] - kps[LEFT_SHOULDER, 1]))
            if dx_sh > 8.0:
                metrics["shoulder_tilt_deg"] = math.degrees(math.atan2(dy_sh, dx_sh))
        else:
            idx = LEFT_SHOULDER if has_ls else RIGHT_SHOULDER
            sh_x = float(kps[idx, 0])
            sh_y = float(kps[idx, 1])
            sh_width = 0.0

        if has_leye and has_reye:
            dx_eye = abs(float(kps[RIGHT_EYE, 0] - kps[LEFT_EYE, 0]))
            dy_eye = abs(float(kps[RIGHT_EYE, 1] - kps[LEFT_EYE, 1]))
            if dx_eye > 4.0:
                metrics["head_roll_deg"] = math.degrees(math.atan2(dy_eye, dx_eye))
        elif has_le and has_re:
            dx_ear = abs(float(kps[RIGHT_EAR, 0] - kps[LEFT_EAR, 0]))
            dy_ear = abs(float(kps[RIGHT_EAR, 1] - kps[LEFT_EAR, 1]))
            if dx_ear > 6.0:
                metrics["head_roll_deg"] = math.degrees(math.atan2(dy_ear, dx_ear))

        head_x: Optional[float] = None
        head_y: Optional[float] = None
        if has_le and has_re:
            head_x = float((kps[LEFT_EAR, 0] + kps[RIGHT_EAR, 0]) / 2.0)
            head_y = float((kps[LEFT_EAR, 1] + kps[RIGHT_EAR, 1]) / 2.0)
        elif has_nose:
            head_x = float(kps[NOSE, 0])
            head_y = float(kps[NOSE, 1])
        elif has_le or has_re:
            idx = LEFT_EAR if has_le else RIGHT_EAR
            head_x = float(kps[idx, 0])
            head_y = float(kps[idx, 1])

        if head_x is not None and head_y is not None:
            metrics["head_angle_deg"] = self._angle_from_vertical(
                head_x - sh_x, head_y - sh_y
            )
            if sh_width > 12.0:
                metrics["neck_drop_ratio"] = (sh_y - head_y) / sh_width

        # Guard against off-screen/clamped hips when sitting at a desk
        if has_lh and has_rh:
            hip_x = float((kps[LEFT_HIP, 0] + kps[RIGHT_HIP, 0]) / 2.0)
            hip_y = float((kps[LEFT_HIP, 1] + kps[RIGHT_HIP, 1]) / 2.0)
            hips_in_frame = frame_height is None or hip_y <= frame_height * 0.95
            if hips_in_frame and math.hypot(sh_x - hip_x, sh_y - hip_y) > 20.0:
                metrics["torso_lean_deg"] = self._angle_from_vertical(
                    sh_x - hip_x, sh_y - hip_y
                )

        return metrics

    def classify_metrics(
        self,
        metrics: Dict[str, Optional[float]],
        sensitivity: str = "balanced",
        current_status: str = "good",
    ) -> Tuple[str, str, int]:
        cfg = SENSITIVITY_PRESETS.get(sensitivity, SENSITIVITY_PRESETS["balanced"])
        is_bad = current_status != "good"

        neck_thresh = cfg["neck_drop_exit"] if is_bad else cfg["neck_drop_enter"]
        tilt_thresh = cfg["shoulder_tilt_exit"] if is_bad else cfg["shoulder_tilt_enter"]
        roll_thresh = cfg["head_roll_exit"] if is_bad else cfg["head_roll_enter"]
        lean_thresh = cfg["torso_lean_exit"] if is_bad else cfg["torso_lean_enter"]
        head_thresh = cfg["head_angle_exit"] if is_bad else cfg["head_angle_enter"]

        issues: List[Tuple[str, str, int]] = []

        neck_ratio = metrics["neck_drop_ratio"]
        if neck_ratio is not None and neck_ratio < neck_thresh:
            deficit = neck_thresh - neck_ratio
            issues.append(("slouching", "Forward slouch / head dropped", min(55, int(25 + deficit * 130))))

        head_angle = metrics["head_angle_deg"]
        if head_angle is not None and head_angle > head_thresh:
            excess = head_angle - head_thresh
            issues.append(("slouching", "Head leaning forward", min(45, int(20 + excess * 1.4))))

        torso_lean = metrics["torso_lean_deg"]
        if torso_lean is not None and torso_lean > lean_thresh:
            excess = torso_lean - lean_thresh
            issues.append(("bending", "Torso bending forward", min(55, int(25 + excess * 1.8))))

        shoulder_tilt = metrics["shoulder_tilt_deg"]
        if shoulder_tilt is not None and shoulder_tilt > tilt_thresh:
            excess = shoulder_tilt - tilt_thresh
            issues.append(("bending", "Bending sideways", min(48, int(22 + excess * 2.0))))

        head_roll = metrics.get("head_roll_deg")
        if head_roll is not None and head_roll > roll_thresh:
            excess = head_roll - roll_thresh
            issues.append(("bending", "Head tilted sideways", min(42, int(20 + excess * 1.8))))

        if not issues:
            score = 96
            if shoulder_tilt is not None:
                score -= int(min(10, shoulder_tilt * 0.5))
            if torso_lean is not None:
                score -= int(min(10, torso_lean * 0.35))
            return "good", "Upright posture", max(80, min(100, score))

        issues.sort(key=lambda item: item[2], reverse=True)
        primary_status, primary_reason, max_penalty = issues[0]
        total_penalty = min(82, max_penalty + sum(p // 3 for _, _, p in issues[1:]))
        return primary_status, primary_reason, max(18, 100 - total_penalty)

    def classify_keypoints(
        self,
        kps: np.ndarray,
        sensitivity: str = "balanced",
    ) -> Tuple[str, str, int, Dict[str, Optional[float]]]:
        """Direct single-frame helper (useful for unit tests)."""
        metrics = self.extract_metrics(kps)
        status, reason, score = self.classify_metrics(metrics, sensitivity=sensitivity)
        rounded = {
            "neck_drop_ratio": round(metrics["neck_drop_ratio"], 3) if metrics["neck_drop_ratio"] is not None else None,
            "shoulder_tilt_deg": round(metrics["shoulder_tilt_deg"], 1) if metrics["shoulder_tilt_deg"] is not None else None,
            "torso_lean_deg": round(metrics["torso_lean_deg"], 1) if metrics["torso_lean_deg"] is not None else None,
            "head_angle_deg": round(metrics["head_angle_deg"], 1) if metrics["head_angle_deg"] is not None else None,
        }
        return status, reason, score, rounded

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        sensitivity: str = "balanced",
        high_res: bool = False,
    ) -> Dict[str, Any]:
        """Run multi-person YOLOv8-Pose inference with smoothing & hysteresis."""
        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        imgsz = 960 if high_res else 640

        assert self.model is not None
        try:
            results = self.model.track(
                frame_bgr,
                persist=True,
                conf=self.conf_threshold,
                iou=0.45,
                max_det=self.max_students,
                imgsz=imgsz,
                verbose=False,
            )
        except Exception:
            results = self.model.predict(
                frame_bgr,
                conf=self.conf_threshold,
                iou=0.45,
                max_det=self.max_students,
                imgsz=imgsz,
                verbose=False,
            )

        students: List[StudentPosture] = []
        active_ids = set()

        if results and len(results) > 0:
            res = results[0]
            boxes = res.boxes
            kps_obj = res.keypoints

            if boxes is not None and kps_obj is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = (
                    boxes.id.int().cpu().numpy().tolist()
                    if boxes.id is not None
                    else list(range(1, len(boxes) + 1))
                )
                kps_data = kps_obj.data.cpu().numpy()

                for i in range(len(boxes)):
                    person_kps = kps_data[i]
                    if not self._is_valid_student_pose(person_kps, width, height):
                        continue

                    sid = int(ids[i])
                    active_ids.add(sid)

                    mem = self._memory.setdefault(sid, _TrackMemory())
                    mem.seen_frames += 1
                    mem.missed_frames = 0

                    raw_metrics = self.extract_metrics(person_kps, frame_height=height)
                    mem.neck_drop = _ema(mem.neck_drop, raw_metrics["neck_drop_ratio"])
                    mem.shoulder_tilt = _ema(mem.shoulder_tilt, raw_metrics["shoulder_tilt_deg"])
                    mem.head_roll = _ema(mem.head_roll, raw_metrics["head_roll_deg"])
                    mem.torso_lean = (
                        _ema(mem.torso_lean, raw_metrics["torso_lean_deg"])
                        if raw_metrics["torso_lean_deg"] is not None
                        else None
                    )
                    mem.head_angle = _ema(mem.head_angle, raw_metrics["head_angle_deg"])

                    smooth_metrics = {
                        "neck_drop_ratio": mem.neck_drop,
                        "shoulder_tilt_deg": mem.shoulder_tilt,
                        "head_roll_deg": mem.head_roll,
                        "torso_lean_deg": mem.torso_lean,
                        "head_angle_deg": mem.head_angle,
                    }

                    preset_cfg = SENSITIVITY_PRESETS.get(sensitivity, SENSITIVITY_PRESETS["balanced"])
                    eval_status, eval_reason, eval_score = self.classify_metrics(
                        smooth_metrics,
                        sensitivity=sensitivity,
                        current_status=mem.confirmed_status,
                    )

                    if eval_status == mem.confirmed_status:
                        mem.pending_status = mem.confirmed_status
                        mem.pending_frames = 0
                        mem.confirmed_reason = eval_reason
                        mem.confirmed_score = eval_score
                    else:
                        if eval_status == mem.pending_status:
                            mem.pending_frames += 1
                        else:
                            mem.pending_status = eval_status
                            mem.pending_frames = 1

                        required = (
                            int(preset_cfg["confirm_good_frames"])
                            if eval_status == "good"
                            else int(preset_cfg["confirm_bad_frames"])
                            if mem.confirmed_status == "good"
                            else CONFIRM_SWITCH_FRAMES
                        )
                        if mem.pending_frames >= required:
                            mem.confirmed_status = eval_status
                            mem.confirmed_reason = eval_reason
                            mem.confirmed_score = eval_score
                            mem.pending_frames = 0

                    if mem.seen_frames < MIN_SEEN_FRAMES:
                        continue

                    status = mem.confirmed_status
                    message = (
                        "Please sit straight! Slouching detected."
                        if status == "slouching"
                        else "Please sit straight! Bending detected."
                        if status == "bending"
                        else "Good posture"
                    )

                    x1, y1, x2, y2 = xyxy[i]
                    bw_px = x2 - x1
                    bh_px = y2 - y1
                    pad_x = bw_px * 0.14
                    pad_y = bh_px * 0.14
                    norm_bbox = [
                        round(float(max(0.01, (x1 - pad_x) / width)), 4),
                        round(float(max(0.01, (y1 - pad_y) / height)), 4),
                        round(float(min(0.99, (x2 + pad_x) / width)), 4),
                        round(float(min(0.99, (y2 + pad_y) / height)), 4),
                    ]
                    norm_kps = [
                        [
                            round(float(kp[0] / width), 4),
                            round(float(kp[1] / height), 4),
                            round(float(kp[2]), 3),
                        ]
                        for kp in person_kps
                    ]

                    students.append(
                        StudentPosture(
                            student_id=sid,
                            status=status,
                            message=message,
                            reason=mem.confirmed_reason,
                            score=mem.confirmed_score,
                            bbox=norm_bbox,
                            keypoints=norm_kps,
                            metrics={
                                "neck_drop_ratio": round(mem.neck_drop, 3) if mem.neck_drop is not None else None,
                                "shoulder_tilt_deg": round(mem.shoulder_tilt, 1) if mem.shoulder_tilt is not None else None,
                                "torso_lean_deg": round(mem.torso_lean, 1) if mem.torso_lean is not None else None,
                                "head_angle_deg": round(mem.head_angle, 1) if mem.head_angle is not None else None,
                            },
                        )
                    )

        # Expire stale tracks
        stale_ids = []
        for sid, mem in self._memory.items():
            if sid not in active_ids:
                mem.missed_frames += 1
                if mem.missed_frames > 10:
                    stale_ids.append(sid)
        for sid in stale_ids:
            self._memory.pop(sid, None)

        students.sort(key=lambda s: (s.bbox[0] + s.bbox[2]) / 2.0)

        total = len(students)
        slouching_ids = [s.student_id for s in students if s.status == "slouching"]
        bending_ids = [s.student_id for s in students if s.status == "bending"]
        good_count = sum(1 for s in students if s.status == "good")
        bad_students = [s for s in students if s.status != "good"]
        class_score = round(sum(s.score for s in students) / total) if total > 0 else 100

        alert_active = len(bad_students) > 0
        if total == 1 and alert_active:
            issue_word = bad_students[0].status
            alert_message = f"Please sit straight! ({issue_word.capitalize()} detected)"
        elif len(bad_students) == 1:
            s = bad_students[0]
            alert_message = f"Student #{s.student_id}: Please sit straight! ({s.reason})"
        elif len(bad_students) > 1:
            preview_ids = ", ".join(f"#{s.student_id}" for s in bad_students[:5])
            extra = f" +{len(bad_students) - 5} more" if len(bad_students) > 5 else ""
            alert_message = (
                f"Please sit straight! {len(bad_students)} students ({preview_ids}{extra}) "
                f"are slouching or bending."
            )
        else:
            alert_message = (
                "Great posture across the class!" if total > 0 else "Waiting for students..."
            )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "timestamp": time.time(),
            "inference_ms": inference_ms,
            "summary": {
                "total_students": total,
                "good_count": good_count,
                "slouching_count": len(slouching_ids),
                "bending_count": len(bending_ids),
                "class_posture_score": class_score,
                "alert_active": alert_active,
                "alert_message": alert_message,
            },
            "students": [s.to_dict() for s in students],
        }


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    """Decode a data URL or raw base64 JPEG/PNG string into an OpenCV BGR image."""
    import base64

    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(data_url)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None
