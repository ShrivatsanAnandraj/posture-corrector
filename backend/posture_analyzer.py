"""
PostureGuard AI — Team 9's Posture Corrector
Multi-Person (1 to 40+ Students) Classroom Posture Analyzer using YOLOv8-Pose.

Analyzes 17 COCO keypoints per detected student to identify:
  - Slouching (forward head drop / hunched shoulders / craniovertebral slump)
  - Bending (excessive torso forward lean or sideways shoulder tilt)
  - Good Posture (upright alignment)

Works reliably for both front-facing classroom cameras (where desks may hide hips)
and angled / side-view setups.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass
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
        "neck_drop_min": 0.24,      # Lower = more slumped before flagging
        "shoulder_tilt_max": 18.0,  # Degrees of lateral shoulder tilt
        "torso_lean_max": 26.0,     # Degrees of torso bend from vertical
        "head_angle_max": 34.0,     # Degrees of head-to-shoulder lean
    },
    "balanced": {
        "neck_drop_min": 0.32,
        "shoulder_tilt_max": 13.5,
        "torso_lean_max": 19.0,
        "head_angle_max": 26.0,
    },
    "strict": {
        "neck_drop_min": 0.40,
        "shoulder_tilt_max": 9.5,
        "torso_lean_max": 14.0,
        "head_angle_max": 20.0,
    },
}


@dataclass
class StudentPosture:
    student_id: int
    status: str  # "good" | "slouching" | "bending"
    message: str
    reason: str
    score: int
    bbox: List[float]  # [x1, y1, x2, y2] normalized 0..1
    keypoints: List[List[float]]  # [[x, y, conf], ...] normalized 0..1
    metrics: Dict[str, Optional[float]]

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


class MultiPersonPostureAnalyzer:
    """Tracks and classifies sitting posture for 1 to 40+ people in a frame."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_students: int = 50,
        conf_threshold: float = 0.25,
    ) -> None:
        self.model_name = model_name or os.getenv("YOLO_MODEL", "yolov8n-pose.pt")
        self.max_students = max_students
        self.conf_threshold = conf_threshold
        self.model = None
        # Smooth status per track ID over recent frames to avoid flickering alerts
        self._history: Dict[int, deque] = {}
        self._load_model()

    def _load_model(self) -> None:
        if YOLO is None:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            )
        self.model = YOLO(self.model_name)

    @staticmethod
    def _kp_valid(kps: np.ndarray, idx: int, min_conf: float = 0.30) -> bool:
        return bool(kps[idx, 2] >= min_conf and (kps[idx, 0] > 0 or kps[idx, 1] > 0))

    @staticmethod
    def _angle_from_vertical(dx: float, dy: float) -> float:
        """Angle in degrees from upward vertical vector (0, -1). 0 deg = perfectly upright."""
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return 0.0
        # Image y increases downward, so upward vertical is (0, -1)
        cos_theta = max(-1.0, min(1.0, (-dy) / length))
        return math.degrees(math.acos(cos_theta))

    def classify_keypoints(
        self,
        kps: np.ndarray,
        sensitivity: str = "balanced",
    ) -> Tuple[str, str, int, Dict[str, Optional[float]]]:
        """
        Evaluate a single person's 17 COCO keypoints (shape: [17, 3] in pixel coords).
        Returns (status, reason, score, metrics).
        """
        cfg = SENSITIVITY_PRESETS.get(sensitivity, SENSITIVITY_PRESETS["balanced"])

        has_ls = self._kp_valid(kps, LEFT_SHOULDER)
        has_rs = self._kp_valid(kps, RIGHT_SHOULDER)
        has_lh = self._kp_valid(kps, LEFT_HIP)
        has_rh = self._kp_valid(kps, RIGHT_HIP)
        has_le = self._kp_valid(kps, LEFT_EAR)
        has_re = self._kp_valid(kps, RIGHT_EAR)
        has_nose = self._kp_valid(kps, NOSE)

        metrics: Dict[str, Optional[float]] = {
            "neck_drop_ratio": None,
            "shoulder_tilt_deg": None,
            "torso_lean_deg": None,
            "head_angle_deg": None,
        }

        if not (has_ls or has_rs):
            return "good", "Upper body partially visible", 85, metrics

        # Compute shoulder midpoint & width
        if has_ls and has_rs:
            sh_x = float((kps[LEFT_SHOULDER, 0] + kps[RIGHT_SHOULDER, 0]) / 2.0)
            sh_y = float((kps[LEFT_SHOULDER, 1] + kps[RIGHT_SHOULDER, 1]) / 2.0)
            sh_width = float(
                math.hypot(
                    kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0],
                    kps[RIGHT_SHOULDER, 1] - kps[LEFT_SHOULDER, 1],
                )
            )
            # Lateral shoulder tilt (bending sideways)
            dx_sh = abs(float(kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0]))
            dy_sh = abs(float(kps[RIGHT_SHOULDER, 1] - kps[LEFT_SHOULDER, 1]))
            if dx_sh > 6.0:
                shoulder_tilt = math.degrees(math.atan2(dy_sh, dx_sh))
                metrics["shoulder_tilt_deg"] = round(shoulder_tilt, 1)
        else:
            idx = LEFT_SHOULDER if has_ls else RIGHT_SHOULDER
            sh_x = float(kps[idx, 0])
            sh_y = float(kps[idx, 1])
            sh_width = 0.0

        # Determine head anchor (prefer midpoint of ears; fall back to nose)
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

        # Metric 1: Neck drop ratio (works great for front-facing seated students)
        if head_x is not None and head_y is not None:
            head_dx = head_x - sh_x
            head_dy = head_y - sh_y  # Negative when head is above shoulders
            head_angle = self._angle_from_vertical(head_dx, head_dy)
            metrics["head_angle_deg"] = round(head_angle, 1)

            if sh_width > 12.0:
                # Positive when head is above shoulders; shrinks toward 0 or negative when slouching
                neck_drop_ratio = (sh_y - head_y) / sh_width
                metrics["neck_drop_ratio"] = round(neck_drop_ratio, 3)

        # Metric 2: Torso lean angle (when hips are visible above/beside desk)
        if has_lh or has_rh:
            if has_lh and has_rh:
                hip_x = float((kps[LEFT_HIP, 0] + kps[RIGHT_HIP, 0]) / 2.0)
                hip_y = float((kps[LEFT_HIP, 1] + kps[RIGHT_HIP, 1]) / 2.0)
            else:
                idx = LEFT_HIP if has_lh else RIGHT_HIP
                hip_x = float(kps[idx, 0])
                hip_y = float(kps[idx, 1])

            torso_len = math.hypot(sh_x - hip_x, sh_y - hip_y)
            if torso_len > 15.0:
                torso_lean = self._angle_from_vertical(sh_x - hip_x, sh_y - hip_y)
                metrics["torso_lean_deg"] = round(torso_lean, 1)

        # --- Decision logic & posture scoring ---
        issues: List[Tuple[str, str, int]] = []  # (category, reason, penalty)

        neck_ratio = metrics["neck_drop_ratio"]
        if neck_ratio is not None and neck_ratio < cfg["neck_drop_min"]:
            deficit = cfg["neck_drop_min"] - neck_ratio
            penalty = min(55, int(25 + deficit * 120))
            issues.append(("slouching", "Forward slouch / head dropped", penalty))

        head_angle = metrics["head_angle_deg"]
        if head_angle is not None and head_angle > cfg["head_angle_max"]:
            excess = head_angle - cfg["head_angle_max"]
            penalty = min(45, int(20 + excess * 1.4))
            issues.append(("slouching", "Head leaning forward", penalty))

        torso_lean = metrics["torso_lean_deg"]
        if torso_lean is not None and torso_lean > cfg["torso_lean_max"]:
            excess = torso_lean - cfg["torso_lean_max"]
            penalty = min(55, int(25 + excess * 1.8))
            issues.append(("bending", "Torso bending forward", penalty))

        shoulder_tilt = metrics["shoulder_tilt_deg"]
        if shoulder_tilt is not None and shoulder_tilt > cfg["shoulder_tilt_max"]:
            excess = shoulder_tilt - cfg["shoulder_tilt_max"]
            penalty = min(45, int(20 + excess * 1.6))
            issues.append(("bending", "Bending sideways", penalty))

        if not issues:
            # Calculate high score (80–100) based on closeness to ideal
            score = 96
            if shoulder_tilt is not None:
                score -= int(min(10, shoulder_tilt * 0.6))
            if torso_lean is not None:
                score -= int(min(10, torso_lean * 0.4))
            return "good", "Upright posture", max(78, min(100, score)), metrics

        # Sort by largest penalty
        issues.sort(key=lambda item: item[2], reverse=True)
        primary_status, primary_reason, max_penalty = issues[0]
        total_penalty = min(82, max_penalty + sum(p // 3 for _, _, p in issues[1:]))
        score = max(18, 100 - total_penalty)
        return primary_status, primary_reason, score, metrics

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        sensitivity: str = "balanced",
        high_res: bool = False,
    ) -> Dict[str, Any]:
        """Run multi-person YOLOv8-Pose inference and classify every student in the frame."""
        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        imgsz = 960 if high_res else 640

        assert self.model is not None
        try:
            results = self.model.track(
                frame_bgr,
                persist=True,
                conf=self.conf_threshold,
                iou=0.55,
                max_det=self.max_students,
                imgsz=imgsz,
                verbose=False,
            )
        except Exception:
            results = self.model.predict(
                frame_bgr,
                conf=self.conf_threshold,
                iou=0.55,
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
                kps_data = kps_obj.data.cpu().numpy()  # (N, 17, 3)

                for i in range(len(boxes)):
                    sid = int(ids[i])
                    active_ids.add(sid)

                    x1, y1, x2, y2 = xyxy[i]
                    norm_bbox = [
                        round(float(max(0.0, x1 / width)), 4),
                        round(float(max(0.0, y1 / height)), 4),
                        round(float(min(1.0, x2 / width)), 4),
                        round(float(min(1.0, y2 / height)), 4),
                    ]

                    person_kps = kps_data[i]
                    raw_status, reason, score, metrics = self.classify_keypoints(
                        person_kps, sensitivity=sensitivity
                    )

                    # Short temporal smoothing (3 frames) to eliminate single-frame jitter
                    hist = self._history.setdefault(sid, deque(maxlen=3))
                    hist.append(raw_status)
                    if len(hist) >= 2 and hist.count("good") == 0:
                        status = raw_status
                    elif raw_status != "good" and list(hist).count(raw_status) >= 2:
                        status = raw_status
                    elif len(hist) == 1:
                        status = raw_status
                    else:
                        status = "good" if hist.count("good") >= 2 else raw_status

                    if status == "slouching":
                        message = "Please sit straight! Slouching detected."
                    elif status == "bending":
                        message = "Please sit straight! Bending detected."
                    else:
                        message = "Good posture"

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
                            reason=reason,
                            score=score,
                            bbox=norm_bbox,
                            keypoints=norm_kps,
                            metrics=metrics,
                        )
                    )

        # Clean up stale track histories
        stale_ids = [sid for sid in self._history if sid not in active_ids]
        for sid in stale_ids[:50]:
            self._history.pop(sid, None)

        # Sort students left-to-right for clean classroom seating order
        students.sort(key=lambda s: (s.bbox[0] + s.bbox[2]) / 2.0)

        total = len(students)
        slouching_ids = [s.student_id for s in students if s.status == "slouching"]
        bending_ids = [s.student_id for s in students if s.status == "bending"]
        good_count = sum(1 for s in students if s.status == "good")
        bad_students = [s for s in students if s.status != "good"]

        class_score = (
            round(sum(s.score for s in students) / total) if total > 0 else 100
        )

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
