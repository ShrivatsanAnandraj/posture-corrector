import { FilesetResolver, NormalizedLandmark, PoseLandmarker } from '@mediapipe/tasks-vision';
import {
  PostureStatus,
  Sensitivity,
  StudentMetrics,
  StudentPosture,
  TrackingResponse,
} from '../types/posture';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// Map MediaPipe 33-landmark indices -> COCO 17-keypoint indices
const MP_TO_COCO: number[] = [
  0,  // 0: nose
  2,  // 1: left_eye
  5,  // 2: right_eye
  7,  // 3: left_ear
  8,  // 4: right_ear
  11, // 5: left_shoulder
  12, // 6: right_shoulder
  13, // 7: left_elbow
  14, // 8: right_elbow
  15, // 9: left_wrist
  16, // 10: right_wrist
  23, // 11: left_hip
  24, // 12: right_hip
  25, // 13: left_knee
  26, // 14: right_knee
  27, // 15: left_ankle
  28, // 16: right_ankle
];

const SENSITIVITY_PRESETS: Record<
  Sensitivity,
  {
    neckDropMin: number;
    shoulderTiltMax: number;
    torsoLeanMax: number;
    headAngleMax: number;
  }
> = {
  relaxed: {
    neckDropMin: 0.24,
    shoulderTiltMax: 18.0,
    torsoLeanMax: 26.0,
    headAngleMax: 34.0,
  },
  balanced: {
    neckDropMin: 0.32,
    shoulderTiltMax: 13.5,
    torsoLeanMax: 19.0,
    headAngleMax: 26.0,
  },
  strict: {
    neckDropMin: 0.40,
    shoulderTiltMax: 9.5,
    torsoLeanMax: 14.0,
    headAngleMax: 20.0,
  },
};

function angleFromVertical(dx: number, dy: number): number {
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return 0;
  const cosTheta = Math.max(-1, Math.min(1, -dy / len));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

function classifyLandmarks(
  kps: [number, number, number][],
  aspectRatio: number,
  sensitivity: Sensitivity
): { status: PostureStatus; reason: string; score: number; metrics: StudentMetrics } {
  const cfg = SENSITIVITY_PRESETS[sensitivity];
  const valid = (idx: number, minConf = 0.3) =>
    kps[idx] && kps[idx][2] >= minConf && (kps[idx][0] > 0 || kps[idx][1] > 0);

  // Convert normalized coordinates to aspect-corrected coordinates so angles are true
  const px = (idx: number) => kps[idx][0] * aspectRatio;
  const py = (idx: number) => kps[idx][1];

  const hasLs = valid(5);
  const hasRs = valid(6);
  const hasLh = valid(11);
  const hasRh = valid(12);
  const hasLe = valid(3);
  const hasRe = valid(4);
  const hasNose = valid(0);

  const metrics: StudentMetrics = {
    neck_drop_ratio: null,
    shoulder_tilt_deg: null,
    torso_lean_deg: null,
    head_angle_deg: null,
  };

  if (!hasLs && !hasRs) {
    return { status: 'good', reason: 'Upper body partially visible', score: 86, metrics };
  }

  let shX: number;
  let shY: number;
  let shWidth = 0;

  if (hasLs && hasRs) {
    shX = (px(5) + px(6)) / 2;
    shY = (py(5) + py(6)) / 2;
    shWidth = Math.hypot(px(6) - px(5), py(6) - py(5));

    const dxSh = Math.abs(px(6) - px(5));
    const dySh = Math.abs(py(6) - py(5));
    if (dxSh > 0.015) {
      metrics.shoulder_tilt_deg = Number(((Math.atan2(dySh, dxSh) * 180) / Math.PI).toFixed(1));
    }
  } else {
    const idx = hasLs ? 5 : 6;
    shX = px(idx);
    shY = py(idx);
  }

  let headX: number | null = null;
  let headY: number | null = null;
  if (hasLe && hasRe) {
    headX = (px(3) + px(4)) / 2;
    headY = (py(3) + py(4)) / 2;
  } else if (hasNose) {
    headX = px(0);
    headY = py(0);
  } else if (hasLe || hasRe) {
    const idx = hasLe ? 3 : 4;
    headX = px(idx);
    headY = py(idx);
  }

  if (headX !== null && headY !== null) {
    metrics.head_angle_deg = Number(angleFromVertical(headX - shX, headY - shY).toFixed(1));
    if (shWidth > 0.025) {
      metrics.neck_drop_ratio = Number(((shY - headY) / shWidth).toFixed(3));
    }
  }

  if (hasLh || hasRh) {
    const hipX = hasLh && hasRh ? (px(11) + px(12)) / 2 : px(hasLh ? 11 : 12);
    const hipY = hasLh && hasRh ? (py(11) + py(12)) / 2 : py(hasLh ? 11 : 12);
    if (Math.hypot(shX - hipX, shY - hipY) > 0.04) {
      metrics.torso_lean_deg = Number(angleFromVertical(shX - hipX, shY - hipY).toFixed(1));
    }
  }

  const issues: { status: PostureStatus; reason: string; penalty: number }[] = [];

  if (metrics.neck_drop_ratio !== null && metrics.neck_drop_ratio < cfg.neckDropMin) {
    const deficit = cfg.neckDropMin - metrics.neck_drop_ratio;
    issues.push({
      status: 'slouching',
      reason: 'Forward slouch / head dropped',
      penalty: Math.min(55, Math.round(25 + deficit * 120)),
    });
  }

  if (metrics.head_angle_deg !== null && metrics.head_angle_deg > cfg.headAngleMax) {
    const excess = metrics.head_angle_deg - cfg.headAngleMax;
    issues.push({
      status: 'slouching',
      reason: 'Head leaning forward',
      penalty: Math.min(45, Math.round(20 + excess * 1.4)),
    });
  }

  if (metrics.torso_lean_deg !== null && metrics.torso_lean_deg > cfg.torsoLeanMax) {
    const excess = metrics.torso_lean_deg - cfg.torsoLeanMax;
    issues.push({
      status: 'bending',
      reason: 'Torso bending forward',
      penalty: Math.min(55, Math.round(25 + excess * 1.8)),
    });
  }

  if (metrics.shoulder_tilt_deg !== null && metrics.shoulder_tilt_deg > cfg.shoulderTiltMax) {
    const excess = metrics.shoulder_tilt_deg - cfg.shoulderTiltMax;
    issues.push({
      status: 'bending',
      reason: 'Bending sideways',
      penalty: Math.min(45, Math.round(20 + excess * 1.6)),
    });
  }

  if (issues.length === 0) {
    let score = 96;
    if (metrics.shoulder_tilt_deg !== null) score -= Math.min(10, Math.round(metrics.shoulder_tilt_deg * 0.6));
    if (metrics.torso_lean_deg !== null) score -= Math.min(10, Math.round(metrics.torso_lean_deg * 0.4));
    return { status: 'good', reason: 'Upright posture', score: Math.max(78, Math.min(100, score)), metrics };
  }

  issues.sort((a, b) => b.penalty - a.penalty);
  const primary = issues[0];
  const extraPenalty = issues.slice(1).reduce((acc, i) => acc + Math.floor(i.penalty / 3), 0);
  const score = Math.max(18, 100 - Math.min(82, primary.penalty + extraPenalty));
  return { status: primary.status, reason: primary.reason, score, metrics };
}

class BrowserPoseTracker {
  private landmarker: PoseLandmarker | null = null;
  private initPromise: Promise<PoseLandmarker> | null = null;
  private lastTimestamp = -1;

  async init(): Promise<PoseLandmarker> {
    if (this.landmarker) return this.landmarker;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
      try {
        this.landmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MODEL_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numPoses: 40,
          minPoseDetectionConfidence: 0.35,
          minPosePresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        });
      } catch {
        // Fallback to CPU delegate if WebGL GPU is unavailable
        this.landmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MODEL_URL,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numPoses: 40,
          minPoseDetectionConfidence: 0.35,
          minPosePresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        });
      }
      return this.landmarker;
    })();

    return this.initPromise;
  }

  detect(video: HTMLVideoElement, sensitivity: Sensitivity): TrackingResponse | null {
    if (!this.landmarker || video.readyState < 2 || video.videoWidth === 0) return null;

    const nowMs = performance.now();
    if (nowMs <= this.lastTimestamp) return null;
    this.lastTimestamp = nowMs;

    const t0 = performance.now();
    const result = this.landmarker.detectForVideo(video, nowMs);
    const inferenceMs = Number((performance.now() - t0).toFixed(1));

    const aspectRatio = video.videoWidth / Math.max(1, video.videoHeight);
    const rawPoses: NormalizedLandmark[][] = result.landmarks || [];

    const students: StudentPosture[] = rawPoses.map((pose, idx) => {
      const keypoints: [number, number, number][] = MP_TO_COCO.map((mpIdx) => {
        const lm = pose[mpIdx];
        if (!lm) return [0, 0, 0];
        return [
          Number(Math.max(0, Math.min(1, lm.x)).toFixed(4)),
          Number(Math.max(0, Math.min(1, lm.y)).toFixed(4)),
          Number((lm.visibility ?? 0.9).toFixed(3)),
        ];
      });

      // Compute tight bounding box around visible landmarks
      let minX = 1;
      let minY = 1;
      let maxX = 0;
      let maxY = 0;
      for (const kp of keypoints) {
        if (kp[2] < 0.25) continue;
        if (kp[0] < minX) minX = kp[0];
        if (kp[1] < minY) minY = kp[1];
        if (kp[0] > maxX) maxX = kp[0];
        if (kp[1] > maxY) maxY = kp[1];
      }
      const padX = Math.max(0.03, (maxX - minX) * 0.18);
      const padY = Math.max(0.04, (maxY - minY) * 0.14);
      const bbox: [number, number, number, number] = [
        Number(Math.max(0, minX - padX).toFixed(4)),
        Number(Math.max(0, minY - padY).toFixed(4)),
        Number(Math.min(1, maxX + padX).toFixed(4)),
        Number(Math.min(1, maxY + padY).toFixed(4)),
      ];

      const { status, reason, score, metrics } = classifyLandmarks(
        keypoints,
        aspectRatio,
        sensitivity
      );

      const message =
        status === 'slouching'
          ? 'Please sit straight! Slouching detected.'
          : status === 'bending'
          ? 'Please sit straight! Bending detected.'
          : 'Good posture';

      return {
        id: idx + 1,
        status,
        message,
        reason,
        score,
        bbox,
        keypoints,
        metrics,
      };
    });

    // Sort left-to-right and assign stable classroom seat numbers
    students.sort((a, b) => (a.bbox[0] + a.bbox[2]) / 2 - (b.bbox[0] + b.bbox[2]) / 2);
    students.forEach((s, i) => {
      s.id = i + 1;
    });

    const total = students.length;
    const goodCount = students.filter((s) => s.status === 'good').length;
    const slouchingCount = students.filter((s) => s.status === 'slouching').length;
    const bendingCount = students.filter((s) => s.status === 'bending').length;
    const badStudents = students.filter((s) => s.status !== 'good');
    const classScore =
      total > 0 ? Math.round(students.reduce((sum, s) => sum + s.score, 0) / total) : 100;

    let alertMessage =
      total > 0 ? 'Great posture across the class!' : 'Waiting for students in camera view...';

    if (total === 1 && badStudents.length === 1) {
      const issue = badStudents[0].status === 'slouching' ? 'Slouching' : 'Bending';
      alertMessage = `Please sit straight! (${issue} detected)`;
    } else if (badStudents.length === 1) {
      alertMessage = `Student #${badStudents[0].id}: Please sit straight! (${badStudents[0].reason})`;
    } else if (badStudents.length > 1) {
      const ids = badStudents
        .slice(0, 5)
        .map((s) => `#${s.id}`)
        .join(', ');
      const extra = badStudents.length > 5 ? ` +${badStudents.length - 5} more` : '';
      alertMessage = `Please sit straight! ${badStudents.length} students (${ids}${extra}) are slouching or bending.`;
    }

    return {
      timestamp: Date.now() / 1000,
      inference_ms: inferenceMs,
      summary: {
        total_students: total,
        good_count: goodCount,
        slouching_count: slouchingCount,
        bending_count: bendingCount,
        class_posture_score: classScore,
        alert_active: badStudents.length > 0,
        alert_message: alertMessage,
      },
      students,
    };
  }
}

export const browserPoseTracker = new BrowserPoseTracker();
