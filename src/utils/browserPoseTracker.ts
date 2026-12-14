import {
  FilesetResolver,
  Landmark,
  NormalizedLandmark,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import {
  PostureStatus,
  Sensitivity,
  StudentMetrics,
  StudentPosture,
  TrackingResponse,
} from '../types/posture';

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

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
    neckDropEnter: number;
    neckDropExit: number;
    forwardPitch3DEnter: number;
    forwardPitch3DExit: number;
    torsoPitch3DEnter: number;
    torsoPitch3DExit: number;
    shoulderTiltEnter: number;
    shoulderTiltExit: number;
    headRollEnter: number;
    headRollExit: number;
    lateralShiftEnter: number;
    lateralShiftExit: number;
    headAngleEnter: number;
    headAngleExit: number;
    torsoLeanEnter: number;
    torsoLeanExit: number;
    confirmBadFrames: number;
    confirmGoodFrames: number;
  }
> = {
  relaxed: {
    neckDropEnter: 0.29,
    neckDropExit: 0.33,
    forwardPitch3DEnter: 39.0,
    forwardPitch3DExit: 32.0,
    torsoPitch3DEnter: 30.0,
    torsoPitch3DExit: 24.0,
    shoulderTiltEnter: 13.5,
    shoulderTiltExit: 10.0,
    headRollEnter: 18.0,
    headRollExit: 13.5,
    lateralShiftEnter: 0.27,
    lateralShiftExit: 0.20,
    headAngleEnter: 23.0,
    headAngleExit: 17.5,
    torsoLeanEnter: 20.5,
    torsoLeanExit: 15.5,
    confirmBadFrames: 5,
    confirmGoodFrames: 3,
  },
  balanced: {
    neckDropEnter: 0.37,
    neckDropExit: 0.41,
    forwardPitch3DEnter: 31.0,
    forwardPitch3DExit: 25.0,
    torsoPitch3DEnter: 23.0,
    torsoPitch3DExit: 18.0,
    shoulderTiltEnter: 8.8,
    shoulderTiltExit: 6.2,
    headRollEnter: 12.0,
    headRollExit: 8.8,
    lateralShiftEnter: 0.19,
    lateralShiftExit: 0.14,
    headAngleEnter: 16.0,
    headAngleExit: 12.0,
    torsoLeanEnter: 14.5,
    torsoLeanExit: 10.5,
    confirmBadFrames: 4,
    confirmGoodFrames: 3,
  },
  strict: {
    neckDropEnter: 0.45,
    neckDropExit: 0.48,
    forwardPitch3DEnter: 25.0,
    forwardPitch3DExit: 20.0,
    torsoPitch3DEnter: 17.0,
    torsoPitch3DExit: 13.0,
    shoulderTiltEnter: 5.2,
    shoulderTiltExit: 3.5,
    headRollEnter: 7.5,
    headRollExit: 5.2,
    lateralShiftEnter: 0.13,
    lateralShiftExit: 0.09,
    headAngleEnter: 10.5,
    headAngleExit: 7.2,
    torsoLeanEnter: 9.5,
    torsoLeanExit: 6.5,
    confirmBadFrames: 3,
    confirmGoodFrames: 3,
  },
};

interface RawMetrics {
  neckDrop: number | null;
  forwardPitch3D: number | null;
  torsoPitch3D: number | null;
  shoulderTilt: number | null;
  headRoll: number | null;
  lateralShift: number | null;
  torsoLean: number | null;
  headAngle: number | null;
}

interface RawDetection {
  keypoints: [number, number, number][];
  worldPose: Landmark[] | null;
  tightBbox: [number, number, number, number];
  displayBbox: [number, number, number, number];
  shoulderCenter: [number, number];
  shoulderWidth: number;
  confidence: number;
  hipsInFrame: boolean;
}

interface TrackedStudentState {
  trackId: number;
  keypoints: [number, number, number][];
  bbox: [number, number, number, number];
  shoulderCenter: [number, number];
  shoulderWidth: number;
  smoothMetrics: RawMetrics;
  confirmedStatus: PostureStatus;
  confirmedReason: string;
  confirmedScore: number;
  pendingStatus: PostureStatus;
  pendingFrames: number;
  seenFrames: number;
  missedFrames: number;
}

const EMA_KP_ALPHA = 0.45;
const EMA_METRIC_ALPHA = 0.45;
const CONFIRM_SWITCH_FRAMES = 4;
const MIN_SEEN_FRAMES = 3;
const MAX_MISSED_FRAMES = 4;

function ema(prev: number | null, next: number | null, alpha: number): number | null {
  if (next === null) return prev;
  if (prev === null) return next;
  return prev + alpha * (next - prev);
}

function angleFromVertical(dx: number, dy: number): number {
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return 0;
  const cosTheta = Math.max(-1, Math.min(1, -dy / len));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
  const areaB = Math.max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
  return inter / (areaA + areaB - inter);
}

/**
 * Validates a raw MediaPipe pose, rejects ghost detections (hair/clothes/chairs),
 * and computes a generous, easy-to-read student bounding box.
 */
function parseValidDetection(
  pose: NormalizedLandmark[],
  worldPose: Landmark[] | null
): RawDetection | null {
  if (!pose || pose.length < 25) return null;

  const ls = pose[11];
  const rs = pose[12];
  const nose = pose[0];
  const le = pose[7];
  const re = pose[8];
  const lh = pose[23];
  const rh = pose[24];

  const lsVis = ls?.visibility ?? 0;
  const rsVis = rs?.visibility ?? 0;
  const noseVis = nose?.visibility ?? 0;
  const leVis = le?.visibility ?? 0;
  const reVis = re?.visibility ?? 0;

  const hasBothShoulders = lsVis >= 0.55 && rsVis >= 0.55;
  const hasOneStrongShoulder = (lsVis >= 0.70 || rsVis >= 0.70) && noseVis >= 0.65;
  const hasHead = noseVis >= 0.55 || leVis >= 0.55 || reVis >= 0.55;
  if ((!hasBothShoulders && !hasOneStrongShoulder) || !hasHead) {
    return null;
  }

  const lsInFrame = ls.x >= 0.0 && ls.x <= 1.0 && ls.y >= 0.0 && ls.y <= 0.98;
  const rsInFrame = rs.x >= 0.0 && rs.x <= 1.0 && rs.y >= 0.0 && rs.y <= 0.98;
  if (!lsInFrame && !rsInFrame) return null;

  const shCenterX = hasBothShoulders ? (ls.x + rs.x) / 2 : lsVis >= rsVis ? ls.x : rs.x;
  const shCenterY = hasBothShoulders ? (ls.y + rs.y) / 2 : lsVis >= rsVis ? ls.y : rs.y;
  const shWidth = hasBothShoulders ? Math.hypot(rs.x - ls.x, rs.y - ls.y) : 0.08;

  if (hasBothShoulders && shWidth < 0.035) {
    return null;
  }

  const headY = noseVis >= 0.5 ? nose.y : leVis >= reVis ? le.y : re.y;
  if (headY - shCenterY > Math.max(0.18, shWidth * 0.9)) {
    return null;
  }

  const lhValid =
    (lh?.visibility ?? 0) >= 0.65 && lh.y > shCenterY + 0.06 && lh.y <= 0.95 && lh.x >= 0 && lh.x <= 1;
  const rhValid =
    (rh?.visibility ?? 0) >= 0.65 && rh.y > shCenterY + 0.06 && rh.y <= 0.95 && rh.x >= 0 && rh.x <= 1;
  const hipsInFrame = lhValid && rhValid;

  const keypoints: [number, number, number][] = MP_TO_COCO.map((mpIdx, cocoIdx) => {
    const lm = pose[mpIdx];
    if (!lm) return [0, 0, 0];
    const vis = lm.visibility ?? 0;
    const inFrame = lm.x >= -0.02 && lm.x <= 1.02 && lm.y >= -0.02 && lm.y <= 0.98;
    const minVis = cocoIdx >= 11 ? 0.62 : 0.45;
    if (vis < minVis || !inFrame) {
      return [0, 0, 0];
    }
    return [
      Number(Math.max(0, Math.min(1, lm.x)).toFixed(4)),
      Number(Math.max(0, Math.min(1, lm.y)).toFixed(4)),
      Number(vis.toFixed(3)),
    ];
  });

  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  let validCount = 0;
  let confSum = 0;

  for (let i = 0; i < keypoints.length; i++) {
    const kp = keypoints[i];
    if (kp[2] < 0.45) continue;
    validCount += 1;
    confSum += kp[2];
    if (kp[0] < minX) minX = kp[0];
    if (kp[1] < minY) minY = kp[1];
    if (kp[0] > maxX) maxX = kp[0];
    if (kp[1] > maxY) maxY = kp[1];
  }

  if (validCount < 4) return null;
  const avgConf = confSum / validCount;
  if (avgConf < 0.56) return null;

  const rawW = maxX - minX;
  const rawH = maxY - minY;
  if (rawW < 0.04 || rawH < 0.07) return null;

  // Tight inner bbox used strictly for NMS deduplication so adjacent students don't merge
  const tightBbox: [number, number, number, number] = [minX, minY, maxX, maxY];

  // Bigger, generous visual student box that cleanly frames head, hair, shoulders, and upper torso
  const padX = Math.max(0.055, rawW * 0.34, shWidth * 0.45);
  const padTop = Math.max(0.085, rawH * 0.45, shWidth * 0.42);
  const padBottom = Math.max(0.085, rawH * 0.32, shWidth * 0.45);
  const displayBbox: [number, number, number, number] = [
    Number(Math.max(0.01, minX - padX).toFixed(4)),
    Number(Math.max(0.01, minY - padTop).toFixed(4)),
    Number(Math.min(0.99, maxX + padX).toFixed(4)),
    Number(Math.min(0.99, maxY + padBottom).toFixed(4)),
  ];

  return {
    keypoints,
    worldPose,
    tightBbox,
    displayBbox,
    shoulderCenter: [shCenterX, shCenterY],
    shoulderWidth: shWidth,
    confidence: avgConf,
    hipsInFrame,
  };
}

/**
 * Removes duplicate/ghost poses overlapping on the same person (hair/clothes) using tight boxes.
 */
function deduplicateDetections(detections: RawDetection[]): RawDetection[] {
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
  const kept: RawDetection[] = [];

  for (const cand of sorted) {
    let isDuplicate = false;
    for (const existing of kept) {
      const iou = computeIoU(cand.tightBbox, existing.tightBbox);
      const centerDist = Math.hypot(
        cand.shoulderCenter[0] - existing.shoulderCenter[0],
        cand.shoulderCenter[1] - existing.shoulderCenter[1]
      );
      const minShW = Math.max(0.05, Math.min(cand.shoulderWidth, existing.shoulderWidth));

      const ix1 = Math.max(cand.tightBbox[0], existing.tightBbox[0]);
      const iy1 = Math.max(cand.tightBbox[1], existing.tightBbox[1]);
      const ix2 = Math.min(cand.tightBbox[2], existing.tightBbox[2]);
      const iy2 = Math.min(cand.tightBbox[3], existing.tightBbox[3]);
      const interArea = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      const candArea = Math.max(
        1e-6,
        (cand.tightBbox[2] - cand.tightBbox[0]) * (cand.tightBbox[3] - cand.tightBbox[1])
      );
      const containment = interArea / candArea;

      if (iou > 0.30 || containment > 0.55 || centerDist < minShW * 0.75) {
        isDuplicate = true;
        break;
      }
    }
    if (!isDuplicate) {
      kept.push(cand);
    }
  }

  return kept;
}

/**
 * Extracts BOTH 2D image-space AND 3D world-space (Z-depth) posture metrics.
 * Using 3D worldLandmarks catches forward bending/slouching toward the camera immediately!
 */
function extractRawMetrics(
  kps: [number, number, number][],
  worldPose: Landmark[] | null,
  aspectRatio: number,
  hipsInFrame: boolean
): RawMetrics {
  const valid = (idx: number, minConf = 0.48) =>
    kps[idx] && kps[idx][2] >= minConf && (kps[idx][0] > 0 || kps[idx][1] > 0);

  const px = (idx: number) => kps[idx][0] * aspectRatio;
  const py = (idx: number) => kps[idx][1];

  const hasLs = valid(5);
  const hasRs = valid(6);
  const hasLh = hipsInFrame && valid(11, 0.62);
  const hasRh = hipsInFrame && valid(12, 0.62);
  const hasLe = valid(3);
  const hasRe = valid(4);
  const hasLEye = valid(1);
  const hasREye = valid(2);
  const hasNose = valid(0);

  let neckDrop: number | null = null;
  let forwardPitch3D: number | null = null;
  let torsoPitch3D: number | null = null;
  let shoulderTilt: number | null = null;
  let headRoll: number | null = null;
  let lateralShift: number | null = null;
  let torsoLean: number | null = null;
  let headAngle: number | null = null;

  if (!hasLs && !hasRs) {
    return {
      neckDrop,
      forwardPitch3D,
      torsoPitch3D,
      shoulderTilt,
      headRoll,
      lateralShift,
      torsoLean,
      headAngle,
    };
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
      shoulderTilt = (Math.atan2(dySh, dxSh) * 180) / Math.PI;
    }
  } else {
    const idx = hasLs ? 5 : 6;
    shX = px(idx);
    shY = py(idx);
  }

  // Eye-to-eye / ear-to-ear lateral head tilt
  if (hasLEye && hasREye) {
    const dxEye = Math.abs(px(2) - px(1));
    const dyEye = Math.abs(py(2) - py(1));
    if (dxEye > 0.008) {
      headRoll = (Math.atan2(dyEye, dxEye) * 180) / Math.PI;
    }
  } else if (hasLe && hasRe) {
    const dxEar = Math.abs(px(4) - px(3));
    const dyEar = Math.abs(py(4) - py(3));
    if (dxEar > 0.012) {
      headRoll = (Math.atan2(dyEar, dxEar) * 180) / Math.PI;
    }
  }

  // Head anchor: compute BOTH nose drop and ear drop; use the lower (more sensitive to chin drop/slouch)
  let headX: number | null = null;
  let headY: number | null = null;
  if (hasNose) {
    headX = px(0);
    headY = py(0);
  } else if (hasLe && hasRe) {
    headX = (px(3) + px(4)) / 2;
    headY = (py(3) + py(4)) / 2;
  } else if (hasLe || hasRe) {
    const idx = hasLe ? 3 : 4;
    headX = px(idx);
    headY = py(idx);
  }

  if (headX !== null && headY !== null) {
    headAngle = angleFromVertical(headX - shX, headY - shY);
    if (shWidth > 0.025) {
      const noseDrop = hasNose ? (shY - py(0)) / shWidth : null;
      const earDrop = hasLe && hasRe ? (shY - (py(3) + py(4)) / 2) / shWidth : null;
      if (noseDrop !== null && earDrop !== null) {
        neckDrop = Math.min(noseDrop, earDrop);
      } else {
        neckDrop = noseDrop ?? earDrop;
      }
      lateralShift = Math.abs(headX - shX) / shWidth;
    }
  }

  // 2D torso lean when hips are genuinely visible in frame
  if (hasLh && hasRh) {
    const hipX = (px(11) + px(12)) / 2;
    const hipY = (py(11) + py(12)) / 2;
    if (Math.hypot(shX - hipX, shY - hipY) > 0.06) {
      torsoLean = angleFromVertical(shX - hipX, shY - hipY);
    }
  }

  // TRUE 3D FORWARD BENDING DETECTION using MediaPipe worldLandmarks (in real-world meters!)
  // MediaPipe world coordinates: Y increases downward, Z is negative toward the camera.
  if (worldPose && worldPose.length >= 25 && hasLs && hasRs) {
    const wLs = worldPose[11];
    const wRs = worldPose[12];
    const wShY = (wLs.y + wRs.y) / 2;
    const wShZ = (wLs.z + wRs.z) / 2;

    // 3D Forward Head/Neck Pitch (catches leaning forward toward desk/camera immediately!)
    let wHeadY: number | null = null;
    let wHeadZ: number | null = null;
    if (hasLe && hasRe) {
      wHeadY = (worldPose[7].y + worldPose[8].y) / 2;
      wHeadZ = (worldPose[7].z + worldPose[8].z) / 2;
    } else if (hasNose) {
      wHeadY = worldPose[0].y;
      wHeadZ = worldPose[0].z;
    }

    if (wHeadY !== null && wHeadZ !== null) {
      const upY = Math.max(0.02, wShY - wHeadY); // positive when head is above shoulders
      const forwardZ = wShZ - wHeadZ;            // positive when head moves forward toward camera
      if (forwardZ > 0) {
        forwardPitch3D = (Math.atan2(forwardZ, upY) * 180) / Math.PI;
      } else {
        forwardPitch3D = 0;
      }
    }

    // 3D Forward Torso Pitch (hip midpoint -> shoulder midpoint in 3D world space)
    const wLh = worldPose[23];
    const wRh = worldPose[24];
    if (wLh && wRh) {
      const wHipY = (wLh.y + wRh.y) / 2;
      const wHipZ = (wLh.z + wRh.z) / 2;
      const torsoUpY = Math.max(0.05, wHipY - wShY);
      const torsoForwardZ = wHipZ - wShZ; // positive when shoulders lean forward ahead of hips
      if (torsoForwardZ > 0) {
        torsoPitch3D = (Math.atan2(torsoForwardZ, torsoUpY) * 180) / Math.PI;
      } else {
        torsoPitch3D = 0;
      }
    }
  }

  return {
    neckDrop,
    forwardPitch3D,
    torsoPitch3D,
    shoulderTilt,
    headRoll,
    lateralShift,
    torsoLean,
    headAngle,
  };
}

function classifyWithHysteresis(
  smooth: RawMetrics,
  currentStatus: PostureStatus,
  sensitivity: Sensitivity
): { status: PostureStatus; reason: string; score: number; metrics: StudentMetrics } {
  const cfg = SENSITIVITY_PRESETS[sensitivity];
  const isBad = currentStatus !== 'good';

  const neckThresh = isBad ? cfg.neckDropExit : cfg.neckDropEnter;
  const fwdPitchThresh = isBad ? cfg.forwardPitch3DExit : cfg.forwardPitch3DEnter;
  const torsoPitchThresh = isBad ? cfg.torsoPitch3DExit : cfg.torsoPitch3DEnter;
  const tiltThresh = isBad ? cfg.shoulderTiltExit : cfg.shoulderTiltEnter;
  const rollThresh = isBad ? cfg.headRollExit : cfg.headRollEnter;
  const shiftThresh = isBad ? cfg.lateralShiftExit : cfg.lateralShiftEnter;
  const leanThresh = isBad ? cfg.torsoLeanExit : cfg.torsoLeanEnter;
  const headThresh = isBad ? cfg.headAngleExit : cfg.headAngleEnter;

  const metrics: StudentMetrics = {
    neck_drop_ratio: smooth.neckDrop !== null ? Number(smooth.neckDrop.toFixed(3)) : null,
    shoulder_tilt_deg: smooth.shoulderTilt !== null ? Number(smooth.shoulderTilt.toFixed(1)) : null,
    torso_lean_deg:
      smooth.torsoPitch3D !== null
        ? Number(smooth.torsoPitch3D.toFixed(1))
        : smooth.torsoLean !== null
        ? Number(smooth.torsoLean.toFixed(1))
        : null,
    head_angle_deg:
      smooth.forwardPitch3D !== null
        ? Number(smooth.forwardPitch3D.toFixed(1))
        : smooth.headAngle !== null
        ? Number(smooth.headAngle.toFixed(1))
        : null,
  };

  const issues: { status: PostureStatus; reason: string; penalty: number }[] = [];

  if (smooth.forwardPitch3D !== null && smooth.forwardPitch3D > fwdPitchThresh) {
    const excess = smooth.forwardPitch3D - fwdPitchThresh;
    issues.push({
      status: 'slouching',
      reason: 'Leaning forward / slouching',
      penalty: Math.min(58, Math.round(28 + excess * 2.0)),
    });
  }

  if (smooth.torsoPitch3D !== null && smooth.torsoPitch3D > torsoPitchThresh) {
    const excess = smooth.torsoPitch3D - torsoPitchThresh;
    issues.push({
      status: 'bending',
      reason: 'Bending forward over desk',
      penalty: Math.min(60, Math.round(28 + excess * 2.2)),
    });
  }

  if (smooth.neckDrop !== null && smooth.neckDrop < neckThresh) {
    const deficit = neckThresh - smooth.neckDrop;
    issues.push({
      status: 'slouching',
      reason: 'Forward slouch / head dropped',
      penalty: Math.min(55, Math.round(26 + deficit * 140)),
    });
  }

  if (smooth.headAngle !== null && smooth.headAngle > headThresh) {
    const excess = smooth.headAngle - headThresh;
    issues.push({
      status: 'slouching',
      reason: 'Head leaning off center',
      penalty: Math.min(48, Math.round(22 + excess * 1.8)),
    });
  }

  if (smooth.shoulderTilt !== null && smooth.shoulderTilt > tiltThresh) {
    const excess = smooth.shoulderTilt - tiltThresh;
    issues.push({
      status: 'bending',
      reason: 'Bending sideways',
      penalty: Math.min(55, Math.round(26 + excess * 2.4)),
    });
  }

  if (smooth.lateralShift !== null && smooth.lateralShift > shiftThresh) {
    const excess = smooth.lateralShift - shiftThresh;
    issues.push({
      status: 'bending',
      reason: 'Leaning sideways',
      penalty: Math.min(50, Math.round(24 + excess * 150)),
    });
  }

  if (smooth.headRoll !== null && smooth.headRoll > rollThresh) {
    const excess = smooth.headRoll - rollThresh;
    issues.push({
      status: 'bending',
      reason: 'Head tilted sideways',
      penalty: Math.min(45, Math.round(22 + excess * 2.0)),
    });
  }

  if (smooth.torsoLean !== null && smooth.torsoLean > leanThresh) {
    const excess = smooth.torsoLean - leanThresh;
    issues.push({
      status: 'bending',
      reason: 'Torso bending sideways',
      penalty: Math.min(55, Math.round(26 + excess * 2.0)),
    });
  }

  if (issues.length === 0) {
    let score = 97;
    if (smooth.shoulderTilt !== null) score -= Math.min(8, Math.round(smooth.shoulderTilt * 0.6));
    if (smooth.forwardPitch3D !== null) score -= Math.min(8, Math.round(smooth.forwardPitch3D * 0.25));
    return {
      status: 'good',
      reason: 'Upright posture',
      score: Math.max(82, Math.min(100, score)),
      metrics,
    };
  }

  issues.sort((a, b) => b.penalty - a.penalty);
  const primary = issues[0];
  const extraPenalty = issues.slice(1).reduce((acc, i) => acc + Math.floor(i.penalty / 3), 0);
  const score = Math.max(15, 100 - Math.min(85, primary.penalty + extraPenalty));
  return { status: primary.status, reason: primary.reason, score, metrics };
}

class BrowserPoseTracker {
  private landmarker: PoseLandmarker | null = null;
  private initPromise: Promise<PoseLandmarker> | null = null;
  private lastTimestamp = -1;
  private tracks: TrackedStudentState[] = [];
  private nextTrackId = 1;

  reset(): void {
    this.tracks = [];
    this.nextTrackId = 1;
  }

  async init(): Promise<PoseLandmarker> {
    if (this.landmarker) return this.landmarker;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
      const options = {
        runningMode: 'VIDEO' as const,
        numPoses: 40,
        minPoseDetectionConfidence: 0.62,
        minPosePresenceConfidence: 0.62,
        minTrackingConfidence: 0.60,
      };
      try {
        this.landmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
          ...options,
        });
      } catch {
        this.landmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
          ...options,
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
    const worldPoses: Landmark[][] = result.worldLandmarks || [];

    const validDetections: RawDetection[] = [];
    for (let i = 0; i < rawPoses.length; i++) {
      const det = parseValidDetection(rawPoses[i], worldPoses[i] ?? null);
      if (det) validDetections.push(det);
    }
    const cleanDetections = deduplicateDetections(validDetections);

    const matchedTrackIndices = new Set<number>();
    const matchedDetIndices = new Set<number>();

    const pairs: { trackIdx: number; detIdx: number; dist: number }[] = [];
    for (let ti = 0; ti < this.tracks.length; ti++) {
      const tr = this.tracks[ti];
      for (let di = 0; di < cleanDetections.length; di++) {
        const det = cleanDetections[di];
        const dist = Math.hypot(
          tr.shoulderCenter[0] - det.shoulderCenter[0],
          tr.shoulderCenter[1] - det.shoulderCenter[1]
        );
        const maxDist = Math.max(0.14, Math.max(tr.shoulderWidth, det.shoulderWidth) * 1.4);
        if (dist <= maxDist) {
          pairs.push({ trackIdx: ti, detIdx: di, dist });
        }
      }
    }
    pairs.sort((a, b) => a.dist - b.dist);

    const preset = SENSITIVITY_PRESETS[sensitivity];

    for (const p of pairs) {
      if (matchedTrackIndices.has(p.trackIdx) || matchedDetIndices.has(p.detIdx)) continue;
      matchedTrackIndices.add(p.trackIdx);
      matchedDetIndices.add(p.detIdx);

      const tr = this.tracks[p.trackIdx];
      const det = cleanDetections[p.detIdx];

      tr.keypoints = tr.keypoints.map((prev, i) => {
        const next = det.keypoints[i];
        if (next[2] < 0.45) return [0, 0, 0];
        if (prev[2] < 0.45) return next;
        return [
          Number((prev[0] + EMA_KP_ALPHA * (next[0] - prev[0])).toFixed(4)),
          Number((prev[1] + EMA_KP_ALPHA * (next[1] - prev[1])).toFixed(4)),
          Number((prev[2] + EMA_KP_ALPHA * (next[2] - prev[2])).toFixed(3)),
        ];
      });

      tr.bbox = [
        Number((tr.bbox[0] + EMA_KP_ALPHA * (det.displayBbox[0] - tr.bbox[0])).toFixed(4)),
        Number((tr.bbox[1] + EMA_KP_ALPHA * (det.displayBbox[1] - tr.bbox[1])).toFixed(4)),
        Number((tr.bbox[2] + EMA_KP_ALPHA * (det.displayBbox[2] - tr.bbox[2])).toFixed(4)),
        Number((tr.bbox[3] + EMA_KP_ALPHA * (det.displayBbox[3] - tr.bbox[3])).toFixed(4)),
      ];
      tr.shoulderCenter = det.shoulderCenter;
      tr.shoulderWidth = det.shoulderWidth;
      tr.seenFrames += 1;
      tr.missedFrames = 0;

      const rawM = extractRawMetrics(tr.keypoints, det.worldPose, aspectRatio, det.hipsInFrame);
      tr.smoothMetrics.neckDrop = ema(tr.smoothMetrics.neckDrop, rawM.neckDrop, EMA_METRIC_ALPHA);
      tr.smoothMetrics.forwardPitch3D = ema(
        tr.smoothMetrics.forwardPitch3D,
        rawM.forwardPitch3D,
        EMA_METRIC_ALPHA
      );
      tr.smoothMetrics.torsoPitch3D = ema(
        tr.smoothMetrics.torsoPitch3D,
        rawM.torsoPitch3D,
        EMA_METRIC_ALPHA
      );
      tr.smoothMetrics.shoulderTilt = ema(
        tr.smoothMetrics.shoulderTilt,
        rawM.shoulderTilt,
        EMA_METRIC_ALPHA
      );
      tr.smoothMetrics.headRoll = ema(tr.smoothMetrics.headRoll, rawM.headRoll, EMA_METRIC_ALPHA);
      tr.smoothMetrics.lateralShift = ema(
        tr.smoothMetrics.lateralShift,
        rawM.lateralShift,
        EMA_METRIC_ALPHA
      );
      tr.smoothMetrics.torsoLean = det.hipsInFrame
        ? ema(tr.smoothMetrics.torsoLean, rawM.torsoLean, EMA_METRIC_ALPHA)
        : null;
      tr.smoothMetrics.headAngle = ema(
        tr.smoothMetrics.headAngle,
        rawM.headAngle,
        EMA_METRIC_ALPHA
      );

      const evalRes = classifyWithHysteresis(tr.smoothMetrics, tr.confirmedStatus, sensitivity);
      if (evalRes.status === tr.confirmedStatus) {
        tr.pendingStatus = tr.confirmedStatus;
        tr.pendingFrames = 0;
        tr.confirmedReason = evalRes.reason;
        tr.confirmedScore = evalRes.score;
      } else {
        if (evalRes.status === tr.pendingStatus) {
          tr.pendingFrames += 1;
        } else {
          tr.pendingStatus = evalRes.status;
          tr.pendingFrames = 1;
        }

        const requiredFrames =
          evalRes.status === 'good'
            ? preset.confirmGoodFrames
            : tr.confirmedStatus === 'good'
            ? preset.confirmBadFrames
            : CONFIRM_SWITCH_FRAMES;

        if (tr.pendingFrames >= requiredFrames) {
          tr.confirmedStatus = evalRes.status;
          tr.confirmedReason = evalRes.reason;
          tr.confirmedScore = evalRes.score;
          tr.pendingFrames = 0;
        }
      }
    }

    for (let ti = 0; ti < this.tracks.length; ti++) {
      if (!matchedTrackIndices.has(ti)) {
        this.tracks[ti].missedFrames += 1;
      }
    }
    this.tracks = this.tracks.filter((tr) => tr.missedFrames <= MAX_MISSED_FRAMES);

    for (let di = 0; di < cleanDetections.length; di++) {
      if (matchedDetIndices.has(di)) continue;
      const det = cleanDetections[di];
      const rawM = extractRawMetrics(det.keypoints, det.worldPose, aspectRatio, det.hipsInFrame);
      this.tracks.push({
        trackId: this.nextTrackId++,
        keypoints: det.keypoints,
        bbox: det.displayBbox,
        shoulderCenter: det.shoulderCenter,
        shoulderWidth: det.shoulderWidth,
        smoothMetrics: {
          neckDrop: rawM.neckDrop,
          forwardPitch3D: rawM.forwardPitch3D,
          torsoPitch3D: rawM.torsoPitch3D,
          shoulderTilt: rawM.shoulderTilt,
          headRoll: rawM.headRoll,
          lateralShift: rawM.lateralShift,
          torsoLean: det.hipsInFrame ? rawM.torsoLean : null,
          headAngle: rawM.headAngle,
        },
        confirmedStatus: 'good',
        confirmedReason: 'Upright posture',
        confirmedScore: 94,
        pendingStatus: 'good',
        pendingFrames: 0,
        seenFrames: 1,
        missedFrames: 0,
      });
    }

    const activeTracks = this.tracks
      .filter((tr) => tr.seenFrames >= MIN_SEEN_FRAMES)
      .sort((a, b) => (a.bbox[0] + a.bbox[2]) / 2 - (b.bbox[0] + b.bbox[2]) / 2);

    const students: StudentPosture[] = activeTracks.map((tr, idx) => {
      const message =
        tr.confirmedStatus === 'slouching'
          ? 'Please sit straight! Slouching detected.'
          : tr.confirmedStatus === 'bending'
          ? 'Please sit straight! Bending detected.'
          : 'Good posture';

      return {
        id: idx + 1,
        status: tr.confirmedStatus,
        message,
        reason: tr.confirmedReason,
        score: tr.confirmedScore,
        bbox: tr.bbox,
        keypoints: tr.keypoints,
        metrics: {
          neck_drop_ratio:
            tr.smoothMetrics.neckDrop !== null
              ? Number(tr.smoothMetrics.neckDrop.toFixed(3))
              : null,
          shoulder_tilt_deg:
            tr.smoothMetrics.shoulderTilt !== null
              ? Number(tr.smoothMetrics.shoulderTilt.toFixed(1))
              : null,
          torso_lean_deg:
            tr.smoothMetrics.torsoPitch3D !== null
              ? Number(tr.smoothMetrics.torsoPitch3D.toFixed(1))
              : tr.smoothMetrics.torsoLean !== null
              ? Number(tr.smoothMetrics.torsoLean.toFixed(1))
              : null,
          head_angle_deg:
            tr.smoothMetrics.forwardPitch3D !== null
              ? Number(tr.smoothMetrics.forwardPitch3D.toFixed(1))
              : tr.smoothMetrics.headAngle !== null
              ? Number(tr.smoothMetrics.headAngle.toFixed(1))
              : null,
        },
      };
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
