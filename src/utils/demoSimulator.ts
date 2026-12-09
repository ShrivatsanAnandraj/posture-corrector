import { PostureStatus, StudentPosture, TrackingResponse } from '../types/posture';

/**
 * Generates a realistic multi-student classroom posture frame (1 to 40 students)
 * for previewing the dashboard when the local Python server is not yet connected.
 */
export function generateSimulatedClassroom(
  studentCount: number,
  tick: number
): TrackingResponse {
  const count = Math.max(1, Math.min(40, studentCount));
  const cols = count === 1 ? 1 : count <= 4 ? 2 : count <= 9 ? 3 : count <= 16 ? 4 : count <= 25 ? 5 : 8;
  const rows = Math.ceil(count / cols);

  const students: StudentPosture[] = [];
  const marginX = 0.04;
  const marginY = 0.12;
  const cellW = (1 - marginX * 2) / cols;
  const cellH = (1 - marginY * 2) / rows;

  for (let i = 0; i < count; i++) {
    const row = Math.floor(i / cols);
    const col = i % cols;
    const sid = i + 1;

    // Deterministic gentle posture transitions over time
    const phase = (tick + sid * 7) % 36;
    let status: PostureStatus = 'good';
    let reason = 'Upright posture';
    let score = 90 + (sid % 9);

    if (count === 1) {
      if (phase >= 12 && phase < 22) {
        status = 'slouching';
        reason = 'Forward slouch / head dropped';
        score = 54;
      } else if (phase >= 26 && phase < 33) {
        status = 'bending';
        reason = 'Torso bending forward';
        score = 48;
      }
    } else {
      if (phase >= 26 && phase < 31) {
        status = 'slouching';
        reason = 'Forward slouch / head dropped';
        score = 52 + (sid % 10);
      } else if (phase >= 32 && phase < 36 && sid % 2 === 0) {
        status = 'bending';
        reason = 'Bending sideways';
        score = 46 + (sid % 12);
      }
    }

    const padX = cellW * 0.14;
    const padY = cellH * 0.10;
    const x1 = marginX + col * cellW + padX;
    const x2 = marginX + (col + 1) * cellW - padX;
    const y1 = marginY + row * cellH + padY;
    const y2 = marginY + (row + 1) * cellH - padY;
    const cx = (x1 + x2) / 2;
    const bw = x2 - x1;
    const bh = y2 - y1;

    // Construct plausible 17 COCO keypoints reflecting status
    const headDrop = status === 'slouching' ? bh * 0.13 : 0;
    const sideShift = status === 'bending' ? bw * 0.15 : 0;
    const shoulderTilt = status === 'bending' ? bh * 0.08 : 0;

    const headY = y1 + bh * 0.22 + headDrop;
    const shY = y1 + bh * 0.44;
    const hipY = y1 + bh * 0.85;

    const keypoints: [number, number, number][] = Array.from({ length: 17 }, () => [0, 0, 0]);
    keypoints[0] = [cx + sideShift, headY, 0.95]; // nose
    keypoints[1] = [cx - bw * 0.06 + sideShift, headY - bh * 0.03, 0.9];
    keypoints[2] = [cx + bw * 0.06 + sideShift, headY - bh * 0.03, 0.9];
    keypoints[3] = [cx - bw * 0.13 + sideShift, headY, 0.88]; // L ear
    keypoints[4] = [cx + bw * 0.13 + sideShift, headY, 0.88]; // R ear
    keypoints[5] = [cx - bw * 0.28 + sideShift * 0.5, shY - shoulderTilt, 0.96]; // L shoulder
    keypoints[6] = [cx + bw * 0.28 + sideShift * 0.5, shY + shoulderTilt, 0.96]; // R shoulder
    keypoints[7] = [cx - bw * 0.34, shY + bh * 0.22, 0.85];
    keypoints[8] = [cx + bw * 0.34, shY + bh * 0.22, 0.85];
    keypoints[9] = [cx - bw * 0.25, shY + bh * 0.35, 0.8];
    keypoints[10] = [cx + bw * 0.25, shY + bh * 0.35, 0.8];
    keypoints[11] = [cx - bw * 0.20, hipY, 0.9]; // L hip
    keypoints[12] = [cx + bw * 0.20, hipY, 0.9]; // R hip

    students.push({
      id: sid,
      status,
      message:
        status === 'good'
          ? 'Good posture'
          : `Please sit straight! ${status === 'slouching' ? 'Slouching' : 'Bending'} detected.`,
      reason,
      score,
      bbox: [x1, y1, x2, y2],
      keypoints,
      metrics: {
        neck_drop_ratio: status === 'slouching' ? 0.21 : 0.44,
        shoulder_tilt_deg: status === 'bending' ? 17.5 : 3.2,
        torso_lean_deg: status === 'bending' ? 23.0 : 5.1,
        head_angle_deg: status === 'slouching' ? 31.0 : 8.4,
      },
    });
  }

  const goodCount = students.filter((s) => s.status === 'good').length;
  const slouchingCount = students.filter((s) => s.status === 'slouching').length;
  const bendingCount = students.filter((s) => s.status === 'bending').length;
  const badStudents = students.filter((s) => s.status !== 'good');
  const classScore = Math.round(students.reduce((acc, s) => acc + s.score, 0) / count);

  let alertMessage = 'Great posture across the class!';
  if (badStudents.length === 1) {
    alertMessage =
      count === 1
        ? `Please sit straight! (${badStudents[0].status === 'slouching' ? 'Slouching' : 'Bending'} detected)`
        : `Student #${badStudents[0].id}: Please sit straight! (${badStudents[0].reason})`;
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
    inference_ms: 18.4,
    summary: {
      total_students: count,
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
