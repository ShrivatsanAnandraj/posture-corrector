import { OverlaySettings, PostureStatus, StudentPosture } from '../types/posture';

// COCO 17-keypoint upper-body & full-body skeleton connections
const SKELETON_EDGES: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6], // Shoulders
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11], // Left torso
  [6, 12], // Right torso
  [11, 12], // Hips
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

const STATUS_COLORS: Record<PostureStatus, { stroke: string; fill: string; badgeBg: string }> = {
  good: {
    stroke: '#10b981', // emerald-500
    fill: 'rgba(16, 185, 129, 0.10)',
    badgeBg: '#059669',
  },
  slouching: {
    stroke: '#f59e0b', // amber-500
    fill: 'rgba(245, 158, 11, 0.16)',
    badgeBg: '#d97706',
  },
  bending: {
    stroke: '#f43f5e', // rose-500
    fill: 'rgba(244, 63, 94, 0.18)',
    badgeBg: '#e11d48',
  },
};

export function drawPostureOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  students: StudentPosture[],
  settings: OverlaySettings
): void {
  ctx.clearRect(0, 0, width, height);
  if (!students.length) return;

  const denseClassroom = students.length > 12;
  const lineWidth = denseClassroom ? 1.8 : 2.5;
  const jointRadius = denseClassroom ? 2.5 : 3.8;
  const fontSize = denseClassroom ? 10 : 12;

  for (const student of students) {
    const palette = STATUS_COLORS[student.status];
    const [nx1, ny1, nx2, ny2] = student.bbox;

    const mapX = (nx: number) => (settings.mirrorVideo ? (1 - nx) * width : nx * width);
    const rawX1 = mapX(nx1);
    const rawX2 = mapX(nx2);
    const x1 = Math.min(rawX1, rawX2);
    const x2 = Math.max(rawX1, rawX2);
    const y1 = ny1 * height;
    const y2 = ny2 * height;
    const bw = x2 - x1;
    const bh = y2 - y1;

    // 1. Bounding box with subtle fill & crisp corner accents
    if (settings.showBoxes) {
      ctx.fillStyle = palette.fill;
      ctx.fillRect(x1, y1, bw, bh);

      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = student.status === 'good' ? lineWidth * 0.8 : lineWidth;
      ctx.strokeRect(x1, y1, bw, bh);

      // Corner brackets for clean AI HUD feel
      const corner = Math.max(6, Math.min(18, bw * 0.18, bh * 0.18));
      ctx.lineWidth = lineWidth + 1;
      ctx.beginPath();
      // Top-left
      ctx.moveTo(x1, y1 + corner);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 + corner, y1);
      // Top-right
      ctx.moveTo(x2 - corner, y1);
      ctx.lineTo(x2, y1);
      ctx.lineTo(x2, y1 + corner);
      // Bottom-left
      ctx.moveTo(x1, y2 - corner);
      ctx.lineTo(x1, y2);
      ctx.lineTo(x1 + corner, y2);
      // Bottom-right
      ctx.moveTo(x2 - corner, y2);
      ctx.lineTo(x2, y2);
      ctx.lineTo(x2, y2 - corner);
      ctx.stroke();
    }

    // 2. Pose skeleton
    if (settings.showSkeleton && student.keypoints && student.keypoints.length >= 13) {
      const kps = student.keypoints;
      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = denseClassroom ? 1.5 : 2.2;

      for (const [a, b] of SKELETON_EDGES) {
        if (!kps[a] || !kps[b]) continue;
        if (kps[a][2] < 0.3 || kps[b][2] < 0.3) continue;
        ctx.beginPath();
        ctx.moveTo(mapX(kps[a][0]), kps[a][1] * height);
        ctx.lineTo(mapX(kps[b][0]), kps[b][1] * height);
        ctx.stroke();
      }

      // Draw keypoint joints
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = palette.stroke;
      ctx.lineWidth = 1.5;
      for (let i = 0; i < Math.min(kps.length, 17); i++) {
        if (kps[i][2] < 0.3) continue;
        ctx.beginPath();
        ctx.arc(mapX(kps[i][0]), kps[i][1] * height, jointRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 3. Label pill above student
    if (settings.showLabels) {
      const tagText =
        student.status === 'good'
          ? `#${student.id} • Good (${student.score}%)`
          : `#${student.id} • SIT STRAIGHT! (${student.status === 'slouching' ? 'Slouch' : 'Bend'})`;

      ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
      const metrics = ctx.measureText(tagText);
      const padX = denseClassroom ? 5 : 8;
      const padY = denseClassroom ? 3 : 4;
      const pillW = metrics.width + padX * 2;
      const pillH = fontSize + padY * 2;
      const pillX = Math.max(4, Math.min(width - pillW - 4, x1));
      const pillY = Math.max(4, y1 - pillH - 4);

      ctx.fillStyle = palette.badgeBg;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 5);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'middle';
      ctx.fillText(tagText, pillX + padX, pillY + pillH / 2);
    }
  }
}
