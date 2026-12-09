export type PostureStatus = 'good' | 'slouching' | 'bending';

export type Sensitivity = 'relaxed' | 'balanced' | 'strict';

export type ConnectionState = 'disconnected' | 'connecting' | 'connected' | 'error';

export interface StudentMetrics {
  neck_drop_ratio: number | null;
  shoulder_tilt_deg: number | null;
  torso_lean_deg: number | null;
  head_angle_deg: number | null;
}

export interface StudentPosture {
  id: number;
  status: PostureStatus;
  message: string;
  reason: string;
  score: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] normalized 0..1
  keypoints: [number, number, number][]; // [x, y, conf] normalized 0..1
  metrics: StudentMetrics;
}

export interface PostureSummary {
  total_students: number;
  good_count: number;
  slouching_count: number;
  bending_count: number;
  class_posture_score: number;
  alert_active: boolean;
  alert_message: string;
}

export interface TrackingResponse {
  timestamp: number;
  inference_ms: number;
  summary: PostureSummary;
  students: StudentPosture[];
  error?: string;
}

export interface AlertLogItem {
  id: string;
  time: string;
  message: string;
  count: number;
  severity: 'slouching' | 'bending';
}

export interface OverlaySettings {
  showSkeleton: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  mirrorVideo: boolean;
  voiceAlerts: boolean;
  highResClassroom: boolean;
}
