import React from 'react';
import {
  AlertOctagon,
  Camera,
  CameraOff,
  CheckCircle2,
  Download,
  Loader2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { OverlaySettings, PostureSummary } from '../types/posture';

interface CameraStageProps {
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  cameraActive: boolean;
  cameraError: string | null;
  aiLoading: boolean;
  summary: PostureSummary;
  settings: OverlaySettings;
  devices: MediaDeviceInfo[];
  selectedDeviceId: string;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onSelectDevice: (deviceId: string) => void;
  onToggleVoice: () => void;
  onCaptureSnapshot: () => void;
}

export const CameraStage: React.FC<CameraStageProps> = ({
  videoRef,
  canvasRef,
  cameraActive,
  cameraError,
  aiLoading,
  summary,
  settings,
  devices,
  selectedDeviceId,
  onStartCamera,
  onStopCamera,
  onSelectDevice,
  onToggleVoice,
  onCaptureSnapshot,
}) => {
  return (
    <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
      {/* Simple Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/80 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {!cameraActive ? (
            <button
              onClick={onStartCamera}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700"
            >
              <Camera className="h-4 w-4" />
              Turn On Camera
            </button>
          ) : (
            <button
              onClick={onStopCamera}
              className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-rose-700"
            >
              <CameraOff className="h-4 w-4" />
              Stop Camera
            </button>
          )}

          {devices.length > 1 && (
            <select
              value={selectedDeviceId}
              onChange={(e) => onSelectDevice(e.target.value)}
              className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              {devices.map((d, idx) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={onToggleVoice}
            title="Spoken 'Please sit straight' reminder"
            className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-semibold transition ${
              settings.voiceAlerts
                ? 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-300'
                : 'bg-white text-slate-600 ring-1 ring-slate-300 hover:bg-slate-100'
            }`}
          >
            {settings.voiceAlerts ? (
              <Volume2 className="h-4 w-4" />
            ) : (
              <VolumeX className="h-4 w-4" />
            )}
            Voice Alert
          </button>

          {cameraActive && (
            <button
              onClick={onCaptureSnapshot}
              title="Save annotated photo"
              className="inline-flex items-center gap-1.5 rounded-xl bg-white px-3 py-2 text-xs font-semibold text-slate-700 ring-1 ring-slate-300 transition hover:bg-slate-100"
            >
              <Download className="h-4 w-4" />
              Save Photo
            </button>
          )}
        </div>
      </div>

      {/* Prominent Live Posture Alert Banner */}
      {cameraActive && (
        <div
          className={`flex items-center justify-between gap-3 px-4 py-3 text-sm font-semibold transition-all ${
            summary.alert_active
              ? 'alert-pulse border-b border-rose-200 bg-rose-50 text-rose-900'
              : 'border-b border-emerald-200 bg-emerald-50 text-emerald-900'
          }`}
        >
          <div className="flex items-center gap-2.5">
            {summary.alert_active ? (
              <AlertOctagon className="h-5 w-5 shrink-0 text-rose-600" />
            ) : (
              <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-600" />
            )}
            <span className="text-sm sm:text-base">{summary.alert_message}</span>
          </div>
          {summary.alert_active && (
            <span className="shrink-0 rounded-full bg-rose-600 px-3 py-1 text-xs font-bold uppercase tracking-wider text-white">
              Sit Straight
            </span>
          )}
        </div>
      )}

      {/* Video + Canvas Viewport */}
      <div className="relative aspect-video w-full bg-slate-100">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={`h-full w-full object-cover ${
            settings.mirrorVideo ? '-scale-x-100' : ''
          } ${cameraActive ? 'block' : 'hidden'}`}
        />

        <canvas
          ref={canvasRef}
          className={`pointer-events-none absolute inset-0 h-full w-full ${
            cameraActive ? 'block' : 'hidden'
          }`}
        />

        {cameraActive && aiLoading && (
          <div className="absolute bottom-4 left-4 inline-flex items-center gap-2 rounded-xl border border-indigo-200 bg-white/95 px-3.5 py-2 text-xs font-semibold text-indigo-700 shadow-sm backdrop-blur-sm">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Initializing posture detection...
          </div>
        )}

        {/* Simple Idle / Start Screen */}
        {!cameraActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
            <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-indigo-100 text-indigo-600">
              <Camera className="h-8 w-8" />
            </div>
            <h2 className="text-xl font-bold text-slate-900">
              Start Classroom Posture Check
            </h2>
            <p className="mt-2 max-w-md text-sm text-slate-600">
              Turn on the camera to monitor 1 to 40 students in real time. PostureGuard AI
              automatically detects good posture, slouching, and bending, and reminds students to
              sit straight.
            </p>

            {cameraError && (
              <div className="mt-4 max-w-md rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs font-medium text-rose-700">
                {cameraError}
              </div>
            )}

            <div className="mt-6">
              <button
                onClick={onStartCamera}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700"
              >
                <Camera className="h-4 w-4" />
                Turn On Camera
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
