import React, { useState } from 'react';
import { ChevronDown, ChevronUp, RefreshCw, Server, Sliders } from 'lucide-react';
import { ConnectionState, OverlaySettings, Sensitivity } from '../types/posture';

interface ControlPanelProps {
  backendUrl: string;
  connectionState: ConnectionState;
  sensitivity: Sensitivity;
  settings: OverlaySettings;
  onChangeBackendUrl: (url: string) => void;
  onReconnect: () => void;
  onChangeSensitivity: (s: Sensitivity) => void;
  onUpdateSettings: (partial: Partial<OverlaySettings>) => void;
}

export const ControlPanel: React.FC<ControlPanelProps> = ({
  backendUrl,
  connectionState,
  sensitivity,
  settings,
  onChangeBackendUrl,
  onReconnect,
  onChangeSensitivity,
  onUpdateSettings,
}) => {
  const [showPythonSettings, setShowPythonSettings] = useState(false);

  return (
    <div className="space-y-4">
      {/* Easy Controls (Primary) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
          <Sliders className="h-4 w-4 text-indigo-600" />
          Easy Controls
        </h3>

        <div className="mt-3">
          <span className="text-xs font-medium text-slate-500">Detection Sensitivity</span>
          <div className="mt-1.5 grid grid-cols-3 gap-1.5">
            {(['relaxed', 'balanced', 'strict'] as Sensitivity[]).map((level) => (
              <button
                key={level}
                onClick={() => onChangeSensitivity(level)}
                className={`rounded-xl py-2 text-xs font-semibold capitalize transition ${
                  sensitivity === level
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                {level}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 space-y-2">
          {[
            {
              key: 'highResClassroom' as const,
              label: 'Large Class Mode (20–40 Students)',
              desc: 'Higher resolution for back-row students',
            },
            {
              key: 'showSkeleton' as const,
              label: 'Show Pose Skeleton',
              desc: 'Draw posture lines on each student',
            },
            {
              key: 'showBoxes' as const,
              label: 'Show Student Boxes',
              desc: 'Highlight each person in frame',
            },
            {
              key: 'showLabels' as const,
              label: 'Show Sit Straight Labels',
              desc: 'Display status tag above each student',
            },
            {
              key: 'mirrorVideo' as const,
              label: 'Mirror Camera',
              desc: 'Flip front webcam horizontally',
            },
          ].map((item) => (
            <label
              key={item.key}
              className="flex cursor-pointer items-center justify-between gap-3 rounded-xl bg-slate-50 px-3 py-2.5 transition hover:bg-slate-100"
            >
              <div>
                <div className="text-xs font-semibold text-slate-800">{item.label}</div>
                <div className="text-[11px] text-slate-500">{item.desc}</div>
              </div>
              <input
                type="checkbox"
                checked={settings[item.key]}
                onChange={(e) => onUpdateSettings({ [item.key]: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 accent-indigo-600"
              />
            </label>
          ))}
        </div>
      </div>

      {/* Optional Python YOLOv8-Pose Server (Collapsible so UI stays clean & automatic) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <button
          onClick={() => setShowPythonSettings(!showPythonSettings)}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="flex items-center gap-2 text-xs font-bold text-slate-700">
            <Server className="h-4 w-4 text-indigo-600" />
            Optional: Python YOLOv8-Pose Server
          </span>
          <span className="flex items-center gap-2 text-[11px] font-semibold text-slate-500">
            {connectionState === 'connected' ? 'Connected' : 'Auto Mode'}
            {showPythonSettings ? (
              <ChevronUp className="h-4 w-4" />
            ) : (
              <ChevronDown className="h-4 w-4" />
            )}
          </span>
        </button>

        {showPythonSettings && (
          <div className="mt-3 space-y-2.5 border-t border-slate-100 pt-3">
            <p className="text-[11px] text-slate-500">
              Tracking runs automatically in your browser. To switch to the local Python
              YOLOv8-Pose backend, run <code className="rounded bg-slate-100 px-1 text-indigo-700">backend/start.bat</code> and click Connect.
            </p>
            <div className="flex gap-2">
              <input
                type="text"
                value={backendUrl}
                onChange={(e) => onChangeBackendUrl(e.target.value)}
                placeholder="ws://localhost:8000/ws/track"
                className="w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none"
              />
              <button
                onClick={onReconnect}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-slate-800"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Connect
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
