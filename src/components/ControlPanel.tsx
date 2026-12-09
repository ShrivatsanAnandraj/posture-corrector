import React from 'react';
import { Sliders } from 'lucide-react';
import { OverlaySettings, Sensitivity } from '../types/posture';

interface ControlPanelProps {
  sensitivity: Sensitivity;
  settings: OverlaySettings;
  onChangeSensitivity: (s: Sensitivity) => void;
  onUpdateSettings: (partial: Partial<OverlaySettings>) => void;
}

export const ControlPanel: React.FC<ControlPanelProps> = ({
  sensitivity,
  settings,
  onChangeSensitivity,
  onUpdateSettings,
}) => {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
        <Sliders className="h-4 w-4 text-indigo-600" />
        Controls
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
  );
};
