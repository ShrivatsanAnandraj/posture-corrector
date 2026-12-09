import React from 'react';
import { Activity, Cpu, ShieldCheck, Wifi, WifiOff } from 'lucide-react';
import { ConnectionState } from '../types/posture';

interface HeaderProps {
  connectionState: ConnectionState;
  demoMode: boolean;
  inferenceMs: number;
}

export const Header: React.FC<HeaderProps> = ({
  connectionState,
  demoMode,
  inferenceMs,
}) => {
  const statusBadge = () => {
    if (demoMode) {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 ring-1 ring-indigo-200">
          <Activity className="h-3.5 w-3.5" />
          Demo Mode
        </span>
      );
    }
    if (connectionState === 'connected') {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
          <Wifi className="h-3.5 w-3.5" />
          Python AI Connected {inferenceMs > 0 ? `(${inferenceMs} ms)` : ''}
        </span>
      );
    }
    if (connectionState === 'connecting') {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-700 ring-1 ring-amber-200">
          <Cpu className="h-3.5 w-3.5 animate-spin" />
          Connecting to Python AI...
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-600 ring-1 ring-slate-200">
        <WifiOff className="h-3.5 w-3.5 text-rose-500" />
        Python Server Offline
      </span>
    );
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 shadow-sm">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-lg font-extrabold tracking-tight text-slate-900 sm:text-xl">
                PostureGuard AI
              </h1>
              <span className="rounded-md bg-indigo-50 px-2.5 py-0.5 text-[11px] font-bold uppercase tracking-wider text-indigo-700 ring-1 ring-indigo-200">
                Team 9&apos;s Posture Corrector
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Classroom Posture Monitor (1 to 40+ Students) — Python YOLOv8-Pose Tracking
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">{statusBadge()}</div>
      </div>
    </header>
  );
};
