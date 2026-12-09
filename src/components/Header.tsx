import React from 'react';
import { Activity, Cpu, ShieldCheck, Wifi } from 'lucide-react';
import { ConnectionState } from '../types/posture';

interface HeaderProps {
  connectionState: ConnectionState;
  demoMode: boolean;
  browserAiReady: boolean;
  inferenceMs: number;
}

export const Header: React.FC<HeaderProps> = ({
  connectionState,
  demoMode,
  browserAiReady,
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
          Python YOLOv8-Pose Active {inferenceMs > 0 ? `(${inferenceMs} ms)` : ''}
        </span>
      );
    }
    if (browserAiReady) {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
          <Cpu className="h-3.5 w-3.5" />
          AI Tracking Active {inferenceMs > 0 ? `(${inferenceMs} ms)` : ''}
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 ring-1 ring-indigo-200">
        <Cpu className="h-3.5 w-3.5" />
        Auto AI Ready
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
              Classroom Posture Monitor (1 to 40+ Students) — Automatic Real-Time AI Tracking
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">{statusBadge()}</div>
      </div>
    </header>
  );
};
