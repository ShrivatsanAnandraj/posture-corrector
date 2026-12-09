import React from 'react';
import { AlertTriangle, CheckCircle2, Gauge, Users } from 'lucide-react';
import { PostureSummary } from '../types/posture';

interface StatsBarProps {
  summary: PostureSummary;
}

export const StatsBar: React.FC<StatsBarProps> = ({ summary }) => {
  const needsCorrection = summary.slouching_count + summary.bending_count;

  const scoreColor =
    summary.class_posture_score >= 80
      ? 'text-emerald-600'
      : summary.class_posture_score >= 60
      ? 'text-amber-600'
      : 'text-rose-600';

  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs font-medium text-slate-500">
          <span>Students Detected</span>
          <Users className="h-4 w-4 text-indigo-600" />
        </div>
        <div className="mt-2 flex items-baseline gap-1.5">
          <span className="text-2xl font-extrabold text-slate-900">
            {summary.total_students}
          </span>
          <span className="text-xs text-slate-400">of 40+ max</span>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs font-medium text-slate-500">
          <span>Sitting Straight</span>
          <CheckCircle2 className="h-4 w-4 text-emerald-600" />
        </div>
        <div className="mt-2 flex items-baseline gap-1.5">
          <span className="text-2xl font-extrabold text-emerald-600">
            {summary.good_count}
          </span>
          <span className="text-xs text-slate-400">good posture</span>
        </div>
      </div>

      <div
        className={`rounded-2xl border p-4 shadow-sm transition-colors ${
          needsCorrection > 0
            ? 'border-rose-300 bg-rose-50'
            : 'border-slate-200 bg-white'
        }`}
      >
        <div className="flex items-center justify-between text-xs font-medium text-slate-600">
          <span>Slouching / Bending</span>
          <AlertTriangle
            className={`h-4 w-4 ${
              needsCorrection > 0 ? 'text-rose-600' : 'text-slate-400'
            }`}
          />
        </div>
        <div className="mt-2 flex items-baseline gap-2">
          <span
            className={`text-2xl font-extrabold ${
              needsCorrection > 0 ? 'text-rose-600' : 'text-slate-900'
            }`}
          >
            {needsCorrection}
          </span>
          <span className="text-[11px] text-slate-500">
            {summary.slouching_count} slouch, {summary.bending_count} bend
          </span>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex items-center justify-between text-xs font-medium text-slate-500">
          <span>Class Posture Score</span>
          <Gauge className="h-4 w-4 text-indigo-600" />
        </div>
        <div className="mt-2 flex items-baseline gap-1.5">
          <span className={`text-2xl font-extrabold ${scoreColor}`}>
            {summary.total_students > 0 ? `${summary.class_posture_score}%` : '--'}
          </span>
          <span className="text-xs text-slate-400">alignment</span>
        </div>
      </div>
    </div>
  );
};
