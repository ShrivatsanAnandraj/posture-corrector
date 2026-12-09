import React, { useState } from 'react';
import { AlertTriangle, BellRing, CheckCircle2, Users } from 'lucide-react';
import { AlertLogItem, StudentPosture } from '../types/posture';

interface StudentRosterProps {
  students: StudentPosture[];
  alertLogs: AlertLogItem[];
}

export const StudentRoster: React.FC<StudentRosterProps> = ({ students, alertLogs }) => {
  const [filter, setFilter] = useState<'all' | 'alerts' | 'good'>('all');

  const filtered = students.filter((s) => {
    if (filter === 'alerts') return s.status !== 'good';
    if (filter === 'good') return s.status === 'good';
    return true;
  });

  const alertCount = students.filter((s) => s.status !== 'good').length;

  return (
    <div className="grid gap-4 lg:grid-cols-3">
      {/* Live Student Cards */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Users className="h-4 w-4 text-indigo-600" />
            Live Student Status ({students.length})
          </h3>
          <div className="flex gap-1.5 text-xs">
            {(
              [
                { id: 'all', label: `All (${students.length})` },
                { id: 'alerts', label: `Needs Fix (${alertCount})` },
                { id: 'good', label: `Good (${students.length - alertCount})` },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setFilter(tab.id)}
                className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                  filter === tab.id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-300 bg-slate-50 py-8 text-center text-xs text-slate-500">
            {students.length === 0
              ? 'No students detected yet. Click "Turn On Camera" or "Test 1–40 Students" above.'
              : 'No students match this filter.'}
          </div>
        ) : (
          <div className="mt-3 grid max-h-72 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 xl:grid-cols-3">
            {filtered.map((student) => {
              const isBad = student.status !== 'good';
              return (
                <div
                  key={student.id}
                  className={`flex items-center justify-between rounded-xl border p-3 transition ${
                    student.status === 'bending'
                      ? 'border-rose-200 bg-rose-50'
                      : student.status === 'slouching'
                      ? 'border-amber-200 bg-amber-50'
                      : 'border-slate-200 bg-slate-50/70'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs font-bold text-slate-900">
                        Student #{student.id}
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                          student.status === 'bending'
                            ? 'bg-rose-100 text-rose-700'
                            : student.status === 'slouching'
                            ? 'bg-amber-100 text-amber-800'
                            : 'bg-emerald-100 text-emerald-700'
                        }`}
                      >
                        {student.status}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-[11px] text-slate-600">
                      {isBad ? 'Please sit straight!' : student.reason}
                    </p>
                  </div>
                  <div className="ml-2 flex flex-col items-end">
                    {isBad ? (
                      <AlertTriangle
                        className={`h-4 w-4 ${
                          student.status === 'bending' ? 'text-rose-600' : 'text-amber-600'
                        }`}
                      />
                    ) : (
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    )}
                    <span className="mt-1 text-[11px] font-bold text-slate-700">
                      {student.score}%
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Recent Posture Alerts Feed */}
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
          <BellRing className="h-4 w-4 text-rose-600" />
          Recent Alerts
        </h3>

        {alertLogs.length === 0 ? (
          <div className="mt-4 rounded-xl border border-dashed border-slate-300 bg-slate-50 py-8 text-center text-xs text-slate-500">
            Sit-straight alerts will appear here automatically.
          </div>
        ) : (
          <div className="mt-3 max-h-72 space-y-2 overflow-y-auto pr-1">
            {alertLogs.map((log) => (
              <div
                key={log.id}
                className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-xs"
              >
                <div className="flex items-center justify-between text-[11px]">
                  <span
                    className={`font-bold ${
                      log.severity === 'bending' ? 'text-rose-600' : 'text-amber-700'
                    }`}
                  >
                    Sit Straight Alert
                  </span>
                  <span className="text-slate-400">{log.time}</span>
                </div>
                <p className="mt-1 text-slate-700">{log.message}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
