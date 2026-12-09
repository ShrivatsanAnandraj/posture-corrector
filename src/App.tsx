import { useCallback, useEffect, useRef, useState } from 'react';
import { Cpu, Eye, ShieldCheck, Users } from 'lucide-react';
import { CameraStage } from './components/CameraStage';
import { ControlPanel } from './components/ControlPanel';
import { Header } from './components/Header';
import { StatsBar } from './components/StatsBar';
import { StudentRoster } from './components/StudentRoster';
import {
  AlertLogItem,
  ConnectionState,
  OverlaySettings,
  PostureSummary,
  Sensitivity,
  StudentPosture,
  TrackingResponse,
} from './types/posture';
import { browserPoseTracker } from './utils/browserPoseTracker';
import { generateSimulatedClassroom } from './utils/demoSimulator';
import { drawPostureOverlay } from './utils/drawOverlay';

const DEFAULT_BACKEND_URL =
  import.meta.env.VITE_BACKEND_URL ||
  import.meta.env.VITE_BACKEND_WS_URL ||
  'ws://localhost:8000/ws/track';

const EMPTY_SUMMARY: PostureSummary = {
  total_students: 0,
  good_count: 0,
  slouching_count: 0,
  bending_count: 0,
  class_posture_score: 100,
  alert_active: false,
  alert_message: 'Waiting for students...',
};

function isWebSocketUrl(url: string): boolean {
  return /^wss?:\/\//i.test(url.trim());
}

function getHealthUrl(endpointUrl: string): string {
  const trimmed = endpointUrl.trim();
  if (trimmed.endsWith('/api/analyze')) {
    return trimmed.replace(/\/api\/analyze$/, '/api/health');
  }
  return '/api/health';
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);
  const lastSpokenRef = useRef(0);
  const lastLoggedRef = useRef(0);

  const [backendUrl, setBackendUrl] = useState<string>(DEFAULT_BACKEND_URL);
  const [connectionState, setConnectionState] = useState<ConnectionState>('disconnected');
  const [browserAiReady, setBrowserAiReady] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');

  const [demoMode, setDemoMode] = useState(false);
  const [demoStudentCount, setDemoStudentCount] = useState(12);

  const [sensitivity, setSensitivity] = useState<Sensitivity>('balanced');
  const [settings, setSettings] = useState<OverlaySettings>({
    showSkeleton: true,
    showBoxes: true,
    showLabels: true,
    mirrorVideo: true,
    voiceAlerts: false,
    highResClassroom: false,
  });

  const [students, setStudents] = useState<StudentPosture[]>([]);
  const [summary, setSummary] = useState<PostureSummary>(EMPTY_SUMMARY);
  const [inferenceMs, setInferenceMs] = useState(0);
  const [alertLogs, setAlertLogs] = useState<AlertLogItem[]>([]);

  const maybeSpeakAlert = useCallback(
    (newSummary: PostureSummary) => {
      if (!settings.voiceAlerts || !newSummary.alert_active) return;
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      const now = Date.now();
      if (now - lastSpokenRef.current < 7000) return;
      lastSpokenRef.current = now;

      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance('Please sit straight.');
      utterance.rate = 1.05;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    },
    [settings.voiceAlerts]
  );

  const handleTrackingResult = useCallback(
    (data: TrackingResponse) => {
      setStudents(data.students);
      setSummary(data.summary);
      setInferenceMs(data.inference_ms || 0);
      maybeSpeakAlert(data.summary);

      if (data.summary.alert_active) {
        const now = Date.now();
        if (now - lastLoggedRef.current > 4000) {
          lastLoggedRef.current = now;
          const timeStr = new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          });
          setAlertLogs((prev) => [
            {
              id: `${now}`,
              time: timeStr,
              message: data.summary.alert_message,
              count: data.summary.slouching_count + data.summary.bending_count,
              severity: data.summary.bending_count > 0 ? 'bending' : 'slouching',
            },
            ...prev.slice(0, 24),
          ]);
        }
      }
    },
    [maybeSpeakAlert]
  );

  // Silently connect to optional Python YOLOv8-Pose server if available
  const connectBackend = useCallback(
    async (urlToUse?: string) => {
      const targetUrl = (urlToUse ?? backendUrl).trim();
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }

      if (isWebSocketUrl(targetUrl)) {
        try {
          setConnectionState('connecting');
          const ws = new WebSocket(targetUrl);

          ws.onopen = () => {
            setConnectionState('connected');
            inFlightRef.current = false;
          };

          ws.onmessage = (event) => {
            inFlightRef.current = false;
            try {
              const parsed: TrackingResponse = JSON.parse(event.data);
              if (!parsed.error && parsed.summary) {
                handleTrackingResult(parsed);
              }
            } catch {
              // Ignore malformed JSON frames
            }
          };

          ws.onerror = () => {
            inFlightRef.current = false;
            setConnectionState('disconnected');
          };

          ws.onclose = () => {
            inFlightRef.current = false;
            setConnectionState('disconnected');
          };

          wsRef.current = ws;
        } catch {
          setConnectionState('disconnected');
        }
        return;
      }

      try {
        setConnectionState('connecting');
        const res = await fetch(getHealthUrl(targetUrl), { method: 'GET' });
        if (res.ok) {
          setConnectionState('connected');
          inFlightRef.current = false;
        } else {
          setConnectionState('disconnected');
        }
      } catch {
        setConnectionState('disconnected');
      }
    },
    [backendUrl, handleTrackingResult]
  );

  useEffect(() => {
    connectBackend(DEFAULT_BACKEND_URL);
    return () => {
      wsRef.current?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all.filter((d) => d.kind === 'videoinput');
      setDevices(cams);
      if (!selectedDeviceId && cams[0]) {
        setSelectedDeviceId(cams[0].deviceId);
      }
    } catch {
      // Ignore permission restrictions before camera starts
    }
  }, [selectedDeviceId]);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setAiLoading(false);
    setStudents([]);
    setSummary(EMPTY_SUMMARY);
  }, []);

  const startCamera = useCallback(
    async (deviceIdOverride?: string) => {
      setCameraError(null);
      setDemoMode(false);
      stopCamera();

      try {
        const chosenId = deviceIdOverride ?? selectedDeviceId;
        const constraints: MediaStreamConstraints = {
          video: chosenId
            ? { deviceId: { exact: chosenId }, width: { ideal: 1280 }, height: { ideal: 720 } }
            : { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setCameraActive(true);
        refreshDevices();

        // Automatically warm up built-in multi-person AI tracker so tracking starts instantly
        if (!browserAiReady && connectionState !== 'connected') {
          setAiLoading(true);
          browserPoseTracker
            .init()
            .then(() => {
              setBrowserAiReady(true);
            })
            .catch(() => {
              // If WASM fails to load, user can still connect Python server
            })
            .finally(() => {
              setAiLoading(false);
            });
        }
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to access webcam. Please allow camera permissions in your browser.';
        setCameraError(msg);
      }
    },
    [selectedDeviceId, stopCamera, refreshDevices, browserAiReady, connectionState]
  );

  // Automatic tracking loop:
  // Uses Python YOLOv8-Pose server if connected; otherwise automatically runs built-in multi-person AI.
  useEffect(() => {
    if (!cameraActive || demoMode) return;

    if (connectionState === 'connected') {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement('canvas');
      }

      const useWs = isWebSocketUrl(backendUrl);
      const intervalMs = useWs ? 120 : 280;

      const interval = window.setInterval(() => {
        const video = videoRef.current;
        const cap = captureCanvasRef.current;
        if (!video || !cap) return;
        if (inFlightRef.current || video.readyState < 2 || video.videoWidth === 0) return;

        if (useWs) {
          const ws = wsRef.current;
          if (!ws || ws.readyState !== WebSocket.OPEN) return;
        }

        const targetW = settings.highResClassroom ? 960 : 640;
        const scale = Math.min(1, targetW / video.videoWidth);
        cap.width = Math.round(video.videoWidth * scale);
        cap.height = Math.round(video.videoHeight * scale);

        const ctx = cap.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, cap.width, cap.height);
        const image = cap.toDataURL('image/jpeg', 0.72);

        const payload = JSON.stringify({
          image,
          sensitivity,
          high_res: settings.highResClassroom,
        });

        inFlightRef.current = true;

        if (useWs) {
          wsRef.current?.send(payload);
        } else {
          fetch(backendUrl.trim(), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: payload,
          })
            .then(async (res) => {
              if (!res.ok) throw new Error(`HTTP ${res.status}`);
              const parsed: TrackingResponse = await res.json();
              if (!parsed.error && parsed.summary) {
                handleTrackingResult(parsed);
              }
            })
            .catch(() => {
              setConnectionState('disconnected');
            })
            .finally(() => {
              inFlightRef.current = false;
            });
        }
      }, intervalMs);

      return () => window.clearInterval(interval);
    }

    // Built-in automatic multi-person AI tracking (no manual server needed)
    let cancelled = false;
    let rafId = 0;
    let lastRun = 0;

    const runLoop = (ts: number) => {
      if (cancelled) return;
      if (ts - lastRun >= 100 && videoRef.current && browserAiReady) {
        lastRun = ts;
        const result = browserPoseTracker.detect(videoRef.current, sensitivity);
        if (result) {
          handleTrackingResult(result);
        }
      }
      rafId = window.requestAnimationFrame(runLoop);
    };

    if (!browserAiReady) {
      setAiLoading(true);
      browserPoseTracker
        .init()
        .then(() => {
          if (!cancelled) setBrowserAiReady(true);
        })
        .finally(() => {
          if (!cancelled) setAiLoading(false);
        });
    } else {
      rafId = window.requestAnimationFrame(runLoop);
    }

    return () => {
      cancelled = true;
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [
    cameraActive,
    demoMode,
    connectionState,
    browserAiReady,
    backendUrl,
    sensitivity,
    settings.highResClassroom,
    handleTrackingResult,
  ]);

  useEffect(() => {
    if (!demoMode) return;
    let tick = 0;
    const runTick = () => {
      tick += 1;
      const simulated = generateSimulatedClassroom(demoStudentCount, tick);
      handleTrackingResult(simulated);
    };
    runTick();
    const timer = window.setInterval(runTick, 900);
    return () => window.clearInterval(timer);
  }, [demoMode, demoStudentCount, handleTrackingResult]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const w = parent.clientWidth || 960;
    const h = parent.clientHeight || 540;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    drawPostureOverlay(ctx, w, h, students, {
      ...settings,
      mirrorVideo: cameraActive ? settings.mirrorVideo : false,
    });
  }, [students, settings, cameraActive, demoMode]);

  const handleCaptureSnapshot = () => {
    const overlay = canvasRef.current;
    if (!overlay) return;
    const out = document.createElement('canvas');
    out.width = overlay.width;
    out.height = overlay.height;
    const ctx = out.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(0, 0, out.width, out.height);

    if (cameraActive && videoRef.current) {
      ctx.save();
      if (settings.mirrorVideo) {
        ctx.translate(out.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(videoRef.current, 0, 0, out.width, out.height);
      ctx.restore();
    }
    ctx.drawImage(overlay, 0, 0);

    const link = document.createElement('a');
    link.download = `postureguard-team9-${Date.now()}.png`;
    link.href = out.toDataURL('image/png');
    link.click();
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <Header
        connectionState={connectionState}
        demoMode={demoMode}
        browserAiReady={browserAiReady}
        inferenceMs={inferenceMs}
      />

      <main className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6">
        <StatsBar summary={summary} />

        <div className="grid gap-5 lg:grid-cols-12">
          <div className="lg:col-span-8">
            <CameraStage
              videoRef={videoRef}
              canvasRef={canvasRef}
              cameraActive={cameraActive}
              cameraError={cameraError}
              aiLoading={aiLoading}
              demoMode={demoMode}
              demoStudentCount={demoStudentCount}
              summary={summary}
              settings={settings}
              devices={devices}
              selectedDeviceId={selectedDeviceId}
              onStartCamera={() => startCamera()}
              onStopCamera={stopCamera}
              onSelectDevice={(id) => {
                setSelectedDeviceId(id);
                if (cameraActive) startCamera(id);
              }}
              onToggleDemo={() => {
                if (!demoMode) {
                  stopCamera();
                  setDemoMode(true);
                } else {
                  setDemoMode(false);
                  setStudents([]);
                  setSummary(EMPTY_SUMMARY);
                }
              }}
              onChangeDemoCount={setDemoStudentCount}
              onToggleVoice={() =>
                setSettings((prev) => ({ ...prev, voiceAlerts: !prev.voiceAlerts }))
              }
              onCaptureSnapshot={handleCaptureSnapshot}
            />
          </div>

          <div className="lg:col-span-4">
            <ControlPanel
              backendUrl={backendUrl}
              connectionState={connectionState}
              sensitivity={sensitivity}
              settings={settings}
              onChangeBackendUrl={setBackendUrl}
              onReconnect={() => connectBackend()}
              onChangeSensitivity={setSensitivity}
              onUpdateSettings={(partial) =>
                setSettings((prev) => ({ ...prev, ...partial }))
              }
            />
          </div>
        </div>

        <StudentRoster students={students} alertLogs={alertLogs} />

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900">
                How PostureGuard AI Works — Team 9&apos;s AI Project
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Real-time computer vision designed for 1 student or a full class of 40 students.
              </p>
            </div>
            <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 ring-1 ring-indigo-200">
              React + Python YOLOv8-Pose + Auto AI
            </span>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
              <Eye className="h-5 w-5 text-indigo-600" />
              <h3 className="mt-2 text-xs font-bold text-slate-900">
                1. Multi-Person Tracking (1 to 40+)
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-600">
                Automatically detects up to 40 students in real time — using Python YOLOv8-Pose
                when connected or the built-in multi-person AI engine directly in the browser.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
              <Cpu className="h-5 w-5 text-indigo-600" />
              <h3 className="mt-2 text-xs font-bold text-slate-900">
                2. Slouch and Bend Detection
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-600">
                Measures neck drop, forward head angle, shoulder tilt, and torso lean to detect
                slouching or bending even when desks hide students&apos; legs.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
              <Users className="h-5 w-5 text-indigo-600" />
              <h3 className="mt-2 text-xs font-bold text-slate-900">
                3. Instant Sit-Straight Feedback
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-600">
                Highlights each student with color-coded boxes, shows a live &ldquo;Please sit
                straight&rdquo; banner, and optionally speaks a gentle voice reminder.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="mt-8 border-t border-slate-200 bg-white py-5 text-center text-xs text-slate-500">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 sm:px-6">
          <span className="flex items-center gap-1.5 font-semibold text-slate-800">
            <ShieldCheck className="h-4 w-4 text-indigo-600" />
            PostureGuard AI — Team 9&apos;s Posture Corrector
          </span>
          <span>Built with React, TypeScript, Tailwind CSS, and Python YOLOv8-Pose</span>
        </div>
      </footer>
    </div>
  );
}
