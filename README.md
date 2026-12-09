# PostureGuard AI — Team 9's Posture Corrector

An AI-powered classroom posture monitoring website that uses your camera and **Python YOLOv8-Pose** to detect **slouching** and **bending** in real time — supporting **1 person up to 40+ students** simultaneously — and immediately alerts them to **sit straight**.

## Features
- **Multi-Person Tracking (1–40+ Students):** Powered by Ultralytics **YOLOv8-Pose** + ByteTrack in Python (`max_det=50`), with a toggleable 960px High-Res mode for wide classrooms.
- **Classroom-Friendly Biomechanics:** Detects forward slouching (neck drop & head angle), torso bending, and sideways leaning even when desks hide students' lower bodies.
- **Live "Sit Straight!" Alerts:** Real-time bounding boxes, 17-keypoint skeletons, floating status badges, prominent warning banners, incident logs, and optional spoken voice reminders.
- **1–40 Student Demo Mode:** Built-in classroom simulator so you can preview the UI even before launching the Python server.
- **Vercel-Ready React Frontend:** Root directory is a clean Vite + React + TypeScript + Tailwind CSS app ready for 1-click Vercel deployment.

---

## 1. Deploy the React Website on Vercel
1. Go to [vercel.com](https://vercel.com) → **Add New Project** → Import `ShrivatsanAnandraj/posture-corrector`.
2. Keep the default Vite settings (`npm run build`, output directory `dist`) and click **Deploy**.
3. *(Optional)* If you host the Python backend online (e.g., Render / Railway / Hugging Face Spaces), set the environment variable `VITE_BACKEND_WS_URL=wss://<your-backend-host>/ws/track` in Vercel, or paste it directly into the website's **Python AI Tracker Server** input box.

---

## 2. Run the Python AI Tracking Backend

### Windows (One-Click)
Double-click `backend/start.bat`.

### Manual (Windows / Mac / Linux)
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
# source venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

> **Note:** On first launch, Ultralytics automatically downloads `yolov8n-pose.pt` (~6 MB). For dense 30–40 student classrooms on a GPU laptop, you can set `YOLO_MODEL=yolov8s-pose.pt` for even higher accuracy.

---

## 3. Run the React Frontend Locally (Optional)
```bash
npm install
npm run dev
```
Open `http://localhost:5173`.

---

**Team 9's Posture Corrector** — Built with React, TypeScript, Tailwind CSS, FastAPI, OpenCV, and YOLOv8-Pose.
