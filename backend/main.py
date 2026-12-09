"""
PostureGuard AI — Team 9's Posture Corrector
FastAPI + WebSocket server for real-time multi-person (1–40 students) posture tracking.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from posture_analyzer import MultiPersonPostureAnalyzer, decode_base64_image

app = FastAPI(
    title="PostureGuard AI — Team 9's Posture Corrector API",
    description="Real-time multi-person (1–40 students) classroom posture tracking powered by Python & YOLOv8-Pose.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_analyzer: Optional[MultiPersonPostureAnalyzer] = None


def get_analyzer() -> MultiPersonPostureAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = MultiPersonPostureAnalyzer(
            model_name=os.getenv("YOLO_MODEL", "yolov8n-pose.pt"),
            max_students=int(os.getenv("MAX_STUDENTS", "50")),
        )
    return _analyzer


class AnalyzeRequest(BaseModel):
    image: str
    sensitivity: str = "balanced"
    high_res: bool = False


@app.on_event("startup")
async def warmup_model() -> None:
    """Pre-load the YOLOv8-Pose model on server startup."""
    get_analyzer()


@app.get("/")
@app.get("/health")
@app.get("/api/health")
async def health() -> dict:
    analyzer = get_analyzer()
    return {
        "status": "ok",
        "project": "PostureGuard AI — Team 9's Posture Corrector",
        "model": analyzer.model_name,
        "max_students": analyzer.max_students,
    }


@app.post("/api/analyze")
async def analyze_image(req: AnalyzeRequest) -> dict:
    frame = decode_base64_image(req.image)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.")
    analyzer = get_analyzer()
    return analyzer.analyze_frame(
        frame,
        sensitivity=req.sensitivity,
        high_res=req.high_res,
    )


@app.websocket("/ws/track")
async def websocket_track(websocket: WebSocket) -> None:
    await websocket.accept()
    analyzer = get_analyzer()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            image_b64 = payload.get("image")
            if not image_b64:
                continue

            sensitivity = payload.get("sensitivity", "balanced")
            high_res = bool(payload.get("high_res", False))

            frame = decode_base64_image(image_b64)
            if frame is None:
                await websocket.send_json({"error": "Invalid frame"})
                continue

            result = analyzer.analyze_frame(
                frame,
                sensitivity=sensitivity,
                high_res=high_res,
            )
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
