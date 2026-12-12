from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from .routers import analyze, history

app = FastAPI(title="Disaster VQA API", version="1.1.0")
app.include_router(analyze.router)
app.include_router(history.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "blip_loaded": analyze.vqa_pipeline.model is not None,
            "yolo_loaded": analyze.object_detector.model is not None}


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True))
