import base64
import logging
from io import BytesIO
from threading import Lock

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, ImageOps
# Keep the format-restricted Pillow reader before Ultralytics patches Image.open.
from PIL.Image import open as open_image

from ..ml.model_pipeline import vqa_pipeline
from ..ml.object_detection import object_detector
from ..services.history_service import history_service

router = APIRouter()
inference_lock = Lock()
MAX_BYTES = 10 * 1024 * 1024


def read_image(upload):
    content = upload.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MiB.")
    try:
        with open_image(BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > 20_000_000:
                raise HTTPException(413, "Image exceeds 20 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1920, 1920))
            return image
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "Upload a valid JPEG, PNG or WebP image.")


@router.post("/api/analyze")
def analyze_image(request: Request, response: Response, image: UploadFile = File(...),
                  question: str = Form(..., max_length=500)):
    question = question.strip()
    if not question:
        raise HTTPException(422, "Enter a question.")
    with inference_lock:
        photo = read_image(image)
        try:
            result = vqa_pipeline.generate(photo, question)
        except Exception:
            logging.exception("BLIP inference failed")
            raise HTTPException(503, "Analysis unavailable. Check model weights and server logs.")
        try:
            overlay, objects = object_detector.detect_objects(photo)
        except Exception:
            logging.exception("Object detection unavailable")
            overlay, objects = None, None

    session = history_service.add_entry(request.cookies.get("vqa_session"), question, result)
    response.headers["Cache-Control"] = "private, no-store"
    response.set_cookie("vqa_session", session, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    result["detected_objects"] = objects
    if overlay:
        buffer = BytesIO()
        overlay.save(buffer, format="JPEG", quality=85)
        result["annotated_image"] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return result
