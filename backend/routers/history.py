from fastapi import APIRouter, Query, Request, Response
from ..services.history_service import history_service

router = APIRouter()


@router.get("/api/history")
def get_history(request: Request, response: Response, limit: int = Query(50, ge=1, le=100)):
    response.headers["Cache-Control"] = "private, no-store"
    return history_service.get_history(request.cookies.get("vqa_session"), limit)
