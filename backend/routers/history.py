from fastapi import APIRouter, Query, Request
from ..services.history_service import history_service

router = APIRouter()


@router.get("/api/history")
def get_history(request: Request, limit: int = Query(50, ge=1, le=100)):
    return history_service.get_history(request.cookies.get("vqa_session"), limit)
