from fastapi import APIRouter

from rag_docs_api.schemas.ask import AskRequest, AskResponse
from rag_docs_api.services.rag_service import responder_pregunta

router = APIRouter(tags=["rag"])


@router.post("/ask", response_model=AskResponse)
async def preguntar(payload: AskRequest) -> AskResponse:
    return await responder_pregunta(
        pregunta=payload.pregunta,
        top_k=payload.top_k,
        document_id=payload.document_id,
    )
