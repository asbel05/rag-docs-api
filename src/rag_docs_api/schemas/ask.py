from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    pregunta: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: UUID | None = None


class Citation(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_index: int
    score: float
    extracto: str


class LLMGroundedAnswer(BaseModel):
    respuesta: str
    tiene_soporte: bool
    chunk_indices_citados: list[int]


class AskUsage(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    costo_estimado_usd: float
    latencia_ms: int


class AskResponse(BaseModel):
    respuesta: str
    tiene_soporte: bool
    citas: list[Citation]
    uso: AskUsage | None = None
