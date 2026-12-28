from uuid import UUID

from pydantic import BaseModel

from rag_docs_api.schemas.document import DocumentResponse


class DocumentListResult(BaseModel):
    documentos: list[DocumentResponse]
    total: int


class SearchChunkItem(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    score: float


class SearchDocumentsResult(BaseModel):
    resultados: list[SearchChunkItem]
    total: int
