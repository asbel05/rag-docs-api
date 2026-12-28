from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, UploadFile

from rag_docs_api.config import settings
from rag_docs_api.schemas.document import DocumentResponse
from rag_docs_api.services.chunking import sanitizar_filename, validar_archivo
from rag_docs_api.services.document_service import ingestar_documento
from rag_docs_api.services.retrieval import (
    eliminar_documento,
    listar_documentos,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=201, response_model=DocumentResponse)
async def subir_documento(
    file: Annotated[UploadFile, File()],
) -> DocumentResponse:
    filename = sanitizar_filename(file.filename or "")
    validar_archivo(filename, 0, settings.max_file_size_mb)

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    contenido = await file.read(max_bytes + 1)

    return await ingestar_documento(
        filename=filename,
        content_type=file.content_type or "application/octet-stream",
        contenido=contenido,
    )


@router.get("", response_model=list[DocumentResponse])
async def obtener_documentos() -> list[DocumentResponse]:
    return await listar_documentos()


@router.delete("/{document_id}", status_code=204)
async def borrar_documento(document_id: UUID) -> None:
    await eliminar_documento(document_id)
