import asyncio

from rag_docs_api.config import settings
from rag_docs_api.exceptions import DocumentoDuplicadoError
from rag_docs_api.schemas.document import DocumentResponse
from rag_docs_api.services.chunking import (
    calcular_hash_sha256,
    dividir_en_chunks,
    extraer_texto,
    validar_archivo,
)
from rag_docs_api.services.embeddings import embed_documents
from rag_docs_api.services.retrieval import (
    existe_hash,
    guardar_documento_con_chunks,
)


async def ingestar_documento(
    filename: str,
    content_type: str,
    contenido: bytes,
) -> DocumentResponse:
    validar_archivo(filename, len(contenido), settings.max_file_size_mb)

    content_hash = calcular_hash_sha256(contenido)
    if await existe_hash(content_hash):
        raise DocumentoDuplicadoError(
            detalle_interno=f"Hash duplicado detectado: {content_hash}"
        )

    texto = await asyncio.to_thread(extraer_texto, filename, contenido)
    chunks = await asyncio.to_thread(
        dividir_en_chunks,
        texto,
        settings.chunk_size_tokens,
        settings.chunk_overlap_tokens,
    )

    textos_chunks = []
    for chunk in chunks:
        textos_chunks.append(chunk.content)

    embeddings = await asyncio.to_thread(embed_documents, textos_chunks)

    return await guardar_documento_con_chunks(
        filename=filename,
        content_type=content_type,
        content_hash=content_hash,
        chunks=chunks,
        embeddings=embeddings,
    )
