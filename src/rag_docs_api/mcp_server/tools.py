import asyncio
import logging
from typing import Annotated
from uuid import UUID

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from rag_docs_api.exceptions import AppError
from rag_docs_api.schemas.mcp import (
    DocumentListResult,
    SearchChunkItem,
    SearchDocumentsResult,
)
from rag_docs_api.services.retrieval import (
    buscar_chunks_hibrido,
    listar_documentos,
)

logger = logging.getLogger(__name__)

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _embed_query_lazy(texto: str) -> list[float]:
    from rag_docs_api.services.embeddings import embed_query

    return embed_query(texto)


def register_tools(mcp: MCPServer) -> None:
    @mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def list_documents() -> DocumentListResult:
        """Lista los documentos indexados disponibles para búsqueda."""
        try:
            documentos = await listar_documentos()
        except AppError as exc:
            logger.warning("%s: %s", exc.error_code, exc.detalle_interno or exc)
            raise ToolError(exc.mensaje_cliente) from exc
        except Exception as exc:
            logger.exception("Error inesperado al listar documentos en MCP")
            raise ToolError("No se pudieron listar los documentos.") from exc

        return DocumentListResult(documentos=documentos, total=len(documentos))

    @mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
    async def search_documents(
        query: Annotated[
            str,
            Field(
                min_length=2,
                max_length=500,
                description="Pregunta o texto a buscar en los documentos indexados.",
            ),
        ],
        top_k: Annotated[
            int,
            Field(
                ge=1,
                le=10,
                description="Cantidad máxima de fragmentos a devolver (entre 1 y 10).",
            ),
        ] = 5,
        document_id: Annotated[
            str | None,
            Field(
                description="UUID opcional para filtrar la búsqueda a un solo documento.",
            ),
        ] = None,
    ) -> SearchDocumentsResult:
        """Busca fragmentos relevantes mediante búsqueda híbrida (vectorial + texto)."""
        query_limpia = query.strip()
        if len(query_limpia) < 2:
            raise ToolError("La consulta debe tener al menos 2 caracteres.")

        doc_uuid: UUID | None = None
        if document_id is not None:
            doc_id_limpio = document_id.strip()
            if doc_id_limpio:
                try:
                    doc_uuid = UUID(doc_id_limpio)
                except ValueError as exc:
                    raise ToolError("document_id debe ser un UUID válido.") from exc

        try:
            query_vector = await asyncio.to_thread(_embed_query_lazy, query_limpia)
            chunks = await buscar_chunks_hibrido(
                query_text=query_limpia,
                query_embedding=query_vector,
                top_k=top_k,
                document_id=doc_uuid,
            )
        except AppError as exc:
            logger.warning("%s: %s", exc.error_code, exc.detalle_interno or exc)
            raise ToolError(exc.mensaje_cliente) from exc
        except Exception as exc:
            logger.exception("Error inesperado al buscar documentos en MCP")
            raise ToolError("No se pudo completar la búsqueda.") from exc

        resultados: list[SearchChunkItem] = []
        for chunk in chunks:
            resultados.append(
                SearchChunkItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=chunk.score,
                )
            )

        return SearchDocumentsResult(resultados=resultados, total=len(resultados))
