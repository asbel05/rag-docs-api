import logging

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError

from rag_docs_api.exceptions import AppError
from rag_docs_api.schemas.mcp import DocumentListResult
from rag_docs_api.services.retrieval import listar_documentos

logger = logging.getLogger(__name__)


def register_resources(mcp: MCPServer) -> None:
    @mcp.resource("docs://list", mime_type="application/json")
    async def list_documents_resource() -> str:
        """Catálogo JSON de los documentos cargados en PostgreSQL."""
        try:
            documentos = await listar_documentos()
        except AppError as exc:
            logger.warning("%s: %s", exc.error_code, exc.detalle_interno or exc)
            raise ResourceError(exc.mensaje_cliente) from exc
        except Exception as exc:
            logger.exception("Error inesperado al leer docs://list")
            raise ResourceError("No se pudo cargar el catálogo de documentos.") from exc

        catalogo = DocumentListResult(documentos=documentos, total=len(documentos))
        return catalogo.model_dump_json(indent=2)
