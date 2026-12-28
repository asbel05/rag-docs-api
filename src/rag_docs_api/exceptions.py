import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    status_code: int = 500
    error_code: str = "internal_error"
    mensaje_cliente: str = "Ocurrió un error interno."

    def __init__(self, detalle_interno: str = "", mensaje_cliente: str | None = None):
        self.detalle_interno = detalle_interno
        if mensaje_cliente is not None:
            self.mensaje_cliente = mensaje_cliente
        super().__init__(detalle_interno or self.mensaje_cliente)


class ArchivoNoSoportadoError(AppError):
    status_code = 415
    error_code = "unsupported_media_file"
    mensaje_cliente = "Solo se permiten archivos .pdf, .txt o .md."


class ArchivoDemasiadoGrandeError(AppError):
    status_code = 413
    error_code = "file_too_large"
    mensaje_cliente = "El archivo supera el tamaño máximo permitido."


class DocumentoDemasiadoLargoError(AppError):
    status_code = 413
    error_code = "document_too_long"
    mensaje_cliente = (
        "El documento supera el límite máximo de páginas o fragmentos permitidos."
    )


class DocumentoVacioError(AppError):
    status_code = 400
    error_code = "empty_document"
    mensaje_cliente = "El documento está vacío."


class DocumentoDuplicadoError(AppError):
    status_code = 409
    error_code = "duplicate_document"
    mensaje_cliente = "Este documento ya fue cargado anteriormente."


class DocumentoNoEncontradoError(AppError):
    status_code = 404
    error_code = "document_not_found"
    mensaje_cliente = "El documento no existe."


class ProveedorLLMError(AppError):
    status_code = 502
    error_code = "llm_provider_error"
    mensaje_cliente = "No se pudo completar la consulta con el modelo."


class ProveedorLLMTimeoutError(AppError):
    status_code = 504
    error_code = "llm_provider_timeout"
    mensaje_cliente = "El modelo tardó demasiado en responder."


class ProveedorLLMRateLimitError(AppError):
    status_code = 429
    error_code = "llm_rate_limit"
    mensaje_cliente = (
        "Se alcanzó el límite temporal del modelo. Intenta en unos segundos."
    )


class BaseDatosNoDisponibleError(AppError):
    status_code = 503
    error_code = "database_unavailable"
    mensaje_cliente = "El servicio de base de datos no está disponible temporalmente."


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("%s: %s", exc.error_code, exc.detalle_interno or exc)
        else:
            logger.warning("%s: %s", exc.error_code,
                           exc.detalle_interno or exc)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.error_code, "mensaje": exc.mensaje_cliente},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Error no controlado: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "mensaje": "Ocurrió un error interno inesperado.",
            },
        )
