import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from psycopg import OperationalError

from rag_docs_api.database import pool
from rag_docs_api.exceptions import (
    BaseDatosNoDisponibleError,
    register_exception_handlers,
)
from rag_docs_api.routers.ask import router as ask_router
from rag_docs_api.routers.documents import router as documents_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await pool.open()
    await pool.wait()
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="RAG Docs API", lifespan=lifespan)
register_exception_handlers(app)
app.include_router(documents_router)
app.include_router(ask_router)


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT 1")
    except OperationalError as exc:
        raise BaseDatosNoDisponibleError(str(exc)) from exc

    return {"status": "ok", "database": "ok"}
