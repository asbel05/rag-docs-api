from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from rag_docs_api.config import settings


async def _configure_connection(conn: AsyncConnection) -> None:
    await register_vector_async(conn)


pool = AsyncConnectionPool(
    conninfo=settings.database_url,
    min_size=1,
    max_size=5,
    open=False,
    configure=_configure_connection,
)
