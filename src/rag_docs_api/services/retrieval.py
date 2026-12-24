from dataclasses import dataclass
from uuid import UUID, uuid4

from pgvector import Vector
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

from rag_docs_api.database import pool
from rag_docs_api.exceptions import (
    AppError,
    DocumentoDuplicadoError,
    DocumentoNoEncontradoError,
)
from rag_docs_api.schemas.document import DocumentResponse
from rag_docs_api.services.chunking import ChunkData


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    score: float


async def existe_hash(content_hash: str) -> bool:
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT 1 FROM documents WHERE content_hash = %s",
                (content_hash,),
            )
            return await cur.fetchone() is not None


async def guardar_documento_con_chunks(
    filename: str,
    content_type: str,
    content_hash: str,
    chunks: list[ChunkData],
    embeddings: list[list[float]],
) -> DocumentResponse:
    document_id = uuid4()

    async with pool.connection() as conn:
        try:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute(
                        """
                        INSERT INTO documents (
                            id, filename, content_type, content_hash, total_chunks
                        )
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id, filename, content_type, total_chunks, created_at
                        """,
                        (document_id, filename, content_type,
                         content_hash, len(chunks)),
                    )
                    doc_row = await cur.fetchone()
                    if doc_row is None:
                        raise AppError(
                            detalle_interno="INSERT documents no devolvió fila")

                    chunk_rows = []
                    for chunk, embedding in zip(chunks, embeddings, strict=True):
                        chunk_rows.append(
                            (
                                uuid4(),
                                document_id,
                                chunk.chunk_index,
                                chunk.content,
                                chunk.token_count,
                                Vector(embedding),
                            )
                        )

                    await cur.executemany(
                        """
                        INSERT INTO chunks (
                            id, document_id, chunk_index, content, token_count, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        chunk_rows,
                    )
        except UniqueViolation as exc:
            raise DocumentoDuplicadoError(
                detalle_interno=f"Hash duplicado: {content_hash}"
            ) from exc

    return DocumentResponse(**doc_row)


async def listar_documentos() -> list[DocumentResponse]:
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT id, filename, content_type, total_chunks, created_at
                FROM documents
                ORDER BY created_at DESC
                """
            )
            rows = await cur.fetchall()

    documentos: list[DocumentResponse] = []
    for row in rows:
        documentos.append(DocumentResponse(**row))
    return documentos


async def eliminar_documento(document_id: UUID) -> None:
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM documents WHERE id = %s RETURNING id",
                (document_id,),
            )
            deleted = await cur.fetchone()
            if deleted is None:
                raise DocumentoNoEncontradoError(
                    detalle_interno=f"Documento no encontrado: {document_id}"
                )


async def buscar_chunks_hibrido(
    query_text: str,
    query_embedding: list[float],
    top_k: int = 5,
    document_id: UUID | None = None,
) -> list[RetrievedChunk]:
    candidatos = max(top_k * 4, 20)

    if document_id is not None:
        filtro_semantico = "WHERE document_id = %(document_id)s"
        filtro_keyword = "AND document_id = %(document_id)s"
    else:
        filtro_semantico = ""
        filtro_keyword = ""

    sql = f"""
    WITH semantic_search AS (
        SELECT
            id,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vector)s) AS rank
        FROM chunks
        {filtro_semantico}
        ORDER BY embedding <=> %(query_vector)s
        LIMIT %(candidatos)s
    ),
    keyword_search AS (
        SELECT
            id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(fts, plainto_tsquery('spanish', %(query_text)s)) DESC
            ) AS rank
        FROM chunks
        WHERE fts @@ plainto_tsquery('spanish', %(query_text)s)
          {filtro_keyword}
        ORDER BY ts_rank_cd(fts, plainto_tsquery('spanish', %(query_text)s)) DESC
        LIMIT %(candidatos)s
    ),
    combined AS (
        SELECT
            COALESCE(s.id, k.id) AS id,
            COALESCE(1.0 / (60 + s.rank), 0.0)
            + COALESCE(1.0 / (60 + k.rank), 0.0) AS rrf_score
        FROM semantic_search s
        FULL OUTER JOIN keyword_search k ON s.id = k.id
    )
    SELECT
        ch.id AS chunk_id,
        ch.document_id,
        d.filename,
        ch.chunk_index,
        ch.content,
        c.rrf_score AS score
    FROM combined c
    JOIN chunks ch ON ch.id = c.id
    JOIN documents d ON d.id = ch.document_id
    ORDER BY c.rrf_score DESC
    LIMIT %(top_k)s
    """

    params: dict = {
        "query_vector": Vector(query_embedding),
        "query_text": query_text,
        "candidatos": candidatos,
        "top_k": top_k,
    }
    if document_id is not None:
        params["document_id"] = document_id

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()

    resultados: list[RetrievedChunk] = []
    for row in rows:
        resultados.append(
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=round(float(row["score"]), 6),
            )
        )
    return resultados
