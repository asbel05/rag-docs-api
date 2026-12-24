# RAG Docs API

API REST construida con **FastAPI**, **PostgreSQL + `pgvector`**, embeddings locales (`Qwen/Qwen3-Embedding-0.6B`) y **Groq** para subir documentos (`.pdf`, `.txt`, `.md`) y responder preguntas usando búsqueda híbrida, *grounding* estricto y citas verificables.

## Stack
- Python 3.13 + `uv`
- FastAPI + Pydantic v2 + `pydantic-settings`
- PostgreSQL 17 + `pgvector` (`HNSW` + `tsvector` español + RRF) en Docker Compose
- `psycopg` v3 (`AsyncConnectionPool`)
- `sentence-transformers` (`Qwen/Qwen3-Embedding-0.6B`, 1024 dims)
- `groq` (`AsyncGroq` + Structured Outputs)
- `pypdf` + `tiktoken` (`o200k_harmony`)
- `pytest` + `ruff`

## Estructura
```text
rag-docs-api/
├── docker-compose.yml              # PostgreSQL 17 + pgvector (puerto 5433)
├── sql/init.sql                    # Tablas documents/chunks e índices HNSW y GIN
├── src/rag_docs_api/
│   ├── main.py                     # FastAPI, lifespan (pool DB) y GET /health
│   ├── config.py                   # Configuración tipada desde .env
│   ├── database.py                 # AsyncConnectionPool + register_vector_async
│   ├── exceptions.py               # Excepciones de dominio y handlers globales
│   ├── schemas/                    # DTOs Pydantic (document.py, ask.py)
│   ├── services/                   # chunking, embeddings, retrieval, document_service, rag_service
│   └── routers/                    # Endpoints HTTP (documents.py, ask.py)
└── tests/
    └── test_chunking.py            # Pruebas unitarias con pytest
```

## Cómo ejecutar en local

1. Instalar dependencias:
   ```cmd
   uv sync
   ```
2. Copiar `.env.example` a `.env` y colocar tu API key de Groq:
   ```env
   GROQ_API_KEY=tu_api_key_de_groq
   GROQ_MODEL=openai/gpt-oss-120b
   DATABASE_URL=postgresql://rag_user:rag_pass@localhost:5433/rag_docs
   EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
   EMBEDDING_DIMENSION=1024
   CHUNK_SIZE_TOKENS=500
   CHUNK_OVERLAP_TOKENS=50
   MAX_FILE_SIZE_MB=10
   ```
3. Levantar PostgreSQL + `pgvector` con Docker:
   ```cmd
   docker compose up -d
   docker compose ps
   ```
4. Levantar la API:
   ```cmd
   uv run fastapi dev src\rag_docs_api\main.py
   ```
5. Abrir la documentación interactiva en `http://127.0.0.1:8000/docs`.

## Pruebas y linter

```cmd
uv run pytest
uv run ruff check src\ tests\
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Verifica estado de la API y conexión con PostgreSQL |
| `POST` | `/documents` | Sube un `.pdf`, `.txt` o `.md`, valida duplicados (SHA-256), genera chunks/embeddings y los guarda en `pgvector` |
| `GET` | `/documents` | Lista los documentos cargados |
| `DELETE` | `/documents/{document_id}` | Elimina un documento y sus chunks en cascada (`204`) |
| `POST` | `/ask` | Búsqueda híbrida (`HNSW` + `tsvector` + RRF) y respuesta con *grounding*, citas reales y métricas de costo/tokens |

## Nota
Proyecto de práctica enfocado en fundamentos de RAG con `PostgreSQL + pgvector` en Python. La primera vez que subes un archivo descarga `Qwen/Qwen3-Embedding-0.6B` (~1.2 GB) a la caché local de Hugging Face.
