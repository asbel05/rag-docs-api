# RAG Docs API

API REST y servidor **MCP** de solo lectura construidos con **FastAPI**, **`mcp` (`MCPServer`)**, **PostgreSQL + `pgvector`**, embeddings locales (`Qwen/Qwen3-Embedding-0.6B`) y **Groq** para subir documentos (`.pdf`, `.txt`, `.md`) y consultarlos con búsqueda híbrida, *grounding* estricto, citas verificables y mitigaciones **OWASP LLM**.

## Stack
- Python 3.13 + `uv`
- FastAPI + Pydantic v2 + `pydantic-settings`
- `mcp[cli]` (`MCPServer` v2, transporte `stdio`, solo lectura)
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
│   ├── config.py                   # Configuración y límites tipados desde .env
│   ├── database.py                 # AsyncConnectionPool + register_vector_async
│   ├── exceptions.py               # Excepciones de dominio y handlers globales
│   ├── schemas/                    # DTOs Pydantic (document.py, ask.py, mcp.py)
│   ├── services/                   # chunking, embeddings, retrieval, document_service, rag_service
│   ├── routers/                    # Endpoints HTTP (documents.py, ask.py)
│   └── mcp_server/                 # Servidor MCP modular (server, tools, resources, prompts)
└── tests/                          # 37 pruebas unitarias en total
    ├── conftest.py                 # Variables de entorno de prueba para pytest
    ├── test_chunking.py            # Validación, sanitización, límites y chunking
    ├── test_mcp_server.py          # Tools, resource docs://list y prompt MCP
    └── test_rag_security.py        # Grounding, escape XML, 429/503 y handlers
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
   MAX_PDF_PAGES=100
   MAX_CHUNKS_PER_DOCUMENT=200
   MAX_DOCUMENTS_LIST=100
   ```
3. Levantar PostgreSQL + `pgvector` con Docker:
   ```cmd
   docker compose up -d
   docker compose ps
   ```
4. Levantar la API REST:
   ```cmd
   uv run fastapi dev src\rag_docs_api\main.py
   ```
5. Abrir la documentación interactiva en `http://127.0.0.1:8000/docs`.

## Servidor MCP (solo lectura)

Reutiliza directamente `retrieval.py` y `embeddings.py` (sin llamadas HTTP a FastAPI ni consumo de Groq):

- **Tools:** `list_documents`, `search_documents` (`query`, `top_k`, `document_id` opcional).
- **Resource:** `docs://list` (`application/json`).
- **Prompt:** `consultar_con_citas` (plantilla con reglas de citas y escape XML).

Probar en **MCP Inspector** (con PostgreSQL levantado):
```cmd
npx -y @modelcontextprotocol/inspector uv run python -m rag_docs_api.mcp_server.server
```
*(En Windows se arranca con `python -m` para usar `SelectorEventLoop` con `psycopg` async.)*

Ejemplo para conectarlo a un cliente MCP (`mcp_config.json`, sin claves en el JSON):
```json
{
  "mcpServers": {
    "rag-docs": {
      "command": "uv",
      "args": [
        "--directory",
        "C:\\ruta\\a\\rag-docs-api",
        "run",
        "python",
        "-m",
        "rag_docs_api.mcp_server.server"
      ]
    }
  }
}
```

## Pruebas y linter

```cmd
uv run pytest
uv run ruff check src\ tests\
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Verifica estado de la API y conexión con PostgreSQL (`503` si falla) |
| `POST` | `/documents` | Sube un `.pdf`, `.txt` o `.md`, valida duplicados (SHA-256) y límites, genera chunks/embeddings y los guarda en `pgvector` |
| `GET` | `/documents` | Lista los documentos cargados (con `LIMIT` defensivo) |
| `DELETE` | `/documents/{document_id}` | Elimina un documento y sus chunks en cascada (`204`) |
| `POST` | `/ask` | Búsqueda híbrida (`HNSW` + `tsvector` + RRF) y respuesta con *grounding*, citas reales y métricas de costo/tokens |

## Nota
Proyecto de práctica enfocado en fundamentos de RAG con `PostgreSQL + pgvector` y exposición por **MCP** en Python. La primera vez que subes un archivo o buscas descarga `Qwen/Qwen3-Embedding-0.6B` (~1.2 GB) a la caché local de Hugging Face.
