from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    database_url: str
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dimension: int = 1024
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    max_file_size_mb: int = 10
    max_pdf_pages: int = 100
    max_chunks_per_document: int = 200
    max_documents_list: int = 100


settings = Settings()
