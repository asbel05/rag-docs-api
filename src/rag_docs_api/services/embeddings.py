from sentence_transformers import SentenceTransformer

from rag_docs_api.config import settings

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed_documents(textos: list[str]) -> list[list[float]]:
    if not textos:
        return []
    model = get_embedding_model()
    vectores = model.encode(
        textos,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectores.tolist()


def embed_query(pregunta: str) -> list[float]:
    model = get_embedding_model()
    vector = model.encode(
        pregunta,
        prompt_name="query",
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
