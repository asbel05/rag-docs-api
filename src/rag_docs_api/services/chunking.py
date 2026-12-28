import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from rag_docs_api.exceptions import (
    ArchivoDemasiadoGrandeError,
    ArchivoNoSoportadoError,
    DocumentoDemasiadoLargoError,
    DocumentoVacioError,
)

EXTENSIONES_PERMITIDAS = {".pdf", ".txt", ".md"}
MAX_FILENAME_LENGTH = 150
PDF_MAGIC_HEADER = b"%PDF-"
_encoding = tiktoken.get_encoding("o200k_harmony")


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    content: str
    token_count: int


def calcular_hash_sha256(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


def sanitizar_filename(filename: str) -> str:
    nombre_base = Path(filename.replace("\\", "/")).name
    caracteres_limpios: list[str] = []
    for ch in nombre_base:
        codigo = ord(ch)
        if codigo >= 32 and codigo != 127:
            caracteres_limpios.append(ch)

    limpio = "".join(caracteres_limpios).strip()
    if len(limpio) <= MAX_FILENAME_LENGTH:
        return limpio

    ruta = Path(limpio)
    extension = ruta.suffix
    max_stem = MAX_FILENAME_LENGTH - len(extension)
    if max_stem > 0:
        return f"{ruta.stem[:max_stem]}{extension}"
    return limpio[:MAX_FILENAME_LENGTH]


def validar_archivo(filename: str, size_bytes: int, max_file_size_mb: int) -> str:
    nombre_limpio = sanitizar_filename(filename)
    extension = Path(nombre_limpio).suffix.lower()
    if extension not in EXTENSIONES_PERMITIDAS:
        raise ArchivoNoSoportadoError(
            detalle_interno=f"Extensión: {extension}")

    max_bytes = max_file_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise ArchivoDemasiadoGrandeError(
            detalle_interno=f"Tamaño: {size_bytes} bytes (máx {max_bytes})"
        )

    return extension


def extraer_texto(
    filename: str,
    contenido: bytes,
    max_pdf_pages: int = 100,
) -> str:
    extension = Path(sanitizar_filename(filename)).suffix.lower()
    if extension == ".pdf":
        if not contenido.lstrip().startswith(PDF_MAGIC_HEADER):
            raise DocumentoVacioError(
                detalle_interno=f"Cabecera PDF inválida en {filename}",
                mensaje_cliente="No se pudo leer el archivo PDF.",
            )
        try:
            reader = PdfReader(io.BytesIO(contenido))
            if len(reader.pages) > max_pdf_pages:
                raise DocumentoDemasiadoLargoError(
                    detalle_interno=(
                        f"PDF {filename} tiene {len(reader.pages)} páginas "
                        f"(máx {max_pdf_pages})"
                    )
                )
            paginas = []
            for page in reader.pages:
                texto_pagina = page.extract_text() or ""
                if texto_pagina.strip():
                    paginas.append(texto_pagina.strip())
            texto = "\n\n".join(paginas)
        except DocumentoDemasiadoLargoError:
            raise
        except (PdfReadError, ValueError) as exc:
            raise DocumentoVacioError(
                detalle_interno=f"PDF inválido {filename}: {exc}",
                mensaje_cliente="No se pudo leer el archivo PDF.",
            ) from exc
    else:
        texto = contenido.decode("utf-8-sig", errors="replace")

    texto_limpio = texto.replace("\x00", "").strip()
    if not texto_limpio:
        raise DocumentoVacioError(detalle_interno=f"Sin texto en {filename}")

    return texto_limpio


def dividir_en_chunks(
    texto: str,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    max_chunks: int | None = None,
) -> list[ChunkData]:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens debe ser mayor a 0")
    if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError(
            "chunk_overlap_tokens debe estar entre 0 y chunk_size - 1")

    tokens = _encoding.encode(texto, disallowed_special=())
    if not tokens:
        raise DocumentoVacioError(detalle_interno="Texto sin tokens")

    chunks: list[ChunkData] = []
    paso = chunk_size_tokens - chunk_overlap_tokens
    indice = 0

    for inicio in range(0, len(tokens), paso):
        ventana = tokens[inicio: inicio + chunk_size_tokens]
        if not ventana:
            break
        contenido_chunk = _encoding.decode(ventana).strip()
        if contenido_chunk:
            if max_chunks is not None and len(chunks) >= max_chunks:
                raise DocumentoDemasiadoLargoError(
                    detalle_interno=(
                        f"El documento excede el límite de {max_chunks} chunks"
                    )
                )
            chunks.append(
                ChunkData(
                    chunk_index=indice,
                    content=contenido_chunk,
                    token_count=len(ventana),
                )
            )
            indice += 1
        if inicio + chunk_size_tokens >= len(tokens):
            break

    if not chunks:
        raise DocumentoVacioError(detalle_interno="No se generaron chunks")

    return chunks
