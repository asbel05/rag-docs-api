import pytest

from rag_docs_api.exceptions import (
    ArchivoDemasiadoGrandeError,
    ArchivoNoSoportadoError,
    DocumentoDemasiadoLargoError,
    DocumentoVacioError,
)
from rag_docs_api.services import chunking
from rag_docs_api.services.chunking import (
    MAX_FILENAME_LENGTH,
    calcular_hash_sha256,
    dividir_en_chunks,
    extraer_texto,
    sanitizar_filename,
    validar_archivo,
)


def test_calcular_hash_sha256_es_deterministico():
    h1 = calcular_hash_sha256(b"documento de prueba")
    h2 = calcular_hash_sha256(b"documento de prueba")
    h3 = calcular_hash_sha256(b"documento distinto")

    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


@pytest.mark.parametrize("filename,esperado", [
    ("apuntes.pdf", ".pdf"),
    ("MANUAL.PDF", ".pdf"),
    ("notas.txt", ".txt"),
    ("guia.md", ".md"),
])
def test_validar_archivo_acepta_extensiones_permitidas(filename: str, esperado: str):
    assert validar_archivo(filename, 1024, max_file_size_mb=10) == esperado


@pytest.mark.parametrize("filename", ["virus.exe", "foto.png", "sin_extension"])
def test_validar_archivo_rechaza_extension_no_soportada(filename: str):
    with pytest.raises(ArchivoNoSoportadoError) as exc_info:
        validar_archivo(filename, 100, max_file_size_mb=10)

    assert exc_info.value.status_code == 415


def test_validar_archivo_rechaza_tamano_excedido():
    max_mb = 2
    tamano_excedido = max_mb * 1024 * 1024 + 1

    with pytest.raises(ArchivoDemasiadoGrandeError) as exc_info:
        validar_archivo("grande.pdf", tamano_excedido, max_file_size_mb=max_mb)

    assert exc_info.value.status_code == 413


def test_sanitizar_filename_elimina_rutas_control_y_recorta():
    assert sanitizar_filename("../../etc/secreto\r\n.pdf") == "secreto.pdf"
    assert sanitizar_filename(
        "..\\..\\carpeta\\manual\x00.txt") == "manual.txt"

    nombre_largo = ("a" * 250) + ".pdf"
    recortado = sanitizar_filename(nombre_largo)
    assert len(recortado) <= MAX_FILENAME_LENGTH
    assert recortado.endswith(".pdf")


def test_extraer_texto_txt_quita_bom_utf8():
    contenido = b"\xef\xbb\xbfHola mundo desde TXT"
    assert extraer_texto("notas.txt", contenido) == "Hola mundo desde TXT"


def test_extraer_texto_elimina_bytes_nulos():
    contenido = b"Hola\x00 mundo\x00 seguro"
    assert extraer_texto("notas.txt", contenido) == "Hola mundo seguro"


def test_extraer_texto_vacio_lanza_error():
    with pytest.raises(DocumentoVacioError) as exc_info:
        extraer_texto("vacio.txt", b"   \n\t  ")

    assert exc_info.value.status_code == 400


def test_extraer_texto_pdf_corrupto_lanza_error_controlado():
    with pytest.raises(DocumentoVacioError) as exc_info:
        extraer_texto("roto.pdf", b"esto no es un pdf valido")

    assert exc_info.value.status_code == 400


def test_extraer_texto_pdf_rechaza_si_supera_limite_de_paginas(monkeypatch):
    class FakeReader:
        def __init__(self, _stream):
            self.pages = [object(), object(), object()]

    monkeypatch.setattr(chunking, "PdfReader", FakeReader)

    with pytest.raises(DocumentoDemasiadoLargoError) as exc_info:
        extraer_texto("largo.pdf", b"%PDF-1.7 contenido", max_pdf_pages=2)

    assert exc_info.value.status_code == 413


def test_dividir_en_chunks_texto_corto_crea_un_chunk():
    chunks = dividir_en_chunks(
        "PostgreSQL con pgvector permite búsqueda vectorial.",
        chunk_size_tokens=100,
        chunk_overlap_tokens=10,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].token_count > 0
    assert "pgvector" in chunks[0].content


def test_dividir_en_chunks_acepta_tokens_especiales_literales():
    chunks = dividir_en_chunks(
        "Texto técnico con <|endoftext|> y <|endofprompt|> literales.",
        chunk_size_tokens=50,
        chunk_overlap_tokens=10,
    )

    assert len(chunks) == 1
    assert "<|endoftext|>" in chunks[0].content


def test_dividir_en_chunks_genera_overlap_y_indices_consecutivos():
    palabras = [f"palabra{i}" for i in range(120)]
    texto = " ".join(palabras)

    chunks = dividir_en_chunks(
        texto,
        chunk_size_tokens=60,
        chunk_overlap_tokens=15,
    )

    assert len(chunks) >= 3
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i
        assert 0 < chunk.token_count <= 60

    final_primero = chunks[0].content.split()[-3:]
    for palabra in final_primero:
        assert palabra in chunks[1].content


def test_dividir_en_chunks_rechaza_si_supera_max_chunks():
    palabras = [f"palabra{i}" for i in range(120)]
    texto = " ".join(palabras)

    with pytest.raises(DocumentoDemasiadoLargoError) as exc_info:
        dividir_en_chunks(
            texto,
            chunk_size_tokens=30,
            chunk_overlap_tokens=5,
            max_chunks=2,
        )

    assert exc_info.value.status_code == 413


@pytest.mark.parametrize("size,overlap", [
    (0, 0),
    (-10, 0),
    (50, -1),
    (50, 50),
    (50, 60),
])
def test_dividir_en_chunks_rechaza_parametros_invalidos(size: int, overlap: int):
    with pytest.raises(ValueError):
        dividir_en_chunks("Texto válido de prueba", size, overlap)
