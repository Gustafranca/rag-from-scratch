# Contratos do loader. Rode: uv run pytest
from pathlib import Path

import pytest

loader = pytest.importorskip("rag_from_scratch.loader")

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def _fn(nome):
    if not hasattr(loader, nome):
        pytest.skip(f"{nome} ainda não implementado")
    return getattr(loader, nome)


def _paragrafo(prefixo, n):
    """Parágrafo com n palavras distintas: a0 a1 a2 ..."""
    return " ".join(f"{prefixo}{i}" for i in range(n))


def _reconstroi(chunks, overlap):
    """Junta os chunks descontando a sobreposição."""
    palavras = chunks[0].split()
    for c in chunks[1:]:
        palavras += c.split()[overlap:]
    return palavras


# ---------- load_documents ----------

def test_load_documents_le_txt_em_ordem(tmp_path):
    load_documents = _fn("load_documents")
    (tmp_path / "b.txt").write_text("texto b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("texto á", encoding="utf-8")
    (tmp_path / "ignorar.pdf").write_bytes(b"%PDF")
    assert load_documents(tmp_path) == [("a.txt", "texto á"), ("b.txt", "texto b")]


def test_load_documents_pasta_vazia(tmp_path):
    assert _fn("load_documents")(tmp_path) == []


# ---------- chunk ----------

def test_chunk_texto_vazio():
    assert _fn("chunk")("") == []


def test_chunk_texto_curto_vira_um_chunk():
    chunk = _fn("chunk")
    assert chunk("o gato subiu\n\nno telhado", max_palavras=200, overlap=40) == ["o gato subiu no telhado"]


def test_chunk_respeita_limite_de_palavras():
    chunk = _fn("chunk")
    texto = "\n\n".join(_paragrafo(p, 50) for p in "abcdefgh")
    for c in chunk(texto, max_palavras=120, overlap=20):
        assert len(c.split()) <= 120


def test_chunk_nao_corta_paragrafo_que_cabe():
    chunk = _fn("chunk")
    texto = "\n\n".join(_paragrafo(p, 50) for p in "abcd")
    assert chunk(texto, max_palavras=120, overlap=0) == [
        _paragrafo("a", 50) + " " + _paragrafo("b", 50),
        _paragrafo("c", 50) + " " + _paragrafo("d", 50),
    ]


def test_chunk_overlap_repete_fim_do_anterior():
    chunk = _fn("chunk")
    texto = "\n\n".join(_paragrafo(p, 50) for p in "abcdefgh")
    chunks = chunk(texto, max_palavras=120, overlap=20)
    assert len(chunks) > 1
    for anterior, atual in zip(chunks, chunks[1:]):
        assert atual.split()[:20] == anterior.split()[-20:]


def test_chunk_nao_perde_nem_duplica_palavras():
    chunk = _fn("chunk")
    texto = "\n\n".join(_paragrafo(p, n) for p, n in zip("abcdef", [30, 80, 10, 150, 45, 60]))
    chunks = chunk(texto, max_palavras=100, overlap=15)
    assert _reconstroi(chunks, 15) == texto.split()


def test_chunk_paragrafo_gigante_e_quebrado_por_palavras():
    chunk = _fn("chunk")
    texto = _paragrafo("x", 500)
    chunks = chunk(texto, max_palavras=100, overlap=10)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert _reconstroi(chunks, 10) == texto.split()


def test_chunk_overlap_invalido():
    with pytest.raises(ValueError):
        _fn("chunk")("a b c", max_palavras=10, overlap=10)


# ---------- texto real ----------

def test_politica_da_meta_vira_chunks_validos():
    load_documents, chunk = _fn("load_documents"), _fn("chunk")
    docs = dict(load_documents(RAW))
    if "meta_politica_privacidade.txt" not in docs:
        pytest.skip("data/raw/meta_politica_privacidade.txt não encontrado")
    texto = docs["meta_politica_privacidade.txt"]
    chunks = chunk(texto, max_palavras=200, overlap=40)
    assert len(chunks) > 40  # ~8.900 palavras
    assert all(len(c.split()) <= 200 for c in chunks)
    assert _reconstroi(chunks, 40) == texto.split()
