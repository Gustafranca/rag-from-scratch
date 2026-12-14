# Contratos do Retriever. Rode: uv run pytest
import numpy as np
import pytest

from rag_from_scratch.indexing import Indexer

ret = pytest.importorskip("rag_from_scratch.retrieval")

CORPUS = ["o gato subiu no telhado", "o cachorro latiu", "o gato dormiu"]


def _retriever():
    if not hasattr(ret, "Retriever"):
        pytest.skip("Retriever ainda não implementado")
    indexer = Indexer().fit(CORPUS)
    return ret.Retriever(indexer).index(CORPUS)


def test_matriz_de_documentos():
    r = _retriever()
    assert isinstance(r.doc_vectors, np.ndarray)
    assert r.doc_vectors.shape == (3, 8)  # (N documentos, V palavras)


def test_formato_do_resultado():
    res = _retriever().retrieve("o gato", k=2)
    assert isinstance(res, list) and len(res) == 2
    doc, score = res[0]
    assert isinstance(doc, str) and isinstance(score, float)


def test_ordem_e_valores():
    res = _retriever().retrieve("o gato", k=3)
    assert [d for d, _ in res] == ["o gato dormiu", "o gato subiu no telhado", "o cachorro latiu"]
    assert np.allclose([s for _, s in res], [0.6936, 0.4859, 0.2364], atol=1e-3)


def test_scores_decrescentes():
    scores = [s for _, s in _retriever().retrieve("gato telhado", k=3)]
    assert scores == sorted(scores, reverse=True)


def test_k_maior_que_n():
    assert len(_retriever().retrieve("o gato", k=10)) == 3


def test_pergunta_sem_palavras_conhecidas_retorna_vazio():
    assert _retriever().retrieve("xyz abc", k=3) == []


def test_documentos_com_score_zero_ficam_de_fora():
    docs = [d for d, _ in _retriever().retrieve("telhado", k=3)]
    assert docs == ["o gato subiu no telhado"]
