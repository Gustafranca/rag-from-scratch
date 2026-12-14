# Contratos que sua implementação deve cumprir. Rode: uv run pytest
import numpy as np
import pytest

idx = pytest.importorskip("rag_from_scratch.indexing")

CORPUS = ["o gato subiu no telhado", "o cachorro latiu", "o gato dormiu"]


def _index():
    if not hasattr(idx, "Indexer"):
        pytest.skip("Indexer ainda não implementado")
    return idx.Indexer().fit(CORPUS)


def test_shape_e_dtype():
    v = _index().embed("o gato dormiu")
    assert isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype == np.float32


def test_norma_l2_igual_a_1():
    v = _index().embed("gato no telhado")
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)


def test_mensagem_sem_palavras_conhecidas_vira_zeros():
    v = _index().embed("xyz abc")
    assert np.allclose(v, 0)


def test_similaridade_faz_sentido():
    ix = _index()
    q = ix.embed("gato")
    assert q @ ix.embed("o gato dormiu") > q @ ix.embed("o cachorro latiu")


def test_palavra_comum_pesa_menos():
    ix = _index()
    v = ix.embed("o gato")
    assert v[ix.vocab["o"]] < v[ix.vocab["gato"]]
