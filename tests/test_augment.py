# Contratos do augment. Rode: uv run pytest
import pytest

aug = pytest.importorskip("rag_from_scratch.augment")


def _get(nome):
    if not hasattr(aug, nome):
        pytest.skip(f"{nome} ainda não implementado")
    return getattr(aug, nome)


def _texto(prefixo, n):
    """Trecho com n palavras distintas."""
    return " ".join(f"{prefixo}{i}" for i in range(n))


RESULTADOS = [
    (_texto("a", 200), 0.47),
    (_texto("b", 200), 0.12),
    (_texto("c", 200), 0.03),
]


# ---------- A1: select_context ----------

def test_select_descarta_score_baixo():
    sel = _get("select_context")(RESULTADOS, min_score=0.05, max_palavras=10_000)
    assert [s for _, s in sel] == [0.47, 0.12]


def test_select_respeita_max_palavras():
    sel = _get("select_context")(RESULTADOS, min_score=0.0, max_palavras=300)
    assert [s for _, s in sel] == [0.47]
    assert sum(len(t.split()) for t, _ in sel) <= 300


def test_select_mantem_ordem():
    sel = _get("select_context")(RESULTADOS, min_score=0.0, max_palavras=10_000)
    assert sel == RESULTADOS


def test_select_lista_vazia():
    assert _get("select_context")([], min_score=0.05, max_palavras=1200) == []


# ---------- A2: format_context ----------

def test_format_estrutura_e_numeracao():
    out = _get("format_context")([("o gato subiu", 0.9), ("o cachorro latiu", 0.4)])
    assert out.startswith("<documentos>") and out.rstrip().endswith("</documentos>")
    assert '<trecho id="1">' in out and '<trecho id="2">' in out
    assert out.index("o gato subiu") < out.index('<trecho id="2">') < out.index("o cachorro latiu")
    assert out.count("</trecho>") == 2


def test_format_nao_inclui_score():
    out = _get("format_context")([("o gato subiu", 0.9137)])
    assert "0.9137" not in out


def test_format_lista_vazia():
    assert _get("format_context")([]) == ""


# ---------- A3: SYSTEM_PROMPT ----------

def test_system_prompt_e_texto_fixo():
    sp = _get("SYSTEM_PROMPT")
    assert isinstance(sp, str) and sp.strip()
    assert "<trecho" not in sp


# ---------- A4 / A5: build_messages ----------

def test_build_formato():
    prompt = _get("build_messages")("o que o gato fez?", [("o gato subiu no telhado", 0.6)])
    assert set(prompt) == {"system", "messages"}
    assert prompt["system"] == _get("SYSTEM_PROMPT")
    assert len(prompt["messages"]) == 1
    msg = prompt["messages"][0]
    assert msg["role"] == "user" and isinstance(msg["content"], str)


def test_build_documentos_antes_da_pergunta():
    pergunta = "o que o gato fez?"
    content = _get("build_messages")(pergunta, [("o gato subiu no telhado", 0.6)])["messages"][0]["content"]
    assert "o gato subiu no telhado" in content and pergunta in content
    assert content.index("</documentos>") < content.index(pergunta)


def test_build_pergunta_fora_do_system():
    pergunta = "pergunta bem especifica xyz"
    prompt = _get("build_messages")(pergunta, [("o gato subiu no telhado", 0.6)])
    assert pergunta not in prompt["system"]


def test_build_sem_resultados_retorna_none():
    assert _get("build_messages")("qualquer coisa", []) is None


def test_build_so_scores_baixos_retorna_none():
    assert _get("build_messages")("qualquer coisa", [("texto irrelevante", 0.001)]) is None
