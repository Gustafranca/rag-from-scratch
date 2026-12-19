# Contratos do generate. Rode: uv run pytest
# Os testes não chamam o Ollama de verdade: o requests.post é trocado por um falso.
# Só o último (integração) usa o Ollama, e é pulado se o servidor não responder.
import pytest
import requests

gen = pytest.importorskip("rag_from_scratch.generate")

PROMPT = {
    "system": "regras fixas",
    "messages": [{"role": "user", "content": "<documentos>...</documentos>\n\nPergunta: oi"}],
}


def _get(nome):
    if not hasattr(gen, nome):
        pytest.skip(f"{nome} ainda não implementado")
    return getattr(gen, nome)


class RespostaFalsa:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self.payload


@pytest.fixture
def post_falso(monkeypatch):
    """Troca requests.post e guarda as chamadas recebidas."""
    chamadas = []

    def fake_post(url, json=None, timeout=None, **kwargs):
        chamadas.append({"url": url, "json": json, "timeout": timeout})
        return RespostaFalsa({"message": {"role": "assistant", "content": "  resposta [1]  "}, "done": True})

    monkeypatch.setattr(requests, "post", fake_post)
    return chamadas


class RetrieverFalso:
    def __init__(self, resultados):
        self.resultados = resultados

    def retrieve(self, query, k):
        return self.resultados[:k]


# ---------- G1: to_ollama_messages ----------

def test_system_vira_primeira_mensagem():
    msgs = _get("to_ollama_messages")(PROMPT)
    assert msgs[0] == {"role": "system", "content": "regras fixas"}
    assert msgs[1:] == PROMPT["messages"]


def test_nao_altera_o_prompt_original():
    prompt = {"system": "s", "messages": [{"role": "user", "content": "u"}]}
    _get("to_ollama_messages")(prompt)
    assert prompt == {"system": "s", "messages": [{"role": "user", "content": "u"}]}


# ---------- G2: generate ----------

def test_generate_chama_api_chat(post_falso):
    _get("generate")(PROMPT, model="modelo-x", url="http://host:1234")
    assert len(post_falso) == 1
    assert post_falso[0]["url"] == "http://host:1234/api/chat"


def test_generate_corpo_da_requisicao(post_falso):
    _get("generate")(PROMPT, model="modelo-x")
    corpo = post_falso[0]["json"]
    assert corpo["model"] == "modelo-x"
    assert corpo["stream"] is False
    assert corpo["messages"][0]["role"] == "system"
    assert corpo["options"]["num_ctx"] >= 4096


def test_generate_passa_timeout(post_falso):
    _get("generate")(PROMPT, timeout=123)
    assert post_falso[0]["timeout"] == 123


def test_generate_devolve_texto_sem_espacos(post_falso):
    assert _get("generate")(PROMPT) == "resposta [1]"


def test_generate_padroes():
    assert gen.OLLAMA_URL == "http://localhost:11434"
    assert isinstance(gen.MODELO, str) and gen.MODELO


def test_generate_erro_http_vira_excecao(monkeypatch):
    generate = _get("generate")
    monkeypatch.setattr(requests, "post", lambda *a, **k: RespostaFalsa({"error": "model not found"}, 404))
    with pytest.raises(requests.HTTPError):
        generate(PROMPT)


def test_generate_ollama_fora_do_ar(monkeypatch):
    generate = _get("generate")

    def recusa(*a, **k):
        raise requests.ConnectionError("conexão recusada")

    monkeypatch.setattr(requests, "post", recusa)
    with pytest.raises(requests.ConnectionError):
        generate(PROMPT)


# ---------- G4: answer ----------

def test_answer_sem_contexto_nao_chama_llm(post_falso):
    resposta = _get("answer")("xyz abc", RetrieverFalso([]))
    assert resposta == gen.SEM_CONTEXTO
    assert post_falso == []


def test_answer_score_baixo_nao_chama_llm(post_falso):
    resposta = _get("answer")("pergunta", RetrieverFalso([("texto irrelevante", 0.001)]))
    assert resposta == gen.SEM_CONTEXTO
    assert post_falso == []


def test_answer_com_contexto_devolve_resposta_do_llm(post_falso):
    retriever = RetrieverFalso([("o gato subiu no telhado", 0.6)])
    assert _get("answer")("o que o gato fez?", retriever) == "resposta [1]"
    assert len(post_falso) == 1
    content = post_falso[0]["json"]["messages"][-1]["content"]
    assert "o gato subiu no telhado" in content and "o que o gato fez?" in content


def test_answer_repassa_o_modelo(post_falso):
    _get("answer")("pergunta", RetrieverFalso([("o gato subiu no telhado", 0.6)]), model="outro")
    assert post_falso[0]["json"]["model"] == "outro"


# ---------- integração (Ollama de verdade) ----------

def _ollama_no_ar():
    try:
        return requests.get(f"{gen.OLLAMA_URL}/api/version", timeout=2).ok
    except requests.RequestException:
        return False


@pytest.mark.slow
def test_integracao_ollama_responde():
    generate = _get("generate")
    if not _ollama_no_ar():
        pytest.skip("Ollama não está rodando")
    prompt = {
        "system": "Responda em uma palavra.",
        "messages": [{"role": "user", "content": "Qual a cor do céu num dia limpo?"}],
    }
    resposta = generate(prompt)
    assert isinstance(resposta, str) and resposta.strip()
