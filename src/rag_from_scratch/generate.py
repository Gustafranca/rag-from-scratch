"""Generate: prompt do augment -> resposta do LLM (Ollama, local e gratuito).

Passos (ver docs/g_do_rag.md):
  G1. to_ollama_messages(prompt) -> list[dict]
        [{"role": "system", "content": prompt["system"]}] + prompt["messages"]
        - lista nova; não altera prompt["messages"]
  G2. generate(prompt, model=MODELO, url=OLLAMA_URL, timeout=600) -> str
        requests.post(f"{url}/api/chat", json={
            "model": model,
            "messages": to_ollama_messages(prompt),
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 8192},
        }, timeout=timeout)
        - raise_for_status(); devolve json()["message"]["content"].strip()
        - use `import requests` + `requests.post(...)`: os testes trocam o
          requests.post por uma função falsa
  G3. erros (ConnectionError, 404 modelo não baixado, Timeout):
        tratar no __main__, não dentro do generate
  G4. answer(pergunta, retriever, k=5, model=MODELO) -> str
        retrieve -> build_messages -> None? SEM_CONTEXTO (sem chamar o LLM)
                                   -> senão generate(prompt, model=model)
  G5. __main__: carrega o índice, loop de perguntas, imprime resposta + trechos citados

Uso:
  retriever = Retriever.load(INDEX_PATH)
  print(answer("quanto tempo guardam meus dados", retriever))
"""

import requests

from rag_from_scratch.augment import INDEX_PATH, SEM_CONTEXTO, build_messages
from rag_from_scratch.retrieval import Retriever

OLLAMA_URL = "http://localhost:11434"
MODELO = "gemma3:4b"


def to_ollama_messages(prompt: dict) -> list[dict]:
    """Converte o prompt do augment para a lista de mensagens do Ollama."""
    return [{"role": "system", "content": prompt["system"]}] + prompt["messages"]


def generate(
    prompt: dict, model: str = MODELO, url: str = OLLAMA_URL, timeout: int = 600
) -> str:
    response = requests.post(
        f"{url}/api/chat",
        json={
            "model": model,
            "messages": to_ollama_messages(prompt),
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 8192},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def answer(pergunta: str, retriever: Retriever, k: int = 5, model: str = MODELO) -> str:
    """Responde a pergunta usando o retriever e o modelo do Ollama."""
    resultados = retriever.retrieve(pergunta, k=k)
    prompt = build_messages(pergunta, resultados)
    if prompt is None:
        return SEM_CONTEXTO
    return generate(prompt, model=model)


if __name__ == "__main__":
    if not INDEX_PATH.exists():
        raise SystemExit(
            f"Índice não encontrado em {INDEX_PATH}. "
            "Rode antes: uv run python src/rag_from_scratch/retrieval.py"
        )
    retriever = Retriever.load(INDEX_PATH)
    print(f"Índice carregado de {INDEX_PATH} ({len(retriever.docs)} chunks)")

    while True:
        pergunta = input("\nPergunta (enter para sair): ").strip()
        if not pergunta:
            break

        try:
            resposta = answer(pergunta, retriever)
        except requests.ConnectionError:
            print("Ollama não está rodando. Rode `ollama serve`.")
            continue
        except requests.HTTPError:
            print(f"Erro do Ollama. O modelo foi baixado? Rode `ollama pull {MODELO}`.")
            continue

        print(f"\nResposta:\n{resposta}")
