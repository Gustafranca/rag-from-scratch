# O G do RAG: Generation (o LLM responde)

## Objetivo

RAG = **R**etrieval + **A**ugmented + **G**eneration.

- **R** (feito, `r_do_rag.md`): pergunta → os k trechos mais parecidos da política.
- **A** (feito, `a_do_rag.md`): pergunta + trechos → prompt `{"system", "messages"}`.
- **G** (esta etapa): enviar o prompt para um LLM e devolver a **resposta escrita**, com as citações [1], [2].

Arquivo: `src/rag_from_scratch/generate.py`
Testes: `tests/test_generate.py` (14 testes; o de integração chama o Ollama de verdade e é pulado se ele estiver parado. Para pular sempre: `uv run pytest -m "not slow"`)

---

## Qual LLM: local e de graça, com o Ollama

**Escolha:** rodar o modelo **na sua máquina** com o [Ollama](https://ollama.com). Não tem custo por pergunta, não precisa de conta nem de chave, e o texto não sai do computador.

**Sua máquina hoje:**

| Item | Situação |
|---|---|
| Ollama | instalado (0.40.14) e rodando em `http://localhost:11434` |
| Modelo baixado | `gemma3:4b` (3,9 bilhões de parâmetros, 3,4 GB, contexto de até 131 mil tokens) |
| Hardware | 15 GB de RAM, 12 núcleos, sem GPU NVIDIA: o modelo roda na CPU |

**Teste real** com o prompt do A para "quanto tempo guardam meus dados" (5 trechos):

| Medida | Valor |
|---|---|
| Tokens do prompt (`prompt_eval_count`) | 1.342 |
| Tokens da resposta (`eval_count`) | 33 |
| Tempo total | 45 s (inclui carregar o modelo na memória; as perguntas seguintes são mais rápidas) |
| Resposta | "Mantemos as informações pelo tempo necessário para oferecer nossos Produtos, cumprir as obrigações legais ou proteger nossos interesses ou os de outras pessoas. [1]" |

Ou seja: o modelo respondeu com base no trecho e citou a fonte no formato pedido.

**Por que o `gemma3:4b`:** já está baixado, cabe na sua RAM e é multilíngue, então responde bem em português. Outras opções no Ollama (veja os nomes atuais em `ollama.com/library`):

| Modelo | Tamanho | Quando usar |
|---|---|---|
| `gemma3:4b` | ~3,4 GB | padrão aqui: bom equilíbrio para CPU |
| um modelo de ~1B | ~1 GB | se ficar lento demais; responde pior |
| um modelo de 7B a 8B (Llama, Qwen) | ~5 GB | respostas melhores, mas bem mais lento sem GPU e aperta a RAM |

Para baixar outro: `ollama pull <nome>`. Para ver os instalados: `ollama list`.

**Alternativas gratuitas na nuvem** (não recomendadas agora): Groq, Gemini e OpenRouter têm planos gratuitos com modelos como Llama. São mais rápidos que a CPU, mas exigem conta e chave de API, têm limite de requisições e o texto sai da sua máquina. Se um dia quiser trocar, só o G4 muda.

---

## Como o Ollama recebe uma conversa

A API do Ollama é HTTP simples:

```
POST http://localhost:11434/api/chat
{
  "model": "gemma3:4b",
  "messages": [
    {"role": "system", "content": "...regras..."},
    {"role": "user",   "content": "<documentos>...</documentos>\n\nPergunta: ..."}
  ],
  "stream": false,
  "options": {"temperature": 0.2, "num_ctx": 8192}
}
```

Resposta (só os campos que importam):

```
{
  "message": {"role": "assistant", "content": "...a resposta..."},
  "done": true,
  "prompt_eval_count": 1342,
  "eval_count": 33
}
```

**Diferença em relação ao formato do A:** o A devolve o `system` **separado** das `messages` (é o formato da API do Claude). No Ollama, o system vai **dentro** da lista, como a primeira mensagem, com `role: "system"`. Cada provedor tem seu formato; o G1 faz essa conversão.

---

## G0: preparar o ambiente

1. Conferir que o servidor responde: `curl localhost:11434/api/version`. Se não responder, rode `ollama serve` num terminal, ou abra o app do Ollama.
2. Conferir que o modelo está baixado: `ollama list` deve mostrar `gemma3:4b`.
3. Adicionar uma biblioteca HTTP ao projeto: `uv add requests`.
   - Também daria com a biblioteca padrão (`urllib.request`, que foi o usado no teste acima), sem dependência nova, mas o `requests` deixa o código e o tratamento de erros mais simples.

---

## G1: `to_ollama_messages(prompt) -> list[dict]`

**Para que serve:** converter a saída do A (`{"system": ..., "messages": [...]}`) no formato do Ollama.

**Algoritmo:**
1. Criar a mensagem `{"role": "system", "content": prompt["system"]}`.
2. Devolver `[mensagem_system] + prompt["messages"]`.

**Exemplo:**

```python
to_ollama_messages({"system": "regras", "messages": [{"role": "user", "content": "oi"}]})
# [{"role": "system", "content": "regras"}, {"role": "user", "content": "oi"}]
```

**Cuidado:** não modifique a lista `prompt["messages"]` original (por exemplo, com `insert(0, ...)`): crie uma lista nova.

---

## G2: `generate(prompt, model="gemma3:4b", url=OLLAMA_URL, timeout=600) -> str`

**Para que serve:** fazer a chamada HTTP e devolver só o texto da resposta.

**Algoritmo:**
1. Montar o corpo:
   - `model`: o nome do modelo;
   - `messages`: `to_ollama_messages(prompt)` (G1);
   - `stream`: `False` (a resposta vem inteira, de uma vez);
   - `options`: `{"temperature": 0.2, "num_ctx": 8192}`.
2. `requests.post(f"{url}/api/chat", json=corpo, timeout=timeout)`.
3. `resposta.raise_for_status()`, para transformar erro HTTP em exceção.
4. Devolver `resposta.json()["message"]["content"]`, sem espaços nas pontas (`.strip()`).

**Por que essas opções:**

| Opção | Valor | Por quê |
|---|---|---|
| `stream` | `False` | mais simples: um JSON só. Com `True` vem uma linha JSON por pedaço do texto (fica para o extra de streaming) |
| `temperature` | `0.2` | baixa = respostas mais previsíveis e presas ao texto. Para RAG, criatividade atrapalha |
| `num_ctx` | `8192` | tamanho da "janela" em tokens. O prompt do A tem até ~1.200 palavras (~2.000 tokens em português). Se a janela for menor que o prompt, o Ollama **corta o começo sem avisar**, e o modelo perde o system prompt ou os trechos. Definir explicitamente evita depender do padrão da versão instalada |
| `timeout` | `600` s | na CPU, a primeira chamada carrega o modelo e pode passar de 1 minuto |

**Constante sugerida:** `OLLAMA_URL = "http://localhost:11434"` e `MODELO = "gemma3:4b"` no topo do arquivo, como o `INDEX_PATH` do augment.

---

## G3: erros que vão acontecer

| Situação | Como aparece | O que fazer |
|---|---|---|
| Ollama não está rodando | `requests.ConnectionError` | mensagem clara: "Ollama não está rodando. Rode `ollama serve`." |
| Modelo não baixado | HTTP 404, com `"error": "model ... not found"` no JSON | mensagem clara: "Rode `ollama pull gemma3:4b`." |
| Demorou demais | `requests.Timeout` | aumentar o `timeout` ou usar um modelo menor |

**Onde tratar:** no `__main__` (ou numa função acima do `generate`), não dentro do `generate`. O `generate` deixa a exceção subir; quem chama decide se mostra a mensagem e continua o loop. Assim os testes conseguem verificar que o erro acontece.

---

## G4: `answer(pergunta, retriever, k=5, model=MODELO) -> str`

**Para que serve:** juntar R + A + G numa função só. É o RAG completo.

**Algoritmo:**
1. `resultados = retriever.retrieve(pergunta, k=k)` (R).
2. `prompt = build_messages(pergunta, resultados)` (A).
3. Se `prompt is None`: devolver `SEM_CONTEXTO`, **sem chamar o LLM** (regra do A5).
4. Senão: devolver `generate(prompt, model=model)` (G).

**Por que o retriever entra como parâmetro:** carregar o índice demora; carregando uma vez no `__main__` e passando para o `answer`, cada pergunta só faz a busca. E nos testes dá para passar um retriever falso.

---

## G5: `__main__` para conversar com a política

```
carrega o Retriever de data/index (ou avisa para rodar o retrieval.py)
loop:
    pergunta = input("Pergunta (enter para sair): ")
    tenta:
        resposta = answer(pergunta, retriever)
        imprime a resposta
        imprime quais trechos foram usados (os [n] da resposta) e o começo de cada um
    se ConnectionError: imprime o aviso do G3 e continua
```

**Mostrar as fontes:** a resposta cita [1], [2]. Para conferir, imprima o começo dos trechos citados. O número `n` corresponde ao n-ésimo trecho que o `select_context` escolheu. Para isso, o `__main__` precisa ter os trechos em mãos: faça o retrieve e o `select_context` ali, ou faça o `answer` devolver também os trechos (por exemplo, uma tupla `(resposta, trechos)`).

**Rodar:** `uv run python src/rag_from_scratch/generate.py`, da raiz do projeto.

---

## G6: testes sem depender do modelo

O LLM é lento e não determinístico (a mesma pergunta pode gerar textos diferentes). Por isso, os testes **não chamam o Ollama de verdade**: eles trocam o `requests.post` por uma função falsa (com o `monkeypatch` do pytest), que devolve uma resposta fixa e guarda o que recebeu.

**O que verificar:**

| Função | Verificação |
|---|---|
| `to_ollama_messages` | system vira a 1ª mensagem; as demais vêm na ordem; a lista original não é alterada |
| `generate` | chama `{url}/api/chat`; corpo com `model`, `messages`, `stream: False` e `num_ctx`; devolve `message.content` sem espaços nas pontas; erro HTTP vira exceção |
| `answer` | sem trechos relevantes, devolve `SEM_CONTEXTO` e **não** chama o `requests.post`; com trechos, devolve o texto do LLM |
| integração (opcional) | uma chamada real ao Ollama, **pulada** se o servidor não responder; só confere que voltou um texto não vazio |

---

## Como avaliar se as respostas são boas

Os testes garantem que o código funciona, não que a resposta é boa. Para isso, faça uma lista fixa de perguntas e anote, para cada uma:

| Pergunta | Está na política? | Respondeu certo? | Citou o trecho certo? | Inventou algo? |
|---|---|---|---|---|
| "quanto tempo guardam meus dados" | sim | | | |
| "quais informações vocês coletam" | sim | | | |
| "vocês vendem meus dados" | depende do texto | | | |
| "qual a capital da França" | não | deve dizer que não encontrou | | |

A última é importante: testa se o modelo obedece ao "responda só com base nos trechos". Repita a lista sempre que mudar algo (modelo, `min_score`, system prompt, chunking) e compare.

**O que esperar do `gemma3:4b`:** modelos pequenos seguem bem instruções simples, mas às vezes esquecem de citar, misturam conhecimento próprio ou erram detalhes. E o R ainda é TF-IDF: se o trecho certo não vier no retrieve, nenhum LLM acerta. Quando uma resposta sair errada, olhe primeiro o prompt (rode o `augment.py`): o problema pode ser do R, não do G.

---

## Extras (depois do básico)

- **Streaming:** com `"stream": True`, o Ollama manda a resposta aos pedaços (uma linha JSON por pedaço). Imprimindo cada pedaço assim que chega, o texto aparece aos poucos, em vez de 30 s de tela parada.
- **Mostrar o custo em tokens:** imprimir `prompt_eval_count` e `eval_count` de cada resposta.
- **Validar as citações:** conferir que todo `[n]` da resposta existe (n entre 1 e o número de trechos).
- **Trocar de modelo pela linha de comando:** por exemplo, `MODELO` lido de uma variável de ambiente.
- **Embeddings neurais no R:** o Ollama também gera embeddings (`/api/embed`) com modelos próprios para isso. É o caminho natural para melhorar o R sem custo.
