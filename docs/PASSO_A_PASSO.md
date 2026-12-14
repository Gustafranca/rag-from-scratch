# RAG from scratch: indexação (mensagem → vetor)

## Objetivo

Construir uma função que recebe uma mensagem (`str`) e devolve um vetor numérico (`np.ndarray`) que representa o significado dela. Com isso dá para comparar a pergunta do usuário com os documentos e achar os mais parecidos. Essa é a parte "R" (Retrieval) do RAG.

O método usado aqui é o **TF-IDF**, implementado à mão com numpy:

- **TF (Term Frequency):** quanto uma palavra aparece **nesta** mensagem.
- **IDF (Inverse Document Frequency):** quão **rara** a palavra é no conjunto de documentos.
- **TF × IDF:** uma palavra pesa muito quando aparece bastante na mensagem e é rara nos documentos. Palavras como "o" e "de" aparecem em todo lugar e ficam com peso baixo.

Arquivo: `src/rag_from_scratch/indexing.py`
Testes: `tests/test_indexing.py`

---

## Ambiente

```bash
uv sync                         # instala numpy e pytest no .venv
source .venv/bin/activate       # ativa o .venv (ou use "uv run python ...")
uv run pytest                   # roda os testes
uv run python src/rag_from_scratch/indexing.py   # roda o arquivo
```

- O `python3` do sistema **não tem o numpy**. Rode sempre pelo `.venv`.
- VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `./.venv/bin/python`. Isso resolve o "import não resolvido".

---

## Corpus de exemplo (usado em todos os passos)

```python
corpus = ["o gato subiu no telhado", "o cachorro latiu", "o gato dormiu"]
```

`N = 3` documentos. Os números de exemplo abaixo foram calculados com este corpus e servem para conferir a sua implementação.

---

## Visão geral

O processo tem duas fases:

| Fase | Quando roda | Passos | O que guarda |
|---|---|---|---|
| **fit** (treino) | uma vez, sobre todos os documentos | 1, 2, 3, 4 | `vocab` e `idf` |
| **embed** (uso) | a cada mensagem nova | 1, 2, 5, 6, 7 | nada, só devolve o vetor |

O `vocab` e o `idf` são calculados **só no fit** e reutilizados em todo `embed`. A mensagem do usuário nunca altera o vocabulário.

---

## Passo 1: `normalize(text) -> str`

**Para que serve:** fazer com que "Gato", "gato," e "GATO!" virem a mesma palavra. Sem isso, cada variação vira uma dimensão diferente do vetor e a busca falha.

**O que fazer, em ordem:**
1. Passar para minúsculas com `text.lower()`.
2. Remover acentos:
   - `unicodedata.normalize("NFD", text)` separa a letra do acento: "é" vira "e" + "´".
   - Remova os caracteres em que `unicodedata.combining(c)` é verdadeiro (os acentos soltos).
3. Trocar pontuação por **espaço**, não por nada. Se você remover, "gato,cachorro" vira "gatocachorro"; trocando por espaço, vira "gato cachorro".

**Exemplo:** `"O Gato, subiu no TELHADO!"` → `"o gato  subiu no telhado "`

Espaços duplicados não são problema, porque o `split()` do passo 2 cuida disso.

**Cuidados:**
- O "ç" também é decomposto pelo NFD e vira "c". Se quiser manter o "ç", trate esse caso antes.
- Dica: em vez de vários `replace`, dá para percorrer o texto e trocar tudo que não for letra ou número (`c.isalnum()`) por espaço.

---

## Passo 2: `tokenize(text) -> list[str]`

**Para que serve:** quebrar o texto em palavras (tokens), que são as unidades que viram dimensões do vetor.

**O que fazer:** chamar `normalize(text).split()`. O `split()` sem argumento quebra em qualquer espaço, tab ou quebra de linha e ignora espaços repetidos.

**Exemplo:** `"O gato, subiu!"` → `["o", "gato", "subiu"]`

**Opcional, para depois:**
- **Stopwords:** remover palavras muito comuns ("o", "a", "de", "que"). O IDF já reduz o peso delas, então não é obrigatório.
- **Stemming:** reduzir "gatos" e "gata" a "gat". Isso aumenta os acertos, mas é mais complexo. Deixe para o final.

**Cuidado:** use **sempre a mesma** função `tokenize` no fit e no embed. Se tokenizar diferente, as palavras não batem com o vocab.

---

## Passo 3: `vocabulary(docs_tokens) -> dict[str, int]`

**Para que serve:** dar a cada palavra única do corpus uma **posição fixa** no vetor. Se `vocab["gato"] == 1`, então a posição 1 de todo vetor representa "gato".

**Entrada:** uma lista de documentos já tokenizados (`list[list[str]]`), uma lista de tokens por documento.

```python
docs_tokens = [tokenize(d) for d in corpus]
# [["o","gato","subiu","no","telhado"], ["o","cachorro","latiu"], ["o","gato","dormiu"]]
```

**Algoritmo:**
1. Começar com um dict vazio.
2. Para cada documento, e para cada token dentro dele:
   - se o token **ainda não está** no dict, atribuir `vocab[token] = len(vocab)`;
   - se já está, ignorar.
3. Retornar o dict.

`len(vocab)` é sempre o próximo índice livre, então não precisa de contador.

**Resultado esperado:**
```python
{"o": 0, "gato": 1, "subiu": 2, "no": 3, "telhado": 4, "cachorro": 5, "latiu": 6, "dormiu": 7}
```
`V = len(vocab) = 8`, então todo vetor terá 8 posições.

**Regras que precisam valer:**
- Os índices vão de `0` a `V-1`, sem buracos e sem repetição.
- Uma palavra repetida não muda de índice.

**Erros comuns:**
- `{token, num}` é um **set**. O dict é `{token: num}`, ou melhor ainda, `vocab[token] = ...`.
- Variável chamada `dict` esconde o tipo `dict` do Python.
- Passar uma lista **plana** de tokens (`["o","gato","o","cachorro"]`) perde a separação entre documentos, que o passo 4 precisa.

---

## Passo 4: `compute_idf(docs_tokens, vocab) -> np.ndarray` (tamanho V)

**Para que serve:** medir quão rara cada palavra é. Palavra rara é informativa ("telhado"); palavra presente em todo documento não ajuda a diferenciar nada ("o").

**Fórmulas:**

```
df(t)  = número de documentos em que t aparece (pelo menos 1 vez)
idf(t) = ln( (1 + N) / (1 + df(t)) ) + 1
```

- `N` é o total de documentos.
- O `+1` dentro da fração (suavização) evita divisão por zero.
- O `+1` no fim garante que uma palavra presente em todos os docs tenha peso 1, e não 0.
- `ln` é o logaritmo natural (`np.log`).

**Algoritmo:**
1. Criar `df = np.zeros(V)`.
2. Para cada documento, pegar o **conjunto** de tokens (`set(tokens)`) e somar +1 em `df[vocab[t]]` para cada um. O `set` serve para que a mesma palavra repetida num doc conte só 1 vez.
3. Aplicar a fórmula no vetor inteiro: `np.log((1 + N) / (1 + df)) + 1`.

**Resultado esperado:**

| palavra | df | idf |
|---|---|---|
| o | 3 | 1.0000 |
| gato | 2 | 1.2877 |
| subiu, no, telhado, cachorro, latiu, dormiu | 1 | 1.6931 |

**Erro comum:** contar ocorrências em vez de documentos. "gato gato gato" num doc só conta **1** no df.

---

## Passo 5: `tf(tokens, vocab) -> np.ndarray` (tamanho V)

**Para que serve:** representar **uma** mensagem: quanto cada palavra do vocab aparece nela.

**Fórmula:**

```
tf(t) = (vezes que t aparece na mensagem) / (total de tokens da mensagem)
```

Dividir pelo total faz com que mensagens longas e curtas fiquem na mesma escala.

**Algoritmo:**
1. Criar `vec = np.zeros(V)`.
2. Para cada token da mensagem: se estiver no vocab, somar +1 em `vec[vocab[token]]`. Se **não** estiver, ignorar (a palavra não existe no corpus, então não tem posição).
3. Dividir pelo número de tokens. Se a mensagem estiver vazia, devolver os zeros, para não dividir por 0.

**Exemplo:** mensagem `"o gato"` → tokens `["o","gato"]` (2 tokens)
```
tf = [0.5, 0.5, 0, 0, 0, 0, 0, 0]
```

**Decisão a tomar:** dividir por todos os tokens ou só pelos que estão no vocab? Qualquer uma funciona, porque o passo 7 normaliza no final. Escolha uma e seja consistente.

---

## Passo 6: TF-IDF, `w = tf * idf`

**Para que serve:** combinar as duas medidas. É uma multiplicação **elemento a elemento** (o `*` do numpy, não produto escalar).

**Exemplo** (`"o gato"`):
```
tf  = [0.5,    0.5,    0, ...]
idf = [1.0,    1.2877, 1.6931, ...]
w   = [0.5,    0.6438, 0, ...]
```

O "gato" passou a pesar mais que o "o", porque é mais raro no corpus.

---

## Passo 7: `l2_normalize(w) -> np.ndarray`

**Para que serve:** deixar todo vetor com **comprimento 1**. Assim a comparação mede só a **direção** (o conteúdo) e não o tamanho do texto. Com norma 1, o produto escalar vira direto a similaridade de cosseno.

**Fórmula:**

```
‖w‖ = √( w₀² + w₁² + ... + w_{V-1}² )      →  np.linalg.norm(w)
v   = w / ‖w‖
```

**Caso especial:** se `‖w‖ == 0` (nenhuma palavra da mensagem está no vocab), devolva o vetor de zeros, para não dividir por zero e gerar `nan`.

**Exemplo** (`"o gato"`):
```
‖w‖ = √(0.5² + 0.6438²) = 0.8152
v   = [0.6134, 0.7898, 0, 0, 0, 0, 0, 0]
```

Para conferir: `np.linalg.norm(v)` tem que dar `1.0`.

**Tipo:** os testes exigem `float32`, então use `.astype(np.float32)` no final.

---

## Passo 8: `embed(message) -> np.ndarray`

**Para que serve:** é a função final, que recebe uma mensagem e devolve o vetor.

**Algoritmo:** `tokenize` → `tf` (com o vocab do fit) → `* idf` (do fit) → `l2_normalize` → `float32`.

**Exemplo:** `embed("o gato dormiu")` → `[0.4254, 0.5478, 0, 0, 0, 0, 0, 0.7203]`

---

## Passo 9: busca (similaridade)

**Para que serve:** achar quais documentos respondem à pergunta.

**Fórmula:** com vetores normalizados, `similaridade(q, d) = q · d = Σ qᵢ·dᵢ` (`q @ d` no numpy). O resultado vai de 0 (nada em comum) a 1 (idênticos).

**Algoritmo:**
1. No fit, calcular o vetor de cada documento do corpus e empilhar numa matriz `D` de forma `(N, V)`.
2. Para uma pergunta, `q = embed(pergunta)`.
3. `scores = D @ q` dá um score por documento.
4. Ordenar do maior para o menor com `np.argsort(-scores)` e pegar os top-k.

**Exemplo:** pergunta `"o gato"`

| documento | score |
|---|---|
| o gato dormiu | 0.6936 |
| o gato subiu no telhado | 0.4859 |
| o cachorro latiu | 0.2364 |

"o gato dormiu" ganha de "o gato subiu no telhado" porque é mais curto, então "gato" pesa mais nele. O "cachorro latiu" pontua só por causa do "o".

---

## Juntando tudo: a classe `Indexer` (contrato dos testes)

| Item | O que é |
|---|---|
| `Indexer()` | cria vazio |
| `.fit(corpus: list[str])` | roda os passos 2, 3 e 4, guarda `self.vocab` e `self.idf`, e **retorna `self`** (permite `Indexer().fit(corpus)`) |
| `.vocab` | `dict[str, int]` do passo 3 |
| `.embed(msg: str)` | passo 8; retorna `np.ndarray` 1-D, `float32`, norma 1 (ou zeros) |

**O que os testes verificam:**
1. O vetor é `np.ndarray`, 1-D e `float32`.
2. A norma é 1.
3. Uma mensagem só com palavras desconhecidas vira um vetor de zeros.
4. `embed("gato")` é mais parecido com "o gato dormiu" do que com "o cachorro latiu".
5. No vetor de "o gato", a posição do "o" é menor que a do "gato" (efeito do IDF).

---

## Dúvidas resolvidas

- **Por que `vocabulary` recebe `list[list[str]]` e não as frases?** Para tokenizar uma vez só e reaproveitar o resultado no passo 4. Não use uma lista plana de tokens, porque o IDF precisa saber em qual documento cada palavra está.
- **`{a, b}` ou `{a: b}`?** `{a, b}` é um set, `{a: b}` é um dict. Para inserir, use `vocab[token] = indice`.
- **Não chame variáveis de `dict`, `list`, `str`**, porque esses nomes escondem os tipos do Python.
- **Teste manual** (`print`, `input`) vai dentro de `if __name__ == "__main__":`. Fora disso, roda quando o pytest importa o arquivo e trava esperando o `input`.
- **Recuo:** use 4 espaços em todo o arquivo.

---

## Depois do TF-IDF

- **Limitação:** o TF-IDF só compara palavras **iguais**. "gato" e "felino" não têm relação nenhuma para ele.
- **Evolução:** trocar os passos 3 a 6 por um modelo de embeddings neural (por exemplo, `sentence-transformers`), que entende sinônimos. Por fora, `embed(str) → vetor` continua igual, então o resto do RAG não muda.
