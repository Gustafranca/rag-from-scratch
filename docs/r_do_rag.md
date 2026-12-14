# O R do RAG: Retrieval feito do zero

## Objetivo

RAG = **R**etrieval (buscar trechos relevantes) + **A**ugmented (colocá-los no prompt) + **G**eneration (o LLM responde). Este documento cobre o **R**: dada uma pergunta, achar os trechos de um conjunto de documentos que mais têm a ver com ela.

## Status

| Etapa | Arquivo | Testes | Status |
|---|---|---|---|
| Indexação (texto → vetor) | `src/rag_from_scratch/indexing.py` | `tests/test_indexing.py` (5) | feito |
| Retrieve (busca top-k) + save/load | `src/rag_from_scratch/retrieval.py` | `tests/test_retrieval.py` (7) | feito |
| Loader + chunking | `src/rag_from_scratch/loader.py` | `tests/test_loader.py` (11) | feito |
| Corpus real | `data/raw/meta_politica_privacidade.txt` | | 74 chunks, vocab de 994 palavras |

Os 23 testes passam (`uv run pytest`).

**Para fazer perguntas sobre a política de privacidade:**

```bash
uv run python src/rag_from_scratch/retrieval.py
```

Na primeira vez, ele lê `data/raw`, quebra em chunks, faz o `fit` (~3 s) e salva o índice em `data/index`. Nas próximas, só carrega o índice. A saída são os **3 trechos** mais parecidos com a pergunta, com score. Ainda não é uma resposta escrita: isso é o A e o G.

Se mudar os arquivos de `data/raw`, apague `data/index` para o índice ser recriado.

---

## Indexação: mensagem → vetor

Uma função que recebe uma mensagem (`str`) e devolve um vetor numérico (`np.ndarray`) que representa o conteúdo dela. Com isso dá para comparar a pergunta do usuário com os documentos e achar os mais parecidos.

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
uv run python src/rag_from_scratch/retrieval.py   # faz perguntas ao corpus
```

- Rode sempre **da raiz do projeto**: os caminhos `data/raw` e `data/index` são relativos a ela.
- O `python3` do sistema **não tem o numpy**. Rode sempre pelo `.venv`.
- VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `./.venv/bin/python`. Isso resolve o "import não resolvido".
- Formatação: a extensão Ruff do VS Code formata ao salvar (configurado em `.vscode/settings.json`), no padrão PEP 8 de 4 espaços. O ruff não está nas dependências do projeto; ele vem embutido na extensão.

---

## Corpus de exemplo (usado nos passos 1 a 8 e no retrieve)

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
| **retrieve** (busca) | a cada pergunta | embed + `D @ q` | ver seção Retrieve |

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

## Passo 3: `vocabulary(corpus) -> dict[str, int]`

**Para que serve:** dar a cada palavra única do corpus uma **posição fixa** no vetor. Se `vocab["gato"] == 1`, então a posição 1 de todo vetor representa "gato".

**Entrada:** a lista de documentos como texto (`list[str]`). A função chama `tokenize` em cada um.

**Algoritmo:**
1. Começar com um dict vazio.
2. Para cada documento, e para cada token de `tokenize(documento)`:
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
- Passar uma lista **plana** de tokens (`["o","gato","o","cachorro"]`) em vez da lista de documentos: cada palavra vira um "documento" e o passo 4 fica errado.

---

## Passo 4: `compute_idf(corpus, vocab) -> np.ndarray` (tamanho V)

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

**Algoritmo (como está no código):** para cada palavra do vocab, contar em quantos documentos ela aparece (`token in tokenize(documento)`) e aplicar a fórmula.

**Algoritmo recomendado (uma passada só):**
1. Criar `df = np.zeros(V)`.
2. Para cada documento, pegar o **conjunto** de tokens (`set(tokenize(documento))`) e somar +1 em `df[vocab[t]]` para cada um. O `set` serve para que a mesma palavra repetida num doc conte só 1 vez.
3. Aplicar a fórmula no vetor inteiro: `np.log((1 + N) / (1 + df)) + 1`.

Os dois dão o mesmo resultado. A diferença é o custo: veja "Gargalo" na seção Loader e chunking.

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

**Fórmula (como está no código):**

```
tf(t) = vezes que t aparece na mensagem
```

A versão "de livro" divide pelo total de tokens (`contagem / nº_tokens`). Aqui não precisa: dividir o vetor inteiro por um número só muda o tamanho dele, e o passo 7 (L2) desfaz isso. O vetor final é o mesmo nos dois jeitos.

**Algoritmo:**
1. Criar `vec = np.zeros(V)`.
2. Para cada token da mensagem: se estiver no vocab, somar +1 em `vec[vocab[token]]`. Se **não** estiver, ignorar (a palavra não existe no corpus, então não tem posição).

**Exemplo:** mensagem `"o gato"` → tokens `["o","gato"]`
```
tf = [1, 1, 0, 0, 0, 0, 0, 0]
```

---

## Passo 6: TF-IDF, `w = tf * idf`

**Para que serve:** combinar as duas medidas. É uma multiplicação **elemento a elemento** (o `*` do numpy, não produto escalar).

**Exemplo** (`"o gato"`):
```
tf  = [1,      1,      0, ...]
idf = [1.0,    1.2877, 1.6931, ...]
w   = [1.0,    1.2877, 0, ...]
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
‖w‖ = √(1.0² + 1.2877²) = 1.6304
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

## Juntando tudo: a classe `Indexer` (contrato dos testes)

| Item | O que é |
|---|---|
| `Indexer()` | cria vazio |
| `.fit(corpus: list[str])` | roda os passos 2, 3 e 4, guarda `self.vocab` e `self.idf`, e **retorna `self`** (permite `Indexer().fit(corpus)`) |
| `.vocab` | `dict[str, int]` do passo 3 |
| `.idf` | `np.ndarray` (V,) do passo 4 |
| `.embed(msg: str)` | passo 8; retorna `np.ndarray` 1-D, `float32`, norma 1 (ou zeros) |
| `.save(pasta)` / `Indexer.load(pasta)` | grava e lê `vocab.json` + `idf.npy` (ver Persistência) |

**O que os testes verificam:**
1. O vetor é `np.ndarray`, 1-D e `float32`.
2. A norma é 1.
3. Uma mensagem só com palavras desconhecidas vira um vetor de zeros.
4. `embed("gato")` é mais parecido com "o gato dormiu" do que com "o cachorro latiu".
5. No vetor de "o gato", a posição do "o" é menor que a do "gato" (efeito do IDF).

---

## Retrieve: `retrieval.py`

O **retrieve** recebe uma pergunta e devolve os k documentos mais parecidos com ela.

**Por que um arquivo separado:** o `Indexer` só transforma texto em vetor. O `Retriever` guarda os vetores dos documentos e faz a busca. Quando você trocar o TF-IDF por um modelo neural, só o `Indexer` muda.

Arquivo: `src/rag_from_scratch/retrieval.py`
Testes: `tests/test_retrieval.py`

### R1: `Retriever(indexer)`

**Para que serve:** receber um `Indexer` **já treinado** (com `fit` feito) e guardá-lo em `self.indexer`. O `Retriever` não calcula vocab nem idf: ele só usa o `embed`.

```python
indexer = Indexer().fit(corpus)
retriever = Retriever(indexer).index(corpus)
```

### R2: `.index(docs: list[str]) -> self`

**Para que serve:** calcular **uma vez** o vetor de cada documento e guardar tudo numa matriz, para a busca não precisar recalcular nada.

**Algoritmo:**
1. Guardar os textos em `self.docs`. A busca devolve o texto, então ele precisa estar guardado.
2. Fazer o `embed` de cada documento e empilhar numa matriz com `np.stack(...)` (ou `np.array([...])`).
3. Guardar em `self.doc_vectors` e retornar `self`.

**Forma da matriz:** `(N, V)`, com uma **linha por documento** e uma **coluna por palavra do vocab**. Com o corpus de exemplo, `(3, 8)`.

**Detalhe:** os documentos indexados não precisam ser os mesmos do `fit`. Palavras fora do vocab são ignoradas pelo `embed`. Na prática, porém, você faz o `fit` com os mesmos documentos que indexa.

### R3: `.retrieve(query: str, k: int) -> list[tuple[str, float]]`

**Para que serve:** dada uma pergunta, devolver os k documentos mais parecidos, do mais para o menos parecido.

**Fórmulas:**

```
q      = embed(query)                       → forma (V,)
scores = D @ q                              → forma (N,)
scores[i] = Σⱼ D[i, j] · q[j]  =  cos(docᵢ, query)
```

`D @ q` é o produto da matriz pelo vetor: calcula o produto escalar da pergunta com **todos** os documentos de uma vez, sem `for`. Como todos os vetores têm norma 1, cada score já é a similaridade de cosseno, que vai de 0 a 1.

**Algoritmo:**
1. `q = self.indexer.embed(query)`.
2. `scores = self.doc_vectors @ q`.
3. `ordem = np.argsort(-scores)` dá os índices do **maior** para o menor score. O `argsort` ordena do menor para o maior, por isso o sinal de menos.
4. Pegar só os `k` primeiros. Se `k > N`, o fatiamento `[:k]` já limita sozinho.
5. Montar a lista de `(self.docs[i], float(scores[i]))`, **pulando os scores iguais a 0**.
6. Retornar a lista.

**Por que `float(...)`:** `scores[i]` é um número do numpy (`np.float32`/`np.float64`). O contrato pede um `float` do Python, que fica mais limpo para imprimir e serializar.

**Por que tirar os score 0:** um documento com score 0 não tem nenhuma palavra em comum com a pergunta. Mandá-lo para o LLM só polui o contexto.

**Exemplos** (corpus de exemplo):

| pergunta | k | resultado |
|---|---|---|
| `"o gato"` | 3 | `[("o gato dormiu", 0.6936), ("o gato subiu no telhado", 0.4859), ("o cachorro latiu", 0.2364)]` |
| `"o gato"` | 10 | os mesmos 3 (k é limitado por N) |
| `"telhado"` | 3 | `[("o gato subiu no telhado", ...)]` (os outros têm score 0) |
| `"xyz abc"` | 3 | `[]` (nenhuma palavra conhecida) |

"o gato dormiu" ganha de "o gato subiu no telhado" porque é mais curto, então "gato" pesa mais nele. O "cachorro latiu" pontua só por causa do "o".

### Contrato dos testes (`tests/test_retrieval.py`)

| Item | O que é |
|---|---|
| `Retriever(indexer)` | recebe um `Indexer` já com `fit` |
| `.index(docs)` | calcula e guarda `self.doc_vectors` com forma `(N, V)`; retorna `self` |
| `.doc_vectors` | `np.ndarray` `(N, V)` |
| `.retrieve(query, k)` | `list[tuple[str, float]]`, ordenada do maior para o menor score, no máximo k itens, sem score 0 |

**O que os testes verificam:**
1. `doc_vectors` é um `np.ndarray` de forma `(3, 8)`.
2. O resultado é uma lista de tuplas `(str, float)` com k itens.
3. A ordem e os scores de `"o gato"` batem com a tabela acima.
4. Os scores vêm em ordem decrescente.
5. Com `k=10` e 3 documentos, voltam 3.
6. Uma pergunta só com palavras desconhecidas devolve `[]`.
7. Documentos com score 0 não aparecem.

### Erros comuns

- Calcular os vetores dos documentos **dentro** do `retrieve`. Assim a busca recalcula tudo a cada pergunta; esse trabalho é do `index`, que roda uma vez.
- `np.argsort(scores)` sem o sinal de menos devolve os **piores** primeiro.
- `q @ D` dá erro de forma (`(V,) @ (N, V)`). O certo é `D @ q` (ou `q @ D.T`).
- Devolver os índices em vez dos textos.
- Fazer `fit` dentro do `Retriever`. O `Indexer` já chega treinado.

### Persistência: `save` / `load`

Sem salvar, toda execução refaz o `fit` e o `index`. Com `save`/`load`, isso roda uma vez e as próximas execuções só leem do disco.

**O que precisa ser salvo** (e por quê):

| Arquivo | Vem de | Por quê |
|---|---|---|
| `vocab.json` | `Indexer.vocab` | a pergunta precisa cair nas mesmas posições do vetor |
| `idf.npy` | `Indexer.idf` | a pergunta precisa ter os mesmos pesos |
| `docs.json` | `Retriever.docs` | para devolver o texto dos trechos |
| `doc_vectors.npy` | `Retriever.doc_vectors` | para não recalcular os vetores |

Salvar só os vetores **não basta**: um novo `fit` pode gerar outro vocab, e a pergunta deixaria de bater com os vetores salvos.

**Como está implementado:**
- `Indexer.save(pasta)`: cria a pasta (`Path(pasta).mkdir(parents=True, exist_ok=True)`), grava `vocab.json` com `json.dump(..., ensure_ascii=False)` e `idf.npy` com `np.save`.
- `Indexer.load(pasta)` é um `@classmethod`: cria `cls()` **sem** `fit` e preenche `vocab` e `idf` a partir dos arquivos.
- `Retriever.save(pasta)` chama `self.indexer.save(pasta)` e grava `docs.json` e `doc_vectors.npy`.
- `Retriever.load(pasta)` faz `Indexer.load(pasta)`, depois `cls(indexer)`, e lê `docs` e `doc_vectors`.
- `__main__`: se `data/index` existe, carrega; senão, monta o índice e salva.

**Por que `.npy` e não `.json` para os vetores:** `json` só guarda texto, número, lista e dict. O `.npy` guarda o array com forma e tipo (`float32`/`float64`) exatos, e é bem mais compacto.

**Erros que aconteceram aqui:**
- `Path(path).parent.mkdir(...)` cria a pasta **de cima**, não a de destino.
- `path + "vocab.json"` só funciona se o path terminar em `/`. Use `Path(path) / "vocab.json"`.
- `path / "x"` com `path` sendo `str` dá erro. Converta com `path = Path(path)` no começo.
- Caminho padrão `'../data/'` é relativo a onde o comando roda, e acabava gravando fora do projeto.
- Passar um nome de arquivo como pasta (`save('../data/docs.json')`) gera arquivos como `docs.jsonvocab.json`.

**Banco vetorial?** Com TF-IDF não vale a pena: a dimensão `V` muda sempre que o corpus muda, e os vetores são quase todos zero. Banco vetorial (ChromaDB, Qdrant, pgvector) combina com embeddings neurais, que têm dimensão fixa.

---

## Loader e chunking: `loader.py`

Até aqui o corpus eram 3 frases escritas no código. Agora o corpus é um texto real: a Política de Privacidade da Meta, em `data/raw/meta_politica_privacidade.txt`, com cerca de 8.900 palavras.

**Como o `.txt` foi gerado:** o PDF (impressão da página no navegador, 31 páginas) foi convertido com `pdftotext`. Depois foram removidos os cabeçalhos e rodapés repetidos (data, título da aba, URL, "n/31", tempos de vídeo) e as linhas quebradas pelo PDF foram juntadas em parágrafos. Limitações: o PDF tinha seções recolhidas ("Saiba mais" aparece 19 vezes), então o texto não é a política completa, e sobraram pequenos defeitos (itens de lista grudados, restos de links). O PDF fica fora do git (`data/raw/*.pdf` no `.gitignore`); o `.txt` é versionado.

Arquivo: `src/rag_from_scratch/loader.py`
Testes: `tests/test_loader.py`

### Por que não usar o arquivo inteiro como um documento só

O `retrieve` devolve **documentos inteiros**. Com o arquivo todo como um único documento:
- toda pergunta devolveria as 8.900 palavras, que não cabem num prompt e não respondem nada específico;
- o TF de cada palavra fica diluído (uma palavra em 8.900) e não há com o que comparar, porque N = 1 e todos os idf ficam iguais.

Por isso o texto é quebrado em **chunks** (pedaços) de no máximo ~200 palavras, e **cada chunk vira um documento do corpus**.

### L1: `load_documents(pasta) -> list[tuple[str, str]]`

**Para que serve:** ler todos os textos de uma pasta, guardando de qual arquivo cada um veio.

**Algoritmo:**
1. `Path(pasta).glob("*.txt")` lista só os `.txt`, ignorando o PDF.
2. Ordenar com `sorted(...)`, para a ordem ser sempre a mesma: o `glob` não garante ordem.
3. Para cada arquivo, montar `(arquivo.name, arquivo.read_text(encoding="utf-8"))`.

**Exemplo:** `[("meta_politica_privacidade.txt", "Política de Privacidade\nO que é...")]`

**Cuidado:** sem `encoding="utf-8"`, os acentos podem sair errados, dependendo do sistema.

### L2: `chunk(texto, max_palavras=200, overlap=40) -> list[str]`

**Para que serve:** quebrar um texto longo em pedaços de tamanho controlado, **sem cortar parágrafos à toa** e **sem perder contexto na fronteira** entre dois pedaços.

**Conceitos:**
- **Parágrafo:** um bloco separado por linha em branco (`texto.split("\n\n")`). No `.txt` da Meta, cada parágrafo está numa linha só, e os blocos são separados por linha em branco.
- **max_palavras:** o tamanho máximo do chunk, contado em palavras (`len(x.split())`).
- **overlap:** quantas palavras do **fim** de um chunk são **repetidas no começo** do próximo. Se uma ideia começa no fim do chunk 3 e termina no chunk 4, o overlap faz ela aparecer inteira no chunk 4.

**Algoritmo:**
1. Se `overlap >= max_palavras`, levantar um `ValueError`, porque o chunk nunca avançaria.
2. Separar os parágrafos com `split("\n\n")` e transformar cada um em lista de palavras com `.split()`. Pular os vazios.
3. Manter uma lista `atual` com as palavras do chunk em construção.
4. Para cada parágrafo:
   - **se cabe** (`len(atual) + len(paragrafo) <= max_palavras`): junte ao `atual`;
   - **se não cabe:** feche o chunk (`" ".join(atual)` vai para a lista de resultado) e comece um novo `atual` com as **últimas `overlap` palavras** do chunk fechado, mais o parágrafo;
   - **se o parágrafo sozinho não cabe** num chunk: vá enchendo o `atual` com as palavras do parágrafo até `max_palavras`, fechando chunks (sempre com overlap) até o parágrafo acabar.
5. No fim, se o `atual` tem palavras **novas** (não só o overlap do chunk anterior), feche o último chunk.
6. Texto vazio devolve `[]`.

**Exemplo** (`max_palavras=120`, `overlap=20`, 4 parágrafos de 50 palavras: A, B, C, D):

| chunk | conteúdo | palavras |
|---|---|---|
| 1 | A + B | 100 (C não cabe: 100 + 50 > 120) |
| 2 | últimas 20 de B + C + D | 120 |

Com `overlap=0`, o chunk 2 seria só C + D.

**Regras que os testes verificam:**
1. Nenhum chunk passa de `max_palavras`.
2. Um parágrafo que cabe não é cortado no meio.
3. As primeiras `overlap` palavras de um chunk são iguais às últimas `overlap` do anterior.
4. **Nada se perde nem se duplica:** juntando os chunks e descontando o overlap, você recupera exatamente as palavras do texto original, na ordem.
5. Um parágrafo gigante (500 palavras) é quebrado por palavras e continua obedecendo às regras 1, 3 e 4.
6. `overlap >= max_palavras` levanta `ValueError`; texto vazio devolve `[]`.
7. O texto real da Meta vira mais de 40 chunks válidos.

**Erros comuns:**
- Começar o próximo chunk com o parágrafo que **não coube** e esquecer o overlap.
- Fechar um chunk que só tem o overlap. Ele duplicaria palavras e quebraria a regra 4.
- Cortar por caracteres (`texto[:1000]`) em vez de palavras, o que parte palavras no meio.
- Usar `split("\n")` em vez de `split("\n\n")`, o que trata títulos e itens de lista como parágrafos de uma palavra. Funciona, mas os chunks perdem a noção de bloco.

**Implementação de referência** (é a que está no código): percorre os parágrafos acumulando palavras em `atual`; uma função interna `fechar()` grava o chunk e já começa o próximo com as últimas `overlap` palavras; a flag `tem_novidade` impede de fechar um chunk que só tem o overlap; um `while` quebra por palavras os parágrafos maiores que o limite.

**Resultado com a política da Meta** (`max_palavras=200`, `overlap=40`): 74 chunks, de 41 a 200 palavras.

**Primeira versão (janela fixa) e por que foi trocada:** cortar `palavras[start:start + max_palavras]` andando de `max_palavras - overlap` em `max_palavras - overlap` é simples, mas corta parágrafos no meio e, sem um `break` quando a janela chega ao fim do texto, gera um último chunk só com o overlap (duplicado).

### L3: juntar com o Indexer e o Retriever (no `__main__` do `retrieval.py`)

```python
chunks = [p for _, texto in load_documents(RAW_PATH) for p in chunk(texto)]
indexer = Indexer().fit(chunks)
retriever = Retriever(indexer).index(chunks)
retriever.save(INDEX_PATH)
```

Depois disso, um `while True` lê perguntas com `input()` e imprime os 3 trechos mais parecidos, até receber uma linha vazia.

**Ainda não feito (opcional): `fontes`.** Guardar de qual arquivo veio cada chunk, numa lista paralela a `docs`, salva no `save` e lida no `load`. Com um arquivo só não faz diferença; com vários, a resposta pode citar a fonte.

### Gargalo: o `compute_idf` (ainda não otimizado)

Hoje ele tokeniza **todo o corpus para cada palavra do vocab**: 994 palavras × 74 chunks ≈ 73 mil tokenizações, cerca de **3 s** no `fit`. Com mais documentos isso cresce rápido (o custo é V × N). Versão em uma passada:

```
df = zeros(V)
para cada documento:
    para cada t em set(tokenize(documento)):
        df[vocab[t]] += 1
idf = log((1 + N) / (1 + df)) + 1      ← no vetor inteiro, sem for
```

O resultado é o mesmo (os testes do indexing confirmam) e o custo cai para N tokenizações.

### Resultados reais com a política da Meta

Rodando as perguntas no índice (74 chunks, vocab de 994 palavras):

| pergunta | palavras fora do vocab | melhor score | o que veio |
|---|---|---|---|
| "quais informações vocês coletam" | voces, coletam | 0.21 | trechos genéricos ("configurações dos Produtos da Meta") |
| "cookies" | nenhuma | 0.08 | listas que citam "cookies" de passagem |
| "compartilham meus dados com a polícia" | meus | 0.15 | trecho sobre transferência de informações, não o de autoridades policiais |
| "vocês vendem meus dados" | voces, vendem, meus | 0.30 | trechos que só batem em "dados" |
| "quanto tempo guardam meus dados" | guardam, meus | 0.47 | trecho do Encarregado da Proteção dos **Dados** |

**O que isso mostra:**
- **Palavra ausente pesa zero:** "coletam", "vendem", "guardam" não aparecem com essa forma no texto, então a busca se apoia no que sobra ("dados", "informações").
- **Formas diferentes da mesma palavra não batem:** "coletamos" ≠ "coletam", "policiais" ≠ "polícia". Stemming ajudaria.
- **Termo exato com score baixo:** "cookies" aparece num item curto dentro de chunks de ~200 palavras, então pesa pouco no vetor do chunk.

Essas falhas são a limitação do TF-IDF (só palavras iguais) e justificam o próximo passo: embeddings neurais.

---

## Dúvidas resolvidas

- **`vocabulary` recebe frases ou tokens?** No código, recebe as frases (`list[str]`) e tokeniza dentro. Também daria para tokenizar fora e passar `list[list[str]]` (uma lista de tokens por documento), reaproveitando a tokenização no passo 4. O que não pode é uma lista **plana** de tokens: o IDF precisa saber em qual documento cada palavra está.
- **A query faz o papel do corpus?** Não. O corpus são os documentos onde se busca: entra uma vez, define o vocab e o idf e fica guardado. A query é a pergunta: entra a cada busca, usa o vocab e o idf que já existem e é descartada depois. Para uma base de normas de empresa, os documentos de normas (em chunks) são o corpus e as perguntas dos funcionários são as queries.
- **TF-IDF × busca por similaridade?** São etapas diferentes. O TF-IDF transforma texto em vetor (`Indexer`). A busca compara vetores (`Retriever.retrieve`, a linha `scores = self.doc_vectors @ q`). A busca funciona com qualquer tipo de vetor, por isso dá para trocar o TF-IDF por um modelo neural sem mexer no `Retriever`.
- **Por que "a gata fez?" devolveu `[]`?** Nenhuma das palavras ("a", "gata", "fez") estava no vocab do corpus dos gatos. Para o TF-IDF, "gata" e "gato" são palavras totalmente diferentes.
- **`doc_vectors` é método?** Não, é **atributo** (variável do objeto): criado no `__init__`, preenchido no `index`, acessado sem parênteses.
- **Herdar do `Indexer` ou guardar um?** O `Retriever` guarda um (`self.indexer = indexer`), em vez de herdar. Assim, trocar o `Indexer` por outro não exige mudar o `Retriever`.
- **`Path(__file__).parent` não achou `data/raw`?** `__file__` é o próprio `.py`, então `.parent` é `src/rag_from_scratch`. A raiz do projeto é `Path(__file__).resolve().parents[2]`. O `glob` numa pasta que não existe devolve vazio, sem erro.
- **`yield` × `return lista`:** com `yield` a função vira gerador, e `gerador == []` nunca é verdade. Os testes esperam uma lista.
- **`{a, b}` ou `{a: b}`?** `{a, b}` é um set, `{a: b}` é um dict. Para inserir, use `vocab[token] = indice`.
- **Não chame variáveis de `dict`, `list`, `str`**, porque esses nomes escondem os tipos do Python.
- **Teste manual** (`print`, `input`) vai dentro de `if __name__ == "__main__":`. Fora disso, roda quando o pytest importa o arquivo e trava esperando o `input`.
- **Recuo:** 4 espaços (PEP 8). O Ruff formata ao salvar.

---

## Depois do TF-IDF

- **Limitação:** o TF-IDF só compara palavras **iguais**. "gato" e "felino" não têm relação nenhuma para ele.
- **Evolução:** trocar os passos 3 a 6 por um modelo de embeddings neural (por exemplo, `sentence-transformers`), que entende sinônimos. Por fora, `embed(str) → vetor` continua igual, então o resto do RAG não muda.
- **Busca híbrida:** usar os dois juntos. O TF-IDF acerta termos exatos (números de artigo, siglas, "cookies"); o modelo neural acerta o significado ("vender dados" ≈ "compartilhar com terceiros").
- **Próximas letras do RAG:**
  1. **Augment:** montar o prompt com a pergunta e os k trechos recuperados ("Responda usando apenas o contexto abaixo...").
  2. **Generate:** mandar o prompt para um LLM e devolver a resposta escrita.
