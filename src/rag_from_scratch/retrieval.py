"""Retrieve: pergunta (str) -> k documentos mais parecidos.

Você implementa. Passos (ver docs/r_do_rag.md, seção Retrieve):
  R1. Retriever(indexer)       -> guarda um Indexer já com fit
  R2. .index(docs)             -> self.docs, self.doc_vectors (N, V); retorna self
  R3. .retrieve(query, k)      -> list[tuple[str, float]]
        q      = indexer.embed(query)        (V,)
        scores = doc_vectors @ q             (N,)
        ordem  = argsort(-scores)[:k]
        pular score == 0, score como float

Uso:
  indexer = Indexer().fit(corpus)
  retriever = Retriever(indexer).index(corpus)
  retriever.retrieve("o gato", k=3)
"""

import json
from pathlib import Path

import numpy as np

from rag_from_scratch.indexing import Indexer


class Retriever:
    """Classe para recuperar os k documentos mais parecidos com a query."""

    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        self.docs = []
        self.doc_vectors = np.empty((0, len(indexer.vocab)), dtype=np.float32)

    def index(self, docs: list[str]):
        """Indexa os documentos."""
        self.docs = docs
        self.doc_vectors = np.array(
            [self.indexer.embed(doc) for doc in docs], dtype=np.float32
        )
        return self

    def retrieve(self, query: str, k: int) -> list[tuple[str, float]]:
        """Recupera os k documentos mais parecidos com a query."""
        q = self.indexer.embed(query)  # (V,)
        scores = (
            self.doc_vectors @ q
        )  # (N,) Produto escalar entre cada vetor de documento e o vetor da query
        ordem = np.argsort(-scores)[:k]
        resultados = [(self.docs[i], float(scores[i])) for i in ordem if scores[i] > 0]
        return resultados

    def save(self, path):
        """Salva indexer + docs (docs.json) + doc_vectors (doc_vectors.npy) na pasta path."""
        path = Path(path)
        self.indexer.save(path)
        with open(path / "docs.json", "w", encoding="utf-8") as f:
            json.dump(self.docs, f, ensure_ascii=False, indent=4)
        np.save(path / "doc_vectors.npy", self.doc_vectors)

    @classmethod
    def load(cls, path):
        """Carrega um Retriever salvo com save(), sem refazer fit nem index."""
        path = Path(path)
        retriever = cls(Indexer.load(path))
        with open(path / "docs.json", encoding="utf-8") as f:
            retriever.docs = json.load(f)
        retriever.doc_vectors = np.load(path / "doc_vectors.npy")
        return retriever


INDEX_PATH = Path("data/index")
RAW_PATH = Path("data/raw")

if __name__ == "__main__":
    from rag_from_scratch.loader import chunk, load_documents

    if INDEX_PATH.exists():
        retriever = Retriever.load(INDEX_PATH)
        print(f"Índice carregado de {INDEX_PATH}")
    else:
        chunks = [p for _, texto in load_documents(RAW_PATH) for p in chunk(texto)]
        indexer = Indexer().fit(chunks)
        retriever = Retriever(indexer).index(chunks)
        retriever.save(INDEX_PATH)
        print(f"Índice criado com {len(chunks)} chunks e salvo em {INDEX_PATH}")

    while True:
        query = input("\nPergunta (enter para sair): ").strip()
        if not query:
            break
        for i, (texto, score) in enumerate(retriever.retrieve(query, k=3), 1):
            print(f"\n[{i}] score {score:.3f}\n{texto}")
