"""Indexação: mensagem (str) -> vetor (np.ndarray).

Definições:
- Corpus: lista de documentos ou palavras para consulta (list[str])
- Vocabulário: dicionário de palavras para índices (dict[str, int])

Passos (ver docs/r_do_rag.md):
  1. normalize(text)          -> str
  2. tokenize(text)           -> list[str]
  3. vocabulary(corpus)      -> dict[str, int]       (fit)
  4. compute_idf(corpus,vocab)-> np.ndarray [V]       (fit)
  5. tf(tokens, vocab)        -> np.ndarray [V]
  6. tfidf = tf * idf
  7. l2_normalize(v)          -> np.ndarray [V]
  8. embed(message)           -> np.ndarray [V]       (transform)
"""

import json
import unicodedata
from pathlib import Path

import numpy as np


class Indexer:
    """Classe para indexação de mensagens."""

    def __init__(self):
        pass

    def fit(self, corpus: list[str]):
        self.vocab = vocabulary(corpus)
        self.idf = compute_idf(corpus, self.vocab)
        return self

    def embed(self, message: str) -> np.ndarray:
        """Embeds the message into a vector using TF-IDF and L2 normalization."""
        tokens = tokenize(message)
        tfidf_vector = tfidf(tokens, self.vocab, self.idf)
        normalized_vector = l2_normalize(tfidf_vector)
        normalized_vector = normalized_vector.astype(
            np.float32
        )  # Ensure the vector is of type float32
        return normalized_vector

    def save(self, path):
        """Salva vocab (vocab.json) e idf (idf.npy) na pasta path."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=4)
        np.save(path / "idf.npy", self.idf)

    @classmethod
    def load(cls, path):
        """Carrega um Indexer salvo com save(), sem refazer o fit."""
        path = Path(path)
        indexer = cls()
        with open(path / "vocab.json", encoding="utf-8") as f:
            indexer.vocab = json.load(f)
        indexer.idf = np.load(path / "idf.npy")
        return indexer


def normalize(text: str) -> str:
    """Normaliza o texto."""
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace(".", " ")
    text = text.replace(",", " ")
    text = text.replace("!", " ")
    text = text.replace("?", " ")
    text = text.replace(":", " ")
    text = text.replace(";", " ")
    text = text.replace("-", " ")
    text = text.replace("(", " ")
    text = text.replace(")", " ")
    text = text.replace('"', " ")
    text = text.replace("'", " ")
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    return text


def tokenize(text: str) -> list[str]:
    """Tokeniza o texto."""
    text = normalize(text)
    tokens = text.split()
    return tokens


## Corpus: vetor de strings (list[str])
def vocabulary(corpus: list[str]) -> dict[str, int]:
    """Constroi o vocabulário a partir do corpus."""
    vocab = {}
    for frase in corpus:
        for token in tokenize(frase):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def compute_idf(corpus: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Computa o IDF a partir do corpus e do vocabulário.
    IDF: idf(t) = log((N + 1) / (df(t) + 1)) + 1
    IDF representa a importância de um termo no corpus.
    Termos raros têm IDF alto, termos comuns têm IDF baixo.
    """
    N = len(corpus)
    V = len(vocab)
    idf = np.zeros(V)
    for token, index in vocab.items():
        df = sum(1 for frase in corpus if token in tokenize(frase))
        idf[index] = np.log((N + 1) / (df + 1)) + 1
    return idf


def tf(tokens: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Computa o TF a partir dos tokens e do vocabulário.
    TF: tf(t, d) = (número de vezes que t aparece em d)
    TF representa a frequência de um termo em um documento.
    """
    V = len(vocab)
    tf_vector = np.zeros(V)
    for token in tokens:
        if token in vocab:
            index = vocab[token]
            tf_vector[index] += 1
    return tf_vector


def tfidf(tokens: list[str], vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    """Computa o TF-IDF a partir dos tokens, do vocabulário e do IDF.
    TF-IDF: tfidf(t, d) = tf(t, d) * idf(t)
    TF-IDF representa a importância de um termo em um documento.
    """
    tf_vector = tf(tokens, vocab)
    tfidf_vector = tf_vector * idf
    return tfidf_vector


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Normaliza o vetor v usando a norma L2."""
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computa a similaridade entre dois vetores usando o produto interno."""
    return np.dot(vec1, vec2)
