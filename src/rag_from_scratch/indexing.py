"""Indexação: mensagem (str) -> vetor (np.ndarray).

Você implementa. Passos (ver README do chat):
  1. normalize(text)          -> str
  2. tokenize(text)           -> list[str]
  3. build_vocab(corpus)      -> dict[str, int]       (fit)
  4. compute_idf(corpus,vocab)-> np.ndarray [V]       (fit)
  5. tf(tokens, vocab)        -> np.ndarray [V]
  6. tfidf = tf * idf
  7. l2_normalize(v)          -> np.ndarray [V]
  8. embed(message)           -> np.ndarray [V]       (transform)
"""
import unicodedata

import numpy as np  # noqa: F401


def normalize(text: str) -> str:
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
    text = normalize(text)
    tokens = text.split()
    return tokens
  
text = str(input("Digite uma frase: "))
tokens = tokenize(text)
print(tokens)
