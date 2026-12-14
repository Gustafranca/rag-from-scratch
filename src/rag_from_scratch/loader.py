"""Loader: arquivos .txt -> documentos -> chunks.

Você implementa. Passos (ver docs/r_do_rag.md, seção Loader e chunking):
  L1. load_documents(pasta)              -> list[tuple[str, str]]   (nome_arquivo, texto)
        - só arquivos .txt, em ordem alfabética
        - Path(pasta).glob("*.txt"), read_text(encoding="utf-8")
  L2. chunk(texto, max_palavras=200, overlap=40) -> list[str]
        - parágrafos = blocos separados por linha em branco ("\\n\\n")
        - junta parágrafos inteiros enquanto couber em max_palavras
        - próximo chunk começa com as últimas `overlap` palavras do anterior
        - parágrafo maior que o limite: quebra por palavras
        - overlap >= max_palavras: ValueError
        - texto vazio: []

Uso:
  for nome, texto in load_documents("data/raw"):
      for pedaco in chunk(texto):
          ...
"""

from pathlib import Path


def load_documents(pasta: str) -> list[tuple[str, str]]:
    folder = Path(pasta)
    documentos = []
    for arquivo in sorted(folder.glob("*.txt")):
        texto = arquivo.read_text(encoding="utf-8")
        documentos.append((arquivo.name, texto))
    return documentos


def chunk(texto: str, max_palavras: int = 200, overlap: int = 40) -> list[str]:
    if overlap >= max_palavras:
        raise ValueError("overlap must be less than max_palavras")

    chunks = []
    atual = []  # palavras do chunk em construção
    tem_novidade = False  # atual tem algo além do overlap?

    def fechar():
        nonlocal atual, tem_novidade
        chunks.append(" ".join(atual))
        atual = atual[-overlap:] if overlap else []
        tem_novidade = False

    for paragrafo in texto.split("\n\n"):
        palavras = paragrafo.split()
        if not palavras:
            continue

        if len(atual) + len(palavras) > max_palavras and tem_novidade:
            fechar()

        while len(atual) + len(palavras) > max_palavras:
            cabe = max_palavras - len(atual)
            atual += palavras[:cabe]
            palavras = palavras[cabe:]
            fechar()

        atual += palavras
        tem_novidade = True

    if tem_novidade:
        chunks.append(" ".join(atual))
    return chunks


if __name__ == "__main__":
    # Teste de chunking
    texto_teste = " ".join(f"palavra{i}" for i in range(1, 501))  # 500 palavras
    chunks = chunk(texto_teste, max_palavras=200, overlap=40)
    print(f"Número de chunks: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"Chunk {i + 1}: {len(c.split())} palavras")
