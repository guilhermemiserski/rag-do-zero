"""RAG sem framework: chunking -> embeddings -> busca vetorial -> resposta com citações.

Uso:
  python rag.py index                 # lê docs/ e salva o índice em index/
  python rag.py ask "quantos dias de férias posso vender?"
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

EMBED_MODEL = "intfloat/multilingual-e5-small"  # 118M params, multilíngue, roda em CPU
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
INDEX = Path("index")
MAX_CHARS = 500


def chunk(text: str, source: str) -> list[dict]:
    """Agrupa parágrafos até MAX_CHARS, repetindo o último parágrafo no chunk seguinte (overlap).

    Cada chunk carrega o título do documento: sem isso, "pode ser dividido em 3 períodos"
    perde o contexto de que se trata de FÉRIAS e a busca erra.
    """
    title, *paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    title = title.lstrip("# ")
    chunks, cur = [], []
    for p in paras:
        if cur and len("\n".join(cur + [p])) > MAX_CHARS:
            chunks.append(cur)
            cur = cur[-1:]  # overlap de 1 parágrafo
        cur.append(p)
    if cur:
        chunks.append(cur)
    return [{"source": source, "text": f"{title}\n" + "\n".join(c)} for c in chunks]


_model = None


def embed(texts: list[str], kind: str) -> np.ndarray:
    # O E5 foi treinado com prefixos: "query: " para perguntas, "passage: " para documentos.
    # Esquecer isso derruba a qualidade da busca sem dar erro nenhum.
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL)
    return _model.encode([f"{kind}: {t}" for t in texts], normalize_embeddings=True)


def build_index(docs_dir="docs"):
    chunks = [c for f in sorted(Path(docs_dir).glob("*.md")) for c in chunk(f.read_text(encoding="utf-8"), f.name)]
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", embed([c["text"] for c in chunks], "passage"))
    (INDEX / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chunks)} chunks indexados")


def search(query: str, k=4) -> list[dict]:
    # ponytail: busca exata O(n) em numpy; troque por FAISS/pgvector acima de ~1M chunks
    vectors = np.load(INDEX / "vectors.npy")
    chunks = json.loads((INDEX / "chunks.json").read_text(encoding="utf-8"))
    scores = vectors @ embed([query], "query")[0]  # vetores normalizados: produto escalar = cosseno
    return [{**chunks[i], "score": float(scores[i])} for i in np.argsort(-scores)[:k]]


SYSTEM = """Você responde dúvidas de colaboradores usando SOMENTE as fontes fornecidas.
Cite as fontes no formato [1], [2] logo após cada afirmação.
Se a resposta não estiver nas fontes, diga que não encontrou. Nunca invente."""


def answer(query: str) -> str:
    import anthropic

    hits = search(query)
    fontes = "\n\n".join(f"[{i + 1}] ({h['source']})\n{h['text']}" for i, h in enumerate(hits))
    r = anthropic.Anthropic().beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low"},  # pergunta simples sobre texto curto: pensar muito só custa
        system=SYSTEM,
        messages=[{"role": "user", "content": f"<fontes>\n{fontes}\n</fontes>\n\nPergunta: {query}"}],
    )
    if r.stop_reason == "refusal":
        return "(o modelo recusou a pergunta)"
    texto = "".join(b.text for b in r.content if b.type == "text")
    return texto + "\n\nFontes:\n" + "\n".join(f"  [{i + 1}] {h['source']} (score {h['score']:.2f})" for i, h in enumerate(hits))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["index"]:
            build_index()
        case ["ask", *q] if q:
            print(answer(" ".join(q)))
        case _:
            print(__doc__)
