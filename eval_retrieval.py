"""Mede a qualidade da BUSCA (sem gastar API): Hit@k e MRR.

Se o trecho certo não é recuperado, nem o melhor LLM do mundo acerta a resposta.
Uso: python eval_retrieval.py   (rode `python rag.py index` antes)
"""
import json

from rag import search

K = 4


def metrics(ranks: list[int | None], k=K) -> dict:
    """ranks: posição (1-based) da fonte correta em cada pergunta, ou None se não veio."""
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,  # Mean Reciprocal Rank: premia acertar cedo
    }


def main():
    with open("questions.jsonl", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    ranks = []
    for q in qs:
        sources = [h["source"] for h in search(q["pergunta"], k=K)]
        rank = sources.index(q["fonte"]) + 1 if q["fonte"] in sources else None
        ranks.append(rank)
        print(f"{'[ok]' if rank == 1 else f'[#{rank}]' if rank else '[--]'} {q['pergunta']}  ->  {sources[0]}")
    print("\n" + "  ".join(f"{k}={v:.2f}" for k, v in metrics(ranks).items()))


if __name__ == "__main__":
    assert metrics([1, 2, None, 1], k=4) == {"hit@1": 0.5, "hit@4": 0.75, "mrr": 0.625}
    main()
