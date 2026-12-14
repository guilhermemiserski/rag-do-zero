<div align="center">

# 🔎 RAG do Zero

**Retrieval-Augmented Generation sem LangChain e sem banco vetorial: ~100 linhas de Python para entender cada peça.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Embeddings](https://img.shields.io/badge/embeddings-multilingual--e5-FFD21E)
![NumPy](https://img.shields.io/badge/busca-NumPy-013243?logo=numpy)
![Claude](https://img.shields.io/badge/Claude-respostas_com_citação-D97757)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

```text
$ python rag.py ask "posso vender minhas férias?"

Sim. Você pode vender até 10 dias de férias (abono pecuniário), e a solicitação
deve ser feita junto com o pedido de férias [1].

Fontes:
  [1] ferias.md (score 0.89)
  [2] ferias.md (score 0.86)
  ...
```

## 💡 Por que "do zero"?

Frameworks são ótimos até a busca começar a trazer o trecho errado e você não saber por quê. Este projeto expõe cada etapa de um RAG para que você consiga **depurar e melhorar** um de verdade:

```mermaid
flowchart LR
    subgraph Indexação
        D[📄 docs/*.md] --> C[✂️ chunking<br/>+ título + overlap] --> E[🔢 embeddings<br/>passage:]
        E --> I[(vectors.npy)]
    end
    subgraph Pergunta
        Q[❓ pergunta] --> QE[🔢 embedding<br/>query:] --> S[📐 cosseno<br/>top-k]
        I --> S --> P[🧩 prompt com<br/>fontes numeradas] --> L[🧠 Claude] --> A[✅ resposta + citações]
    end
```

A base de conhecimento de exemplo é o manual de RH de uma empresa fictícia (férias, home office, reembolso, onboarding). Troque pelos seus `.md`.

## 🚀 Como rodar

```bash
git clone https://github.com/guilhermemiserski/rag-do-zero && cd rag-do-zero
pip install -r requirements.txt

python rag.py index              # indexa docs/ (roda em CPU, sem API)
python eval_retrieval.py         # mede a busca: Hit@1, Hit@4, MRR (sem API)

export ANTHROPIC_API_KEY=sk-ant-...
python rag.py ask "qual o limite de hotel em São Paulo?"
```

## 📊 Avaliação da busca

`eval_retrieval.py` roda 14 perguntas escritas **com palavras diferentes das dos documentos** ("VR" em vez de "vale-refeição", "cerveja" em vez de "bebidas alcoólicas") e mede se o trecho certo foi recuperado:

| métrica | o que mede | resultado |
|---|---|---|
| Hit@1 | o primeiro resultado é do documento certo | **0.86** |
| Hit@4 | o documento certo está entre os 4 enviados ao LLM | **1.00** |
| MRR | quão cedo o documento certo aparece (1.0 = sempre em 1º) | **0.90** |

As 2 perguntas que não vieram em 1º lugar ("Quais dias tenho que ir ao escritório?", "Posso passar dois meses trabalhando de Portugal?") caíram em `ferias.md`: a busca semântica confunde *ausência do escritório* com *férias*. Esse é o caso clássico em que **busca híbrida (BM25 + embeddings)** ajuda. Veja os próximos passos.

> **Por que avaliar a busca separado?** Se o trecho certo não chega ao prompt, nem o melhor LLM do mundo acerta. E essa avaliação roda grátis, sem API.

## 🧠 O que você aprende lendo este código

| Conceito | Onde ver | Por que importa |
|---|---|---|
| **Chunking com overlap** | `chunk()` | Trechos pequenos o bastante para serem precisos e com sobreposição para não cortar uma ideia ao meio. |
| **Contextual chunking** | título em cada chunk | "Pode ser dividido em 3 períodos" sem o título "Férias" é ambíguo. Uma linha de código melhora muito a busca. |
| **Embeddings assimétricos** | prefixos `query:` / `passage:` | Modelos E5 foram treinados assim. Esquecer os prefixos piora a busca sem gerar erro. |
| **Busca vetorial na unha** | `search()` | Vetores normalizados + produto escalar = similaridade de cosseno. É isso que um banco vetorial faz (com índices aproximados). |
| **Quando NÃO usar banco vetorial** | comentário `ponytail:` | NumPy faz busca exata em milhares de chunks em milissegundos. FAISS/pgvector só compensam em outra escala. |
| **Grounding e anti-alucinação** | `SYSTEM` | "Use somente as fontes" e "diga que não encontrou" são instruções explícitas, não esperança. |
| **Citações** | fontes numeradas `[n]` | Respostas verificáveis. O usuário confere a fonte. |
| **Métricas de retrieval** | `eval_retrieval.py` | Hit@k e MRR são o vocabulário de qualquer entrevista sobre RAG. |
| **Controle de custo** | `effort: "low"` | Pergunta simples sobre texto curto não precisa de raciocínio longo. |

## 🔭 Próximos passos

- [ ] **Busca híbrida:** combinar BM25 (palavra exata) + embeddings com Reciprocal Rank Fusion
- [ ] **Reranker:** cross-encoder para reordenar o top-20
- [ ] Avaliar a **resposta final** com LLM-as-judge (veja o repo `llm-evals-judge`)
- [ ] Suporte a PDF
- [ ] API com FastAPI + interface de chat

## 📄 Licença

MIT
