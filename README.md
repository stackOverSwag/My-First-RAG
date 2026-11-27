# RAG Student Support Assistant

A Retrieval-Augmented Generation (RAG) system that answers student questions from a university's own policy documents, plus a set of controlled experiments on how design choices (chunk size, top-k, embedding model, prompt) affect retrieval and answer quality.

Built from a university course practical, then extended with fixes, a reusable evaluation harness and an improved prompt.

**Stack:** Python · Sentence Transformers (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`) · ChromaDB · Google Gemini API (`gemini-flash-lite-latest`) · pandas · Google Colab

## How it works

```
question ─► embed (MiniLM) ─► ChromaDB cosine search ─► top-k chunks ─► Gemini prompt ─► grounded answer + sources
```

- **Knowledge base:** 8 fictional university policy documents (assignments, extensions, library, IT, attendance, assessment, academic integrity, wellbeing), split into overlapping word chunks.
- **Retrieval:** chunk embeddings stored in a persistent ChromaDB collection with cosine distance.
- **Generation:** Gemini answers only from the retrieved context, cites document IDs and refuses when the documents don't contain the answer. Temperature 0 for reproducible evaluation.

## Evaluation

26 test questions: direct, reworded, multi-document, not covered, missing detail, mixed and false-premise.

- **Retrieval metrics:** accuracy (≥1 relevant document in top-k), all relevant documents found, MRR
- **Answer quality:** manual 0/1/2 scoring for correctness, grounding and completeness

### Results

| Config | Chunk / overlap | Top-k | Retrieval acc | All docs found | MRR | Answer score |
|---|---|---|---|---|---|---|
| A | 50 / 10 | 3 | 100% | 81.8% | 0.939 | 1.86 |
| **B (best)** | **100 / 20** | **3** | **100%** | **90.9%** | **0.955** | **1.93** |
| C | 200 / 40 | 3 | 90.9% | 90.9% | 0.909 | 1.79 |
| D | 100 / 20 | 1 | 90.9% | 63.6% | 0.909 | 1.64 |
| E | 100 / 20 | 5 | 100% | 90.9% | 0.955 | 1.93 |

| Embedding model | Dims | Params | Query time | MRR |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | 22.7M | 21 ms | 0.955 |
| all-mpnet-base-v2 | 768 | 109.5M | 106 ms | 1.000 |

**Hallucination tests:** 12/12 passed, with no invented fees, penalties, durations or percentages, and both false premises corrected.

### Key findings

- **Chunk size trades precision against diversity.** Small chunks let one document fill all top-k slots; whole-document chunks dilute specific details.
- **A distance threshold can't detect unanswerable questions here:** an unanswerable question scored 0.408, a correct match 0.863.
- **Same metrics, different failures:** mpnet fixed two questions MiniLM got wrong but broke one ("ChatGPT" matched to the IT guide).
- **Retrieval and generation fail separately:** the LLM sometimes ignored a correctly retrieved second document.
- **An improved prompt (v2)** removed fake source citations on refusals (3/3 → 0/3) and made the model use the second document when it was retrieved, with no accuracy loss. Side effect: unprompted "not covered" disclaimers.

### Fixes to the original practical code

- The chunking loop produced a redundant extra chunk.
- `upsert` left stale chunks when the configuration changed, so the collection is now rebuilt from scratch.
- Retrieval-only evaluation mode, so experiments run in about a second instead of minutes of LLM calls.

## Run it

1. Open `rag_student_support.ipynb` in Google Colab.
2. Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com) and add it under Colab **Secrets** as `GEMINI_API_KEY`.
3. Run the setup cells top to bottom. The experiment cells make many API calls; on the free tier, expect occasional `ServerError`s and retry those rows with `add_answers`.

## Limitations

Small knowledge base (8 short documents) and test set (26 questions), single runs, answers scored by one person, and free-tier model variability.
