# math-search-thesis

Code and evaluation scripts accompanying a master's thesis on a neural approach
to mathematical information retrieval. The thesis system pairs a hybrid
candidate retriever (BM25 plus a multilingual dense encoder) with a fine-tuned
cross-encoder reranker and a slogan-augmented lexical channel.

This repository contains the core, self-contained pieces:

- `src/eval/metrics.py` - information-retrieval metrics (nDCG@k, P@k, MRR, MAP).
- `src/opt_indexer/` - LaTeX to operator-tree tokenization and generation of
  equivalent-formula rewrites (for robustness probing).
- `src/common/` - path and logging helpers.
- `scripts/eval_bm25_mirb.py` - BM25 retrieval evaluation on the MIRB
  ProofWikiQA dataset.
- `scripts/train_reranker.py` - the cross-encoder reranker training recipe.
- `scripts/slogan_generation.py` - batch slogan generation via an
  OpenAI-compatible LLM endpoint.
- `scripts/tokenizer_audit.py` - tokenizer fragmentation audit for candidate
  base models.
- `tests/` - unit tests for the metrics and path helpers.
- `models/MODEL.md` - how to obtain the released reranker weights.

## Setup

Requires Python 3.11. Dependencies are declared in `pyproject.toml`.

    uv sync
    uv run pytest

## License

MIT for the code (see `LICENSE`). The released model weights are under
Apache 2.0 (see `models/MODEL.md`).
