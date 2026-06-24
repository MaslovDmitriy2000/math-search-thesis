# math-cross-encoder-v2.0

Fine-tuned cross-encoder reranker for mathematical information retrieval.

- Base model: `Qwen/Qwen3-Reranker-0.6B` (Apache 2.0), ~600M parameters.
- Fine-tuned on 8,580 (query, document) pairs built from the MIRB ProofWikiQA
  and StacksQA training splits (positives from relevance judgements, BM25-mined
  hard negatives, 1:4 positive-to-negative ratio).
- Training recipe: see `scripts/train_reranker.py`.
- License: Apache 2.0.

## Weights

The weights are published as an asset on the GitHub Release of this repository
(`model.safetensors` in bf16, plus `config.json` and the tokenizer files).
Download them from the Releases page and load with:

    from sentence_transformers import CrossEncoder
    model = CrossEncoder("path/to/downloaded/model-dir", max_length=512)
    score = model.predict([(query_text, document_text)])

The weights are not stored in the git tree itself (they exceed the regular
file-size limit); the Release asset is the canonical download.
