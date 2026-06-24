"""Tokenizer fragmentation audit.

Goal: для 200 (q, gold-doc) train pairs посмотреть как ВЫБРАННЫЙ tokenizer
фрагментирует math content. Если doc-tokens фрагментируются хуже DeBERTa baseline
-> smaller model теряет capacity на subword overhead, prefer DeBERTa.

Применяется к новым кандидатам ДО fine-tune.

Usage:
    uv run python scripts/tokenizer_audit.py --models witiko/mathberta microsoft/deberta-v3-large \\
        Qwen/Qwen3-Reranker-0.6B Alibaba-NLP/gte-reranker-modernbert-base
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import re


def load_pairs(n: int = 200) -> list[tuple[str, str]]:
    """Load 200 (q, doc) pairs from v1.5 train data, picking unique qids."""
    base = Path(os.environ.get("MATHIR_DATA", "data"))
    src = next(iter(base.glob("**/math-rerank-train.jsonl")), None)
    if src is None:
        raise FileNotFoundError(
            "math-rerank-train.jsonl not found under MATHIR_DATA (default: ./data)"
        )
    print(f"  loading from {src}", flush=True)
    pairs = []
    seen_qids = set()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("label") != 1:
            continue
        qid = rec.get("qid", "")
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        pairs.append((rec.get("query_text", ""), rec.get("doc_text", "")))
        if len(pairs) >= n:
            break
    return pairs


LATEX_RX = re.compile(r"\\([a-zA-Z]+|[^a-zA-Z\s])")
MATH_TOKEN_RX = re.compile(r"\\[a-zA-Z]+|[\^_{}\[\]\\]+|\$+|\\\(|\\\)|\\\[|\\\]")


def count_math_pieces(text: str) -> int:
    """Approximate count of math-relevant tokens in raw text."""
    return len(MATH_TOKEN_RX.findall(text))


def audit_one(model_id: str, pairs: list[tuple[str, str]]) -> dict:
    """Compute tokenizer stats."""
    from transformers import AutoTokenizer
    print(f"\n--- {model_id} ---", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception as e:
        print(f"  ERROR loading: {e}", flush=True)
        return {"model": model_id, "error": str(e)[:200]}

    vocab_size = tok.vocab_size if hasattr(tok, "vocab_size") else len(tok)
    q_tok_total = 0
    q_subword_total = 0
    q_words_total = 0
    d_tok_total = 0
    d_subword_total = 0
    d_words_total = 0
    math_pieces_q = 0
    math_pieces_d = 0
    fertilities_q = []
    fertilities_d = []
    for q, d in pairs:
        # Whitespace-separated "words"
        q_words = q.split()
        d_words = d.split()
        q_words_total += len(q_words)
        d_words_total += len(d_words)
        # Tokenize
        q_ids = tok.encode(q, add_special_tokens=False)
        d_ids = tok.encode(d[:2000], add_special_tokens=False)
        q_tok_total += len(q_ids)
        d_tok_total += len(d_ids)
        # Fertility = tokens / words
        if q_words:
            fertilities_q.append(len(q_ids) / len(q_words))
        if d_words:
            fertilities_d.append(len(d_ids) / len(d_words))
        math_pieces_q += count_math_pieces(q)
        math_pieces_d += count_math_pieces(d[:2000])

    fert_q = sum(fertilities_q) / len(fertilities_q) if fertilities_q else 0.0
    fert_d = sum(fertilities_d) / len(fertilities_d) if fertilities_d else 0.0

    # Sample latex command tokenization
    sample_cmds = ["\\frac", "\\sum", "\\int", "\\alpha", "\\Omega", "\\mathbb{R}", "\\sqrt{2}",
                    "x^2", "\\to", "\\circ"]
    cmd_split = {}
    for cmd in sample_cmds:
        ids = tok.encode(cmd, add_special_tokens=False)
        try:
            decoded = [tok.decode([i]) for i in ids]
        except Exception:
            decoded = ["?" for _ in ids]
        cmd_split[cmd] = {"n_tokens": len(ids), "pieces": decoded}

    result = {
        "model": model_id,
        "vocab_size": int(vocab_size),
        "n_pairs": len(pairs),
        "avg_query_tokens": round(q_tok_total / len(pairs), 1),
        "avg_doc_tokens": round(d_tok_total / len(pairs), 1),
        "fertility_query": round(fert_q, 3),
        "fertility_doc": round(fert_d, 3),
        "math_pieces_q_total": math_pieces_q,
        "math_pieces_d_total": math_pieces_d,
        "sample_latex_tokenization": cmd_split,
    }
    print(f"  vocab_size: {vocab_size}", flush=True)
    print(f"  avg query tokens: {result['avg_query_tokens']}, doc tokens: {result['avg_doc_tokens']}", flush=True)
    print(f"  fertility (tokens/word): query={fert_q:.3f}, doc={fert_d:.3f}", flush=True)
    print(f"  sample latex tokenization:", flush=True)
    for cmd, info in cmd_split.items():
        print(f"    {cmd!r:20s} -> {info['n_tokens']} pieces: {info['pieces']}", flush=True)
    return result


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[
        "witiko/mathberta",
        "microsoft/deberta-v3-large",
        "Qwen/Qwen3-Reranker-0.6B",
        "Alibaba-NLP/gte-reranker-modernbert-base",
        "mixedbread-ai/mxbai-rerank-large-v2",
    ])
    p.add_argument("--n-pairs", type=int, default=200)
    p.add_argument("--out", default="tokenizer-audit.json")
    args = p.parse_args()

    print(f"=== Tokenizer fragmentation audit ===")
    print(f"  models: {len(args.models)}, n_pairs: {args.n_pairs}")

    pairs = load_pairs(args.n_pairs)
    print(f"  loaded {len(pairs)} (q, doc) pairs", flush=True)

    results = []
    for m in args.models:
        results.append(audit_one(m, pairs))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out}")

    # Print compact comparison table
    print(f"\n=== Comparison table ===")
    print(f"{'model':45s} {'vocab':>10s} {'qtok':>7s} {'dtok':>7s} {'q_fert':>7s} {'d_fert':>7s}")
    for r in results:
        if "error" in r:
            print(f"{r['model']:45s} ERROR")
            continue
        print(f"{r['model']:45s} {r['vocab_size']:>10d} {r['avg_query_tokens']:>7.1f} "
              f"{r['avg_doc_tokens']:>7.1f} {r['fertility_query']:>7.3f} {r['fertility_doc']:>7.3f}")


if __name__ == "__main__":
    main()
