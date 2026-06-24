"""Standalone slogan-generation batch runner (stdlib only, no pip install).

Читает JSONL-корпус (по документу на строку), для каждой записи обращается к
OpenAI-совместимому LLM-эндпоинту и дописывает slogan в выходной JSONL.

Resumable: пропускает doc_id, уже присутствующие в выходном JSONL.
Fail-fast: при 5 подряд ошибках подключения - выход.

Запуск:
    python3 slogan_generation.py --in corpus.jsonl --out slogans.jsonl --base http://localhost:1234/v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


SYSTEM_PROMPT = (
    "You are a math educator. Read the LaTeX/text below and write a single English "
    "sentence (15-30 words) describing what concept / method / theorem it represents. "
    "Do NOT cite the formula verbatim - describe its meaning, named entities, and the "
    "method or area it belongs to. Be precise. Output ONLY the sentence, nothing else."
)


def post_chat(base: str, model: str, doc_text: str, timeout: float = 120.0) -> tuple[str | None, dict]:
    if len(doc_text) > 4000:
        doc_text = doc_text[:4000]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document:\n{doc_text}\n\nSlogan:"},
        ],
        "temperature": 0.3,
        "max_tokens": 80,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.time() - t0
        msg = data["choices"][0]["message"]["content"].strip()
        return msg, {
            "elapsed_sec": round(elapsed, 2),
            "tokens_in":  (data.get("usage") or {}).get("prompt_tokens"),
            "tokens_out": (data.get("usage") or {}).get("completion_tokens"),
        }
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        return None, {"error": f"{type(e).__name__}: {e}", "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as e:
        return None, {"error": f"{type(e).__name__}: {e}", "elapsed_sec": round(time.time() - t0, 2)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="input", required=True,
                   help="Corpus JSONL (один документ на строку, поля doc_id/title/text)")
    p.add_argument("--out", dest="output", required=True,
                   help="Output slogans JSONL (resumable)")
    p.add_argument("--base", default="http://localhost:1234/v1",
                   help="LM Studio API base URL (default: http://localhost:1234/v1)")
    p.add_argument("--model", default="qwen3-vl-8b",
                   help="Model identifier (default: qwen3-vl-8b)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--report-every", type=int, default=25)
    args = p.parse_args()

    inp = Path(args.input)
    out = Path(args.output)
    log_file = out.with_suffix(".errors.log")

    print("slogan generation runner")
    print(f"  in:    {inp}")
    print(f"  out:   {out}")
    print(f"  base:  {args.base}")
    print(f"  model: {args.model}")

    if not inp.exists():
        print(f"!!! input not found: {inp}")
        return 1

    # Resume: какие doc_id уже сделаны
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(str(json.loads(line)["doc_id"]))
            except Exception:
                pass
    print(f"  resume: {len(done)} done")

    # Pre-check API
    try:
        req = urllib.request.Request(f"{args.base}/models")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
            print(f"  pre-check OK: {len(d.get('data', []))} models reachable")
    except Exception as e:
        print(f"!!! pre-check failed: {e}")
        return 1

    # Main loop
    processed = 0
    failed = 0
    consecutive = 0
    MAX_CONS = 5
    start_t = time.time()
    last_save_t = start_t

    out.parent.mkdir(parents=True, exist_ok=True)
    with inp.open("r", encoding="utf-8") as fin, \
         out.open("a", encoding="utf-8") as fout, \
         log_file.open("a", encoding="utf-8") as flog:
        for i, line in enumerate(fin):
            if i < args.start:
                continue
            if args.limit and (i - args.start) >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            doc_id = str(rec.get("doc_id"))
            if doc_id in done:
                continue
            text = (rec.get("title", "") or "") + " - " + (rec.get("text", "") or "")
            slogan, meta = post_chat(args.base, args.model, text)
            if slogan is None:
                failed += 1
                consecutive += 1
                flog.write(f"FAIL {doc_id}: {meta.get('error','?')}\n")
                flog.flush()
                if consecutive >= MAX_CONS:
                    print(f"!!! {consecutive} consecutive failures - abort")
                    print(f"    last error: {meta.get('error','?')}")
                    return 2
                continue
            consecutive = 0
            outrec = {
                "doc_id": doc_id,
                "title":  rec.get("title", "") or "",
                "slogan": slogan,
                **meta,
            }
            fout.write(json.dumps(outrec, ensure_ascii=False) + "\n")
            fout.flush()
            processed += 1
            now = time.time()
            if processed % args.report_every == 0 or now - last_save_t > 120:
                rate = processed / max(now - start_t, 1)
                print(f"  [{i+1}] processed={processed} failed={failed} "
                      f"rate={rate*60:.1f}/min", flush=True)
                last_save_t = now

    total = time.time() - start_t
    print(f"\nDone. processed={processed} failed={failed} in {total/60:.1f} min "
          f"({processed/max(total/60,0.001):.1f}/min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
