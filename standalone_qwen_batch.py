"""Batch-invariance probe: does vLLM batch scheduling break determinism?

When --max-num-seqs > 1, multiple requests can share a forward pass. The
matrix-multiply reduction order may differ between batch sizes, producing
non-bit-identical logits. At temp=0 the argmax is usually robust, but close
logits CAN flip a token, changing the whole continuation.

This script compares THREE conditions:
  serial      — N requests fired one at a time (effective batch size = 1)
  concurrent  — N requests fired simultaneously (batch up to --max-num-seqs)
  cross       — serial[0] vs concurrent[0]

For each condition: report unique-hash count and which hashes won.

Usage (assuming vLLM started with --max-num-seqs 8):
  python experiments/break_pipeline_e2e/standalone_qwen_batch.py \
      --base-url http://118.138.236.199:8000/v1 \
      --model 'Qwen/Qwen2.5-7B-Instruct' \
      --concurrency 8 --runs-per-mode 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx


CLASS_A_SOURCE = """
package lib;

import java.lang.reflect.Method;

public class A {
    public void m(String p) throws Exception {
        Class<?> c = Class.forName(p);
        Method r = c.getMethod("a");
        r.invoke(c.getDeclaredConstructor().newInstance());
    }
}
""".strip()


# Reuse L0 prompt (full worked example) — strongest constraint, most likely
# to be batch-invariant. If THIS is non-deterministic under batching, weaker
# prompts will be too.

SYSTEM = """\
You are a forensic code analyst. Given a small Java code slice, write a single
self-contained CodeQL .ql query that — when run on a CALLER-side database —
finds every method call to the given lib API and emits the SOURCE EXPRESSION
that defines the value passed at the chosen argument index. Use local
DataFlow to walk back to the defining expression and filter out reflexive
VarAccess so we only emit meaningful sources.

Output: ONE YAML block exactly in the schema shown. No prose outside the YAML.
"""

USER = """\
Java slice (this is the lib API; we want to resolve callers passing into it):

```java
{source}
```

The break of interest: `Class.forName(p)` at line 7 of `lib.A.m(String)`.
Argument 0 of `lib.A.m` is the caller-controlled class name.

Produce the resolver in this exact YAML shape:

```yaml
expected_source_kind: "string_literal | class_literal_or_string | any"
ql: |
  import java
  import semmle.code.java.dataflow.DataFlow

  from MethodCall mc, Expr source
  where
    mc.getMethod().hasQualifiedName("<pkg>", "<Class>", "<method>") and
    DataFlow::localExprFlow(source, mc.getArgument(<idx>)) and
    not source instanceof VarAccess
  select
    mc.getEnclosingCallable().getDeclaringType().getQualifiedName()
      + "." + mc.getEnclosingCallable().getStringSignature() as caller_method,
    mc.getLocation().getStartLine() as call_line,
    source
```

Substitute <pkg>, <Class>, <method>, <idx> with the actual values for THIS lib
API. Output the YAML only.
"""


def call_once(*, base_url: str, model: str, api_key: str | None,
              seed: int, temperature: float, max_tokens: int,
              tag: str = "") -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.format(source=CLASS_A_SOURCE)},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    url = base_url.rstrip("/") + "/chat/completions"
    t0 = time.time()
    with httpx.Client(timeout=300) as cli:
        resp = cli.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
    dt = time.time() - t0
    text = body["choices"][0]["message"]["content"]
    return {
        "tag": tag,
        "text": text,
        "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "duration": dt,
        "tokens_in": body.get("usage", {}).get("prompt_tokens"),
        "tokens_out": body.get("usage", {}).get("completion_tokens"),
        "raw": body,
    }


def fire_serial(n: int, **kw) -> list[dict]:
    out = []
    for i in range(n):
        out.append(call_once(tag=f"serial_{i+1}", **kw))
    return out


def fire_concurrent(n: int, **kw) -> list[dict]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futures = [ex.submit(call_once, tag=f"conc_{i+1}", **kw) for i in range(n)]
        return [f.result() for f in concurrent.futures.as_completed(futures)]


def hash_distribution(results: list[dict]) -> tuple[int, dict[str, int]]:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["hash"]] = counts.get(r["hash"], 0) + 1
    return len(counts), counts


def write_out(results: list[dict], dirp: Path):
    dirp.mkdir(parents=True, exist_ok=True)
    for r in results:
        (dirp / f"{r['tag']}.txt").write_text(r["text"], encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://118.138.236.199:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--api-key", default="dummy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--concurrency", type=int, default=8,
                   help="number of concurrent requests (should match server's --max-num-seqs)")
    p.add_argument("--runs-per-mode", type=int, default=8,
                   help="how many requests per mode (serial / concurrent)")
    p.add_argument("--output-dir", default="libraries/standalone-qwen-batch")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] base_url={args.base_url}  model={args.model}")
    print(f"[setup] seed={args.seed}  temp={args.temperature}")
    print(f"[setup] runs_per_mode={args.runs_per_mode}  concurrency={args.concurrency}")
    print()

    common = dict(
        base_url=args.base_url, model=args.model, api_key=args.api_key,
        seed=args.seed, temperature=args.temperature, max_tokens=args.max_tokens,
    )

    # ── Serial(基线:每次 batch=1)──
    print(f"[serial] firing {args.runs_per_mode} sequential requests...")
    t0 = time.time()
    ser = fire_serial(args.runs_per_mode, **common)
    ser_dt = time.time() - t0
    write_out(ser, out_dir / "serial")
    n_unique_ser, counts_ser = hash_distribution(ser)
    print(f"[serial] done in {ser_dt:.1f}s  unique={n_unique_ser}/{len(ser)}  counts={counts_ser}")
    print()

    # ── Concurrent(测试:--concurrency 个并发)──
    print(f"[concurrent] firing {args.concurrency} simultaneous requests...")
    t0 = time.time()
    con = fire_concurrent(args.concurrency, **common)
    con_dt = time.time() - t0
    write_out(con, out_dir / "concurrent")
    n_unique_con, counts_con = hash_distribution(con)
    print(f"[concurrent] done in {con_dt:.1f}s  unique={n_unique_con}/{len(con)}  counts={counts_con}")
    print()

    # ── Cross-check ──
    ser_hashes = {r["hash"] for r in ser}
    con_hashes = {r["hash"] for r in con}
    overlap = ser_hashes & con_hashes
    only_ser = ser_hashes - con_hashes
    only_con = con_hashes - ser_hashes

    print("=" * 70)
    print("[verdict]")
    print(f"  serial      : {n_unique_ser} unique hash(es) across {len(ser)} runs")
    print(f"  concurrent  : {n_unique_con} unique hash(es) across {len(con)} runs")
    print(f"  shared      : {len(overlap)} hash(es) appear in both modes")
    if only_ser:
        print(f"  serial-only : {len(only_ser)}  ({list(only_ser)})")
    if only_con:
        print(f"  conc-only   : {len(only_con)}  ({list(only_con)})")

    summary = {
        "config": {
            "model": args.model,
            "seed": args.seed,
            "temperature": args.temperature,
            "concurrency": args.concurrency,
            "runs_per_mode": args.runs_per_mode,
        },
        "serial": {
            "n_runs": len(ser),
            "duration_sec": round(ser_dt, 2),
            "unique_hashes": n_unique_ser,
            "counts": counts_ser,
            "hashes": [r["hash"] for r in ser],
        },
        "concurrent": {
            "n_runs": len(con),
            "duration_sec": round(con_dt, 2),
            "unique_hashes": n_unique_con,
            "counts": counts_con,
            "hashes": [r["hash"] for r in con],
        },
        "cross": {
            "shared": sorted(overlap),
            "only_serial": sorted(only_ser),
            "only_concurrent": sorted(only_con),
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[wrote] {summary_path}")

    # ── Plain-English verdict ──
    print()
    print("[interpretation]")
    if n_unique_ser == 1 and n_unique_con == 1 and overlap == ser_hashes == con_hashes:
        print("  ✅ FULLY BATCH-INVARIANT — same hash whether serial or concurrent")
        print("     forensic claim 'bit-identical replay' holds at any concurrency")
    elif n_unique_ser == 1 and n_unique_con == 1 and not overlap:
        print("  ⚠️ batch effect detected — serial and concurrent give DIFFERENT but each-internally-stable hashes")
        print("     reproducibility holds within a fixed batch size; not across batch sizes")
    elif n_unique_con > 1:
        print(f"  ❌ INTRA-BATCH non-determinism — {n_unique_con} variants in {len(con)} concurrent runs")
        print("     even at temp=0 + seed fixed, batch scheduling produces different outputs")
    elif n_unique_ser > 1:
        print(f"  ❌ SERIAL non-determinism — {n_unique_ser} variants in {len(ser)} serial runs")
        print("     model itself isn't deterministic at temp=0 (likely vLLM 0.19 internal)")


if __name__ == "__main__":
    sys.exit(main() or 0)
