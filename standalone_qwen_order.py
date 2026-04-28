"""Order-invariance probe: do 3 distinct questions produce the same answer
each, regardless of which other questions share the batch?

Hypothesis under test: vLLM batches multiple requests into one forward pass.
Even at temp=0 with fixed seed, the position of a request within the batch
*might* affect the FP arithmetic (reduce order), changing the output.

Method:
  - Define 3 distinct prompts Q1, Q2, Q3 (3 different breaks on R2)
  - Generate 6 permutations of [Q1, Q2, Q3] and fire each as a concurrent
    batch of 3
  - For each Qi: collect the answer it produced in each batch
  - Check determinism per question (all answers identical regardless of position)

Usage:
  python experiments/break_pipeline_e2e/standalone_qwen_order.py \
      --base-url http://118.138.236.199:8000/v1 \
      --model 'Qwen/Qwen2.5-7B-Instruct'
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import httpx


SYSTEM = """\
You are a forensic code analyst. Given a small Java code slice, write a single
self-contained CodeQL .ql query that — when run on a CALLER-side database —
finds every method call to the given lib API and emits the SOURCE EXPRESSION
that defines the value passed at the chosen argument index. Use local
DataFlow to walk back to the defining expression and filter out reflexive
VarAccess so we only emit meaningful sources.

Output: ONE YAML block exactly in the schema shown. No prose outside the YAML.
"""


def _user_template(java_slice: str, target_pkg: str, target_class: str,
                   target_method: str, arg_idx: int) -> str:
    return f"""\
Java slice (this is the lib API; we want to resolve callers passing into it):

```java
{java_slice}
```

The lib API of interest: `{target_pkg}.{target_class}.{target_method}`.
Argument {arg_idx} of that method is the caller-controlled value of interest.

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


# Three GENUINELY DIFFERENT lib APIs — each requires a distinct resolver:
#   Q1: lib.A.m(String) — arg 0 (class name for reflection)
#   Q2: lib.B.register(Runnable) — arg 0 (callback handler)
#   Q3: lib.C.load(Class<?>, int) — arg 1 (the int index, NOT arg 0)
# Different fqn AND different arg_idx ensures the model produces 3 distinct
# ql files (different hasQualifiedName tokens, different getArgument(N)).

SLICE_A = """\
package lib;
import java.lang.reflect.Method;

public class A {
    public void m(String p) throws Exception {
        Class<?> c = Class.forName(p);
        Method r = c.getMethod("a");
        r.invoke(c.getDeclaredConstructor().newInstance());
    }
}"""

SLICE_B = """\
package lib;

public class B {
    private Runnable handler;

    public void register(Runnable h) {
        this.handler = h;
    }

    public void fire() {
        handler.run();
    }
}"""

SLICE_C = """\
package lib;

public class C {
    public Object load(Class<?> type, int slot) throws Exception {
        return type.getMethod("get", int.class).invoke(null, slot);
    }
}"""

QUESTIONS = {
    "Q1": _user_template(SLICE_A, "lib", "A", "m", 0),
    "Q2": _user_template(SLICE_B, "lib", "B", "register", 0),
    "Q3": _user_template(SLICE_C, "lib", "C", "load", 1),
}


def call_one(qid: str, user: str, *, base_url: str, model: str,
             api_key: str | None, seed: int, temperature: float,
             max_tokens: int) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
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
    text = body["choices"][0]["message"]["content"]
    return {
        "qid": qid,
        "text": text,
        "hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "duration": round(time.time() - t0, 2),
    }


def fire_batch(perm: list[str], **kw) -> list[dict]:
    """Fire `perm` (list of qids) concurrently. Return results in original perm order."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(perm)) as ex:
        # Submit in perm order — but as_completed loses order, so wrap with index
        future_to_pos = {
            ex.submit(call_one, qid, QUESTIONS[qid], **kw): pos
            for pos, qid in enumerate(perm)
        }
        out: list[dict | None] = [None] * len(perm)
        for fut in concurrent.futures.as_completed(future_to_pos):
            pos = future_to_pos[fut]
            r = fut.result()
            r["batch_position"] = pos
            out[pos] = r
        return [o for o in out if o is not None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://118.138.236.199:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--api-key", default="dummy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--all-permutations", action="store_true",
                   help="run all 6 permutations of (Q1,Q2,Q3) instead of 3")
    p.add_argument("--output-dir", default="libraries/standalone-qwen-order")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        base_url=args.base_url, model=args.model, api_key=args.api_key,
        seed=args.seed, temperature=args.temperature, max_tokens=args.max_tokens,
    )

    qids = list(QUESTIONS.keys())
    if args.all_permutations:
        perms = list(itertools.permutations(qids))
    else:
        # 3 cyclic permutations enough for a quick check
        perms = [
            (qids[0], qids[1], qids[2]),
            (qids[1], qids[2], qids[0]),
            (qids[2], qids[0], qids[1]),
        ]
    perms = [list(p) for p in perms]

    print(f"[setup] model={args.model}  seed={args.seed}  temp={args.temperature}")
    print(f"[setup] batches={len(perms)} × {len(qids)} concurrent / batch")
    print()

    # answers_by_qid: qid -> list of (perm_index, position_in_batch, hash, text_path)
    answers_by_qid: dict[str, list[dict]] = {q: [] for q in qids}
    all_results: list[dict] = []

    for pi, perm in enumerate(perms):
        print(f"[batch {pi+1}/{len(perms)}] order = {perm}")
        results = fire_batch(perm, **common)
        for r in results:
            (out_dir / f"batch_{pi+1}_pos_{r['batch_position']+1}_{r['qid']}.txt").write_text(
                r["text"], encoding="utf-8"
            )
            answers_by_qid[r["qid"]].append({
                "perm_index": pi + 1,
                "perm": perm,
                "position": r["batch_position"] + 1,
                "hash": r["hash"],
                "duration": r["duration"],
            })
            all_results.append({
                "perm_index": pi + 1,
                "qid": r["qid"],
                "position_in_batch": r["batch_position"] + 1,
                "hash": r["hash"],
            })
            print(f"   pos {r['batch_position']+1}: {r['qid']} → hash={r['hash']}  dt={r['duration']}s")
        print()

    # ── Per-question determinism analysis ──
    print("=" * 70)
    print("[per-question analysis]")
    summary: dict[str, dict] = {}
    for qid in qids:
        records = answers_by_qid[qid]
        hashes = [r["hash"] for r in records]
        counts: dict[str, int] = {}
        for h in hashes:
            counts[h] = counts.get(h, 0) + 1
        unique = len(counts)
        marker = "✅" if unique == 1 else "⚠️"
        # Position analysis: did the same hash always appear at any specific position?
        pos_to_hashes: dict[int, set[str]] = {}
        for r in records:
            pos_to_hashes.setdefault(r["position"], set()).add(r["hash"])
        position_consistent = all(len(s) == 1 for s in pos_to_hashes.values())
        positions_summary = ", ".join(
            f"pos{pos}={list(hs)[0] if len(hs) == 1 else f'multi:{hs}'}"
            for pos, hs in sorted(pos_to_hashes.items())
        )
        print(f"  {marker} {qid}: {unique} unique hash(es) across {len(records)} batches  → {counts}")
        if unique > 1:
            print(f"     position breakdown: {positions_summary}")
        summary[qid] = {
            "n_batches": len(records),
            "unique_hashes": unique,
            "counts": counts,
            "by_position": {str(p): list(hs) for p, hs in pos_to_hashes.items()},
        }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps({
        "config": {"model": args.model, "seed": args.seed,
                   "temperature": args.temperature, "n_perms": len(perms)},
        "per_question": summary,
        "all_results": all_results,
        "perms": perms,
    }, indent=2), encoding="utf-8")
    print(f"\n[wrote] {summary_path}")

    print()
    print("[interpretation]")
    all_unique_one = all(s["unique_hashes"] == 1 for s in summary.values())
    if all_unique_one:
        print("  ✅ ORDER-INVARIANT — each question has a single answer regardless of")
        print("     batch position. vLLM's batched forward pass is bit-identical")
        print("     for these prompt sizes at this concurrency.")
    else:
        bad = [q for q, s in summary.items() if s["unique_hashes"] > 1]
        print(f"  ❌ Order-dependent: {bad} produced multiple answers depending on")
        print(f"     batch composition. Forensic claim 'bit-identical replay' must")
        print(f"     fix the batch (or use AST-level hash, not text hash).")


if __name__ == "__main__":
    sys.exit(main() or 0)
