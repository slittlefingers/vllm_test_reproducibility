"""Standalone sanity check: ask vLLM (Qwen2.5-7B-Instruct) to write a CodeQL
resolver for our R2 case, temperature=0, run twice, compare outputs.

Independent of break_pipeline. Uses the OpenAI-compatible endpoint directly via
the openai SDK (or httpx if not available).

Usage:
  python experiments/break_pipeline_e2e/standalone_qwen_check.py \
      --base-url http://localhost:8000/v1 \
      --model 'Qwen/Qwen2.5-7B-Instruct' \
      [--api-key dummy] \
      [--seed 42]
"""

from __future__ import annotations

import argparse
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


SYSTEM_PROMPT = """\
You are a forensic code analyst. Given a small Java code slice, write a single
self-contained CodeQL .ql query that — when run on a CALLER-side database —
finds every method call to the given lib API and emits the SOURCE EXPRESSION
that defines the value passed at the chosen argument index. Use local
DataFlow to walk back to the defining expression and filter out reflexive
VarAccess so we only emit meaningful sources.

Output: ONE YAML block exactly in the schema shown. No prose outside the YAML.
"""


USER_PROMPT_TEMPLATE = """\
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
              seed: int, temperature: float, max_tokens: int) -> tuple[str, dict]:
    """Single chat completion. Returns (text, raw_response_dict)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(source=CLASS_A_SOURCE)},
        ],
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    url = base_url.rstrip("/") + "/chat/completions"
    with httpx.Client(timeout=300) as cli:
        resp = cli.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return text, body


def sha256_short(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://118.138.236.199:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--api-key", default="dummy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--runs", type=int, default=2,
                   help="how many times to call for determinism check")
    p.add_argument("--output-dir", default="libraries/standalone-qwen-check")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] base_url={args.base_url}")
    print(f"[setup] model={args.model}")
    print(f"[setup] seed={args.seed}  temperature={args.temperature}")
    print(f"[setup] runs={args.runs}")
    print()

    responses: list[str] = []
    for i in range(args.runs):
        t0 = time.time()
        text, raw = call_once(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            seed=args.seed,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        dt = time.time() - t0
        h = sha256_short(text)
        responses.append(text)

        run_path = out_dir / f"run_{i+1}.txt"
        run_path.write_text(text, encoding="utf-8")
        raw_path = out_dir / f"run_{i+1}.raw.json"
        raw_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        print(f"=== RUN {i+1}/{args.runs} ===")
        print(f"  hash      = {h}")
        print(f"  duration  = {dt:.2f}s")
        print(f"  tokens_in = {raw.get('usage', {}).get('prompt_tokens')}")
        print(f"  tokens_out= {raw.get('usage', {}).get('completion_tokens')}")
        print(f"  saved     = {run_path}")
        print()
        print(text)
        print()

    print("=" * 60)
    print("[determinism]")
    hashes = [sha256_short(r) for r in responses]
    if len(set(hashes)) == 1:
        print(f"  ALL {len(responses)} runs identical (hash={hashes[0]}) ✅")
    else:
        print(f"  responses DIFFER across runs:")
        for i, h in enumerate(hashes):
            print(f"    run {i+1}: {h}")

    print()
    print("[shape check]")
    expected_phrases = [
        "import java",
        "import semmle.code.java.dataflow.DataFlow",
        "DataFlow::localExprFlow",
        "not source instanceof VarAccess",
        'hasQualifiedName("lib", "A", "m")',
    ]
    for phrase in expected_phrases:
        seen = sum(1 for r in responses if phrase in r)
        ok = "✅" if seen == len(responses) else "⚠️"
        print(f"  {ok} '{phrase}' — present in {seen}/{len(responses)} runs")


if __name__ == "__main__":
    sys.exit(main() or 0)
