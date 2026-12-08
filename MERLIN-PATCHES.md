# Local patches on top of `merlin-v3.0.2.5` (commit `3fe1f17c`)

Made on 2026-12-07 to get `fn-qwen4-35b-2x3090` (Qwen4-35B-A3B, BF16 PLE table on disk, DFlash2)
to boot on this host. All three are one-line-level changes; none touches numerics. Upstream bug
reports belong against `halt95/merlin-engine`.

## 1. `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py`

A comment block sat **between** `@staticmethod` and `@triton.jit(...)`. The kernel never even
imported:

```
ValueError: No function definition found for kernel
  ... triton/runtime/jit.py:1116 in get_def_col_number
  class FusedInvRopeFP8QuantKernel(...)          <- at import time
```

## 2. `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`

A comment sat **between** `@triton.jit` and `def _compute_max_and_sumexp`. This one imported fine
and killed the engine later, during warm-up, the first time the rejection sampler compiled:

```
IndentationError: expected an indented block after function definition on line 1
  ... triton/runtime/jit.py:547 in JITCallable.parse
  ... rejection_sampler_utils.py:1405 in rejection_sample
Worker proc VllmWorker-0 reported a fatal fault; Engine core initialization failed.
```

### The shared cause (worth reading before writing a new kernel)

Triton reads a kernel with `inspect.getsourcelines`, which starts at `co_firstlineno` (the first
decorator) and ends where `inspect.getblock` stops. `inspect.BlockFinder.tokeneater` sets
`started = True` on **any token that is not `@` or `INDENT`** while it is still skipping
decorators - including a bare `COMMENT` line. So a comment between two decorators, or between the
last decorator and the `def`, truncates the source to the decorator prefix. Triton then finds no
`def` in the text (case 1), or a `def` with no body after the `co_firstlineno` bookkeeping
(case 2).

**Comments documenting a Triton kernel belong above the whole decorator stack.** Both files now
carry a note saying so.

Reproduce / re-check after an upgrade:

```bash
venv/bin/python - <<'PY'
import ast, inspect, pathlib, re, textwrap
DEF = re.compile(r"^def\s+\w+\s*\(", re.M)
bad = []
for p in pathlib.Path("vllm").rglob("*.py"):
    try:
        src = p.read_text(); tree = ast.parse(src)
    except Exception:
        continue
    if "triton.jit" not in src:
        continue
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.decorator_list:
            continue
        if not any("triton" in ast.dump(d) for d in node.decorator_list):
            continue
        raw = "".join(inspect.getblock(src.splitlines(keepends=True)[node.decorator_list[0].lineno - 1:]))
        body = textwrap.dedent(raw)
        m = DEF.search(body)
        if not m:
            bad.append((str(p), node.name, "no def in source block")); continue
        try:
            ast.parse(body[m.start():])
        except SyntaxError as e:
            bad.append((str(p), node.name, str(e)))
print("kernels triton cannot read:", bad)
PY
```

Two broken before these patches, zero after.

## 3. `tools/merlin/launch.py` — opt-in `MERLIN_EXTRA_PYTHONPATH`

Not needed to serve; needed to *find* the two bugs above. `launch.py` assigned
`plan.env["PYTHONPATH"] = $TREE` and exec'd vllm with `plan.env` only, so a caller's `PYTHONPATH`
was silently dropped and a `sitecustomize` probe never reached the serving interpreter (which is
where the crash was - `merlin serve` itself imported nothing that failed).

With the patch:

```bash
MERLIN_EXTRA_PYTHONPATH=/path/to/probe TRITON_PROBE=1 merlin/serve.sh
```

`TREE` still comes first on the path, which is what `_check_shadow` protects.
