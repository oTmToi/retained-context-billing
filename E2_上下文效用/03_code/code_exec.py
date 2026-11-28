#!/usr/bin/env python3
"""D2: execute generated code and score by unit-test pass rate.

Implements the plan's code-task metric ("代码任务：单元测试通过率") by running the
generated function against the benchmark's own tests in a sandboxed subprocess.

The ablation design (for E2): a task's context is a list of code-file blocks; the
target block holds the HumanEval function stub that must be completed. Removing
the target removes the task itself; moving it changes its distance from the
question. The model outputs a function body; this module compiles it with the
test suite and reports the fraction of assertions that pass.

Safety: code runs in a separate process with a wall-clock timeout and a
restricted working directory. This is adequate for well-formed benchmark code
and is NOT a hardened sandbox; malformed or adversarial code is reported as an
error rather than executed indefinitely.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "humaneval.jsonl"


def load_humaneval() -> list[dict]:
    return [json.loads(l) for l in DATA.open()]


_HARNESS = '''
import traceback as _tb
# standard typing imports: the model completes only the function body and does
# not repeat the `from typing import ...` line that was in the prompt
from typing import List, Dict, Tuple, Optional, Any, Union, Set, Callable

{completion}

{test_code}

# --- convert HumanEval's check(candidate) into per-assert pass counts ---
import ast as _ast, textwrap as _tw

def _count_assertions():
    """Run each top-level assert inside check() independently and count passes.

    The original check() aborts on the first failing assert, so a partial
    solution scores 0; counting per-assert turns the metric continuous.
    """
    passed = 0
    total = 0
    src = _tw.dedent(_CHECK_SRC).strip()
    try:
        tree = _ast.parse(src)
    except Exception:
        return 0, 1
    body = None
    for node in tree.body:
        if isinstance(node, _ast.FunctionDef) and node.name == "check":
            body = node.body
            break
    if body is None:
        return 0, 1
    g = dict(globals())
    g["candidate"] = {entry_point}          # bind the parameter name
    for stmt in body:
        if isinstance(stmt, _ast.Assert):
            total += 1
            mod = _ast.Module(body=[stmt], type_ignores=[])
            try:
                exec(compile(mod, "<assert>", "exec"), g)
                passed += 1
            except Exception:
                pass
    if total == 0:
        return 0, 1
    return passed, total

_CHECK_SRC = {check_src!r}
_p, _t = _count_assertions()
print(f"RESULT {{_p}} {{_t}}")
'''


def _extract_code(model_output: str, entry_point: str) -> str:
    """Pull the function definition out of the model's answer."""
    # strip markdown fences
    m = re.search(r"```(?:python)?\s*(.*?)```", model_output, re.S)
    code = m.group(1) if m else model_output
    # keep from the first def/import to the end
    lines = code.split("\n")
    start = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "import ", "from ", "class ")):
            start = i
            break
    return "\n".join(lines[start:])


_HARNESS_UNITTEST = '''
import traceback as _tb
from typing import List, Dict, Tuple, Optional, Any, Union, Set, Callable
import unittest as _unittest

{completion}

{test_code}

_loader = _unittest.TestLoader()
_suite = _loader.loadTestsFromTestCase(TestCases)
_res = _unittest.TextTestRunner(verbosity=0).run(_suite)
_p = _res.testsRun - len(_res.failures) - len(_res.errors)
print(f"RESULT {{_p}} {{_res.testsRun}}")
'''


def score_code(model_output: str, task: dict, timeout: int = 15) -> dict:
    """Run the model's completion against the task's unit tests.

    Supports two test styles:
      * HumanEval   -- a `check(candidate)` function with asserts
      * BigCodeBench-- a `TestCases(unittest.TestCase)` class
    Returns {"pass_rate": float, "passed": int, "total": int, "error": str}.
    """
    entry = task["entry_point"]
    code = _extract_code(model_output, entry)
    if f"def {entry}" not in code:
        return {"pass_rate": 0.0, "passed": 0, "total": 1, "error": "no_function_defined"}

    test_code = task["test"]
    if "unittest" in test_code and "TestCases" in test_code:
        program = _HARNESS_UNITTEST.format(completion=code, test_code=test_code)
    else:
        program = _HARNESS.format(completion=code, test_code=test_code,
                                  entry_point=entry, check_src=test_code)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sol.py"
        f.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(f)], capture_output=True,
                               text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return {"pass_rate": 0.0, "passed": 0, "total": 1, "error": "timeout"}
    m = re.search(r"RESULT (\d+) (\d+)", r.stdout)
    if not m:
        return {"pass_rate": 0.0, "passed": 0, "total": 1,
                "error": "no_result:" + (r.stderr.strip().splitlines()[-1][:60] if r.stderr else "")}
    passed, total = int(m.group(1)), int(m.group(2))
    return {"pass_rate": passed / total if total else 0.0,
            "passed": passed, "total": total, "error": ""}


if __name__ == "__main__":
    tasks = load_humaneval()
    print(f"Loaded {len(tasks)} HumanEval tasks")
    ok = bad = 0
    for t in tasks[:20]:
        # correct answer: canonical solution appended to prompt
        good = t["prompt"] + t["canonical_solution"]
        r_good = score_code(good, t)
        # wrong answer: a stub that returns None
        wrong = t["prompt"] + "    return None"
        r_bad = score_code(wrong, t)
        ok += r_good["pass_rate"] == 1.0
        bad += r_bad["pass_rate"] < 1.0
    print(f"  canonical solution passes: {ok}/20")
    print(f"  stub correctly fails:      {bad}/20")
