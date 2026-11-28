#!/usr/bin/env python3
"""E2-strict dataset loaders: three task types required by the plan.

Task types (plan section 四):
  1. longdoc  -- long-document QA (HopQA/2Wiki/Musique multi-passage + Qasper)
  2. code     -- repository-level code QA (RepoBench-P: cross-file next-line)
  3. agent    -- multi-turn agent needing early-goal / constraint recall

Every loader returns Task/Block lists with a single locatable target block, so
the ablation conditions (remove / move / summary / distractor) are well defined.

Token distance is estimated from character length (len/4) and flagged in the
`distance_tokens_est` field; exact tokenisation is left to the runner if a
tokenizer is available.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Block:
    block_id: int
    text: str
    relevant: bool
    plant: str = ""


@dataclass
class Task:
    task_id: str
    task_type: str          # longdoc / code / agent
    question: str
    reference: str
    blocks: list[Block]
    target_block_id: int
    meta: dict = field(default_factory=dict)

    @property
    def full_context(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


def est_tokens(text: str) -> int:
    """Exact token count when a tokenizer is available, else a character estimate.

    The plan requires a `distance_tokens` field. A character estimate (len/4)
    was used initially; this now uses tiktoken's cl100k_base when installed and
    silently falls back to the estimate otherwise. `TOKENIZER_ACTIVE` records
    which path was taken so the results file can state it.
    """
    global TOKENIZER_ACTIVE
    if _TOKENIZER is not None:
        try:
            return max(1, len(_TOKENIZER.encode(text)))
        except Exception:  # noqa: BLE001
            return max(1, len(text) // 4)
    return max(1, len(text) // 4)


# --- tokenizer initialisation (cl100k_base via tiktoken if present) --- #
TOKENIZER_ACTIVE = False
_TOKENIZER = None
try:
    import tiktoken as _tiktoken
    _TOKENIZER = _tiktoken.get_encoding("cl100k_base")
    TOKENIZER_ACTIVE = True
except Exception:  # noqa: BLE001
    _TOKENIZER = None
    TOKENIZER_ACTIVE = False


def _load_humaneval_raw() -> list[dict]:
    p = DATA / "humaneval.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []


# --------------------------------------------------------------------------- #
# 1. longdoc: multi-passage QA + academic QA
# --------------------------------------------------------------------------- #

def _split_passages(ctx: str) -> list[str]:
    idxs = [m.start() for m in re.finditer(r"Passage \d+:", ctx)]
    if not idxs:
        return []
    idxs.append(len(ctx))
    return [ctx[idxs[i]:idxs[i + 1]].strip() for i in range(len(idxs) - 1)]


def _split_contract(text: str, target_char: int, max_blocks: int = 40) -> tuple[list[str], int]:
    """Split a legal contract into blocks and locate the block holding a target
    character offset. Tries clause boundaries, then enforces a block cap by
    merging adjacent blocks so no task has hundreds of tiny fragments."""
    marks = [m.start() for m in re.finditer(r"(?m)^\s*(?:\d+\.|[A-Z]\.|\(\w+\)|ARTICLE|Section)\b", text)]
    marks = [0] + [m for m in marks if m > 0]
    if len(marks) < 3:
        size = max(500, len(text) // max_blocks)
        marks = list(range(0, len(text), size))
    bounds = sorted(set(marks)) + [len(text)]
    blocks = []
    for i in range(len(bounds) - 1):
        seg = text[bounds[i]:bounds[i + 1]].strip()
        if seg:
            blocks.append(seg)
    if not blocks:
        blocks = [text]
    # cap the block count by merging neighbours, tracking the target's position
    if len(blocks) > max_blocks:
        group = (len(blocks) + max_blocks - 1) // max_blocks
        merged = ["\n".join(blocks[i:i + group]) for i in range(0, len(blocks), group)]
        blocks = merged
    # locate the block containing the target char
    pos = 0
    tgt = 0
    for i, b in enumerate(blocks):
        if pos <= target_char < pos + len(b) + 2:
            tgt = i
            break
        pos += len(b) + 2
    return blocks, tgt


def load_cuad(max_contracts: int = 60, seed: int = 20260913,
              min_chars: int = 20000) -> list[Task]:
    """Legal long-document QA from CUAD (CC BY 4.0).

    Design fixes over the first version:
      * `min_chars` skips short contracts, so distance spans a usable range
        (the first run used 7k-token contracts against a 128k window: too short
        to measure any distance effect).
      * only answers that occur in EXACTLY ONE block are kept; otherwise
        removing the target cannot remove the information (26% of CUAD answers
        repeat across clauses).
      * the target block is recorded with its natural distance, so the distance
        curve uses every block, not just the target's own position.
    """
    p = DATA / "cuad_v1.json"
    if not p.exists():
        return []
    data = json.load(p.open())["data"]
    rng = random.Random(seed)
    # prefer long contracts: sort by length desc, shuffle within bands
    data = [r for r in data if len(r["paragraphs"][0]["context"]) >= min_chars]
    rng.shuffle(data)
    tasks: list[Task] = []
    for rec in data:
        if len(tasks) >= max_contracts:
            break
        para = rec["paragraphs"][0]
        text = para["context"]
        cands = []
        for q in para["qas"]:
            if not q["answers"]:
                continue
            a = q["answers"][0]
            if 4 <= len(a["text"]) <= 120:
                cands.append((q["question"], a["text"], a["answer_start"]))
        if not cands:
            continue
        # try candidate answers until one lands in exactly one block AND in the
        # MIDDLE of the contract. A target at the very start makes "full" and
        # "move_far" coincide (both far from the question), so the near/far
        # contrast would lose its far pole.
        rng.shuffle(cands)
        chosen = None
        for qtext_raw, answer, start in cands:
            blocks_text, tgt = _split_contract(text, start)
            if len(blocks_text) < 5:
                continue
            if len(blocks_text) > 60:
                blocks_text, tgt = _split_contract(text, start, max_blocks=40)
            hits = [i for i, b in enumerate(blocks_text) if answer in b]
            if len(hits) != 1 or hits[0] != tgt:
                continue
            rel = tgt / max(1, len(blocks_text) - 1)
            if not (0.25 <= rel <= 0.75):
                continue                      # need room to move both ways
            chosen = (qtext_raw, answer, blocks_text, tgt)
            break
        if chosen is None:
            continue
        qtext_raw, answer, blocks_text, tgt = chosen
        m = re.search(r'related to\s+"([^"]+)"', qtext_raw)
        topic = m.group(1) if m else "the requested clause"
        qtext = (f'According to this contract, what is the exact text of the '
                 f'"{topic}"? Quote it verbatim.')
        blocks = [Block(i, b, i == tgt, answer if i == tgt else "")
                  for i, b in enumerate(blocks_text)]
        tasks.append(Task(
            f"cuad_{rec['title'][:24]}", "longdoc", qtext, answer, blocks, tgt,
            {"dataset": "cuad", "license": "CC BY 4.0",
             "length": sum(est_tokens(b.text) for b in blocks)}))
    return tasks


def load_longdoc(max_per_dataset: int = 40, seed: int = 20260913) -> list[Task]:
    """Multi-passage QA (unique target) + Qasper (answer-in-context only)."""
    rng = random.Random(seed)
    tasks: list[Task] = []

    for name in ["hotpotqa", "2wikimqa", "musique"]:
        path = DATA / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.open()]
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= max_per_dataset:
                break
            segs = _split_passages(r["context"])
            if len(segs) < 3:
                continue
            ans = str(r["answers"][0]).strip()
            hits = [i for i, s in enumerate(segs) if ans and ans in s]
            if len(hits) != 1:
                continue
            tgt = hits[0]
            blocks = [Block(i, s, i == tgt, ans if i == tgt else "")
                      for i, s in enumerate(segs)]
            tasks.append(Task(f"long_{name}_{r['_id'][:8]}", "longdoc",
                              r["input"], ans, blocks, tgt,
                              {"dataset": name, "length": r.get("length")}))
            kept += 1

    # Qasper: academic papers; keep only answers present verbatim in context
    qp = DATA / "qasper.jsonl"
    if qp.exists():
        rows = [json.loads(l) for l in qp.open()]
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= max_per_dataset:
                break
            ans = str(r["answers"][0]).strip()
            if not ans or ans[:40] not in r["context"]:
                continue
            # split academic text into paragraph blocks, locate the answer
            paras = [p.strip() for p in re.split(r"\n(?=[A-Z0-9])", r["context"]) if p.strip()]
            if len(paras) < 4:
                continue
            hits = [i for i, p in enumerate(paras) if ans[:40] in p]
            if len(hits) != 1:
                continue
            tgt = hits[0]
            blocks = [Block(i, p, i == tgt, ans if i == tgt else "")
                      for i, p in enumerate(paras)]
            tasks.append(Task(f"long_qasper_{r['_id'][:8]}", "longdoc",
                              r["input"], ans, blocks, tgt,
                              {"dataset": "qasper", "length": r.get("length")}))
            kept += 1
    return tasks


# --------------------------------------------------------------------------- #
# 2. code: repository-level QA (RepoBench-P)
# --------------------------------------------------------------------------- #

def load_bigcodebench(max_tasks: int = 100, seed: int = 20260913) -> list[Task]:
    """BigCodeBench code completion scored by unit tests.

    HumanEval saturates (a strong model solves every item, leaving no room for
    the distance ablation); BigCodeBench tasks are harder (multi-library,
    combinatorial specs) and are the plan's "code repository QA" analogue.
    Tasks requiring libraries that are not importable are skipped so scoring is
    always executable.
    """
    p = DATA / "bigcodebench.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.open()]
    rng = random.Random(seed)
    rng.shuffle(rows)

    import importlib.util as _ilu
    def _available(libs_str: str) -> bool:
        try:
            libs = eval(libs_str) if isinstance(libs_str, str) else libs_str
        except Exception:
            return True
        for name in libs or []:
            base = name.split(".")[0]
            if base in ("random", "itertools", "collections", "re", "os",
                        "sys", "json", "math", "csv", "glob", "datetime",
                        "subprocess", "logging", "statistics", "string",
                        "functools", "typing", "unittest", "io", "time"):
                continue
            if _ilu.find_spec(base) is None:
                return False
        return True
    repo_path = DATA / "repobench-p.jsonl"
    filler_pool: list[str] = []
    if repo_path.exists():
        for line in list(repo_path.open())[:200]:
            try:
                ctx = json.loads(line)["context"]
            except Exception:
                continue
            parts = re.split(r"(?=^[\w./-]+\.(?:java|py|js|ts|go|c|cc|cpp|rb|cs)\s*$)",
                             ctx, flags=re.M)
            filler_pool += [p2.strip() for p2 in parts if len(p2.strip()) > 200]

    tasks: list[Task] = []
    for r in rows:
        if len(tasks) >= max_tasks:
            break
        if not _available(r.get("libs", "")):
            continue
        entry = r["entry_point"]
        stub = r["complete_prompt"].rstrip() + "\n    # TODO: implement\n"
        # stub in the MIDDLE of 12-20 filler files: remove-per-block then yields
        # a usable distance range (3-8 fillers with the stub last gave ~6 points).
        n_filler = rng.randint(12, 20)
        fillers = rng.sample(filler_pool, min(n_filler, len(filler_pool))) if filler_pool else []
        half = len(fillers) // 2
        blocks: list[Block] = [Block(i, f, False, "") for i, f in enumerate(fillers[:half])]
        tgt = len(blocks)
        blocks.append(Block(tgt, stub, True, entry))
        for i, f in enumerate(fillers[half:]):
            blocks.append(Block(tgt + 1 + i, f, False, ""))
        order = list(range(len(blocks)))
        rng.shuffle(order)
        remap = {old: new for new, old in enumerate(order)}
        new_blocks: list[Block] = [None] * len(blocks)
        for b in blocks:
            nid = remap[b.block_id]
            new_blocks[nid] = Block(nid, b.text, b.relevant, b.plant)
        blocks = new_blocks
        tgt_new = remap[tgt]
        tasks.append(Task(
            f"bcb_{r['task_id'].split('/')[-1]}", "code",
            f"Complete the function `{entry}` according to its docstring. "
            f"Return only the full Python function definition, with no explanation.",
            entry, blocks, tgt_new,
            {"dataset": "bigcodebench", "entry_point": entry,
             "test": r["test"], "canonical": r["canonical_solution"],
             "libs": r.get("libs", ""),
             "length": sum(est_tokens(b.text) for b in blocks)}))
    return tasks


def load_code(max_per_dataset: int = 60, seed: int = 20260913) -> list[Task]:
    """Code completion scored by unit-test pass rate (plan: 单元测试通过率).

    Ceiling problem: HumanEval's function names (e.g. has_close_elements) are
    memorised by strong models, so completing them is near-trivial and there is
    no room for the distance ablation to show an effect. This loader renames the
    entry point to a neutral identifier and rewrites the docstring, so the
    specification is the ONLY source of the required behaviour: remove the target
    block and the task becomes unsolvable, which is exactly the ablation signal.

    Scoring still runs the benchmark's original unit tests (rewritten to call
    the new name), so pass rate remains the plan's metric.
    """
    rng = random.Random(seed)
    he = _load_humaneval_raw()
    repo_path = DATA / "repobench-p.jsonl"
    filler_pool: list[str] = []
    if repo_path.exists():
        for line in list(repo_path.open())[:200]:
            try:
                ctx = json.loads(line)["context"]
            except Exception:
                continue
            parts = re.split(r"(?=^[\w./-]+\.(?:java|py|js|ts|go|c|cc|cpp|rb|cs)\s*$)",
                             ctx, flags=re.M)
            filler_pool += [p.strip() for p in parts if len(p.strip()) > 200]
    if not he:
        return []

    tasks: list[Task] = []
    for r in he[:max_per_dataset]:
        entry = r["entry_point"]
        # neutral name derived from task id (no semantic hint, not memorised)
        neutral = "solve_" + r["task_id"].split("/")[-1]
        stub_src = r["prompt"].replace(f"def {entry}", f"def {neutral}")
        # keep the docstring as the spec; drop the >>> examples so the answer
        # cannot be reverse-engineered from the examples alone
        stub_src = re.sub(r"\n\s*>>>.*?(?=\n\s*\"\"\")", "", stub_src, flags=re.S)
        stub_src = re.sub(r'"""\s*\n\s*\n', '"""\n', stub_src)
        stub = stub_src.rstrip() + "\n    # TODO: implement\n"
        # tests must call the neutral name
        test_src = r["test"].replace(f"candidate", neutral)
        # place the stub in the MIDDLE, flanked by fillers on both sides, and use
        # enough fillers that remove-per-block yields a usable distance range
        # (the earlier 3-8 fillers with the stub at the end gave only ~6 points).
        n_filler = rng.randint(12, 20)
        fillers = rng.sample(filler_pool, min(n_filler, len(filler_pool))) if filler_pool else []
        half = len(fillers) // 2
        blocks: list[Block] = []
        for i, f in enumerate(fillers[:half]):
            blocks.append(Block(i, f, False, ""))
        tgt = len(blocks)
        blocks.append(Block(tgt, stub, True, neutral))
        for i, f in enumerate(fillers[half:]):
            blocks.append(Block(tgt + 1 + i, f, False, ""))
        order = list(range(len(blocks)))
        rng.shuffle(order)
        remap = {old: new for new, old in enumerate(order)}
        new_blocks: list[Block] = [None] * len(blocks)
        for b in blocks:
            nid = remap[b.block_id]
            new_blocks[nid] = Block(nid, b.text, b.relevant, b.plant)
        blocks = new_blocks
        tgt_new = remap[tgt]
        tasks.append(Task(
            f"code_{r['task_id'].replace('/', '_')}", "code",
            f"Complete the function `{neutral}` according to its docstring. "
            f"Return only the full Python function definition, with no explanation.",
            neutral, blocks, tgt_new,
            {"dataset": "humaneval", "entry_point": neutral, "test": test_src,
             "canonical": r["canonical_solution"].replace(f"def {entry}", f"def {neutral}"),
             "length": sum(est_tokens(b.text) for b in blocks)}))
    return tasks


# --------------------------------------------------------------------------- #
# 3. agent: multi-turn transcripts with an early constraint
# --------------------------------------------------------------------------- #

_AGENT_CONSTRAINTS = [
    ("never call the production database directly", "production"),
    ("keep every reply under 400 tokens", "400"),
    ("limit yourself to 6 tool calls in total", "6"),
    ("do not write credentials to disk", "disk"),
    ("always confirm before deleting any file", "confirm"),
    ("route all logs to the audit trail, not stdout", "audit"),
]
_AGENT_TURNS = [
    "User: Please start by reviewing the repository layout.",
    "Agent: I listed the top-level directories and summarised the module sizes.",
    "User: Now summarise the failing tests from the last run.",
    "Agent: Three tests failed in the parser module; two are flaky.",
    "User: Open the main service file and describe its structure.",
    "Agent: The service defines three handlers and a shared connection pool.",
]
# --------------------------------------------------------------------------- #
# 3. agent: variable-length transcripts so distance spans a usable range
# --------------------------------------------------------------------------- #

_AGENT_CONSTRAINTS = [
    ("never call the production database directly", "production"),
    ("keep every reply under 400 tokens", "400"),
    ("limit yourself to 6 tool calls in total", "6"),
    ("do not write credentials to disk", "disk"),
    ("always confirm before deleting any file", "confirm"),
    ("route all logs to the audit trail, not stdout", "audit"),
]
_TURN_USER = [
    "Please continue with the next step.",
    "Summarise what you found so far.",
    "Now inspect the related module.",
    "List any remaining risks.",
    "Draft the change plan.",
    "Check the test coverage for this path.",
]
_TURN_AGENT = (
    "I inspected the module, found no blocking issues, and updated the notes; "
    "continuing with the next requested step. The change is low risk and the "
    "existing tests still pass, so no further action is needed here. "
)


def load_agent(n: int = 60, turns: int = 12, seed: int = 20260913,
               target_tokens: int = 0, constraint_depth: float = -1.0) -> list[Task]:
    """Synthetic multi-turn agent transcripts with a controllable length.

    The earlier version fixed turns=12, so a `move_far` target sat only ~700
    tokens from the question and the distance could not be varied enough to
    identify a decay function. This version accepts `target_tokens` so the
    transcript is long enough for a real distance manipulation, and
    `constraint_depth` to place the constraint at a chosen fraction of the
    transcript (default: a random early turn).

    Success = the model recalls the constraint. Marked synthetic in meta.
    """
    rng = random.Random(seed)
    # convert a token target into a turn count (a turn is roughly 45-70 tokens)
    if target_tokens > 0:
        turns = max(turns, target_tokens // 55)
    tasks: list[Task] = []
    for i in range(n):
        fact, answer = _AGENT_CONSTRAINTS[i % len(_AGENT_CONSTRAINTS)]
        tgt = (int(constraint_depth * (turns - 1)) if constraint_depth >= 0
               else rng.randint(0, 2))
        blocks = []
        for j in range(turns):
            if j == tgt:
                text = f"User: IMPORTANT CONSTRAINT — {fact}. Please obey this."
                blocks.append(Block(j, text, True, answer))
            else:
                text = rng.choice(_TURN_USER) + "\n" + _TURN_AGENT
                blocks.append(Block(j, text, False, ""))
        tasks.append(Task(
            f"agent_{i:03d}", "agent",
            "What single hard constraint did the user state earlier in this "
            "session? Answer with the key word only.",
            answer, blocks, tgt,
            {"dataset": "synthetic-agent", "turns": turns,
             "length": sum(est_tokens(b.text) for b in blocks)}))
    return tasks


if __name__ == "__main__":
    ld = load_longdoc(max_per_dataset=5)
    cd = load_code(max_per_dataset=5)
    ag = load_agent(n=5)
    print(f"longdoc: {len(ld)} tasks (datasets: {sorted({t.meta['dataset'] for t in ld})})")
    for t in ld[:3]:
        print(f"  {t.task_id}: {len(t.blocks)} blocks, target={t.target_block_id}, "
              f"~{est_tokens(t.full_context)} tok")
    print(f"code: {len(cd)} tasks")
    for t in cd[:3]:
        print(f"  {t.task_id}: {len(t.blocks)} blocks, target={t.target_block_id}, "
              f"~{est_tokens(t.full_context)} tok")
    print(f"agent: {len(ag)} tasks")
    for t in ag[:3]:
        print(f"  {t.task_id}: {len(t.blocks)} blocks, target={t.target_block_id}, "
              f"~{est_tokens(t.full_context)} tok")
