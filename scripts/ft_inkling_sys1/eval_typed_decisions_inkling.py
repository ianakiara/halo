"""Evaluation of Inkling-2-Mini (`bare`, `prompted_bare`, `trained`) on `LocalLLaMA/typed-decisions`.

Scores non-thinking `logprob` (options A..E) and minified `json_case` endpoints using the official
`score_one` metric, 10-bin ECE, train/eval overlap checks, and paired bootstrap comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SCHEMA = "halo-ft-inkling-typed-decisions-v1"
DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DATASET_REPO = "LocalLLaMA/typed-decisions"
DATASET_REVISION = "6e446bafd4e8031e7f60021dd79e49ab5cbb8fde"
DATASET_FILE = "all/test-00000-of-00001.parquet"
DATASET_SHA256 = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"
DATASET_LICENSE = "apache-2.0"

ARMS = ("bare", "prompted_bare", "trained")
MODES = ("logprob", "json_case")
DRY_RUN_MODES = ("uniform", "gold", "prior")
ATTN_IMPLEMENTATIONS = ("eager", "inkling2_relative_flex")
DEFAULT_ATTN_IMPLEMENTATION = "eager"
CONV_PATHS = ("native_causal_conv1d", "torch_fallback")
DEFAULT_SEEDS = (101, 102, 103)
LETTERS = "ABCDEFGH"
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_RESAMPLES = 2000
OVERLAP_NGRAM = 8
OVERLAP_DROP_JACCARD = 0.8

# Inkling-2-Mini tokenizer special markers (verified against release tokenizer_config.json / chat_template.jinja).
PAD_TOKEN_FALLBACK = "<|endoftext|>"
ASSISTANT_MESSAGE_TEMPLATE = "<|message_model|>"
CONTENT_TEXT_MARKER = "<|content_text|>"
CONTENT_THINKING_MARKER = "<|content_thinking|>"
END_MESSAGE_MARKER = "<|end_message|>"
END_SAMPLING_MARKER = "<|content_model_end_sampling|>"
END_ALT_MARKER = "<|end|>"
SYS1_ASSISTANT_PREFIX = ASSISTANT_MESSAGE_TEMPLATE + CONTENT_TEXT_MARKER
DEFAULT_REASONING_EFFORT = "none"
REASONING_EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "default")

PROMPTED_SYSTEM_HINT = (
    "You are a System-1 calibrated probabilistic classifier. Do NOT output reasoning, prose, or markdown fences. "
    "For single-letter prompts, answer with one capital letter only. "
    "For JSON prompts, output one minified JSON object matching the requested schema with calibrated confidence in [0, 1]."
)

_WS_RE = re.compile(r"\s+")
_COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}")
_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+?\|>")
_INKLING2_LOOP_MODULE = "transformers.models.inkling2_loop.modeling_inkling2_loop"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_seeds(raw: str | Sequence[str | int]) -> tuple[int, ...]:
    """Parse comma-separated or space-separated integer seeds into a non-empty tuple."""
    if isinstance(raw, str):
        parts = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
    else:
        parts = [p for item in raw for p in re.split(r"[,\s]+", str(item).strip()) if p]
    seeds = tuple(int(p) for p in parts)
    if not seeds:
        raise ValueError("At least one integer seed is required")
    return seeds


def normalize_reasoning_effort(raw: str | None) -> str | None:
    if raw is None or raw == "default":
        return None
    return raw


def _installed_packages_lines() -> list[str]:
    seen = set()
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            seen.add(f"{re.sub(r'[-_.]+', '-', name).lower()}=={dist.version}")
    return sorted(seen)


def _base_os() -> str:
    fields: dict[str, str] = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            fields[key] = value.strip().strip('"')
    except OSError:
        return "unknown"
    return f"{fields.get('ID', 'unknown')}-{fields.get('VERSION_ID', 'unknown')}"


def venv_label() -> str:
    """Compute the canonical replica:<os>+venv_sha256:<hex> environment fingerprint."""
    lines = _installed_packages_lines()
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return f"replica:{_base_os()}+venv_sha256:{digest}"


def _git_head() -> str:
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, stderr=subprocess.DEVNULL, text=True)
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=here, stderr=subprocess.DEVNULL, text=True
        )
        return head.strip() + ("+dirty" if dirty.strip() else "")
    except Exception:  # noqa: BLE001
        return os.environ.get("EVAL_GIT_HEAD", "unknown")


def _collect_env_stamp() -> dict[str, Any]:
    pkgs: dict[str, str] = {}
    for pkg in ("torch", "transformers", "peft", "trl", "triton", "causal_conv1d"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"
    gpu_name = "cpu_dry_run"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        gpu_name = "cpu_dry_run"
    measured_venv_label = venv_label()
    env_digest = os.environ.get("IMAGE_DIGEST", "").strip()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "image_digest": env_digest if env_digest else measured_venv_label,
        "venv_label": measured_venv_label,
        "packages": pkgs,
    }


def _checkpoint_fingerprint(model_arg: str, revision: str, adapter_revision: str | None = None) -> str:
    p = Path(model_arg)
    if p.exists() and p.is_dir():
        h = hashlib.sha256()
        files = sorted(
            f for f in p.rglob("*") if f.is_file() and f.suffix in {".json", ".safetensors", ".bin", ".jinja"}
        )
        for f in files:
            h.update(str(f.relative_to(p)).encode("utf-8"))
            if f.suffix in {".safetensors", ".bin"}:
                sz = f.stat().st_size
                h.update(str(sz).encode("utf-8"))
                with f.open("rb") as fh:
                    h.update(fh.read(1024 * 1024))
                    if sz > 1024 * 1024:
                        fh.seek(max(0, sz - 1024 * 1024))
                        h.update(fh.read(1024 * 1024))
            else:
                h.update(f.read_bytes())
        return h.hexdigest()
    pin = adapter_revision if adapter_revision is not None else revision
    return sha256_text(f"{model_arg}@{pin}")


def _decorator_chose_native(fn: Any) -> bool | None:
    """Read transformers' `use_kernel_func_from_hub_with_fallback` closure variable `is_new_implementation`."""
    try:
        choice = inspect.getclosurevars(fn).nonlocals.get("is_new_implementation")
    except TypeError:
        return None
    return choice if isinstance(choice, bool) else None


def detect_conv_path() -> str:
    """Report Inkling2Loop's bound conv path ('native_causal_conv1d' | 'torch_fallback' | 'unknown' fail-closed)."""
    module = sys.modules.get(_INKLING2_LOOP_MODULE)
    if module is None:
        try:
            module = importlib.import_module(_INKLING2_LOOP_MODULE)
        except Exception:  # noqa: BLE001
            return "unknown"
    names = ("causal_conv1d_fn", "causal_conv1d_update")
    choices = {_decorator_chose_native(getattr(module, name, None)) for name in names}
    if choices == {True}:
        return "native_causal_conv1d"
    if choices == {False}:
        return "torch_fallback"
    return "unknown"


def score_one(
    pred_probs: dict[str, float], gold: dict[str, Any]
) -> tuple[bool, float, float, float, dict[str, float]]:
    """Exact replica of `LocalLLaMA/typed-decisions/bench/score_with_jobs.py:score_one`."""
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    mapped = dict(pred_probs)
    if gold["type"] == "noul":
        mapped = {{"yes": "true", "no": "false"}.get(k, k): v for k, v in mapped.items()}
    p = [float(mapped.get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p, strict=True) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g, strict=True))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p, strict=True))


def compute_ece_10bin(accs: Sequence[bool], confs: Sequence[float]) -> float:
    """Exact 10-bin ECE from `LocalLLaMA/typed-decisions/bench/score_with_jobs.py`."""
    n = len(accs)
    if n == 0:
        return 0.0
    n_bins = 10
    bin_hits = [0] * n_bins
    bin_total = [0] * n_bins
    bin_conf = [0.0] * n_bins
    for ok, conf in zip(accs, confs, strict=True):
        b = min(max(int(conf * n_bins), 0), n_bins - 1)
        bin_total[b] += 1
        bin_hits[b] += int(ok)
        bin_conf[b] += conf
    ece = 0.0
    for b in range(n_bins):
        if bin_total[b]:
            ece += (bin_total[b] / n) * abs((bin_hits[b] / bin_total[b]) - (bin_conf[b] / bin_total[b]))
    return ece


def question_options(question: dict[str, Any]) -> list[tuple[str, str]]:
    """Derive canonical `(option_key, description)` pairs strictly from the input question schema (never reading gold)."""
    qtype = question["type"]
    criteria = question.get("criteria")
    if qtype == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError(f"choice question missing dict criteria: {question!r}")
        return [(str(k), str(criteria[k])) for k in sorted(criteria.keys())]
    if qtype == "noul":
        defaults = {"false": "The statement is false.", "true": "The statement is true."}
        if isinstance(criteria, dict):
            return [(k, str(criteria.get(k, defaults[k]))) for k in ("false", "true")]
        return [(k, defaults[k]) for k in ("false", "true")]
    if qtype == "score":
        if not isinstance(criteria, list) or not criteria:
            raise ValueError(f"score question missing list criteria: {question!r}")
        return [(str(i), str(desc)) for i, desc in enumerate(criteria)]
    raise ValueError(f"Unsupported question type: {qtype!r}")


def build_logprob_prompt(workflow: str, state_json: str, qid: str, question: dict[str, Any]) -> tuple[str, list[str]]:
    opts = question_options(question)
    if len(opts) > len(LETTERS):
        raise ValueError(f"Too many options ({len(opts)}) for letter labels")
    opt_lines = [f"{LETTERS[i]}: {opt} — {desc}" for i, (opt, desc) in enumerate(opts)]
    valid_letters = LETTERS[: len(opts)]
    prompt = (
        f"Workflow: {workflow}\n"
        f"State:\n{state_json}\n\n"
        f"Question ({qid}, type={question['type']}): {question['instructions']}\n"
        "Options:\n"
        + "\n".join(opt_lines)
        + f"\n\nRespond with exactly one capital letter from [{', '.join(valid_letters)}] and nothing else."
    )
    return prompt, [opt for opt, _ in opts]


def build_json_case_prompt(workflow: str, state_json: str, questions: dict[str, dict[str, Any]]) -> str:
    q_blocks = []
    qids = sorted(questions.keys())
    for qid in qids:
        q = questions[qid]
        opts = question_options(q)
        opt_lines = [f"  - {opt}: {desc}" for opt, desc in opts]
        q_blocks.append(f"{qid} (type={q['type']}): {q['instructions']}\n" + "\n".join(opt_lines))
    schema_hint = "{" + ",".join(f'"{qid}":{{"label":"<option>","confidence":0.5}}' for qid in qids) + "}"
    return (
        f"Workflow: {workflow}\n"
        f"State:\n{state_json}\n\n"
        "Answer all questions below in one minified JSON object with no prose, no markdown, and no code fence.\n"
        "For each question key, set `label` to one of its exact allowed option keys and `confidence` to a float "
        "in [0, 1] giving the probability that your label is correct.\n\n"
        "Questions:\n" + "\n\n".join(q_blocks) + f"\n\nRequired JSON shape:\n{schema_hint}"
    )


def build_messages(user_prompt: str, arm: str) -> list[dict[str, str]]:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if arm == "prompted_bare":
        return [{"role": "system", "content": PROMPTED_SYSTEM_HINT}, {"role": "user", "content": user_prompt}]
    return [{"role": "user", "content": user_prompt}]


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if reasoning_effort is not None:
        try:
            return str(tokenizer.apply_chat_template(messages, **kwargs, reasoning_effort=reasoning_effort))
        except TypeError:
            pass
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def render_inkling_sys1_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> str:
    """Render an Inkling-2-Mini System-1 non-thinking prompt ending right before the assistant payload.

    Inkling-2-Mini's release `chat_template.jinja` omits `add_generation_prompt` and terminates the user message
    with `<|end_message|>`, whereas assistant training turns open with `<|message_model|><|content_text|>`
    (skipping `<|content_thinking|>`). Appending `<|message_model|><|content_text|>` aligns next-token logits
    and greedy generation directly with the supervised System-1 answer position.
    """
    rendered = _apply_chat_template(tokenizer, messages, add_generation_prompt=True, reasoning_effort=reasoning_effort)
    if rendered.endswith(SYS1_ASSISTANT_PREFIX):
        return rendered
    if rendered.endswith(ASSISTANT_MESSAGE_TEMPLATE):
        return rendered + CONTENT_TEXT_MARKER
    return rendered + SYS1_ASSISTANT_PREFIX


def extract_inkling_text_channel(raw_text: str) -> str:
    """Extract the final `<|content_text|>` response payload, failing closed if only `<|content_thinking|>` ran."""
    if SYS1_ASSISTANT_PREFIX in raw_text:
        tail = raw_text.rsplit(SYS1_ASSISTANT_PREFIX, 1)[1]
    elif CONTENT_TEXT_MARKER in raw_text:
        tail = raw_text.rsplit(CONTENT_TEXT_MARKER, 1)[1]
    elif CONTENT_THINKING_MARKER in raw_text:
        return ""
    else:
        tail = raw_text
    for stopper in (END_MESSAGE_MARKER, END_SAMPLING_MARKER, END_ALT_MARKER):
        if stopper in tail:
            tail = tail.split(stopper, 1)[0]
    return _SPECIAL_TAG_RE.sub("", tail).strip()


def audit_chat_template_parity(
    tokenizer: Any,
    *,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    """Verify exact string & token-ID prefix parity between System-1 prompt and training rendering."""
    probe_user = [{"role": "user", "content": "Evaluate policy."}]
    probe_full = [
        {"role": "user", "content": "Evaluate policy."},
        {"role": "assistant", "content": "A"},
    ]
    gen_str = render_inkling_sys1_prompt(tokenizer, probe_user, reasoning_effort=reasoning_effort)
    train_str = _apply_chat_template(
        tokenizer, probe_full, add_generation_prompt=False, reasoning_effort=reasoning_effort
    )
    gen_ids = list(tokenizer.encode(gen_str, add_special_tokens=False))
    train_ids = list(tokenizer.encode(train_str, add_special_tokens=False))
    suffix = train_str[len(gen_str) :] if train_str.startswith(gen_str) else ""
    parity_ok = (
        train_str.startswith(gen_str)
        and suffix.startswith("A")
        and CONTENT_THINKING_MARKER not in suffix[: len("A") + 32]
        and train_ids[: len(gen_ids)] == gen_ids
    )
    tmpl_raw = getattr(tokenizer, "chat_template", None) or ""
    return {
        "parity_ok": parity_ok,
        "reasoning_effort": reasoning_effort,
        "pad_token": getattr(tokenizer, "pad_token", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "chat_template_sha256": sha256_text(str(tmpl_raw)),
        "gen_suffix": gen_str[-60:],
        "train_match_window": train_str[max(0, len(gen_str) - 60) : len(gen_str) + 40],
    }


def resolve_stop_token_ids(tokenizer: Any, model: Any) -> tuple[int, ...]:
    """Collect valid Inkling-2-Mini generation stop IDs without text_config's spurious `#` default."""
    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    declared = list(cfg_eos) if isinstance(cfg_eos, (list, tuple)) else [cfg_eos]
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    extra_ids: list[int | None] = [tok_eos]
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for tok in (END_SAMPLING_MARKER, END_MESSAGE_MARKER):
            tid = convert(tok)
            if isinstance(tid, int) and tid >= 0:
                extra_ids.append(tid)
    ids = sorted({int(i) for i in (*declared, *extra_ids) if i is not None})
    if not ids:
        raise ValueError("Neither generation_config nor tokenizer defines an eos/stop token id")
    return tuple(ids)


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _normalize_label(raw: Any, qtype: str, valid_opts: Sequence[str]) -> str | None:
    if isinstance(raw, bool):
        s = "true" if raw else "false"
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        s = str(int(raw)) if float(raw).is_integer() else str(raw)
    elif isinstance(raw, str):
        s = raw.strip()
    else:
        return None
    if s in valid_opts:
        return s
    low = s.lower()
    if qtype == "noul":
        low = {"yes": "true", "no": "false", "1": "true", "0": "false"}.get(low, low)
    for opt in valid_opts:
        if opt.lower() == low:
            return opt
    return None


def parse_json_case_reply(
    reply: str, questions: dict[str, dict[str, Any]]
) -> tuple[bool, bool, dict[str, dict[str, float]], dict[str, str | None]]:
    """Parse a multi-question JSON case reply into `(strict_valid, lenient_valid, probs_by_qid, labels_by_qid)`."""
    stripped = reply.strip()
    strict_obj = None
    if stripped.startswith("{") and stripped.endswith("}") and "```" not in stripped:
        try:
            cand = json.loads(stripped, object_pairs_hook=_no_dup_pairs_hook)
            if isinstance(cand, dict):
                strict_obj = cand
        except (json.JSONDecodeError, ValueError):
            strict_obj = None

    lenient_obj = strict_obj
    if lenient_obj is None:
        dec = json.JSONDecoder(object_pairs_hook=_no_dup_pairs_hook)
        for idx, ch in enumerate(reply):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(reply, idx)
                    if isinstance(cand, dict):
                        lenient_obj = cand
                        break
                except (json.JSONDecodeError, ValueError):
                    continue

    probs_by_qid: dict[str, dict[str, float]] = {}
    labels_by_qid: dict[str, str | None] = {}
    strict_ok = strict_obj is not None and set(strict_obj.keys()) == set(questions.keys())
    lenient_ok = lenient_obj is not None

    for qid, q in questions.items():
        opts = [opt for opt, _ in question_options(q)]
        k = len(opts)
        uniform = dict.fromkeys(opts, 1.0 / k)
        entry = lenient_obj.get(qid) if isinstance(lenient_obj, dict) else None
        if not isinstance(entry, dict):
            strict_ok = False
            lenient_ok = False
            probs_by_qid[qid] = uniform
            labels_by_qid[qid] = None
            continue
        label = _normalize_label(entry.get("label"), q["type"], opts)
        raw_conf = entry.get("confidence")
        conf: float | None = None
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) and math.isfinite(float(raw_conf)):
            c = float(raw_conf)
            if 0.0 <= c <= 1.0:
                conf = c
        if label is None or conf is None:
            strict_ok = False
        if label is None:
            lenient_ok = False
            probs_by_qid[qid] = uniform
            labels_by_qid[qid] = None
            continue
        use_conf = conf if conf is not None else 1.0 / k
        use_conf = min(max(use_conf, 0.0), 1.0)
        rem = (1.0 - use_conf) / max(k - 1, 1)
        probs = {o: (use_conf if o == label else rem) for o in opts}
        probs_by_qid[qid] = probs
        labels_by_qid[qid] = label

    return strict_ok, lenient_ok, probs_by_qid, labels_by_qid


def resolve_parquet_path(parquet_arg: Path | None) -> Path:
    """Resolve the pinned LocalLLaMA/typed-decisions test parquet from disk or HF Hub cache."""
    if parquet_arg is not None:
        return parquet_arg
    hf_hub = importlib.import_module("huggingface_hub")
    downloaded = hf_hub.hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=DATASET_FILE,
        revision=DATASET_REVISION,
    )
    return Path(downloaded)


def load_test_cases(parquet_path: Path, *, verify_sha: bool = True) -> tuple[list[dict[str, Any]], str]:
    pq = importlib.import_module("pyarrow.parquet")

    actual_sha = sha256_file(parquet_path)
    if verify_sha and actual_sha != DATASET_SHA256:
        raise ValueError(f"Pinned parquet SHA mismatch: expected {DATASET_SHA256}, got {actual_sha}")
    table = pq.read_table(parquet_path)
    cases: list[dict[str, Any]] = []
    for i in range(table.num_rows):
        cases.append(
            {
                "id": str(table["id"][i].as_py()),
                "workflow": str(table["workflow"][i].as_py()),
                "state_raw": str(table["state"][i].as_py()),
                "questions": json.loads(table["questions"][i].as_py()),
                "gold": json.loads(table["gold"][i].as_py()),
            }
        )
    return cases, actual_sha


def _ngrams(text: str, n: int = OVERLAP_NGRAM) -> set[str]:
    words = _WS_RE.sub(" ", text.lower()).strip().split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


_JSONL_STATE_RE = re.compile(
    r"(?:^|\n)State:\n(.*?)\n\n(?:Question \(|Answer all questions below|Questions:)",
    re.DOTALL,
)


def _extract_jsonl_train_record(line: str) -> tuple[str | None, str]:
    """Extract optional case ID and canonical state text from a JSONL or plain-text train row."""
    try:
        obj = json.loads(line)
    except ValueError:
        return None, line
    if not isinstance(obj, dict):
        return None, line
    cid = obj.get("case_id") or obj.get("id")
    case_id = str(cid) if isinstance(cid, (str, int)) and str(cid) else None
    raw_state = obj.get("state_raw") or obj.get("state")
    if isinstance(raw_state, str) and raw_state:
        return case_id, raw_state
    msgs = obj.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                match = _JSONL_STATE_RE.search(content)
                if match:
                    return case_id, match.group(1)
    return case_id, line


def _load_train_overlap_index(train_path: Path) -> tuple[set[str], set[str], list[set[str]], int]:
    """Load unique train IDs, normalized states, and 8-gram sets from parquet or JSONL/text."""
    train_ids: set[str] = set()
    train_norm: set[str] = set()
    train_grams: list[set[str]] = []
    if train_path.suffix.lower() == ".parquet":
        pq = importlib.import_module("pyarrow.parquet")
        table = pq.read_table(train_path)
        has_id = "id" in table.column_names
        if "state" not in table.column_names:
            raise ValueError(f"Training parquet missing 'state' column: {train_path}")
        n_rows = table.num_rows
        for i in range(n_rows):
            if has_id:
                cid = str(table["id"][i].as_py())
                if cid:
                    train_ids.add(cid)
            norm = _WS_RE.sub(" ", str(table["state"][i].as_py()).lower()).strip()
            if norm and norm not in train_norm:
                train_norm.add(norm)
                train_grams.append(_ngrams(norm))
        return train_ids, train_norm, train_grams, n_rows

    n_rows = 0
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            n_rows += 1
            cid, state_text = _extract_jsonl_train_record(raw)
            if cid:
                train_ids.add(cid)
            norm = _WS_RE.sub(" ", state_text.lower()).strip()
            if norm and norm not in train_norm:
                train_norm.add(norm)
                train_grams.append(_ngrams(norm))
    return train_ids, train_norm, train_grams, n_rows


def check_train_overlap(
    cases: Sequence[dict[str, Any]],
    train_path: Path,
    *,
    fail_on_overlap: bool = False,
) -> dict[str, Any]:
    """Check case ID, normalized state, and 8-gram Jaccard overlap; optionally fail closed."""
    train_sha = sha256_file(train_path)
    train_ids, train_norm, train_grams, n_rows = _load_train_overlap_index(train_path)
    exact_id_hits = 0
    exact_hits = 0
    near_hits = 0
    for case in cases:
        if str(case.get("id", "")) in train_ids:
            exact_id_hits += 1
        norm = _WS_RE.sub(" ", case["state_raw"].lower()).strip()
        if norm in train_norm:
            exact_hits += 1
            continue
        cg = _ngrams(norm)
        if not cg:
            continue
        for tg in train_grams:
            if not tg:
                continue
            inter = len(cg & tg)
            if inter and inter / len(cg | tg) >= OVERLAP_DROP_JACCARD:
                near_hits += 1
                break
    out = {
        "train_path": str(train_path),
        "train_sha256": train_sha,
        "train_rows": n_rows,
        "train_unique_states": len(train_norm),
        "exact_id_overlap": exact_id_hits,
        "exact_overlap_cases": exact_hits,
        "near_overlap_cases": near_hits,
    }
    if fail_on_overlap and (exact_id_hits > 0 or exact_hits > 0 or near_hits > 0):
        raise ValueError(
            f"Train/eval overlap detected ({train_path}): exact_id={exact_id_hits}, "
            f"exact_state={exact_hits}, near_8gram={near_hits}"
        )
    return out


def _aggregate_decisions(decisions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(decisions)
    accs = [bool(d["ok"]) for d in decisions]
    kls = [float(d["kl"]) for d in decisions]
    briers = [float(d["brier"]) for d in decisions]
    confs = [float(d["conf"]) for d in decisions]
    out: dict[str, Any] = {
        "n_decisions": n,
        "accuracy": sum(accs) / n if n else 0.0,
        "kl_from_gold": sum(kls) / n if n else 0.0,
        "brier": sum(briers) / n if n else 0.0,
        "ece": compute_ece_10bin(accs, confs),
        "mean_confidence": sum(confs) / n if n else 0.0,
    }
    if decisions and "option_mass" in decisions[0]:
        out["mean_option_mass"] = sum(float(d["option_mass"]) for d in decisions) / n
    return out


def _group_metrics(decisions: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in decisions:
        buckets[str(d[key])].append(d)
    return {k: _aggregate_decisions(buckets[k]) for k in sorted(buckets)}


def _run_dry(
    cases: Sequence[dict[str, Any]], dry_mode: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    prior_counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    if dry_mode == "prior":
        for case in cases:
            for qid, gq in case["gold"].items():
                key = (case["workflow"], qid)
                for opt, prob in gq["probabilities"].items():
                    prior_counts[key][opt] += float(prob)

    decisions: list[dict[str, Any]] = []
    preds_jsonl: list[dict[str, Any]] = []
    for case in cases:
        for qid, gq in case["gold"].items():
            opts = list(gq["probabilities"].keys())
            if dry_mode == "gold":
                pred = dict(gq["probabilities"])
            elif dry_mode == "uniform":
                pred = {o: 1.0 / len(opts) for o in opts}
            else:
                pred = dict(prior_counts[(case["workflow"], qid)])
            ok, kl, brier, conf, norm_probs = score_one(pred, gq)
            decisions.append(
                {
                    "id": case["id"],
                    "workflow": case["workflow"],
                    "question": qid,
                    "type": gq["type"],
                    "ok": ok,
                    "kl": kl,
                    "brier": brier,
                    "conf": conf,
                }
            )
            preds_jsonl.append(
                {
                    "id": case["id"],
                    "workflow": case["workflow"],
                    "question": qid,
                    "type": gq["type"],
                    "probabilities": norm_probs,
                }
            )
    return decisions, preds_jsonl, {}


def _load_model_and_tokenizer(
    model_arg: str,
    adapter_arg: str | None,
    base_revision: str,
    adapter_revision: str | None,
    *,
    arm: str,
    attn_implementation: str = DEFAULT_ATTN_IMPLEMENTATION,
) -> tuple[Any, Any, str, bool, str]:
    torch = importlib.import_module("torch")
    peft = importlib.import_module("peft")
    transformers = importlib.import_module("transformers")

    if attn_implementation not in ATTN_IMPLEMENTATIONS:
        raise ValueError(f"Unsupported attn_implementation: {attn_implementation!r}")
    if attn_implementation == "inkling2_relative_flex":
        importlib.import_module("halo.models.attention.inkling2_relative_flex").register_inkling2_relative_flex()

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": attn_implementation,
    }

    adapter_source: str | None = adapter_arg
    if arm == "trained" and adapter_source is None:
        cand_path = Path(model_arg)
        if (cand_path.is_dir() and (cand_path / "adapter_config.json").is_file()) or adapter_revision is not None:
            adapter_source = model_arg
        else:
            raise ValueError("--adapter (or a PEFT adapter --model) is required for --arm trained")

    is_adapter = adapter_source is not None
    if is_adapter:
        assert adapter_source is not None
        ap = Path(adapter_source)
        if ap.exists():
            if not (ap / "adapter_config.json").is_file():
                raise FileNotFoundError(f"{ap} has no adapter_config.json")
            peft_cfg = peft.PeftConfig.from_pretrained(str(ap))
            peft_load_ref = str(ap)
            peft_rev_kw: dict[str, Any] = {}
        else:
            if not adapter_revision or not _COMMIT_SHA_RE.fullmatch(adapter_revision):
                raise ValueError("--adapter-revision must be a full 40-character commit sha for a Hub adapter repo")
            peft_cfg = peft.PeftConfig.from_pretrained(adapter_source, revision=adapter_revision)
            peft_load_ref = adapter_source
            peft_rev_kw = {"revision": adapter_revision}
        base_id = peft_cfg.base_model_name_or_path
        base_rev_kw = {} if Path(base_id).exists() else {"revision": base_revision}
        tokenizer = transformers.AutoTokenizer.from_pretrained(base_id, **base_rev_kw)
        base_model = transformers.AutoModelForImageTextToText.from_pretrained(base_id, **base_rev_kw, **load_kwargs)
        model = peft.PeftModel.from_pretrained(base_model, peft_load_ref, **peft_rev_kw)
        resolved_base = base_id
    else:
        mp = Path(model_arg)
        rev_kw = {} if mp.exists() else {"revision": base_revision}
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_arg, **rev_kw)
        model = transformers.AutoModelForImageTextToText.from_pretrained(model_arg, **rev_kw, **load_kwargs)
        resolved_base = model_arg

    if tokenizer.pad_token is None:
        tokenizer.pad_token = PAD_TOKEN_FALLBACK
    tokenizer.padding_side = "left"
    model.eval()
    conv_path = detect_conv_path()
    return model, tokenizer, resolved_base, is_adapter, conv_path


def _run_logprob_gpu(
    cases: Sequence[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    *,
    arm: str,
    batch_size: int,
    reasoning_effort: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    torch = importlib.import_module("torch")

    letter_token_pairs: list[tuple[int, int]] = []
    for ch in LETTERS:
        bare_ids = tokenizer.encode(ch, add_special_tokens=False)
        sp_ids = tokenizer.encode(" " + ch, add_special_tokens=False)
        if len(bare_ids) != 1 or len(sp_ids) != 1:
            raise ValueError(f"Expected single token for letter {ch!r}, got bare={bare_ids}, space={sp_ids}")
        letter_token_pairs.append((int(bare_ids[0]), int(sp_ids[0])))

    items: list[tuple[dict[str, Any], str, dict[str, Any], str, list[str]]] = []
    for case in cases:
        for qid in sorted(case["questions"].keys()):
            q = case["questions"][qid]
            user_prompt, opts = build_logprob_prompt(case["workflow"], case["state_raw"], qid, q)
            rendered = render_inkling_sys1_prompt(
                tokenizer, build_messages(user_prompt, arm), reasoning_effort=reasoning_effort
            )
            items.append((case, qid, case["gold"][qid], rendered, opts))

    device = next(model.parameters()).device
    decisions: list[dict[str, Any]] = []
    preds_jsonl: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = [x[3] for x in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            log_probs_full = torch.log_softmax(logits, dim=-1)

            for row_idx, (case, qid, gq, _rendered, opts) in enumerate(batch):
                k = len(opts)
                opt_logp = []
                for opt_idx in range(k):
                    id_bare, id_sp = letter_token_pairs[opt_idx]
                    opt_logp.append(torch.logsumexp(log_probs_full[row_idx, [id_bare, id_sp]], dim=0))
                opt_logp_t = torch.stack(opt_logp)
                option_mass = float(torch.exp(torch.logsumexp(opt_logp_t, dim=0)).item())
                probs_t = torch.softmax(opt_logp_t, dim=0).tolist()
                pred_map = dict(zip(opts, probs_t, strict=True))
                ok, kl, brier, conf, norm_probs = score_one(pred_map, gq)
                decisions.append(
                    {
                        "id": case["id"],
                        "workflow": case["workflow"],
                        "question": qid,
                        "type": gq["type"],
                        "ok": ok,
                        "kl": kl,
                        "brier": brier,
                        "conf": conf,
                        "option_mass": option_mass,
                    }
                )
                preds_jsonl.append(
                    {
                        "id": case["id"],
                        "workflow": case["workflow"],
                        "question": qid,
                        "type": gq["type"],
                        "probabilities": norm_probs,
                    }
                )

    elapsed = time.perf_counter() - t0
    extra = {
        "elapsed_seconds": elapsed,
        "ms_per_case": 1000.0 * elapsed / max(len(cases), 1),
        "ms_per_decision": 1000.0 * elapsed / max(len(items), 1),
    }
    return decisions, preds_jsonl, extra


def _generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    stop_token_ids: tuple[int, ...],
) -> list[tuple[str, int, bool]]:
    torch = importlib.import_module("torch")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    in_len = int(enc["input_ids"].shape[1])

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": list(stop_token_ids),
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        if top_k > 0:
            gen_kwargs["top_k"] = top_k

    with torch.inference_mode():
        out_ids = model.generate(**enc, **gen_kwargs)

    stop_set = set(stop_token_ids)
    results: list[tuple[str, int, bool]] = []
    for row in out_ids:
        gen_toks = row[in_len:].tolist()
        stop_pos = next((i for i, tok in enumerate(gen_toks) if tok in stop_set), None)
        if stop_pos is not None:
            kept = gen_toks[:stop_pos]
            hit_cap = False
        else:
            kept = [t for t in gen_toks if t != tokenizer.pad_token_id]
            hit_cap = len(kept) >= max_new_tokens
        raw_text = tokenizer.decode(kept, skip_special_tokens=False)
        text = extract_inkling_text_channel(raw_text)
        results.append((text, len(kept), hit_cap))
    return results


def _run_json_case_gpu(
    cases: Sequence[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    *,
    arm: str,
    batch_size: int,
    max_new_tokens: int,
    seeds: tuple[int, ...],
    temperature: float,
    top_p: float,
    top_k: int,
    reasoning_effort: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    prompts = [
        render_inkling_sys1_prompt(
            tokenizer,
            build_messages(build_json_case_prompt(c["workflow"], c["state_raw"], c["questions"]), arm),
            reasoning_effort=reasoning_effort,
        )
        for c in cases
    ]
    stop_token_ids = resolve_stop_token_ids(tokenizer, model)
    decisions: list[dict[str, Any]] = []
    preds_jsonl: list[dict[str, Any]] = []
    rollouts: list[dict[str, Any]] = []
    strict_cases = 0
    lenient_cases = 0
    cap_cases = 0
    total_new_tokens = 0
    total_case_runs = 0
    t0 = time.perf_counter()

    for seed in seeds:
        for start in range(0, len(cases), batch_size):
            batch_cases = cases[start : start + batch_size]
            batch_prompts = prompts[start : start + batch_size]
            gens = _generate_batch_hf(
                model,
                tokenizer,
                batch_prompts,
                seed=seed,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_token_ids=stop_token_ids,
            )
            for case, (reply, n_tok, at_cap) in zip(batch_cases, gens, strict=True):
                strict_ok, lenient_ok, probs_by_qid, labels_by_qid = parse_json_case_reply(reply, case["questions"])
                total_case_runs += 1
                strict_cases += int(strict_ok)
                lenient_cases += int(lenient_ok)
                cap_cases += int(at_cap)
                total_new_tokens += int(n_tok)
                rollouts.append(
                    {
                        "id": case["id"],
                        "workflow": case["workflow"],
                        "seed": seed,
                        "strict_valid": strict_ok,
                        "lenient_valid": lenient_ok,
                        "new_tokens": int(n_tok),
                        "at_cap": bool(at_cap),
                        "reply_sha256": sha256_text(reply),
                        "reply": reply,
                        "parsed_labels": labels_by_qid,
                    }
                )
                for qid in sorted(case["questions"].keys()):
                    gq = case["gold"][qid]
                    ok, kl, brier, conf, norm_probs = score_one(probs_by_qid[qid], gq)
                    decisions.append(
                        {
                            "id": case["id"],
                            "workflow": case["workflow"],
                            "question": qid,
                            "type": gq["type"],
                            "seed": seed,
                            "ok": ok,
                            "kl": kl,
                            "brier": brier,
                            "conf": conf,
                            "strict_valid": strict_ok,
                            "lenient_valid": lenient_ok,
                        }
                    )
                    preds_jsonl.append(
                        {
                            "id": case["id"],
                            "workflow": case["workflow"],
                            "question": qid,
                            "type": gq["type"],
                            "seed": seed,
                            "probabilities": norm_probs,
                        }
                    )

    elapsed = time.perf_counter() - t0
    denom = max(total_case_runs, 1)
    extra = {
        "elapsed_seconds": elapsed,
        "ms_per_case": 1000.0 * elapsed / denom,
        "strict_json_case_rate": strict_cases / denom,
        "lenient_json_case_rate": lenient_cases / denom,
        "at_cap_rate": cap_cases / denom,
        "mean_new_tokens": total_new_tokens / denom,
    }
    return decisions, preds_jsonl, extra, rollouts


def _exact_sign_test_p(better: int, worse: int) -> float:
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _validate_receipt_pair(bare: dict[str, Any], trained: dict[str, Any]) -> tuple[str, str]:
    if bare["mode"] != trained["mode"]:
        raise ValueError(f"Mode mismatch: {bare['mode']} vs {trained['mode']}")
    if bare["dataset_sha256"] != trained["dataset_sha256"]:
        raise ValueError("Dataset SHA mismatch between receipts")
    bare_conv = str(bare.get("conv_path", "unknown"))
    trained_conv = str(trained.get("conv_path", "unknown"))
    if bare_conv == "unknown" or trained_conv == "unknown":
        raise ValueError(f"Refusing compare with unknown conv_path: bare={bare_conv!r}, trained={trained_conv!r}")
    if bare_conv != trained_conv:
        raise ValueError(f"conv_path mismatch: bare={bare_conv!r} vs trained={trained_conv!r}")
    if bare_conv == "dry_run":
        if not (bare.get("is_dry_run") and trained.get("is_dry_run")):
            raise ValueError("conv_path='dry_run' requires both receipts to be marked is_dry_run=True")
    elif bare_conv not in CONV_PATHS:
        raise ValueError(f"Unsupported conv_path: {bare_conv!r}")
    for key in ("attn_implementation", "reasoning_effort", "seeds"):
        if key in bare and key in trained and bare[key] != trained[key]:
            raise ValueError(f"{key} mismatch: {bare[key]!r} vs {trained[key]!r}")
    return bare_conv, trained_conv


def compare_receipts(bare: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    bare_conv, trained_conv = _validate_receipt_pair(bare, trained)
    b_decs = bare["decisions"]
    t_decs = trained["decisions"]
    if len(b_decs) != len(t_decs):
        raise ValueError("Decision count mismatch")

    by_case_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_case_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bd, td in zip(b_decs, t_decs, strict=True):
        if (bd["id"], bd["question"], bd.get("seed")) != (td["id"], td["question"], td.get("seed")):
            raise ValueError(
                f"Alignment mismatch: {bd['id']}/{bd['question']}/{bd.get('seed')} vs "
                f"{td['id']}/{td['question']}/{td.get('seed')}"
            )
        by_case_b[bd["id"]].append(bd)
        by_case_t[td["id"]].append(td)

    case_ids = sorted(by_case_b.keys())
    n_cases = len(case_ids)
    better = sum(1 for cid in case_ids if sum(d["ok"] for d in by_case_t[cid]) > sum(d["ok"] for d in by_case_b[cid]))
    worse = sum(1 for cid in case_ids if sum(d["ok"] for d in by_case_t[cid]) < sum(d["ok"] for d in by_case_b[cid]))

    rng = random.Random(BOOTSTRAP_SEED)
    boot: dict[str, list[float]] = {m: [] for m in ("accuracy", "kl_from_gold", "brier", "ece")}
    for _ in range(BOOTSTRAP_RESAMPLES):
        sampled = [case_ids[rng.randrange(n_cases)] for _ in range(n_cases)]
        sb = [d for cid in sampled for d in by_case_b[cid]]
        st = [d for cid in sampled for d in by_case_t[cid]]
        mb = _aggregate_decisions(sb)
        mt = _aggregate_decisions(st)
        for m, diffs in boot.items():
            diffs.append(mt[m] - mb[m])

    mb_all = _aggregate_decisions(b_decs)
    mt_all = _aggregate_decisions(t_decs)
    paired: dict[str, dict[str, Any]] = {}
    for m, diffs in boot.items():
        diffs.sort()
        lo = diffs[int(0.025 * len(diffs))]
        hi = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
        row: dict[str, Any] = {
            "bare": mb_all[m],
            "trained": mt_all[m],
            "delta": mt_all[m] - mb_all[m],
            "ci95": [lo, hi],
        }
        if m == "accuracy":
            row["cases_better"] = better
            row["cases_worse"] = worse
            row["cases_tied"] = n_cases - better - worse
            row["sign_test_p"] = _exact_sign_test_p(better, worse)
        paired[m] = row

    wf_b = _group_metrics(b_decs, "workflow")
    wf_t = _group_metrics(t_decs, "workflow")
    tp_b = _group_metrics(b_decs, "type")
    tp_t = _group_metrics(t_decs, "type")

    return {
        "schema": SCHEMA,
        "mode": bare["mode"],
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": bare["dataset_sha256"],
        "bare_conv_path": bare_conv,
        "trained_conv_path": trained_conv,
        "n_cases": n_cases,
        "n_decisions": len(b_decs),
        "paired_trained_minus_bare": paired,
        "by_workflow": {
            w: {
                m: {"bare": wf_b[w][m], "trained": wf_t[w][m], "delta": wf_t[w][m] - wf_b[w][m]}
                for m in ("accuracy", "kl_from_gold", "brier", "ece")
            }
            for w in sorted(wf_b)
        },
        "by_type": {
            t: {
                m: {"bare": tp_b[t][m], "trained": tp_t[t][m], "delta": tp_t[t][m] - tp_b[t][m]}
                for m in ("accuracy", "kl_from_gold", "brier", "ece")
            }
            for t in sorted(tp_b)
        },
        "bare_extra": bare.get("extra", {}),
        "trained_extra": trained.get("extra", {}),
    }


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    parquet_path = resolve_parquet_path(args.parquet)
    cases, parquet_sha = load_test_cases(parquet_path, verify_sha=not args.skip_sha_check)
    overlap = (
        check_train_overlap(cases, args.train_data, fail_on_overlap=True) if args.train_data is not None else None
    )
    seeds = parse_seeds(args.seeds)
    reasoning_effort = normalize_reasoning_effort(args.reasoning_effort)

    if args.dry_run is not None:
        decisions, preds_jsonl, extra = _run_dry(cases, args.dry_run)
        rollouts = None
        template_audit = {"dry_run": args.dry_run, "reasoning_effort": reasoning_effort}
        resolved_base = "dry_run"
        is_adapter = args.arm == "trained"
        ckpt_fp = f"dry_run:{args.dry_run}"
        conv_path = "dry_run"
        is_dry_run = True
    else:
        model, tokenizer, resolved_base, is_adapter, conv_path = _load_model_and_tokenizer(
            args.model,
            args.adapter,
            args.revision,
            args.adapter_revision,
            arm=args.arm,
            attn_implementation=args.attn_implementation,
        )
        template_audit = audit_chat_template_parity(tokenizer, reasoning_effort=reasoning_effort)
        if not template_audit["parity_ok"]:
            raise RuntimeError(f"Inkling-2-Mini System-1 template parity failed: {template_audit}")
        ckpt_target = args.adapter if args.adapter is not None else args.model
        ckpt_fp = _checkpoint_fingerprint(ckpt_target, args.revision, args.adapter_revision)
        is_dry_run = False
        if args.mode == "logprob":
            decisions, preds_jsonl, extra = _run_logprob_gpu(
                cases,
                model,
                tokenizer,
                arm=args.arm,
                batch_size=args.batch_size,
                reasoning_effort=reasoning_effort,
            )
            rollouts = None
        else:
            decisions, preds_jsonl, extra, rollouts = _run_json_case_gpu(
                cases,
                model,
                tokenizer,
                arm=args.arm,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                seeds=seeds,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                reasoning_effort=reasoning_effort,
            )

    if args.out_predictions is not None:
        args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.out_predictions.open("w", encoding="utf-8") as fh:
            for row in preds_jsonl:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
    if args.out_rollouts is not None and rollouts is not None:
        args.out_rollouts.parent.mkdir(parents=True, exist_ok=True)
        with args.out_rollouts.open("w", encoding="utf-8") as fh:
            for row in rollouts:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "schema": SCHEMA,
        "mode": args.mode,
        "arm": args.arm,
        "is_dry_run": is_dry_run,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "dataset_file": DATASET_FILE,
        "dataset_sha256": parquet_sha,
        "dataset_license": DATASET_LICENSE,
        "n_cases": len(cases),
        "n_decisions": len(decisions),
        "model": args.model,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "resolved_base_model": resolved_base,
        "base_revision": args.revision,
        "is_adapter": is_adapter,
        "checkpoint_fingerprint": ckpt_fp,
        "attn_implementation": args.attn_implementation,
        "conv_path": conv_path,
        "reasoning_effort": reasoning_effort,
        "seeds": list(seeds),
        "git_head": _git_head(),
        "env": _collect_env_stamp(),
        "chat_template_audit": template_audit,
        "train_overlap": overlap,
        "metrics": _aggregate_decisions(decisions),
        "by_workflow": _group_metrics(decisions, "workflow"),
        "by_type": _group_metrics(decisions, "type"),
        "extra": extra,
        "decisions": decisions,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LocalLLaMA/typed-decisions eval for Inkling-2-Mini System-1.")
    ap.add_argument("--compare", nargs=2, metavar=("BARE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--mode", choices=MODES, default="logprob")
    ap.add_argument("--arm", choices=ARMS, default=None)
    ap.add_argument("--parquet", type=Path, default=None)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-revision", default=None)
    ap.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    ap.add_argument("--seeds", nargs="+", default=["101,102,103"])
    ap.add_argument("--attn-implementation", choices=ATTN_IMPLEMENTATIONS, default=DEFAULT_ATTN_IMPLEMENTATION)
    ap.add_argument("--reasoning-effort", choices=REASONING_EFFORT_CHOICES, default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--train-data", type=Path, default=None)
    ap.add_argument("--dry-run", choices=DRY_RUN_MODES, default=None)
    ap.add_argument("--out-receipt", type=Path, default=None)
    ap.add_argument("--out-predictions", type=Path, default=None)
    ap.add_argument("--out-rollouts", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare is not None:
        bare = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        trained = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        cmp_res = compare_receipts(bare, trained)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(cmp_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(cmp_res, indent=2, sort_keys=True) + "\n")
        return 0
    if args.arm is None or args.out_receipt is None:
        ap.error("--arm and --out-receipt are required unless --compare is given")
    receipt = run_eval(args)
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps(
            {
                "mode": receipt["mode"],
                "arm": receipt["arm"],
                "conv_path": receipt["conv_path"],
                "metrics": receipt["metrics"],
                "extra": receipt["extra"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
