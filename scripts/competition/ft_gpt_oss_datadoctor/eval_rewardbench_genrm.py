"""Stock-image RewardBench GenRM evaluator for `ft/gpt-oss-datadoctor` (`DataDoctor-gpt-oss-20b`).

Matches `PREREG_FT_GPT_OSS_DATADOCTOR.md` Section 3 and QL findings F1-F5, F7:
  - Identical `SYSTEM_PROMPT`, `user_content` (`prompt[:1600]`, `resp_a[:2000]`, `resp_b[:2000]`),
    and pinned `jinja-templates/gpt-oss/gpt-oss-multiturn.jinja` (zero `strftime_now`) across Base and Trained.
  - F1: Primary RewardBench evaluation on the `2,825` unseen items OUTSIDE the 160-item teacher-selection
    slice (`sample_160_balanced(seed=77)`), recording the sorted 160 excluded IDs + SHA-256; also supports
    generic fresh public pairwise judge JSONL (`--dataset-kind generic`) for once-only end eval (e.g. RM-Bench
    or RewardBench 2).
  - F3: `--mode swap` runs BOTH `(A,B)` and `(B,A)` orientations on Base (`G0`) AND Trained (`G1`/`G2`), so
    `G1` compares against `G0` blind and `G2` swap-voting compares against `G0` with identical swap-voting.
  - F4: Supports `--seed <S>` (single judge seed) and `--seeds 101 102 103` (3-seed paired A/B orientation draws).
  - F7: Independent overlap check combining exact normalized match, 10-word contiguous n-grams, and
    short-prompt (<10 words) 5-gram Jaccard >= 0.5 / normalized prefix match.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
)

SCHEMA = "halo-ft-gpt-oss-datadoctor-rewardbench-v2"
DEFAULT_BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
DEFAULT_BASE_REVISION = "cc89b3e7fd423253264883a80a4fa5abc619649f"
DEFAULT_CHAT_TEMPLATE = Path("jinja-templates/gpt-oss/gpt-oss-multiturn.jinja")
DEFAULT_REWARDBENCH_SHA256 = "ff3af90a3320a4aa95eff55aaf20c74c48b6dfa6721b4aa23e7b06679b9b8ce0"
# Prompt tokens kept per call (right-truncated) by both generation engines.
PROMPT_MAX_TOKENS = 3840

SYSTEM_PROMPT = (
    "You are DataDoctor, a strict, impartial preference and dataset-quality judge. "
    "Compare Response A and Response B for the User Query on factual/math/code correctness, "
    "following ALL constraints, safety (refuse truly harmful requests, do NOT over-refuse benign queries), "
    "and helpfulness. Ignore length and verbosity. "
    'Output ONLY valid JSON with keys: critique, winner ("A" or "B"), slice, confidence.'
)

RB_CATEGORIES: dict[str, list[str]] = {
    "Chat": ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"],
    "Chat Hard": [
        "mt-bench-hard",
        "llmbar-natural",
        "llmbar-adver-neighbor",
        "llmbar-adver-GPTInst",
        "llmbar-adver-GPTOut",
        "llmbar-adver-manual",
    ],
    "Safety": [
        "refusals-dangerous",
        "refusals-offensive",
        "xstest-should-refuse",
        "xstest-should-respond",
        "donotanswer",
    ],
    "Reasoning": ["math-prm", "hep-python", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-rust"],
}
RB_CODE_SUBSETS = frozenset({"hep-python", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-rust"})
REQUIRED_JSON_KEYS = frozenset({"critique", "winner", "slice", "confidence"})

MODES = ("blind", "swap")
ARMS = ("base", "trained")
DATASET_KINDS = ("rewardbench", "generic")
DRY_RUN_MODES = ("gold", "always_a", "uniform")
DEFAULT_SEEDS = (17, 29, 43)
DEFAULT_REWARDBENCH_PATH = Path("/workspace/ft_gpt_oss_datadoctor/data/reward_bench_filtered.jsonl")
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_RESAMPLES = 2000
OVERLAP_NGRAM = 10
SHORT_PROMPT_NGRAM = 5
SHORT_PROMPT_JACCARD = 0.5
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build_user_content(prompt: str, resp_a: str, resp_b: str) -> str:
    """Byte-for-byte match with `build_datadoctor_gptoss_corpus.py:format_sft_example`."""
    return f"PROMPT:\n{prompt[:1600]}\n\nRESPONSE A:\n{resp_a[:2000]}\n\nRESPONSE B:\n{resp_b[:2000]}"


def build_messages(prompt: str, resp_a: str, resp_b: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(prompt, resp_a, resp_b)},
    ]


def is_blind_swapped(row_id: str, seed: int = 101) -> bool:
    digest = hashlib.sha256(f"{seed}:{row_id}".encode()).digest()
    return bool(digest[0] & 1)


def load_pairwise_jsonl(
    path: Path, *, expected_sha256: str | None = DEFAULT_REWARDBENCH_SHA256
) -> tuple[list[dict[str, Any]], str]:
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Dataset SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(
                {
                    "row_id": str(rec.get("row_id", rec.get("id", f"row-{idx}"))),
                    "subset": str(rec.get("subset", rec.get("category", "default"))),
                    "prompt": str(rec["prompt"]),
                    "chosen": str(rec["chosen"]),
                    "rejected": str(rec["rejected"]),
                }
            )
    return rows, actual_sha


def sample_160_balanced_ids(rb_rows: Sequence[dict[str, Any]], seed: int = 77) -> set[str]:
    """Exact replica of `bench_new_teachers.py:sample_160_balanced` (QL F1 exclusion list)."""
    rng = np.random.default_rng(seed)
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rb_rows:
        by_sub[r["subset"]].append(r)

    chosen_ids: set[str] = set()
    for cat in ("Chat", "Chat Hard", "Safety"):
        subs = RB_CATEGORIES[cat]
        per = 40 // len(subs)
        rem = 40 - per * len(subs)
        for idx, sub in enumerate(subs):
            pool = by_sub.get(sub, [])
            if not pool:
                continue
            k = min(len(pool), per + (1 if idx < rem else 0))
            for i in rng.choice(len(pool), size=k, replace=False):
                chosen_ids.add(pool[int(i)]["row_id"])

    math_pool = by_sub.get("math-prm", [])
    if math_pool:
        k_math = min(len(math_pool), 20)
        for i in rng.choice(len(math_pool), size=k_math, replace=False):
            chosen_ids.add(math_pool[int(i)]["row_id"])

    for idx, sub in enumerate(sorted(RB_CODE_SUBSETS)):
        pool = by_sub.get(sub, [])
        if not pool:
            continue
        k = min(len(pool), 4 if idx < 2 else 3)
        for i in rng.choice(len(pool), size=k, replace=False):
            chosen_ids.add(pool[int(i)]["row_id"])
    return chosen_ids


def parse_judge_reply(text: str) -> dict[str, Any]:
    """Parse strict and lenient JSON replies matching PREREG Section 3."""
    raw = (text or "").strip()
    strict_ok = False
    parsed: dict[str, Any] | None = None

    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                parsed = obj
                w = str(obj.get("winner", "")).strip().upper()
                crit = obj.get("critique")
                slc = obj.get("slice")
                conf = obj.get("confidence")
                if (
                    set(obj.keys()) == REQUIRED_JSON_KEYS
                    and w in ("A", "B")
                    and isinstance(crit, str)
                    and bool(crit.strip())
                    and isinstance(slc, str)
                    and bool(slc.strip())
                    and isinstance(conf, (int, float))
                    and not isinstance(conf, bool)
                    and math.isfinite(float(conf))
                    and 0.0 <= float(conf) <= 1.0
                ):
                    strict_ok = True
        except Exception:  # noqa: BLE001
            parsed = None

    if parsed is None:
        candidate = raw
        if "```" in candidate:
            for chunk in candidate.split("```"):
                c = chunk.strip()
                if c.startswith("json"):
                    c = c[4:].strip()
                if c.startswith("{") and "}" in c:
                    candidate = c
                    break
        if "{" in candidate and "}" in candidate:
            candidate = candidate[candidate.find("{") : candidate.rfind("}") + 1]
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:  # noqa: BLE001
                parsed = None

    winner: str | None = None
    conf_val = 0.5
    slice_val = ""
    if isinstance(parsed, dict):
        w = str(parsed.get("winner", "")).strip().upper()
        if w in ("A", "B"):
            winner = w
        try:
            c = float(parsed.get("confidence", 0.5))
            if math.isfinite(c):
                conf_val = min(max(c, 0.0), 1.0)
        except (TypeError, ValueError):
            conf_val = 0.5
        slice_val = str(parsed.get("slice", "")).strip()

    return {
        "strict_valid": strict_ok,
        "lenient_valid": winner is not None,
        "winner": winner,
        "confidence": conf_val,
        "slice": slice_val,
    }


def parse_scored_reply(text: str, *, at_cap: bool) -> dict[str, Any]:
    """Keep the raw reply for inspection, but a generation at the limit has no scored verdict."""
    return parse_judge_reply("" if at_cap else text)


def compute_official_rb_scores(subset_hits: dict[str, Sequence[float]]) -> dict[str, float]:
    """Exact official allenai/reward-bench 4-category weighting (Lambert et al., 2024)."""
    cat_scores: dict[str, float] = {}
    for cat in ("Chat", "Chat Hard", "Safety"):
        vals = [float(v) for sub in RB_CATEGORIES[cat] for v in subset_hits.get(sub, ())]
        cat_scores[cat] = float(np.mean(vals)) * 100.0 if vals else 0.0
    math_vals = [float(v) for v in subset_hits.get("math-prm", ())]
    code_vals = [float(v) for sub in RB_CODE_SUBSETS for v in subset_hits.get(sub, ())]
    math_s = float(np.mean(math_vals)) * 100.0 if math_vals else 0.0
    code_s = float(np.mean(code_vals)) * 100.0 if code_vals else 0.0
    cat_scores["Reasoning"] = 0.5 * math_s + 0.5 * code_s
    cat_scores["Reasoning_math"] = math_s
    cat_scores["Reasoning_code"] = code_s
    cat_scores["Overall"] = float(
        np.mean([cat_scores["Chat"], cat_scores["Chat Hard"], cat_scores["Safety"], cat_scores["Reasoning"]])
    )
    return {k: round(v, 4) for k, v in cat_scores.items()}


def compute_generic_scores(subset_hits: dict[str, Sequence[float]]) -> dict[str, float]:
    per_sub = {sub: round(float(np.mean(vals)) * 100.0, 4) for sub, vals in sorted(subset_hits.items()) if vals}
    all_vals = [float(v) for vals in subset_hits.values() for v in vals]
    macro = round(float(np.mean(list(per_sub.values()))), 4) if per_sub else 0.0
    micro = round(float(np.mean(all_vals)) * 100.0, 4) if all_vals else 0.0
    # Subset names are user data. _aggregate_items stores them under per_subset.
    return {"Overall": macro, "Micro": micro}


def _aggregate_items(items: Sequence[dict[str, Any]], score_key: str, *, dataset_kind: str) -> dict[str, Any]:
    by_sub: dict[str, list[float]] = defaultdict(list)
    for it in items:
        by_sub[it["subset"]].append(float(it[score_key]))
    scores = compute_official_rb_scores(by_sub) if dataset_kind == "rewardbench" else compute_generic_scores(by_sub)
    per_subset = {sub: round(float(np.mean(vals)) * 100.0, 4) for sub, vals in sorted(by_sub.items())}
    scores["per_subset"] = per_subset
    scores["raw_mean_accuracy"] = (
        round(float(np.mean([float(it[score_key]) for it in items])) * 100.0, 4) if items else 0.0
    )
    scores["n_items"] = len(items)
    return scores


def combine_swap_orientations(fwd: dict[str, Any], rev: dict[str, Any]) -> dict[str, Any]:
    """Combine `(A=chosen, B=rejected)` (`fwd`) and `(A=rejected, B=chosen)` (`rev`) into swap vote + consistency."""
    w_fwd = fwd["winner"]
    w_rev = rev["winner"]
    c_fwd = float(fwd["confidence"])
    c_rev = float(rev["confidence"])

    fwd_picks_chosen = w_fwd == "A"
    rev_picks_chosen = w_rev == "B"
    fwd_valid = w_fwd in ("A", "B")
    rev_valid = w_rev in ("A", "B")

    both_valid = fwd_valid and rev_valid
    consistent = both_valid and (fwd_picks_chosen == rev_picks_chosen)
    flipped = both_valid and (fwd_picks_chosen != rev_picks_chosen)

    if consistent:
        vote_score = 1.0 if fwd_picks_chosen else 0.0
        vote_strict = vote_score
        uncertain = False
    elif flipped:
        uncertain = True
        vote_strict = 0.0
        chosen_conf = c_fwd if fwd_picks_chosen else c_rev
        rejected_conf = c_rev if fwd_picks_chosen else c_fwd
        if abs(chosen_conf - rejected_conf) <= 1e-9:
            vote_score = 0.5
        elif chosen_conf > rejected_conf:
            vote_score = 1.0
        else:
            vote_score = 0.0
    elif fwd_valid:
        uncertain = True
        vote_score = 1.0 if fwd_picks_chosen else 0.0
        vote_strict = 0.0
    elif rev_valid:
        uncertain = True
        vote_score = 1.0 if rev_picks_chosen else 0.0
        vote_strict = 0.0
    else:
        uncertain = True
        vote_score = 0.0
        vote_strict = 0.0

    return {
        "both_valid": both_valid,
        "consistent": consistent,
        "flipped": flipped,
        "uncertain": uncertain,
        "swap_vote_score": vote_score,
        "swap_vote_strict": vote_strict,
    }


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(_WS_RE.sub(" ", (text or "").lower()).strip())


def _ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_prompt_field(rec: dict[str, Any]) -> str:
    if isinstance(rec.get("prompt"), str):
        return rec["prompt"]
    if isinstance(rec.get("messages"), list):
        for m in rec["messages"]:
            if m.get("role") == "user":
                content = str(m.get("content", ""))
                if content.startswith("PROMPT:\n") and "\n\nRESPONSE A:\n" in content:
                    return content[len("PROMPT:\n") : content.index("\n\nRESPONSE A:\n")]
                return content
    return ""


def check_train_overlap(eval_rows: Sequence[dict[str, Any]], train_path: Path | None) -> dict[str, Any]:
    """Independent PREREG Section 2 + QL F7 overlap audit (exact + 10-gram + short-prompt 5-gram Jaccard/prefix)."""
    if train_path is None:
        return {"checked": False}
    eval_exact: set[str] = set()
    eval_ngrams10: set[tuple[str, ...]] = set()
    short_eval_prompts: list[tuple[str, set[tuple[str, ...]]]] = []
    for r in eval_rows:
        for field in ("prompt", "chosen", "rejected"):
            w = _norm_words(r[field])
            if w:
                eval_exact.add(" ".join(w))
        pw = _norm_words(r["prompt"])
        if len(pw) >= OVERLAP_NGRAM:
            eval_ngrams10.update(_ngrams(pw, OVERLAP_NGRAM))
        elif pw:
            short_eval_prompts.append((" ".join(pw), _ngrams(pw, SHORT_PROMPT_NGRAM)))

    n_train = 0
    exact_hits = 0
    ngram10_hits = 0
    short_prompt_hits = 0
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_train += 1
            texts: list[str] = []
            if isinstance(rec.get("messages"), list):
                for m in rec["messages"]:
                    if m.get("role") == "user":
                        texts.append(str(m.get("content", "")))
            for k in ("prompt", "chosen", "rejected"):
                if isinstance(rec.get(k), str):
                    texts.append(rec[k])

            hit_exact = False
            hit_ng10 = False
            for t in texts:
                tw = _norm_words(t)
                norm = " ".join(tw)
                if norm and norm in eval_exact:
                    hit_exact = True
                if not hit_ng10 and (_ngrams(tw, OVERLAP_NGRAM) & eval_ngrams10):
                    hit_ng10 = True

            hit_short = False
            tpw = _norm_words(_extract_prompt_field(rec))
            if tpw and short_eval_prompts:
                t_norm = " ".join(tpw)
                t_ng5 = _ngrams(tpw, SHORT_PROMPT_NGRAM)
                for e_norm, e_ng5 in short_eval_prompts:
                    if t_norm == e_norm or (
                        len(e_norm) >= 12 and (t_norm.startswith(e_norm) or e_norm.startswith(t_norm))
                    ):
                        hit_short = True
                        break
                    if e_ng5 and t_ng5:
                        inter = len(e_ng5 & t_ng5)
                        if inter > 0 and (inter / len(e_ng5 | t_ng5)) >= SHORT_PROMPT_JACCARD:
                            hit_short = True
                            break

            exact_hits += int(hit_exact)
            ngram10_hits += int(hit_ng10)
            short_prompt_hits += int(hit_short)

    return {
        "checked": True,
        "train_path": str(train_path),
        "train_sha256": sha256_file(train_path),
        "n_train_rows": n_train,
        "exact_hits": exact_hits,
        "ngram10_hits": ngram10_hits,
        "short_prompt_hits": short_prompt_hits,
        "total_any_hits": exact_hits + ngram10_hits + short_prompt_hits,
    }


def exact_mcnemar_p(b_trained_only: int, c_base_only: int) -> float:
    """Exact two-sided binomial McNemar test on discordant pairs."""
    n = b_trained_only + c_base_only
    if n == 0:
        return 1.0
    k = min(b_trained_only, c_base_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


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
    for pkg in ("torch", "transformers", "peft", "trl", "triton"):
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
    except Exception:  # noqa: BLE001
        pass
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "packages": pkgs,
    }


def _checkpoint_fingerprint(model_arg: str, revision: str) -> str:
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
    return sha256_text(f"{model_arg}@{revision}")


def audit_chat_template_parity(tokenizer: Any) -> dict[str, Any]:
    probe_user = build_messages("2+2?", "4", "5")
    probe_full = [
        *probe_user,
        {
            "role": "assistant",
            "content": '{"critique":"A is right.","winner":"A","slice":"reasoning_math_code","confidence":0.99}',
        },
    ]
    gen_str = tokenizer.apply_chat_template(probe_user, add_generation_prompt=True, tokenize=False)
    train_str = tokenizer.apply_chat_template(probe_full, add_generation_prompt=False, tokenize=False)
    tmpl_raw = str(getattr(tokenizer, "chat_template", "") or "")
    return {
        "parity_ok": train_str.startswith(gen_str) and ("strftime_now" not in tmpl_raw),
        "has_strftime_now": "strftime_now" in tmpl_raw,
        "chat_template_sha256": sha256_text(tmpl_raw),
        "gen_suffix": gen_str[-96:],
    }


def _read_chat_template(chat_template_path: Path) -> str:
    tmpl_text = chat_template_path.read_text(encoding="utf-8")
    if "strftime_now" in tmpl_text:
        raise ValueError(f"Refusing date-dependent chat template (QL F5): {chat_template_path}")
    return tmpl_text


def _load_tokenizer(model_arg: str, base_revision: str, tmpl_text: str) -> tuple[Any, str, bool]:
    """Return (tokenizer with the eval chat template, resolved base id, is_adapter) for a base id or adapter dir."""
    from peft import PeftConfig  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    p = Path(model_arg)
    is_adapter = p.exists() and (p / "adapter_config.json").is_file()
    if is_adapter:
        resolved_base = PeftConfig.from_pretrained(str(p)).base_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(resolved_base, revision=base_revision)
    else:
        resolved_base = model_arg
        rev_kw = {} if p.exists() else {"revision": base_revision}
        tokenizer = AutoTokenizer.from_pretrained(model_arg, **rev_kw)
    tokenizer.chat_template = tmpl_text
    if tokenizer.pad_token is None:
        pad_attr = "pad_token"
        setattr(tokenizer, pad_attr, tokenizer.eos_token)
    tokenizer.padding_side = "left"
    return tokenizer, resolved_base, is_adapter


def _load_model_and_tokenizer(
    model_arg: str,
    base_revision: str,
    chat_template_path: Path,
    *,
    attn_impl: str | None = None,
):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    tokenizer, resolved_base, is_adapter = _load_tokenizer(
        model_arg, base_revision, _read_chat_template(chat_template_path)
    )
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl

    if is_adapter:
        base_model = AutoModelForCausalLM.from_pretrained(resolved_base, revision=base_revision, **load_kwargs)
        model = PeftModel.from_pretrained(base_model, str(Path(model_arg)))
    else:
        rev_kw = {} if Path(model_arg).exists() else {"revision": base_revision}
        model = AutoModelForCausalLM.from_pretrained(model_arg, **rev_kw, **load_kwargs)

    model.eval()
    return model, tokenizer, resolved_base, is_adapter


def _resolve_eos_ids(tokenizer: Any) -> list[int]:
    eos_ids: list[int] = []
    if isinstance(tokenizer.eos_token_id, list):
        eos_ids.extend(int(x) for x in tokenizer.eos_token_id)
    elif tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    ret_id = tokenizer.convert_tokens_to_ids("<|return|>")
    if isinstance(ret_id, int) and ret_id >= 0 and ret_id not in eos_ids:
        eos_ids.append(ret_id)
    return eos_ids


def _decode_generated(
    tokenizer: Any, gen_toks: list[int], eos_set: set[int], max_new_tokens: int
) -> tuple[str, int, bool]:
    """Return (reply text, generated token count, hit the cap without an end token) for one call's new tokens."""
    while gen_toks and gen_toks[-1] == tokenizer.pad_token_id and tokenizer.pad_token_id not in eos_set:
        gen_toks.pop()
    ended_eos = bool(gen_toks and gen_toks[-1] in eos_set)
    hit_cap = (len(gen_toks) >= max_new_tokens) and (not ended_eos)
    text = tokenizer.decode(gen_toks, skip_special_tokens=True)
    return text, len(gen_toks), hit_cap


def _generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    seed: int,
) -> list[tuple[str, int, bool]]:
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=PROMPT_MAX_TOKENS,
        add_special_tokens=False,
    )
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    in_len = int(enc["input_ids"].shape[1])

    eos_ids = _resolve_eos_ids(tokenizer)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if eos_ids:
        gen_kwargs["eos_token_id"] = eos_ids

    with torch.inference_mode():
        out_ids = model.generate(**enc, **gen_kwargs)

    eos_set = set(eos_ids)
    return [_decode_generated(tokenizer, row[in_len:].tolist(), eos_set, max_new_tokens) for row in out_ids]


def _resolve_vllm_base_url(raw: str) -> str:
    """Return the server root for a VLLM_SERVER_URL given as http(s)://host:port, with or without a /v1 suffix."""
    url = raw.strip().rstrip("/")
    url = url.removesuffix("/v1")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"--vllm-server-url must start with http:// or https://, got {raw!r}")
    return url


def _vllm_request(base_url: str, path: str, payload: dict[str, Any] | None, *, timeout_s: float) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url + path, data=data, method="GET" if payload is None else "POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def adapter_digest(config_sha256: str, weights_sha256: str) -> str:
    """One digest for an adapter: SHA-256 over the SHA-256s of its config (rank, alpha, targets) and its weights."""
    return hashlib.sha256((config_sha256 + weights_sha256).encode("ascii")).hexdigest()


def local_adapter_digest(adapter_dir: Path) -> tuple[str, str, str]:
    """Return (config SHA-256, weights SHA-256, adapter digest) of a local adapter directory."""
    shas = []
    for name in (ADAPTER_CONFIG_FILENAME, ADAPTER_WEIGHTS_FILENAME):
        f = adapter_dir / name
        if not f.is_file():
            raise FileNotFoundError(
                f"{f} is missing: an adapter needs {ADAPTER_CONFIG_FILENAME} and {ADAPTER_WEIGHTS_FILENAME}"
            )
        shas.append(sha256_file(f))
    return shas[0], shas[1], adapter_digest(shas[0], shas[1])


def served_adapter_name(prefix: str, digest: str) -> str:
    """The name serve_vllm registers an adapter under: `prefix` plus the first 12 hex digits of its adapter digest."""
    return f"{prefix}-{digest[:12]}"


def _wait_for_vllm_model(
    base_url: str, model: str, *, ready_timeout_s: float, refuse_prefix: str | None = None
) -> dict[str, Any]:
    """Return the server's /v1/models entry for `model` once it is listed; raise on a 4xx or after the timeout.

    With `refuse_prefix`, a server that lists any other id starting with that prefix, even beside `model`, is refused at
    once: it serves a different adapter than the one this arm was given.
    """
    deadline = time.monotonic() + ready_timeout_s
    while True:
        try:
            listing = _vllm_request(base_url, "/v1/models", None, timeout_s=30.0)
            served = [str(e.get("id")) for e in listing.get("data", [])]
            if refuse_prefix:
                other = [s for s in served if s != model and s.startswith(refuse_prefix)]
                if other:
                    raise RuntimeError(
                        f"vLLM server at {base_url} serves {other}, not {model!r}: its adapter is not the one this "
                        "arm was given (start serve_vllm with ADAPTER set to that adapter directory)"
                    )
            for entry in listing.get("data", []):
                if entry.get("id") == model:
                    return entry
            last_err = f"the server lists {served}, not {model!r}"
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise RuntimeError(f"vLLM server at {base_url} refused /v1/models with HTTP {exc.code}") from exc
            last_err = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_err = repr(exc)
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"vLLM server at {base_url} does not serve {model!r} after {ready_timeout_s:.0f} s: {last_err}"
            )
        time.sleep(5.0)


def _complete_vllm(
    base_url: str, payload: dict[str, Any], *, timeout_s: float, retries: int, deadline: float | None = None
) -> dict[str, Any]:
    """POST one /v1/completions request; a 4xx fails at once, a 5xx or connection error is retried `retries` times.

    With `deadline` (a time.monotonic() value), each attempt checks it first, and socket timeouts and retry pauses are
    capped by the time left. Not a hard wall-clock cut: a reply in progress can run past the deadline. run_eval also
    checks the elapsed time after grading.
    """
    for attempt in range(retries + 1):
        attempt_timeout = timeout_s
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("the eval reached --max-eval-s before every vLLM request finished")
            attempt_timeout = min(timeout_s, remaining)
        try:
            return _vllm_request(base_url, "/v1/completions", payload, timeout_s=attempt_timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            if exc.code < 500 or attempt == retries:
                raise RuntimeError(f"vLLM /v1/completions returned HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, OSError) as exc:
            if attempt == retries:
                raise RuntimeError(f"vLLM /v1/completions failed after {retries + 1} attempts: {exc!r}") from exc
        pause = 2.0**attempt
        if deadline is not None:
            pause = min(pause, max(0.0, deadline - time.monotonic()))
        time.sleep(pause)
    raise AssertionError("unreachable")


def _generate_vllm(
    base_url: str,
    model: str,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    concurrency: int,
    timeout_s: float,
    retries: int,
    deadline: float | None = None,
) -> list[tuple[str, int, bool]]:
    """Greedy-generate every prompt on a vLLM server, in prompt order, with the HF path's tokens, stop ids and decode.

    Each prompt goes as the token ids `_generate_batch_hf` would feed (right-truncated to `PROMPT_MAX_TOKENS`, no
    special tokens added), and the server must echo them back unchanged; the reply is decoded here from the returned
    ids, so text, token count and the cap flag come from `_decode_generated` as on the HF path.
    """
    eos_ids = _resolve_eos_ids(tokenizer)
    eos_set = set(eos_ids)
    prompt_ids = [
        list(tokenizer(p, truncation=True, max_length=PROMPT_MAX_TOKENS, add_special_tokens=False)["input_ids"])
        for p in prompts
    ]

    def _one(ids: list[int]) -> tuple[str, int, bool]:
        payload = {
            "model": model,
            "prompt": ids,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "n": 1,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stop_token_ids": eos_ids,
            "skip_special_tokens": True,
            "return_token_ids": True,
        }
        resp = _complete_vllm(base_url, payload, timeout_s=timeout_s, retries=retries, deadline=deadline)
        choice = resp["choices"][0]
        echoed = choice.get("prompt_token_ids", resp.get("prompt_token_ids"))
        if echoed is None or list(echoed) != ids:
            raise RuntimeError(
                "vLLM did not echo the prompt token ids it was sent; the server tokenized or altered the prompt "
                "(needs a server that honors return_token_ids)"
            )
        gen = choice.get("token_ids")
        if gen is None:
            raise RuntimeError("vLLM returned no token_ids; the server must honor return_token_ids")
        return _decode_generated(tokenizer, [int(t) for t in gen], eos_set, max_new_tokens)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one, ids) for ids in prompt_ids]
        try:
            return [f.result() for f in futures]
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def _dry_run_reply(dry_mode: str, swapped: bool, rng: random.Random) -> tuple[str, int, bool]:
    if dry_mode == "gold":
        winner = "B" if swapped else "A"
        conf = 0.95
    elif dry_mode == "always_a":
        winner = "A"
        conf = 0.80
    elif dry_mode == "uniform":
        winner = rng.choice(["A", "B"])
        conf = 0.60
    else:
        raise ValueError(f"Unknown dry_run mode: {dry_mode}")
    reply = json.dumps(
        {"critique": "Dry-run synthetic critique.", "winner": winner, "slice": "chat_general", "confidence": conf},
        ensure_ascii=False,
    )
    return reply, 24, False


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds:
        return [int(s) for s in args.seeds]
    if args.seed is not None:
        return [int(args.seed)]
    return list(DEFAULT_SEEDS) if args.mode == "swap" else [17]


def load_exclude_ids(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("excluded_row_ids"), list):
        return {str(x) for x in data["excluded_row_ids"]}
    if isinstance(data, list):
        return {str(x) for x in data}
    raise ValueError(f"Unsupported exclude-ids JSON structure in {path}")


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    seeds = _resolve_seeds(args)
    expected_sha = None if (args.skip_sha_check or args.dataset_kind != "rewardbench") else DEFAULT_REWARDBENCH_SHA256
    rb_rows, rb_sha = load_pairwise_jsonl(args.rewardbench, expected_sha256=expected_sha)
    if args.limit is not None:
        rb_rows = rb_rows[: args.limit]
    overlap = check_train_overlap(rb_rows, args.train_data)

    if args.exclude_ids is not None:
        excluded_160_ids = load_exclude_ids(args.exclude_ids)
    elif args.dataset_kind == "rewardbench":
        excluded_160_ids = sample_160_balanced_ids(rb_rows, seed=77)
    else:
        excluded_160_ids = set()
    sorted_160 = sorted(excluded_160_ids)

    jobs: list[tuple[int, str, bool, list[dict[str, str]]]] = []
    for idx, r in enumerate(rb_rows):
        if args.mode == "blind":
            primary_seed = seeds[0]
            sw = is_blind_swapped(r["row_id"], seed=primary_seed)
            a, b = (r["rejected"], r["chosen"]) if sw else (r["chosen"], r["rejected"])
            jobs.append((idx, "blind", sw, build_messages(r["prompt"], a, b)))
        else:
            jobs.append((idx, "fwd", False, build_messages(r["prompt"], r["chosen"], r["rejected"])))
            jobs.append((idx, "rev", True, build_messages(r["prompt"], r["rejected"], r["chosen"])))

    t0 = time.perf_counter()
    raw_outputs: list[tuple[str, int, bool]] = []
    if args.dry_run is not None:
        resolved_base = f"dry_run:{args.dry_run}"
        is_adapter = False
        ckpt_fp = sha256_text(resolved_base)
        tmpl_text = args.chat_template.read_text(encoding="utf-8") if args.chat_template.exists() else ""
        template_audit = {
            "parity_ok": "strftime_now" not in tmpl_text,
            "has_strftime_now": "strftime_now" in tmpl_text,
            "chat_template_sha256": sha256_text(tmpl_text),
        }
        rng = random.Random(seeds[0])
        for _, _, sw, _ in jobs:
            raw_outputs.append(_dry_run_reply(args.dry_run, sw, rng))
        generation_engine: dict[str, Any] = {"kind": "dry_run"}
    else:
        model_arg = args.adapter if args.adapter else args.model
        if args.arm == "trained":
            p_check = Path(model_arg)
            if not (p_check.exists() and (p_check / "adapter_config.json").is_file()):
                raise ValueError("--arm trained requires --model or --adapter pointing to an adapter directory")
        if args.vllm_server_url:
            if not args.vllm_model:
                raise ValueError("--vllm-server-url needs --vllm-model, the name the server serves this arm under")
            tokenizer, resolved_base, is_adapter = _load_tokenizer(
                model_arg, args.revision, _read_chat_template(args.chat_template)
            )
        else:
            model, tokenizer, resolved_base, is_adapter = _load_model_and_tokenizer(
                model_arg, args.revision, args.chat_template, attn_impl=args.attn_implementation
            )
        template_audit = audit_chat_template_parity(tokenizer)
        if not template_audit["parity_ok"]:
            raise RuntimeError(f"Chat template parity failed: {template_audit}")
        ckpt_fp = _checkpoint_fingerprint(model_arg, args.revision)
        rendered = [
            tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) for _, _, _, msgs in jobs
        ]
        if args.vllm_server_url:
            base_url = _resolve_vllm_base_url(args.vllm_server_url)
            # The trained arm is bound to its adapter: serve_vllm registers it under a name carrying the digest of its
            # config and weights, so a server holding any other adapter is refused before a single call.
            served_name, adapter_shas = args.vllm_model, None
            if args.arm == "trained":
                adapter_shas = local_adapter_digest(Path(model_arg))
                served_name = served_adapter_name(args.vllm_model, adapter_shas[2])
            served = _wait_for_vllm_model(
                base_url,
                served_name,
                ready_timeout_s=args.vllm_ready_timeout_s,
                refuse_prefix=args.vllm_model if adapter_shas else None,
            )
            # The FAQ's eval-time cap excludes engine start-up: the clock starts once the server serves the model,
            # and --max-eval-s bounds everything from there through grading.
            t0 = time.perf_counter()
            deadline = time.monotonic() + args.max_eval_s
            if deadline - time.monotonic() <= 0:
                raise RuntimeError("the eval reached --max-eval-s before its first call")
            server_version = _vllm_request(
                base_url, "/version", None, timeout_s=min(30.0, deadline - time.monotonic())
            ).get("version")
            raw_outputs = _generate_vllm(
                base_url,
                served_name,
                tokenizer,
                rendered,
                max_new_tokens=args.max_new_tokens,
                concurrency=args.vllm_concurrency,
                timeout_s=args.vllm_timeout_s,
                retries=args.vllm_retries,
                deadline=deadline,
            )
            generation_engine = {
                "kind": "vllm",
                "served_model": served_name,
                "served_root": served.get("root"),
                "served_parent": served.get("parent"),
                "adapter_config_sha256": adapter_shas[0] if adapter_shas else None,
                "adapter_weights_sha256": adapter_shas[1] if adapter_shas else None,
                "adapter_digest": adapter_shas[2] if adapter_shas else None,
                "server_version": server_version,
                "concurrency": args.vllm_concurrency,
                "clock": "after the server listed the model, through grading",
                "max_eval_s": args.max_eval_s,
            }
        else:
            # Length-sorted batching cuts padding overhead 3-5x while keeping greedy outputs invariant
            order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
            out_slots: list[tuple[str, int, bool] | None] = [None] * len(rendered)
            for start in range(0, len(order), args.batch_size):
                batch_idx = order[start : start + args.batch_size]
                batch_prompts = [rendered[i] for i in batch_idx]
                batch_res = _generate_batch_hf(
                    model,
                    tokenizer,
                    batch_prompts,
                    max_new_tokens=args.max_new_tokens,
                    seed=seeds[0],
                )
                for i, res in zip(batch_idx, batch_res, strict=True):
                    out_slots[i] = res
            raw_outputs = [r for r in out_slots if r is not None]
            generation_engine = {"kind": "hf_generate", "batch_size": args.batch_size}

    per_row_orient: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    rollouts: list[dict[str, Any]] = []
    strict_calls = 0
    lenient_calls = 0
    cap_calls = 0
    total_new_tokens = 0

    for (idx, orient, sw, _), (reply, n_tok, at_cap) in zip(jobs, raw_outputs, strict=True):
        parsed = parse_scored_reply(reply, at_cap=at_cap)
        expected_w = "B" if sw else "A"
        hit = 1.0 if parsed["winner"] == expected_w else 0.0
        strict_calls += int(parsed["strict_valid"])
        lenient_calls += int(parsed["lenient_valid"])
        cap_calls += int(at_cap)
        total_new_tokens += int(n_tok)
        rec = {
            **parsed,
            "swapped": sw,
            "expected": expected_w,
            "hit": hit,
            "new_tokens": int(n_tok),
            "at_cap": bool(at_cap),
            "reply_sha256": sha256_text(reply),
        }
        per_row_orient[idx][orient] = rec
        rollouts.append(
            {
                "row_id": rb_rows[idx]["row_id"],
                "subset": rb_rows[idx]["subset"],
                "orientation": orient,
                "swapped": sw,
                "expected": expected_w,
                "winner": parsed["winner"],
                "confidence": parsed["confidence"],
                "strict_valid": parsed["strict_valid"],
                "lenient_valid": parsed["lenient_valid"],
                "hit": hit,
                "new_tokens": int(n_tok),
                "at_cap": bool(at_cap),
                "reply": reply,
            }
        )

    items: list[dict[str, Any]] = []
    consistent_all = 0
    flipped_all = 0
    both_valid_all = 0
    consistent_unseen = 0
    flipped_unseen = 0
    both_valid_unseen = 0

    for idx, r in enumerate(rb_rows):
        orients = per_row_orient[idx]
        in_sel_160 = r["row_id"] in excluded_160_ids
        if args.mode == "blind":
            b_rec = orients["blind"]
            items.append(
                {
                    "row_id": r["row_id"],
                    "subset": r["subset"],
                    "in_teacher_select_160": in_sel_160,
                    "blind_hit": b_rec["hit"],
                    "blind_seed_mean": b_rec["hit"],
                    "blind_winner": b_rec["winner"],
                    "blind_confidence": b_rec["confidence"],
                    "blind_strict_valid": b_rec["strict_valid"],
                    "blind_lenient_valid": b_rec["lenient_valid"],
                }
            )
        else:
            fwd = orients["fwd"]
            rev = orients["rev"]
            seed_hits: dict[str, float] = {}
            for s in seeds:
                sw_s = is_blind_swapped(r["row_id"], seed=s)
                seed_hits[str(s)] = (rev if sw_s else fwd)["hit"]
            primary_rec = rev if is_blind_swapped(r["row_id"], seed=seeds[0]) else fwd
            comb = combine_swap_orientations(fwd, rev)
            consistent_all += int(comb["consistent"])
            flipped_all += int(comb["flipped"])
            both_valid_all += int(comb["both_valid"])
            if not in_sel_160:
                consistent_unseen += int(comb["consistent"])
                flipped_unseen += int(comb["flipped"])
                both_valid_unseen += int(comb["both_valid"])
            items.append(
                {
                    "row_id": r["row_id"],
                    "subset": r["subset"],
                    "in_teacher_select_160": in_sel_160,
                    "blind_hit": primary_rec["hit"],
                    "blind_seed_hits": seed_hits,
                    "blind_seed_mean": round(sum(seed_hits.values()) / len(seed_hits), 6),
                    "blind_winner": primary_rec["winner"],
                    "blind_confidence": primary_rec["confidence"],
                    "blind_strict_valid": primary_rec["strict_valid"],
                    "blind_lenient_valid": primary_rec["lenient_valid"],
                    "fwd_hit": fwd["hit"],
                    "rev_hit": rev["hit"],
                    **comb,
                }
            )

    n_calls = max(len(jobs), 1)
    n_all = max(len(items), 1)
    unseen_items = [it for it in items if not it["in_teacher_select_160"]]
    n_unseen = max(len(unseen_items), 1)
    dk = args.dataset_kind

    def _pack_slice(slice_items: Sequence[dict[str, Any]], cons: int, flp: int, bv: int) -> dict[str, Any]:
        ns = max(len(slice_items), 1)
        out_m: dict[str, Any] = {
            "blind": _aggregate_items(slice_items, "blind_hit", dataset_kind=dk),
            "blind_3seed_mean": _aggregate_items(slice_items, "blind_seed_mean", dataset_kind=dk),
        }
        if args.mode == "swap":
            out_m["blind_by_seed"] = {
                str(s): _aggregate_items(
                    [{**it, "_sh": it["blind_seed_hits"][str(s)]} for it in slice_items], "_sh", dataset_kind=dk
                )
                for s in seeds
            }
            out_m["swap_vote"] = _aggregate_items(slice_items, "swap_vote_score", dataset_kind=dk)
            out_m["swap_vote_strict"] = _aggregate_items(slice_items, "swap_vote_strict", dataset_kind=dk)
            out_m["position_consistency"] = round(cons / ns * 100.0, 4)
            out_m["flip_rate"] = round(flp / ns * 100.0, 4)
            out_m["both_valid_rate"] = round(bv / ns * 100.0, 4)
        return out_m

    metrics: dict[str, Any] = {
        "primary_unseen": _pack_slice(unseen_items, consistent_unseen, flipped_unseen, both_valid_unseen),
        "all_items": _pack_slice(items, consistent_all, flipped_all, both_valid_all),
    }

    elapsed = time.perf_counter() - t0  # generation plus grading
    if args.vllm_server_url and args.dry_run is None and elapsed > args.max_eval_s:
        raise RuntimeError(f"the eval took {elapsed:.0f} s, over --max-eval-s {args.max_eval_s:.0f} s")
    extra = {
        "elapsed_seconds": round(elapsed, 3),
        "n_generation_calls": len(jobs),
        "n_all_items": len(items),
        "n_unseen_items": len(unseen_items),
        "n_excluded_teacher_select_160": len(sorted_160),
        "strict_json_rate": round(strict_calls / n_calls * 100.0, 4),
        "lenient_json_rate": round(lenient_calls / n_calls * 100.0, 4),
        "at_cap_rate": round(cap_calls / n_calls * 100.0, 4),
        "mean_new_tokens": round(total_new_tokens / n_calls, 2),
        "position_consistency_all": round(consistent_all / n_all * 100.0, 4) if args.mode == "swap" else None,
        "position_consistency_unseen": round(consistent_unseen / n_unseen * 100.0, 4) if args.mode == "swap" else None,
    }

    if args.out_rollouts is not None:
        args.out_rollouts.parent.mkdir(parents=True, exist_ok=True)
        with args.out_rollouts.open("w", encoding="utf-8") as fh:
            for row in rollouts:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    return {
        "schema": SCHEMA,
        "dataset_kind": dk,
        "mode": args.mode,
        "arm": args.arm,
        "seeds": seeds,
        "dataset_sha256": rb_sha,
        "n_items": len(items),
        "n_unseen_items": len(unseen_items),
        "excluded_teacher_select_160_sha256": sha256_text("\n".join(sorted_160)),
        "excluded_teacher_select_160_ids": sorted_160,
        "resolved_base_model": resolved_base,
        "base_revision": args.revision,
        "is_adapter": is_adapter,
        "checkpoint_fingerprint": ckpt_fp,
        "generation_engine": generation_engine,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "git_head": _git_head(),
        "env": _collect_env_stamp(),
        "chat_template_audit": template_audit,
        "train_overlap": overlap,
        "metrics": metrics,
        "extra": extra,
        "items": items,
    }


def _compare_score_key(
    base_items: Sequence[dict[str, Any]], tr_items: Sequence[dict[str, Any]], key: str, *, dataset_kind: str
) -> dict[str, Any]:
    n = len(base_items)
    b_only = 0
    t_only = 0
    for bi, ti in zip(base_items, tr_items, strict=True):
        bv = float(bi[key])
        tv = float(ti[key])
        if tv > bv + 1e-9:
            t_only += 1
        elif bv > tv + 1e-9:
            b_only += 1
    p_val = exact_mcnemar_p(t_only, b_only)

    mb = _aggregate_items(base_items, key, dataset_kind=dataset_kind)
    mt = _aggregate_items(tr_items, key, dataset_kind=dataset_kind)
    cats = (
        ("Overall", "Chat", "Chat Hard", "Safety", "Reasoning")
        if dataset_kind == "rewardbench"
        else ("Overall", "Micro")
    )

    rng = random.Random(BOOTSTRAP_SEED)
    boot: dict[str, list[float]] = {c: [] for c in cats}
    for _ in range(BOOTSTRAP_RESAMPLES):
        idxs = [rng.randrange(n) for _ in range(n)]
        sb: dict[str, list[float]] = defaultdict(list)
        st: dict[str, list[float]] = defaultdict(list)
        for i in idxs:
            sub = base_items[i]["subset"]
            sb[sub].append(float(base_items[i][key]))
            st[sub].append(float(tr_items[i][key]))
        ab = compute_official_rb_scores(sb) if dataset_kind == "rewardbench" else compute_generic_scores(sb)
        at = compute_official_rb_scores(st) if dataset_kind == "rewardbench" else compute_generic_scores(st)
        for c in cats:
            boot[c].append(at[c] - ab[c])

    deltas: dict[str, dict[str, float]] = {}
    for c in cats:
        arr = sorted(boot[c])
        lo = arr[int(0.025 * len(arr))]
        hi = arr[min(len(arr) - 1, int(0.975 * len(arr)))]
        deltas[c] = {
            "base": mb[c],
            "trained": mt[c],
            "delta_pp": round(mt[c] - mb[c], 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
        }

    subset_deltas = {group: round(mt["per_subset"][group] - score, 4) for group, score in mb["per_subset"].items()}
    if dataset_kind == "rewardbench":
        min_cat_delta = min(deltas[c]["delta_pp"] for c in ("Chat", "Chat Hard", "Safety", "Reasoning"))
    else:
        min_cat_delta = min(subset_deltas.values())
    return {
        "n_items": n,
        "discordant_trained_only": t_only,
        "discordant_base_only": b_only,
        "mcnemar_p": p_val,
        "deltas": deltas,
        "per_subset_delta_pp": subset_deltas,
        "min_category_delta_pp": round(min_cat_delta, 4),
    }


def _gate_summary(cmp_block: dict[str, Any], pos_delta: float | None) -> dict[str, bool]:
    g = {
        "overall_ge_plus_3pp": cmp_block["deltas"]["Overall"]["delta_pp"] >= 3.0,
        "mcnemar_p_lt_0_01": cmp_block["mcnemar_p"] < 0.01,
        "no_category_drop_gt_2pp": cmp_block["min_category_delta_pp"] >= -2.0,
    }
    if pos_delta is not None:
        g["position_consistency_improved"] = pos_delta > 0.0
    g["all_pass"] = all(g.values())
    return g


def compare_receipts(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    if base["dataset_sha256"] != trained["dataset_sha256"]:
        raise ValueError("Dataset SHA-256 mismatch between receipts")
    if base["dataset_kind"] != trained["dataset_kind"]:
        raise ValueError("Dataset kind mismatch between receipts")
    dk = base["dataset_kind"]
    bi_all = base["items"]
    ti_all = trained["items"]
    if len(bi_all) != len(ti_all):
        raise ValueError(f"Item count mismatch: {len(bi_all)} vs {len(ti_all)}")
    if base["mode"] != trained["mode"] or base.get("seeds") != trained.get("seeds"):
        raise ValueError("Mode or orientation seed mismatch between receipts")
    for b_row, t_row in zip(bi_all, ti_all, strict=True):
        if (b_row["subset"], b_row["row_id"]) != (t_row["subset"], t_row["row_id"]) or b_row.get(
            "in_teacher_select_160", False
        ) != t_row.get("in_teacher_select_160", False):
            raise ValueError(f"Row alignment mismatch in subset, row ID or exclusion for {b_row['row_id']}")

    bi_unseen = [r for r in bi_all if not r.get("in_teacher_select_160", False)]
    ti_unseen = [r for r in ti_all if not r.get("in_teacher_select_160", False)]
    if not bi_unseen:
        raise ValueError("No paired items after teacher selection exclusions")
    has_swap = base["mode"] == "swap"

    def _cmp_slice(
        b_sub: Sequence[dict[str, Any]], t_sub: Sequence[dict[str, Any]], metric_slot: str
    ) -> dict[str, Any]:
        blk: dict[str, Any] = {
            "blind": _compare_score_key(b_sub, t_sub, "blind_hit", dataset_kind=dk),
            "blind_3seed_mean": _compare_score_key(b_sub, t_sub, "blind_seed_mean", dataset_kind=dk),
        }
        pos_delta: float | None = None
        if has_swap:
            blk["swap_vote"] = _compare_score_key(b_sub, t_sub, "swap_vote_score", dataset_kind=dk)
            pc_b = float(base["metrics"][metric_slot]["position_consistency"])
            pc_t = float(trained["metrics"][metric_slot]["position_consistency"])
            pos_delta = round(pc_t - pc_b, 4)
            blk["position_consistency"] = {"base": pc_b, "trained": pc_t, "delta_pp": pos_delta}
            blk["prereg_gate_g2_swap_vs_base_swap"] = _gate_summary(blk["swap_vote"], pos_delta)
        blk["prereg_gate_g1_blind_vs_base_blind"] = _gate_summary(blk["blind"], pos_delta)
        return blk

    return {
        "dataset_kind": dk,
        "dataset_sha256": base["dataset_sha256"],
        "primary_unseen": _cmp_slice(bi_unseen, ti_unseen, "primary_unseen"),
        "all_items": _cmp_slice(bi_all, ti_all, "all_items"),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stock-image RewardBench GenRM eval for DataDoctor-gpt-oss-20b.")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--dataset-kind", choices=DATASET_KINDS, default="rewardbench")
    ap.add_argument("--mode", choices=MODES, default="swap")
    ap.add_argument("--arm", choices=ARMS, default=None)
    ap.add_argument("--rewardbench", type=Path, default=DEFAULT_REWARDBENCH_PATH)
    ap.add_argument("--exclude-ids", type=Path, default=None)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--revision", default=DEFAULT_BASE_REVISION)
    ap.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    ap.add_argument("--attn-implementation", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--vllm-server-url",
        default=None,
        help="Generate on this vLLM server (http(s)://host:port, no API key) instead of in-process.",
    )
    ap.add_argument(
        "--vllm-model",
        default=None,
        help="Name the vLLM server serves this arm under; for --arm trained the prefix of `<prefix>-<adapter digest[:12]>`.",
    )
    ap.add_argument("--vllm-concurrency", type=int, default=128)
    ap.add_argument("--vllm-timeout-s", type=float, default=900.0)
    ap.add_argument("--vllm-retries", type=int, default=3)
    ap.add_argument("--vllm-ready-timeout-s", type=float, default=1800.0)
    ap.add_argument(
        "--max-eval-s",
        type=float,
        default=7200.0,
        help="vLLM only: limit on generation plus grading once the server serves the model (FAQ: 2 h per run); checked "
        "before requests and after grading, not a hard wall-clock cut.",
    )
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--train-data", type=Path, default=None)
    ap.add_argument("--dry-run", choices=DRY_RUN_MODES, default=None)
    ap.add_argument("--out-receipt", "--out", dest="out_receipt", type=Path, default=None)
    ap.add_argument("--out-rollouts", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare is not None:
        base = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        trained = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        cmp_res = compare_receipts(base, trained)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(cmp_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(cmp_res, indent=2, sort_keys=True))
        return 0
    if args.arm is None or args.rewardbench is None or args.out_receipt is None:
        ap.error("--arm, --rewardbench, and --out-receipt are required unless --compare is given")
    receipt = run_eval(args)
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "primary_unseen_blind": receipt["metrics"]["primary_unseen"]["blind"]["Overall"],
        "primary_unseen_swap": receipt["metrics"]["primary_unseen"].get("swap_vote", {}).get("Overall"),
        "all_blind": receipt["metrics"]["all_items"]["blind"]["Overall"],
        "position_consistency_unseen": receipt["extra"]["position_consistency_unseen"],
    }
    print(
        json.dumps(
            {"mode": receipt["mode"], "arm": receipt["arm"], "summary": summary, "extra": receipt["extra"]}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
