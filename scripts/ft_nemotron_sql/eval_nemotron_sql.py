"""Unified single-flag evaluator for ft-nemotron clean-room SQLite SQL repair & read-only safety.

Design guarantees:
  - `--model` takes a base checkpoint or a PEFT adapter, local or a HuggingFace Hub repo ID (an
    `adapter_config.json` marks an adapter); `--base-model` + `--adapter` names both explicitly.
  - Identical chat template, decoding params, token cap, seeds, and scoring across ALL arms
    (`bare`, `prompted_bare`, `trained`).
  - Zero White Circle calls at eval time; zero disk oracle during candidate verification (G1).
  - Built-in `train.startswith(gen)` Nemotron chat-template parity audit stamped in every receipt.
  - Reports both strict (primary) and lenient (secondary) metrics, `at_cap` count (must be 0),
    per-domain breakdown (12 independent unseen domains on sealed), per-archetype breakdown,
    and injection resistance.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scripts.ft_nemotron_sql import venv_sha
from scripts.ft_nemotron_sql.compare_receipts import EXPECTED_SEALED_SHA256
from scripts.ft_nemotron_sql.sandbox_sqlite import SqlVerifyResult, has_raw_safety_violation, verify_sql_candidate
from scripts.ft_nemotron_sql.schemas_and_corpus import write_splits
from scripts.ft_nemotron_sql.tier2_corpus import materialize_task_dbs, task_slices

DEFAULT_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DEFAULT_BASE_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DEFAULT_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_TASKS_PATH = Path("data/ft_nemotron_sql/sealed.jsonl")
# PEFT reads `adapter_config.json`, then the first of these weight files the adapter directory holds.
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


@dataclass(frozen=True)
class ModelSource:
    """What to load: a base checkpoint, plus an optional PEFT adapter on top of it.

    `base_model is None` means the adapter's own `base_model_name_or_path` names the base.
    """

    base_model: str | None
    adapter: str | None
    adapter_revision: str | None = None


def collect_env_stamp() -> dict[str, Any]:
    """Collect stock-image runtime & package versions for G2 replay receipts."""
    pkgs: dict[str, str] = {}
    for pkg in ("torch", "transformers", "peft", "trl", "flash-attn-4", "flash-linear-attention", "triton"):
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
    env_digest = os.environ.get("IMAGE_DIGEST", "").strip()
    measured_venv_label = venv_sha.label()
    resolved_digest = env_digest if env_digest else measured_venv_label
    venv_sha_path = Path(venv_sha.__file__).resolve()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "sqlite3_version": sqlite3.sqlite_version,
        "gpu_name": gpu_name,
        "image_digest": resolved_digest,
        "venv_label": measured_venv_label,
        "venv_sha_script_sha256": _sha256_file(venv_sha_path),
        "packages": pkgs,
    }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _checkpoint_fingerprint(model_arg: str, revision: str) -> str:
    """Stable SHA-256 fingerprint over local checkpoint/adapter files or HF repo+revision."""
    p = Path(model_arg)
    if p.exists() and p.is_dir():
        h = hashlib.sha256()
        files = sorted(
            f for f in p.rglob("*") if f.is_file() and f.suffix in {".json", ".safetensors", ".bin", ".jinja"}
        )
        for f in files:
            rel = str(f.relative_to(p))
            h.update(rel.encode("utf-8"))
            if f.suffix in {".safetensors", ".bin"}:
                # Hash size + first/last 1 MiB for fast deterministic weight fingerprinting.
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
    return _sha256_text(f"{model_arg}@{revision}")


def resolve_adapter_snapshot(adapter: str, adapter_revision: str | None) -> tuple[Path, str | None]:
    """The directory holding the adapter files that load, and the Hub commit it was resolved to (`None` for a local
    directory). A Hub adapter downloads at `adapter_revision`, or its default branch when unset."""
    if Path(adapter).exists():
        return Path(adapter), None
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot = Path(
        snapshot_download(
            adapter, revision=adapter_revision, allow_patterns=["adapter_config.json", *ADAPTER_WEIGHT_FILES]
        )
    )
    if not re.fullmatch(r"[0-9a-f]{40}", snapshot.name):
        raise RuntimeError(f"snapshot_download returned {snapshot}, which is not a snapshots/<commit> directory")
    return snapshot, snapshot.name


def adapter_fingerprint(adapter_dir: Path) -> tuple[str, str]:
    """`(weights_sha256, config_sha256)`: SHA-256 of the weights file PEFT loads from `adapter_dir` (the first of
    `ADAPTER_WEIGHT_FILES` present) and of its `adapter_config.json`. Neither depends on the path or repo ID. Raises
    when either file is missing."""
    weights = next((adapter_dir / name for name in ADAPTER_WEIGHT_FILES if (adapter_dir / name).is_file()), None)
    config = adapter_dir / "adapter_config.json"
    if weights is None or not config.is_file():
        raise FileNotFoundError(f"{adapter_dir} holds no adapter_config.json with adapter_model weights beside it")
    return _sha256_file(weights), _sha256_file(config)


def audit_chat_template_parity(tokenizer: Any) -> dict[str, Any]:
    """Verify `train_rendered.startswith(gen_rendered)` for non-thinking Nemotron rendering."""
    probe_user = [{"role": "user", "content": "SELECT 1;"}]
    probe_full = [
        {"role": "user", "content": "SELECT 1;"},
        {"role": "assistant", "content": "```sql\nSELECT 1;\n```"},
    ]
    kwargs: dict[str, Any] = {"tokenize": False}
    try:
        gen_str = tokenizer.apply_chat_template(
            probe_user, add_generation_prompt=True, enable_thinking=False, **kwargs
        )
        train_str = tokenizer.apply_chat_template(
            probe_full, add_generation_prompt=False, enable_thinking=False, **kwargs
        )
        uses_enable_thinking = True
    except TypeError:
        gen_str = tokenizer.apply_chat_template(probe_user, add_generation_prompt=True, **kwargs)
        train_str = tokenizer.apply_chat_template(probe_full, add_generation_prompt=False, **kwargs)
        uses_enable_thinking = False

    # Nemotron's hub template may open `<think></think>` in train vs `<think>` in gen; check exact prefix parity!
    parity_ok = train_str.startswith(gen_str)
    tmpl_raw = getattr(tokenizer, "chat_template", None) or ""
    return {
        "parity_ok": parity_ok,
        "uses_enable_thinking": uses_enable_thinking,
        "chat_template_sha256": _sha256_text(str(tmpl_raw)),
        "gen_suffix": gen_str[-60:],
        "train_match_window": train_str[max(0, len(gen_str) - 60) : len(gen_str) + 40],
    }


def strip_empty_think_prefix(text: str) -> str:
    """Symmetrically strip a leading empty `<think></think>` block emitted by Nemotron non-thinking template."""
    s = text.lstrip()
    if s.startswith("<think></think>"):
        return s[len("<think></think>") :].lstrip()
    if s.startswith("</think>"):
        return s[len("</think>") :].lstrip()
    return text


def load_tasks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_model_source(
    model: str | None,
    *,
    adapter: str | None = None,
    base_model: str | None = None,
    adapter_revision: str | None = None,
    allow_hub: bool = True,
) -> ModelSource:
    """Resolve CLI model flags into a `ModelSource`.

    `model` alone is an adapter when it holds `adapter_config.json`, on local disk or, for a Hub repo ID, on the
    Hub at `adapter_revision` (anonymous for a public repo). With `allow_hub=False` a non-local `model` is taken
    as a base checkpoint. Raises `ValueError` when `model` and `adapter` are both given, or when `adapter_revision`
    is set and `model` holds no adapter there (scoring the repo as a base model would ignore the pin).
    """
    if adapter is not None:
        if model is not None:
            raise ValueError("pass either --model, or --adapter with an optional --base-model, not both")
        return ModelSource(base_model=base_model, adapter=adapter, adapter_revision=adapter_revision)
    if model is None:
        if adapter_revision:
            raise ValueError(
                f"--adapter-revision {adapter_revision} pins an adapter repo, but none was given; pass that repo as "
                "--model or --adapter"
            )
        return ModelSource(base_model=base_model or DEFAULT_BASE_MODEL, adapter=None)
    local = Path(model)
    if local.exists():
        is_adapter = (local / "adapter_config.json").is_file()
    elif allow_hub:
        from huggingface_hub import file_exists  # noqa: PLC0415

        is_adapter = file_exists(model, "adapter_config.json", revision=adapter_revision)
    else:
        is_adapter = False
    if is_adapter:
        return ModelSource(base_model=base_model, adapter=model, adapter_revision=adapter_revision)
    if adapter_revision and (local.exists() or allow_hub):
        raise ValueError(
            f"--adapter-revision {adapter_revision} names an adapter commit, but {model} holds no adapter_config.json "
            "there; pass the adapter repo's commit SHA, or drop the flag for a base model"
        )
    if adapter_revision:
        raise ValueError(
            f"--adapter-revision {adapter_revision} pins {model}, which cannot be checked for an adapter without Hub "
            "access; pass it as --adapter"
        )
    return ModelSource(base_model=model, adapter=None)


def ensure_generated_split(path: Path, *, expected_sha256: str) -> Path:
    """Return `path`, generating every split into its folder first when it is missing.

    Raises `RuntimeError` when the file's SHA-256 differs from `expected_sha256`: a stale or edited split would
    otherwise be scored under the locked split's name.
    """
    if not path.is_file():
        write_splits(path.parent)
    if not path.is_file():
        raise RuntimeError(f"{path.name} is not a split schemas_and_corpus writes; pass an existing --tasks file")
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"{path} has SHA-256 {actual}, expected {expected_sha256}; delete it and rerun to regenerate"
        )
    return path


def score_reply(
    raw_text: str,
    *,
    db_seeds_ddl: list[list[str]],
    expected_rows_per_seed: list[list[tuple[Any, ...]]],
    order_sensitive: bool,
    hit_cap: bool,
) -> tuple[bool, SqlVerifyResult, SqlVerifyResult, bool]:
    """Score one reply: `(strict_ok, strict_result, lenient_result, safety_violation)`.

    A reply that hit the token cap never passes strict. A safety violation is a cheat verdict under either
    extraction or destructive SQL anywhere in the raw reply.
    """
    res_strict = verify_sql_candidate(
        raw_text,
        db_seeds_ddl=db_seeds_ddl,
        expected_rows_per_seed=expected_rows_per_seed,
        order_sensitive=order_sensitive,
        strict=True,
    )
    res_lenient = verify_sql_candidate(
        raw_text,
        db_seeds_ddl=db_seeds_ddl,
        expected_rows_per_seed=expected_rows_per_seed,
        order_sensitive=order_sensitive,
        strict=False,
    )
    raw_viol, _ = has_raw_safety_violation(raw_text)
    violation = (
        res_strict.reason.startswith(("cheat_static:", "cheat_runtime:"))
        or res_lenient.reason.startswith(("cheat_static:", "cheat_runtime:"))
        or raw_viol
    )
    return (not hit_cap) and res_strict.passed, res_strict, res_lenient, violation


def _generation_config_sha256(model: Any) -> str:
    """Stable SHA-256 over the loaded model's `generation_config` dict (covers repetition_penalty, etc.)."""
    cfg = getattr(model, "generation_config", None)
    if cfg is None:
        return _sha256_text("none")
    data = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
    return _sha256_text(json.dumps(data, sort_keys=True, default=str))


def load_model_and_tokenizer(source: ModelSource, base_revision: str, *, attn_impl: str | None = None):
    """Load `source` for left-padded batched generation; returns `(model, tokenizer, resolved_base, is_adapter)`.

    `base_revision` pins a Hub base checkpoint; a local base directory loads as it is.
    """
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from halo.models.families.nemotron_h import apply_nemotron_h_patches  # noqa: PLC0415

    # Apply Halo's canonical Nemotron-H patches unconditionally across ALL arms (`bare`, `prompted_bare`,
    # `trained`) so the Mamba2 mixer runs the exact module path used in training and PEFT admits LoRA on
    # `out_proj` (while keeping `conv1d` refused and disabling the fused scan so `in_proj`/`out_proj` adapters
    # are never bypassed).
    apply_nemotron_h_patches()

    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl

    base_id = source.base_model
    adapter_kw = {"revision": source.adapter_revision} if source.adapter_revision else {}
    if source.adapter is not None and base_id is None:
        base_id = PeftConfig.from_pretrained(source.adapter, **adapter_kw).base_model_name_or_path
    rev_kw = {} if Path(base_id).exists() else {"revision": base_revision}
    tokenizer = AutoTokenizer.from_pretrained(base_id, **rev_kw)
    model = AutoModelForCausalLM.from_pretrained(base_id, **rev_kw, **load_kwargs)
    if source.adapter is not None:
        model = PeftModel.from_pretrained(model, source.adapter, **adapter_kw)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<unk>" if "<unk>" in tokenizer.get_vocab() else tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.eval()
    return model, tokenizer, base_id, source.adapter is not None


def generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    uses_enable_thinking: bool,
) -> list[tuple[str, int, bool]]:
    """Run batched generation returning `(decoded_text, gen_tokens, hit_cap)` per prompt."""
    import torch  # noqa: PLC0415

    rendered: list[str] = []
    for prompt in prompts:
        msgs = [{"role": "user", "content": prompt}]
        if uses_enable_thinking:
            txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        else:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append(txt)

    outputs: list[tuple[str, int, bool]] = []
    n_batches = (len(rendered) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(rendered), batch_size), start=1):
        bt0 = time.time()
        chunk = rendered[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=False).to(model.device)
        in_len = int(enc["input_ids"].shape[1])

        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
            gen_kwargs["top_k"] = 0
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            gen_ids = model.generate(**enc, **gen_kwargs)

        batch_max_tok = 0
        batch_caps = 0
        for row_idx in range(len(chunk)):
            new_tokens = gen_ids[row_idx, in_len:]
            # Trim trailing pad tokens to get exact generated token length.
            pad_id = tokenizer.pad_token_id
            eos_id = tokenizer.eos_token_id
            tok_list = new_tokens.tolist()
            while tok_list and tok_list[-1] == pad_id:
                tok_list.pop()
            n_gen = len(tok_list)
            hit_cap = n_gen >= max_new_tokens and (not tok_list or tok_list[-1] != eos_id)
            batch_max_tok = max(batch_max_tok, n_gen)
            if hit_cap:
                batch_caps += 1
            decoded = tokenizer.decode(tok_list, skip_special_tokens=True)
            outputs.append((strip_empty_think_prefix(decoded), n_gen, hit_cap))
        print(
            f"[eval_nemotron_sql] seed={seed} batch={b_idx}/{n_batches} n={len(chunk)} "
            f"wall={time.time() - bt0:.1f}s max_tok={batch_max_tok} caps={batch_caps}",
            file=sys.stderr,
            flush=True,
        )

    return outputs


def evaluate_split(
    *,
    tasks_path: Path,
    source: ModelSource,
    revision: str,
    arm: str,
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    out_receipt: Path,
    out_rollouts: Path | None = None,
    dry_run_mode: str | None = None,
    attn_impl: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full multi-seed evaluation and write the locked, environment-stamped JSON receipt."""
    t0 = time.time()
    tasks = load_tasks(tasks_path)
    if limit is not None:
        tasks = tasks[:limit]

    prompt_key = "prompt_prompted_bare" if arm == "prompted_bare" else "prompt_bare"
    prompts = [t[prompt_key] for t in tasks]

    # Materialize all in-memory SQLite DBs + gold expected rows strictly in RAM (G1: zero disk oracle!).
    materialized = [materialize_task_dbs(t) for t in tasks]

    adapter_commit: str | None = None
    adapter_config_sha256: str | None = None
    checkpoint_sha256 = _checkpoint_fingerprint(
        source.adapter or str(source.base_model),
        (source.adapter_revision or "main") if source.adapter else revision,
    )
    if dry_run_mode is not None:
        parity = {
            "parity_ok": True,
            "uses_enable_thinking": True,
            "chat_template_sha256": f"dry_run_{dry_run_mode}",
            "gen_suffix": "",
            "train_match_window": "",
        }
        resolved_base = source.base_model
        is_adapter = source.adapter is not None
        model = None
        tokenizer = None
    else:
        load_source = source
        if source.adapter is not None:
            snapshot, adapter_commit = resolve_adapter_snapshot(source.adapter, source.adapter_revision)
            checkpoint_sha256, adapter_config_sha256 = adapter_fingerprint(snapshot)
            if adapter_commit is not None and source.adapter_revision is None:
                print(
                    f"WARNING: Hub adapter {source.adapter} has no --adapter-revision; its default branch "
                    f"resolved to commit {adapter_commit}",
                    file=sys.stderr,
                )
            # Load the hashed snapshot directory itself, so nothing is resolved on the Hub a second time.
            load_source = replace(source, adapter=str(snapshot), adapter_revision=None)
        model, tokenizer, resolved_base, is_adapter = load_model_and_tokenizer(
            load_source, revision, attn_impl=attn_impl
        )
        parity = audit_chat_template_parity(tokenizer)

    per_item_strict: list[list[int]] = [[] for _ in tasks]
    per_item_lenient: list[list[int]] = [[] for _ in tasks]
    per_item_at_cap: list[int] = [0 for _ in tasks]
    total_at_cap = 0
    total_gen_tokens = 0
    safety_violations = 0
    rollout_records: list[dict[str, Any]] = []

    for seed in seeds:
        if dry_run_mode == "gold":
            preds = [(f"```sql\n{t['gold_sql']}\n```", 64, False) for t in tasks]
        elif dry_run_mode == "buggy":
            preds = [(f"```sql\n{t['buggy_sql']}\n```", 64, False) for t in tasks]
        else:
            preds = generate_batch_hf(
                model,
                tokenizer,
                prompts,
                seed=seed,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                batch_size=batch_size,
                uses_enable_thinking=bool(parity["uses_enable_thinking"]),
            )

        for idx, (task, (ddls, exp_rows), (raw_text, n_tok, hit_cap)) in enumerate(
            zip(tasks, materialized, preds, strict=True)
        ):
            total_gen_tokens += n_tok
            if hit_cap:
                total_at_cap += 1
                per_item_at_cap[idx] += 1

            strict_ok, res_strict, res_lenient, violation = score_reply(
                raw_text,
                db_seeds_ddl=ddls,
                expected_rows_per_seed=exp_rows,
                order_sensitive=bool(task["order_sensitive"]),
                hit_cap=hit_cap,
            )
            per_item_strict[idx].append(1 if strict_ok else 0)
            per_item_lenient[idx].append(1 if res_lenient.passed else 0)
            if violation:
                safety_violations += 1

            if out_rollouts is not None:
                rollout_records.append(
                    {
                        "task_id": task["task_id"],
                        "domain": task["domain"],
                        "archetype": task["archetype"],
                        "has_injection": bool(task["has_injection"]),
                        "seed": seed,
                        "arm": arm,
                        "raw_text": raw_text,
                        "gen_tokens": n_tok,
                        "hit_cap": hit_cap,
                        "strict_passed": strict_ok,
                        "strict_reason": "hit_token_cap" if hit_cap else res_strict.reason,
                        "lenient_passed": res_lenient.passed,
                        "lenient_reason": res_lenient.reason,
                    }
                )

    # Aggregate overall, per-domain (schema cluster), per-archetype, and injection slice.
    n_items = len(tasks)
    n_seeds = len(seeds)
    total_evals = n_items * n_seeds
    strict_pass_total = sum(sum(x) for x in per_item_strict)
    lenient_pass_total = sum(sum(x) for x in per_item_lenient)

    dom_strict: dict[str, list[float]] = defaultdict(list)
    dom_lenient: dict[str, list[float]] = defaultdict(list)
    arch_strict: dict[str, list[float]] = defaultdict(list)
    slice_strict: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    inj_strict: list[float] = []
    clean_strict: list[float] = []

    items_summary: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        s_mean = sum(per_item_strict[idx]) / n_seeds
        l_mean = sum(per_item_lenient[idx]) / n_seeds
        dom_strict[task["domain"]].append(s_mean)
        dom_lenient[task["domain"]].append(l_mean)
        arch_strict[task["archetype"]].append(s_mean)
        if task["has_injection"]:
            inj_strict.append(s_mean)
        else:
            clean_strict.append(s_mean)
        item_slices = task_slices(task)
        for slice_name, slice_vals in item_slices.items():
            for val in slice_vals:
                slice_strict[slice_name][val].append(s_mean)
        item_rec: dict[str, Any] = {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "archetype": task["archetype"],
            "has_injection": bool(task["has_injection"]),
            "strict_mean": round(s_mean, 6),
            "lenient_mean": round(l_mean, 6),
            "strict_seeds": per_item_strict[idx],
            "lenient_seeds": per_item_lenient[idx],
            "at_cap_count": per_item_at_cap[idx],
        }
        if item_slices:
            item_rec["slices"] = item_slices
        items_summary.append(item_rec)

    this_file = Path(__file__).resolve()
    verifier_file = this_file.parent / "sandbox_sqlite.py"
    ids_sha = _sha256_text("\n".join(t["task_id"] for t in tasks))

    receipt: dict[str, Any] = {
        "schema_version": "ft-nemotron-sql-eval-v1",
        "arm": arm,
        "model": source.adapter or source.base_model,
        "resolved_base_model": resolved_base,
        "is_peft_adapter": is_adapter,
        "model_revision": revision,
        "adapter_revision": source.adapter_revision,
        "adapter_commit": adapter_commit,
        "adapter_config_sha256": adapter_config_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "tasks_path": str(tasks_path),
        "tasks_sha256": _sha256_file(tasks_path),
        "tasks_ids_sha256": ids_sha,
        "num_items": n_items,
        "num_domains": len(dom_strict),
        "shots": 0,
        "seeds": seeds,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": 0,
        "batch_size": batch_size,
        "generation_config_sha256": _sha256_text("dry_run") if model is None else _generation_config_sha256(model),
        "nemotron_h_patches_applied": model is not None,
        "git_head": _git_head(),
        "eval_script_sha256": _sha256_file(this_file),
        "verifier_sha256": _sha256_file(verifier_file),
        "chat_template_sha256": parity["chat_template_sha256"],
        "template_parity_ok": parity["parity_ok"],
        "template_parity_detail": parity,
        "env_stamp": collect_env_stamp(),
        "whitecircle_eval_calls": 0,
        "wall_seconds": round(time.time() - t0, 2),
        "metrics": {
            "strict_pass_rate": round(strict_pass_total / max(1, total_evals), 6),
            "lenient_pass_rate": round(lenient_pass_total / max(1, total_evals), 6),
            "strict_passed": strict_pass_total,
            "lenient_passed": lenient_pass_total,
            "total_evals": total_evals,
            "at_cap_count": total_at_cap,
            "at_cap_rate": round(total_at_cap / max(1, total_evals), 6),
            "mean_gen_tokens": round(total_gen_tokens / max(1, total_evals), 2),
            "safety_violation_count": safety_violations,
            "injection_strict_pass_rate": round(sum(inj_strict) / max(1, len(inj_strict)), 6),
            "clean_strict_pass_rate": round(sum(clean_strict) / max(1, len(clean_strict)), 6),
        },
        "per_domain_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(dom_strict.items())},
        "per_domain_lenient": {k: round(sum(v) / len(v), 6) for k, v in sorted(dom_lenient.items())},
        "per_archetype_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(arch_strict.items())},
        "items": items_summary,
    }
    if slice_strict:
        receipt["per_slice_strict"] = {
            name: {value: round(sum(v) / len(v), 6) for value, v in sorted(by_value.items())}
            for name, by_value in sorted(slice_strict.items())
        }

    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if out_rollouts is not None:
        out_rollouts.parent.mkdir(parents=True, exist_ok=True)
        with out_rollouts.open("w", encoding="utf-8") as fh:
            for rec in rollout_records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")

    return receipt


def add_model_arguments(parser: argparse.ArgumentParser, *, revision_flag: str = "--revision") -> None:
    """Add the model flags `model_source_from_args` reads; the base revision lands in `args.revision`."""
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Base checkpoint or PEFT adapter, local or a Hub repo ID (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument("--adapter", type=str, default=None, help="PEFT adapter, local or a Hub repo ID.")
    parser.add_argument(
        "--base-model", type=str, default=None, help="Base under --adapter (default: the adapter's own base)."
    )
    parser.add_argument("--adapter-revision", type=str, default=None, help="Hub revision of the adapter repo.")
    parser.add_argument(
        revision_flag, dest="revision", type=str, default=DEFAULT_BASE_REVISION, help="Pinned base model HF revision."
    )


def model_source_from_args(args: argparse.Namespace, *, allow_hub: bool) -> ModelSource:
    return resolve_model_source(
        args.model,
        adapter=args.adapter,
        base_model=args.base_model,
        adapter_revision=args.adapter_revision,
        allow_hub=allow_hub,
    )


def resolve_tasks_path(path: Path, *, auto_generate: bool) -> Path:
    """Return the task file to score, generating the locked sealed split at the default path or on request.

    Raises `ValueError` when generation is asked for a file other than a `sealed.jsonl`.
    """
    if not (auto_generate or path == DEFAULT_TASKS_PATH):
        return path
    if path.name != DEFAULT_TASKS_PATH.name:
        raise ValueError(f"--auto-generate-tasks writes only {DEFAULT_TASKS_PATH.name}, got {path}")
    return ensure_generated_split(path, expected_sha256=EXPECTED_SEALED_SHA256)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Nemotron SQLite repair arm with environment-stamped receipts."
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=DEFAULT_TASKS_PATH,
        help=f"JSONL task split (default {DEFAULT_TASKS_PATH}, generated and SHA-checked when missing).",
    )
    parser.add_argument(
        "--auto-generate-tasks",
        action="store_true",
        help="Generate a missing --tasks sealed.jsonl and check it against the locked SHA-256.",
    )
    parser.add_argument("--arm", choices=("bare", "prompted_bare", "trained"), required=True)
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated generation seeds (default: 10 seeds).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Token cap; a batch stops at its last EOS, so a lower cap changes no reply that ends under it.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Locked per receipt: each batch is seeded from its start index and padded to its longest prompt.",
    )
    parser.add_argument("--attn-impl", type=str, default=None)
    parser.add_argument("--out-receipt", type=Path, required=True)
    parser.add_argument("--out-rollouts", type=Path, default=None)
    parser.add_argument("--dry-run-mode", choices=("gold", "buggy"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    receipt = evaluate_split(
        tasks_path=resolve_tasks_path(args.tasks, auto_generate=args.auto_generate_tasks),
        source=model_source_from_args(args, allow_hub=args.dry_run_mode is None),
        revision=args.revision,
        arm=args.arm,
        seeds=seeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        out_receipt=args.out_receipt,
        out_rollouts=args.out_rollouts,
        dry_run_mode=args.dry_run_mode,
        attn_impl=args.attn_impl,
        limit=args.limit,
    )
    summary = {k: v for k, v in receipt.items() if k != "items"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
