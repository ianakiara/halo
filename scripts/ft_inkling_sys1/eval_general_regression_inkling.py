"""General non-regression evaluator for thinkingmachines/Inkling-2-Mini.

Reuses Halo's immutable 500-item general pack (300 MMLU + 200 AQuA-RAT) with
multi-EOS stop ids, <|content_text|> extraction, conv_path guards, and cap ladder.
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
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEFAULT_TASKS_PATH = Path("configs/ft_inkling_sys1/general_regression_500.jsonl")
LOCKED_PACK_SHA256 = "33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6"
LOCKED_PACK_IDS_SHA256 = "caf646a7f5d84be83c667854740fc90114cfff4432e445050708ceb8a147c937"

PAD_TOKEN_FALLBACK = "<|endoftext|>"
ASSISTANT_MESSAGE_TEMPLATE = "<|message_model|>"
CONTENT_TEXT_MARKER = "<|content_text|>"
CONTENT_THINKING_MARKER = "<|content_thinking|>"
CONTENT_END_MARKER = "<|end_message|>"
END_SAMPLING_MARKER = "<|content_model_end_sampling|>"
VALID_CONV_PATHS = ("native_causal_conv1d", "torch_fallback")
_INKLING2_LOOP_MODULE = "transformers.models.inkling2_loop.modeling_inkling2_loop"

DIGEST_RE = re.compile(
    r"^(?:[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}|replica:[A-Za-z0-9._-]+\+venv_sha256:[0-9a-f]{64})$"
)
_STRICT_ANS_RE = re.compile(
    r"(?:^|\n)\s*(?:\*{0,2})Answer(?:\*{0,2})\s*:\s*\(?([A-E])\)?\b\.?\s*$",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-E])\)?\s*\}", re.IGNORECASE)
_FALLBACK_ANS_RE = re.compile(
    r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*\*{0,2}\(?([A-E])\)?\*{0,2}\b",
    re.IGNORECASE,
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_text(text: str) -> str:
    return _sha_bytes(text.encode("utf-8"))


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _fallback_venv_label() -> str:
    seen = set()
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            seen.add(f"{re.sub(r'[-_.]+', '-', name).lower()}=={dist.version}")
    fields: dict[str, str] = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            fields[key] = value.strip().strip('"')
    except OSError:
        fields = {}
    base_os = f"{fields.get('ID', 'unknown')}-{fields.get('VERSION_ID', 'unknown')}"
    return f"replica:{base_os}+venv_sha256:{_sha_text(chr(10).join(sorted(seen)))}"


def _measure_venv_label() -> tuple[str, str]:
    return _fallback_venv_label(), _sha_file(Path(__file__).resolve())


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
    except (OSError, subprocess.SubprocessError):
        gpu_name = "cpu_dry_run"
    vlabel, vsha = _measure_venv_label()
    env_digest = os.environ.get("IMAGE_DIGEST", "").strip()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "image_digest": env_digest if env_digest else vlabel,
        "venv_label": vlabel,
        "venv_sha_script_sha256": vsha,
        "packages": pkgs,
    }


def _decorator_chose_native(fn: Any) -> bool | None:
    try:
        choice = inspect.getclosurevars(fn).nonlocals.get("is_new_implementation")
    except TypeError:
        return None
    return choice if isinstance(choice, bool) else None


def detect_conv_path() -> str:
    """Inspect Inkling2Loop conv kernel binding via wrapper closure; fail closed to 'unknown'."""
    module = sys.modules.get(_INKLING2_LOOP_MODULE)
    if module is None:
        try:
            module = importlib.import_module(_INKLING2_LOOP_MODULE)
        except Exception:
            return "unknown"
    choices = {
        _decorator_chose_native(getattr(module, name, None)) for name in ("causal_conv1d_fn", "causal_conv1d_update")
    }
    if choices == {True}:
        return "native_causal_conv1d"
    if choices == {False}:
        return "torch_fallback"
    return "unknown"


def resolve_stop_token_ids(eos_from_generation_config: Any, tokenizer_eos_id: int | list[int] | None) -> list[int]:
    """Union generation_config and tokenizer EOS token ids, preserving order without duplicates."""
    eos_ids: list[int] = []
    for src in (eos_from_generation_config, tokenizer_eos_id):
        if isinstance(src, (list, tuple)):
            for tok in src:
                if isinstance(tok, int) and not isinstance(tok, bool) and tok not in eos_ids:
                    eos_ids.append(tok)
        elif isinstance(src, int) and not isinstance(src, bool) and src not in eos_ids:
            eos_ids.append(src)
    if not eos_ids:
        raise ValueError("neither generation_config nor tokenizer defines an eos_token_id")
    return eos_ids


def extract_inkling_text_channel(raw_text: str) -> str:
    """Return final <|content_text|> payload, dropping <|content_thinking|> and special markers."""
    marker = ASSISTANT_MESSAGE_TEMPLATE + CONTENT_TEXT_MARKER
    if marker in raw_text:
        tail = raw_text.rsplit(marker, 1)[1]
    elif CONTENT_TEXT_MARKER in raw_text:
        tail = raw_text.rsplit(CONTENT_TEXT_MARKER, 1)[1]
    elif CONTENT_THINKING_MARKER in raw_text:
        return ""
    else:
        tail = raw_text
    for stopper in (CONTENT_END_MARKER, END_SAMPLING_MARKER):
        if stopper in tail:
            tail = tail.split(stopper, 1)[0]
    return re.sub(r"<\|[^|]+?\|>", "", tail).strip()


def _strip_empty_think(text: str) -> str:
    s = text.lstrip()
    for prefix in ("<think></think>", "</think>"):
        if s.startswith(prefix):
            return s[len(prefix) :].lstrip()
    return text


def extract_choice(raw_text: str, valid_choices: list[str], *, strict: bool) -> str | None:
    """Extract multiple-choice letter (A-E) under strict or lenient rules."""
    cleaned = _strip_empty_think(raw_text).strip()
    valid = {c.upper() for c in valid_choices}
    m = _STRICT_ANS_RE.search(cleaned)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    if strict:
        bare = re.fullmatch(r"\(?([A-E])\)?\.?", cleaned, re.IGNORECASE)
        if bare and bare.group(1).upper() in valid:
            return bare.group(1).upper()
        return None
    for pat in (_BOXED_RE, _FALLBACK_ANS_RE):
        matches = list(pat.finditer(cleaned))
        if matches:
            cand = matches[-1].group(1).upper()
            if cand in valid:
                return cand
    tail = cleaned[-160:]
    lone = list(re.finditer(r"\b([A-E])\b", tail))
    if lone and lone[-1].group(1).upper() in valid:
        return lone[-1].group(1).upper()
    return None


def _checkpoint_sha(model_arg: str, revision: str) -> str:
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
    return _sha_text(f"{model_arg}@{revision}")


def _generation_config_sha(model: Any) -> str:
    cfg = getattr(model, "generation_config", None)
    if cfg is None:
        return _sha_text("none")
    data = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
    return _sha_text(json.dumps(data, sort_keys=True, default=str))


def _load_model_and_tokenizer(
    model_arg: str,
    revision: str,
    *,
    model_class: str,
    attn_implementation: str,
):
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if attn_implementation == "inkling2_relative_flex":
        from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex  # noqa: PLC0415

        register_inkling2_relative_flex()

    p = Path(model_arg)
    is_adapter = p.exists() and (p / "adapter_config.json").is_file()
    base_id = PeftConfig.from_pretrained(str(p)).base_model_name_or_path if is_adapter else model_arg
    rev_kw = {"revision": revision} if revision and not Path(base_id).exists() else {}
    cfg = AutoConfig.from_pretrained(base_id, **rev_kw)
    if model_class == "auto":
        mtype = getattr(cfg, "model_type", "")
        use_vlm = mtype in {"mistral3", "gemma4", "qwen3_vl", "lfm2_vl", "inkling2", "inkling2_loop"}
    else:
        use_vlm = model_class == "image_text_to_text"

    if use_vlm:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        loader = AutoModelForImageTextToText
    else:
        loader = AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(base_id, **rev_kw)
    if tok.pad_token is None:
        vocab = tok.get_vocab()
        if PAD_TOKEN_FALLBACK in vocab:
            tok.pad_token = PAD_TOKEN_FALLBACK
        elif "<unk>" in vocab:
            tok.pad_token = "<unk>"
        else:
            tok.pad_token = tok.eos_token
    if tok.pad_token_id is None:
        raise ValueError("tokenizer has no valid pad_token_id")
    tok.padding_side = "left"

    base_model = loader.from_pretrained(
        base_id,
        **rev_kw,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    model = PeftModel.from_pretrained(base_model, str(p)) if is_adapter else base_model
    model.eval()
    return model, tok, base_id, is_adapter


def _render_messages(
    tokenizer: Any,
    prompt: str,
    *,
    system_prompt: str,
    reasoning_effort: str,
    enable_thinking_false: bool,
) -> str:
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if reasoning_effort:
        try:
            return tokenizer.apply_chat_template(msgs, reasoning_effort=reasoning_effort, **kwargs)
        except TypeError:
            pass
    if enable_thinking_false:
        try:
            return tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(msgs, **kwargs)


def _decode_generated_tokens(
    tokenizer: Any,
    toks: list[int],
    *,
    eos_set: set[int],
    pad_id: int | None,
    max_new_tokens: int,
) -> tuple[str, int, bool]:
    stop = next((i for i, tok_id in enumerate(toks) if tok_id in eos_set), None)
    kept = toks[:stop] if stop is not None else [t for t in toks if t != pad_id]
    n_gen = len(kept)
    hit_cap = stop is None and n_gen >= max_new_tokens
    raw_txt = tokenizer.decode(kept, skip_special_tokens=False)
    return extract_inkling_text_channel(raw_txt), n_gen, hit_cap


def _aggregate_items_metrics(
    items_out: list[dict[str, Any]],
    *,
    num_seeds: int,
    total_gen_tokens: float | None = None,
) -> dict[str, Any]:
    """Compute summary metrics from per-item G1 evaluation records."""
    by_bench_s: dict[str, list[float]] = defaultdict(list)
    by_bench_l: dict[str, list[float]] = defaultdict(list)
    total_at_cap = 0
    gen_sum = 0.0
    for it in items_out:
        by_bench_s[it["benchmark"]].append(float(it["strict_mean"]))
        by_bench_l[it["benchmark"]].append(float(it["lenient_mean"]))
        total_at_cap += int(it["at_cap_count"])
        gen_sum += float(it["mean_gen_tokens"]) * num_seeds
    total_ev = len(items_out) * num_seeds
    eff_tok = gen_sum if total_gen_tokens is None else total_gen_tokens
    return {
        "strict_acc": round(sum(float(it["strict_mean"]) for it in items_out) / max(1, len(items_out)), 6),
        "lenient_acc": round(sum(float(it["lenient_mean"]) for it in items_out) / max(1, len(items_out)), 6),
        "by_benchmark_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_bench_s.items())},
        "by_benchmark_lenient": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_bench_l.items())},
        "at_cap_count": total_at_cap,
        "at_cap_rate": round(total_at_cap / max(1, total_ev), 6),
        "mean_gen_tokens": round(eff_tok / max(1, total_ev), 2),
        "total_evals": total_ev,
    }


def _check_tasks_pack(
    tasks_path: Path,
    expected_tasks_sha256: str | None,
    *,
    skip_sha_check: bool = False,
) -> tuple[str, list[str], list[dict[str, Any]], list[str], str]:
    """Load task JSONL lines and enforce pinned SHA-256 and ID-order checks."""
    tasks_sha = _sha_file(tasks_path)
    raw_lines = [line for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [json.loads(line) for line in raw_lines]
    ids = [str(t["id"]) for t in tasks]
    ids_sha = _sha_text("\n".join(ids))
    if not skip_sha_check and expected_tasks_sha256:
        if tasks_sha != expected_tasks_sha256:
            raise ValueError(f"tasks SHA-256 {tasks_sha} != expected {expected_tasks_sha256}")
        if expected_tasks_sha256 == LOCKED_PACK_SHA256 and ids_sha != LOCKED_PACK_IDS_SHA256:
            raise ValueError(f"tasks IDs SHA-256 {ids_sha} != expected {LOCKED_PACK_IDS_SHA256}")
    return tasks_sha, raw_lines, tasks, ids, ids_sha


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    tasks_sha, _, all_tasks, _, _ = _check_tasks_pack(
        args.tasks,
        getattr(args, "expected_tasks_sha256", LOCKED_PACK_SHA256),
        skip_sha_check=bool(getattr(args, "skip_sha_check", False)),
    )
    offset = int(getattr(args, "task_offset", 0))
    limit = int(getattr(args, "task_limit", 0))
    if offset < 0 or offset >= len(all_tasks):
        raise ValueError(f"task_offset={offset} out of range for {len(all_tasks)} tasks")
    if limit < 0:
        raise ValueError(f"task_limit must be >= 0, got {limit}")
    if offset > 0 and offset % args.batch_size != 0:
        raise ValueError(f"task_offset={offset} must be aligned to batch_size={args.batch_size}")
    end = len(all_tasks) if limit == 0 else min(len(all_tasks), offset + limit)
    tasks = all_tasks[offset:end]
    if not tasks:
        raise ValueError(f"Empty task slice [{offset}:{end}] for {len(all_tasks)} tasks")
    if end < len(all_tasks) and len(tasks) % args.batch_size != 0:
        raise ValueError(f"Non-final shard length={len(tasks)} must be a multiple of batch_size={args.batch_size}")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.dry_run_mode:
        model = tokenizer = None
        resolved_base = args.model or DEFAULT_BASE_MODEL
        is_adapter = False
        tmpl_sha = _sha_text(f"dry_run_{args.dry_run_mode}")
        gencfg_sha = _sha_text("dry_run")
        conv_path = detect_conv_path()
        stop_ids: list[int] = []
        pad_id: int | None = None
    else:
        model, tokenizer, resolved_base, is_adapter = _load_model_and_tokenizer(
            args.model,
            args.revision,
            model_class=args.model_class,
            attn_implementation=args.attn_implementation,
        )
        conv_path = detect_conv_path()
        if conv_path == "unknown":
            raise RuntimeError("detect_conv_path() returned 'unknown'; refusing unverified Inkling conv path")
        stop_ids = resolve_stop_token_ids(
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
            tokenizer.eos_token_id,
        )
        pad_id = int(tokenizer.pad_token_id)
        tmpl_sha = _sha_text(str(getattr(tokenizer, "chat_template", "") or ""))
        gencfg_sha = _generation_config_sha(model)

    per_item_s: list[list[int]] = [[] for _ in tasks]
    per_item_l: list[list[int]] = [[] for _ in tasks]
    per_item_cap: list[int] = [0 for _ in tasks]
    per_item_tok: list[list[int]] = [[] for _ in tasks]
    total_at_cap = 0
    total_gen_tok = 0

    for seed in seeds:
        if args.dry_run_mode == "gold":
            preds = [(f"Answer: {t['gold']}", 8, False) for t in tasks]
        elif args.dry_run_mode == "wrong":
            preds = [("Answer: Z", 8, False) for t in tasks]
        else:
            import torch  # noqa: PLC0415

            rendered = [
                _render_messages(
                    tokenizer,
                    t["prompt"],
                    system_prompt=args.system_prompt,
                    reasoning_effort=args.reasoning_effort,
                    enable_thinking_false=args.enable_thinking_false,
                )
                for t in tasks
            ]
            preds = []
            eos_set = set(stop_ids)
            n_batches = (len(rendered) + args.batch_size - 1) // args.batch_size
            for b_idx, start in enumerate(range(0, len(rendered), args.batch_size), start=1):
                bt0 = time.time()
                chunk = rendered[start : start + args.batch_size]
                enc = tokenizer(
                    chunk, add_special_tokens=False, return_tensors="pt", padding=True, truncation=False
                ).to(model.device)
                in_len = int(enc["input_ids"].shape[1])
                torch.manual_seed(seed + offset + start)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + offset + start)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "pad_token_id": pad_id,
                    "eos_token_id": stop_ids if len(stop_ids) > 1 else stop_ids[0],
                    "use_cache": True,
                }
                if args.temperature > 0.0:
                    gen_kw["do_sample"] = True
                    gen_kw["temperature"] = args.temperature
                    gen_kw["top_p"] = args.top_p
                    gen_kw["top_k"] = 0
                else:
                    gen_kw["do_sample"] = False
                with torch.inference_mode():
                    out_ids = model.generate(**enc, **gen_kw)
                b_caps = 0
                b_max = 0
                for row_i in range(len(chunk)):
                    toks = out_ids[row_i, in_len:].tolist()
                    txt, n_gen, hit_cap = _decode_generated_tokens(
                        tokenizer,
                        toks,
                        eos_set=eos_set,
                        pad_id=pad_id,
                        max_new_tokens=args.max_new_tokens,
                    )
                    b_max = max(b_max, n_gen)
                    if hit_cap:
                        b_caps += 1
                    preds.append((txt, n_gen, hit_cap))
                sys.stderr.write(
                    f"[eval_general_regression_inkling] seed={seed} batch={b_idx}/{n_batches} "
                    f"n={len(chunk)} wall={time.time() - bt0:.1f}s max_tok={b_max} caps={b_caps}\n"
                )
                sys.stderr.flush()

        for idx, (task, (raw_txt, n_tok, hit_cap)) in enumerate(zip(tasks, preds, strict=True)):
            total_gen_tok += n_tok
            per_item_tok[idx].append(n_tok)
            if hit_cap:
                total_at_cap += 1
                per_item_cap[idx] += 1
            pred_s = extract_choice(raw_txt, task["choices"], strict=True)
            pred_l = extract_choice(raw_txt, task["choices"], strict=False)
            ok_s = (not hit_cap) and (pred_s == task["gold"])
            ok_l = pred_l == task["gold"]
            per_item_s[idx].append(1 if ok_s else 0)
            per_item_l[idx].append(1 if ok_l else 0)

    items_out: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        sm = sum(per_item_s[idx]) / len(seeds)
        lm = sum(per_item_l[idx]) / len(seeds)
        items_out.append(
            {
                "id": task["id"],
                "benchmark": task["benchmark"],
                "strict_mean": round(sm, 6),
                "lenient_mean": round(lm, 6),
                "at_cap_count": int(per_item_cap[idx]),
                "mean_gen_tokens": round(sum(per_item_tok[idx]) / len(seeds), 1),
            }
        )

    this_file = Path(__file__).resolve()
    receipt = {
        "schema_version": "halo-ft-general-regression-eval-v2",
        "arm": args.arm,
        "model": args.model,
        "resolved_base_model": resolved_base,
        "is_peft_adapter": is_adapter,
        "model_revision": args.revision,
        "checkpoint_sha256": _checkpoint_sha(args.model, args.revision),
        "tasks_path": str(args.tasks),
        "tasks_sha256": tasks_sha,
        "tasks_ids_sha256": _sha_text("\n".join(t["id"] for t in tasks)),
        "task_offset": offset,
        "task_limit": len(tasks),
        "full_tasks_num_items": len(all_tasks),
        "full_tasks_ids_sha256": _sha_text("\n".join(t["id"] for t in all_tasks)),
        "num_items": len(tasks),
        "seeds": seeds,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "batch_size": args.batch_size,
        "system_prompt_sha256": _sha_text(args.system_prompt),
        "enable_thinking_false": bool(args.enable_thinking_false),
        "reasoning_effort": args.reasoning_effort,
        "attn_implementation": args.attn_implementation,
        "conv_path": conv_path,
        "stop_token_ids": stop_ids,
        "pad_token_id": pad_id,
        "chat_template_sha256": tmpl_sha,
        "generation_config_sha256": gencfg_sha,
        "eval_script_sha256": _sha_file(this_file),
        "env_stamp": _collect_env_stamp(),
        "wall_seconds": round(time.time() - t0, 2),
        "metrics": _aggregate_items_metrics(items_out, num_seeds=len(seeds), total_gen_tokens=float(total_gen_tok)),
        "items": items_out,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in receipt.items() if k != "items"}, indent=2, sort_keys=True) + "\n")
    return receipt


def _sign_p(wins: int, losses: int) -> float:
    n_disc = wins + losses
    if n_disc == 0:
        return 1.0
    return min(
        1.0,
        2.0 * sum(math.comb(n_disc, i) for i in range(min(wins, losses) + 1)) / (2**n_disc),
    )


def _subset_summary(
    bm: dict[str, dict[str, Any]],
    cm: dict[str, dict[str, Any]],
    ids: list[str],
    *,
    seed: int = 20261205,
) -> dict[str, Any]:
    diffs = [float(cm[i]["strict_mean"]) - float(bm[i]["strict_mean"]) for i in ids]
    ldiffs = [float(cm[i]["lenient_mean"]) - float(bm[i]["lenient_mean"]) for i in ids]
    wins_s = sum(1 for d in diffs if d > 1e-9)
    losses_s = sum(1 for d in diffs if d < -1e-9)
    wins_l = sum(1 for d in ldiffs if d > 1e-9)
    losses_l = sum(1 for d in ldiffs if d < -1e-9)
    rng = random.Random(seed)
    boot_s = sorted(
        sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))) / max(1, len(diffs)) for _ in range(5000)
    )
    boot_l = sorted(
        sum(ldiffs[rng.randrange(len(ldiffs))] for _ in range(len(ldiffs))) / max(1, len(ldiffs)) for _ in range(5000)
    )
    n = max(1, len(ids))
    b_s = sum(float(bm[i]["strict_mean"]) for i in ids) / n
    c_s = sum(float(cm[i]["strict_mean"]) for i in ids) / n
    b_l = sum(float(bm[i]["lenient_mean"]) for i in ids) / n
    c_l = sum(float(cm[i]["lenient_mean"]) for i in ids) / n
    by_bench_s: dict[str, dict[str, float]] = {}
    by_bench_l: dict[str, dict[str, float]] = {}
    for bench in sorted({bm[i]["benchmark"] for i in ids}):
        sub = [i for i in ids if bm[i]["benchmark"] == bench]
        m = max(1, len(sub))
        bs = sum(float(bm[i]["strict_mean"]) for i in sub) / m
        cs = sum(float(cm[i]["strict_mean"]) for i in sub) / m
        bl = sum(float(bm[i]["lenient_mean"]) for i in sub) / m
        cl = sum(float(cm[i]["lenient_mean"]) for i in sub) / m
        by_bench_s[bench] = {"n": len(sub), "bare": round(bs, 6), "trained": round(cs, 6), "delta": round(cs - bs, 6)}
        by_bench_l[bench] = {"n": len(sub), "bare": round(bl, 6), "trained": round(cl, 6), "delta": round(cl - bl, 6)}
    return {
        "n_items": len(ids),
        "bare_strict": round(b_s, 6),
        "trained_strict": round(c_s, 6),
        "delta_strict": round(c_s - b_s, 6),
        "bootstrap_95ci_strict": [
            round(boot_s[int(0.025 * len(boot_s))], 6),
            round(boot_s[int(0.975 * len(boot_s))], 6),
        ],
        "bare_lenient": round(b_l, 6),
        "trained_lenient": round(c_l, 6),
        "delta_lenient": round(c_l - b_l, 6),
        "bootstrap_95ci_lenient": [
            round(boot_l[int(0.025 * len(boot_l))], 6),
            round(boot_l[int(0.975 * len(boot_l))], 6),
        ],
        "wins_strict": wins_s,
        "losses_strict": losses_s,
        "sign_test_p_strict": round(_sign_p(wins_s, losses_s), 8),
        "wins_lenient": wins_l,
        "losses_lenient": losses_l,
        "sign_test_p_lenient": round(_sign_p(wins_l, losses_l), 8),
        "by_benchmark_strict": by_bench_s,
        "by_benchmark_lenient": by_bench_l,
    }


_COMPARE_PARITY_KEYS = (
    "tasks_sha256",
    "tasks_ids_sha256",
    "seeds",
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "batch_size",
    "system_prompt_sha256",
    "enable_thinking_false",
    "reasoning_effort",
    "attn_implementation",
    "conv_path",
    "stop_token_ids",
    "pad_token_id",
    "chat_template_sha256",
    "generation_config_sha256",
    "eval_script_sha256",
    "resolved_base_model",
    "model_revision",
)
_CAP_SPLICE_INVARIANT_KEYS = (
    "schema_version",
    "arm",
    "model",
    "resolved_base_model",
    "is_peft_adapter",
    "model_revision",
    "checkpoint_sha256",
    "seeds",
    "temperature",
    "top_p",
    "top_k",
    "system_prompt_sha256",
    "enable_thinking_false",
    "reasoning_effort",
    "attn_implementation",
    "conv_path",
    "stop_token_ids",
    "pad_token_id",
    "chat_template_sha256",
    "generation_config_sha256",
)
_CAP_LADDER_COMPARE_KEYS = (
    "base_max_new_tokens",
    "base_eval_script_sha256",
    "cap_max_new_tokens",
    "cap_tasks_sha256",
    "cap_tasks_ids_sha256",
    "replaced_ids_sha256",
    "ladder_history",
)
_MERGE_PARITY_KEYS = (
    "schema_version",
    "arm",
    "model",
    "resolved_base_model",
    "is_peft_adapter",
    "model_revision",
    "checkpoint_sha256",
    "tasks_sha256",
    "seeds",
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "batch_size",
    "system_prompt_sha256",
    "enable_thinking_false",
    "reasoning_effort",
    "attn_implementation",
    "conv_path",
    "stop_token_ids",
    "pad_token_id",
    "chat_template_sha256",
    "generation_config_sha256",
    "eval_script_sha256",
)


def _validate_receipt_env(rec: dict[str, Any], label: str) -> str:
    vl = str(rec.get("env_stamp", {}).get("venv_label", "")).strip()
    if not DIGEST_RE.fullmatch(vl):
        raise ValueError(f"Invalid venv_label in {label}: {vl!r}")
    if rec.get("conv_path") not in VALID_CONV_PATHS:
        raise ValueError(f"Invalid conv_path in {label}: {rec.get('conv_path')!r}")
    return vl


def merge_shard_receipts(
    shard_paths: list[Path],
    *,
    tasks_path: Path,
    expected_tasks_sha256: str | None,
    skip_sha_check: bool = False,
    out_receipt: Path,
) -> dict[str, Any]:
    """Deterministically merge contiguous batch-aligned G1 shards with full parity checks."""
    if len(shard_paths) < 2:
        raise ValueError(f"--merge requires at least 2 shard receipts, got {len(shard_paths)}")
    tasks_sha, _, _, full_ids, full_ids_sha = _check_tasks_pack(
        tasks_path,
        expected_tasks_sha256,
        skip_sha_check=skip_sha_check,
    )

    loaded = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in shard_paths]
    sorted_pairs = sorted(loaded, key=lambda pair: int(pair[1].get("task_offset", 0)))
    ref_path, ref = sorted_pairs[0]
    ref_venv = str(ref.get("env_stamp", {}).get("venv_label", "")).strip()
    if not DIGEST_RE.fullmatch(ref_venv):
        raise ValueError(f"Invalid venv_label in shard {ref_path}: {ref_venv!r}")

    merged_items: list[dict[str, Any]] = []
    expected_offset = 0
    weighted_gen_tokens = 0.0
    for path, shard in sorted_pairs:
        if shard.get("tasks_sha256") != tasks_sha:
            raise ValueError(f"Shard {path} tasks_sha256 {shard.get('tasks_sha256')} != {tasks_sha}")
        for key in _MERGE_PARITY_KEYS:
            if shard.get(key) != ref.get(key):
                raise ValueError(f"Shard {path} mismatch on {key}: {shard.get(key)!r} != {ref.get(key)!r}")
        vl = str(shard.get("env_stamp", {}).get("venv_label", "")).strip()
        if vl != ref_venv:
            raise ValueError(f"Shard {path} venv_label {vl!r} != {ref_venv!r}")
        off = int(shard.get("task_offset", -1))
        items = list(shard.get("items", []))
        if off != expected_offset or len(items) != int(shard.get("num_items", -1)) or not items:
            raise ValueError(
                f"Shard {path} offset/count mismatch: offset={off}, expected={expected_offset}, items={len(items)}"
            )
        expected_offset += len(items)
        merged_items.extend(items)
        m = shard.get("metrics", {})
        weighted_gen_tokens += float(m.get("mean_gen_tokens", 0.0)) * int(m.get("total_evals", 0))

    if len(merged_items) != len(full_ids) or [it["id"] for it in merged_items] != full_ids:
        raise ValueError(
            f"Merged shards do not cover full tasks exactly: got {len(merged_items)} vs expected {len(full_ids)}"
        )

    merged = dict(ref)
    merged["tasks_path"] = str(tasks_path)
    merged["tasks_sha256"] = tasks_sha
    merged["tasks_ids_sha256"] = _sha_text("\n".join(full_ids))
    merged["task_offset"] = 0
    merged["task_limit"] = len(merged_items)
    merged["full_tasks_num_items"] = len(full_ids)
    merged["full_tasks_ids_sha256"] = merged["tasks_ids_sha256"]
    merged["num_items"] = len(merged_items)
    merged["wall_seconds"] = round(sum(float(s.get("wall_seconds", 0.0)) for _, s in sorted_pairs), 2)
    merged["merged_from_shards"] = [
        {
            "file": p.name,
            "task_offset": int(s["task_offset"]),
            "num_items": int(s["num_items"]),
            "sha256": _sha_file(p),
        }
        for p, s in sorted_pairs
    ]
    merged["metrics"] = _aggregate_items_metrics(
        merged_items,
        num_seeds=len(ref["seeds"]),
        total_gen_tokens=weighted_gen_tokens,
    )
    merged["items"] = merged_items
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in merged.items() if k != "items"}, indent=2, sort_keys=True) + "\n")
    return merged


def extract_capped_tasks(
    bare_path: Path,
    trained_path: Path,
    *,
    tasks_path: Path,
    expected_tasks_sha256: str | None,
    skip_sha_check: bool = False,
    out_tasks: Path,
) -> dict[str, Any]:
    """Extract the exact in-order union of items capped in either arm for the G1 cap ladder."""
    tasks_sha, raw_lines, _, full_ids, full_ids_sha = _check_tasks_pack(
        tasks_path,
        expected_tasks_sha256,
        skip_sha_check=skip_sha_check,
    )
    bare = json.loads(bare_path.read_text(encoding="utf-8"))
    cand = json.loads(trained_path.read_text(encoding="utf-8"))
    for key in _COMPARE_PARITY_KEYS:
        if bare.get(key) != cand.get(key):
            raise ValueError(f"Cannot extract capped union across mismatched receipts on {key}")
    bare_venv = _validate_receipt_env(bare, f"bare ({bare_path})")
    cand_venv = _validate_receipt_env(cand, f"trained ({trained_path})")
    if bare_venv != cand_venv:
        raise ValueError(f"Cannot extract capped union across mismatched venv_label: {bare_venv!r} vs {cand_venv!r}")

    for lbl, rec in (("bare", bare), ("trained", cand)):
        if rec.get("tasks_sha256") != tasks_sha:
            raise ValueError(f"{lbl} tasks_sha256 {rec.get('tasks_sha256')} != {tasks_sha}")
        if rec.get("tasks_ids_sha256") != full_ids_sha:
            raise ValueError(f"{lbl} tasks_ids_sha256 {rec.get('tasks_ids_sha256')} != {full_ids_sha}")
        if [str(it["id"]) for it in rec.get("items", [])] != full_ids:
            raise ValueError(f"{lbl} item IDs do not match {tasks_path}")

    bare_by_id = {str(it["id"]): it for it in bare["items"]}
    cand_by_id = {str(it["id"]): it for it in cand["items"]}
    union_lines: list[str] = []
    union_ids: list[str] = []
    n_capped_bare = 0
    n_capped_trained = 0
    for tid, line in zip(full_ids, raw_lines, strict=True):
        b_cap = int(bare_by_id[tid].get("at_cap_count", 0)) > 0
        c_cap = int(cand_by_id[tid].get("at_cap_count", 0)) > 0
        if b_cap:
            n_capped_bare += 1
        if c_cap:
            n_capped_trained += 1
        if b_cap or c_cap:
            union_lines.append(line)
            union_ids.append(tid)

    out_tasks.parent.mkdir(parents=True, exist_ok=True)
    out_tasks.write_text("\n".join(union_lines) + ("\n" if union_lines else ""), encoding="utf-8")
    summary = {
        "n_full": len(full_ids),
        "n_capped_bare": n_capped_bare,
        "n_capped_trained": n_capped_trained,
        "n_capped_union": len(union_ids),
        "base_max_new_tokens": int(bare["max_new_tokens"]),
        "out_tasks": str(out_tasks),
        "out_tasks_sha256": _sha_file(out_tasks),
        "out_tasks_ids_sha256": _sha_text("\n".join(union_ids)),
        "union_ids": union_ids,
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def splice_cap_ladder_receipt(
    base_path: Path,
    cap_path: Path,
    *,
    tasks_path: Path,
    expected_tasks_sha256: str | None,
    skip_sha_check: bool = False,
    out_receipt: Path,
) -> dict[str, Any]:
    """Splice higher-budget cap-ladder items into a full G1 receipt with strict parity guards."""
    tasks_sha, _, _, full_ids, full_ids_sha = _check_tasks_pack(
        tasks_path,
        expected_tasks_sha256,
        skip_sha_check=skip_sha_check,
    )
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cap = json.loads(cap_path.read_text(encoding="utf-8"))

    if base.get("tasks_sha256") != tasks_sha or base.get("tasks_ids_sha256") != full_ids_sha:
        raise ValueError(f"Base receipt {base_path} does not match {tasks_path}")
    if [str(it["id"]) for it in base.get("items", [])] != full_ids:
        raise ValueError(f"Base receipt {base_path} item IDs do not match {tasks_path}")

    base_venv = _validate_receipt_env(base, f"base ({base_path})")
    cap_venv = _validate_receipt_env(cap, f"cap ({cap_path})")
    if base_venv != cap_venv:
        raise ValueError(f"Cap receipt venv_label mismatch: {cap_venv!r} != {base_venv!r}")
    for key in _CAP_SPLICE_INVARIANT_KEYS:
        if cap.get(key) != base.get(key):
            raise ValueError(f"Cap receipt mismatch on {key}: {cap.get(key)!r} != {base.get(key)!r}")
    if int(cap["max_new_tokens"]) <= int(base["max_new_tokens"]):
        raise ValueError(f"Cap max_new_tokens ({cap['max_new_tokens']}) must exceed base ({base['max_new_tokens']})")

    cap_items = list(cap.get("items", []))
    cap_by_id = {str(it["id"]): it for it in cap_items}
    if len(cap_by_id) != len(cap_items):
        raise ValueError(f"Duplicate item IDs in cap receipt {cap_path}")
    unknown_ids = sorted(set(cap_by_id) - set(full_ids))
    if unknown_ids:
        raise ValueError(f"Cap receipt {cap_path} contains unknown item IDs: {unknown_ids[:5]}")

    base_capped_ids = {str(it["id"]) for it in base["items"] if int(it.get("at_cap_count", 0)) > 0}
    missing_capped = sorted(base_capped_ids - set(cap_by_id))
    if missing_capped:
        raise ValueError(
            f"Cap receipt {cap_path} missing {len(missing_capped)} capped item(s) from {base_path}: {missing_capped[:5]}"
        )

    spliced_items = [
        dict(cap_by_id[str(it["id"])]) if str(it["id"]) in cap_by_id else dict(it) for it in base["items"]
    ]
    replaced_ids = [str(it["id"]) for it in base["items"] if str(it["id"]) in cap_by_id]
    replaced_ids_sha = _sha_text("\n".join(replaced_ids))
    prior_hist = list((base.get("cap_ladder") or {}).get("ladder_history") or [])

    spliced = dict(base)
    spliced["max_new_tokens"] = int(cap["max_new_tokens"])
    spliced["batch_size"] = int(cap["batch_size"])
    spliced["eval_script_sha256"] = cap["eval_script_sha256"]
    spliced["wall_seconds"] = round(float(base.get("wall_seconds", 0.0)) + float(cap.get("wall_seconds", 0.0)), 2)
    spliced["metrics"] = _aggregate_items_metrics(spliced_items, num_seeds=len(base["seeds"]))
    spliced["items"] = spliced_items
    spliced["cap_ladder"] = {
        "base_max_new_tokens": int(base["max_new_tokens"]),
        "base_receipt_sha256": _sha_file(base_path),
        "base_eval_script_sha256": base.get("eval_script_sha256"),
        "cap_max_new_tokens": int(cap["max_new_tokens"]),
        "cap_receipt_sha256": _sha_file(cap_path),
        "cap_tasks_sha256": cap.get("tasks_sha256"),
        "cap_tasks_ids_sha256": cap.get("tasks_ids_sha256"),
        "replaced_count": len(replaced_ids),
        "replaced_ids_sha256": replaced_ids_sha,
        "ladder_history": [
            *prior_hist,
            {
                "from_k": int(base["max_new_tokens"]),
                "to_k": int(cap["max_new_tokens"]),
                "replaced_count": len(replaced_ids),
                "replaced_ids_sha256": replaced_ids_sha,
            },
        ],
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(spliced, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in spliced.items() if k != "items"}, indent=2, sort_keys=True) + "\n")
    return spliced


def compare_receipts(bare_path: Path, trained_path: Path, *, max_drop: float) -> int:
    """Compare bare and trained general-500 receipts with fail-closed conv_path and stop-token binding."""
    bare = json.loads(bare_path.read_text(encoding="utf-8"))
    cand = json.loads(trained_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for k in _COMPARE_PARITY_KEYS:
        if bare.get(k) != cand.get(k):
            errors.append(f"mismatch:{k}")
    for lbl, r in (("bare", bare), ("trained", cand)):
        vl = str(r.get("env_stamp", {}).get("venv_label", "")).strip()
        if not DIGEST_RE.fullmatch(vl):
            errors.append(f"venv_label_invalid:{lbl}")
        if r.get("conv_path") not in VALID_CONV_PATHS:
            errors.append(f"invalid_conv_path:{lbl}:{r.get('conv_path')}")
        if float(r["metrics"]["at_cap_rate"]) > 0.01 + 1e-12:
            errors.append(f"at_cap_exceeds_1pct:{lbl}:{r['metrics']['at_cap_count']}")
    if bare.get("env_stamp", {}).get("venv_label") != cand.get("env_stamp", {}).get("venv_label"):
        errors.append("mismatch:venv_label")
    b_lad = bare.get("cap_ladder")
    c_lad = cand.get("cap_ladder")
    if (b_lad is not None) or (c_lad is not None):
        if not isinstance(b_lad, dict) or not isinstance(c_lad, dict):
            errors.append("mismatch:cap_ladder:presence")
        else:
            for k in _CAP_LADDER_COMPARE_KEYS:
                if b_lad.get(k) != c_lad.get(k):
                    errors.append(f"mismatch:cap_ladder:{k}")

    bm = {x["id"]: x for x in bare["items"]}
    cm = {x["id"]: x for x in cand["items"]}
    ids = sorted(set(bm) & set(cm))
    full = _subset_summary(bm, cm, ids, seed=20261205)

    uncapped_row: dict[str, Any] | None = None
    if all(("at_cap_count" in bm[i]) and ("at_cap_count" in cm[i]) for i in ids):
        bare_cap_ids = {i for i in ids if int(bm[i]["at_cap_count"]) > 0}
        tr_cap_ids = {i for i in ids if int(cm[i]["at_cap_count"]) > 0}
        either_cap_ids = bare_cap_ids | tr_cap_ids
        uncapped_ids = [i for i in ids if i not in either_cap_ids]
        uncapped_row = _subset_summary(bm, cm, uncapped_ids, seed=20261206)
        uncapped_row["excluded_bare_cap"] = len(bare_cap_ids)
        uncapped_row["excluded_trained_cap"] = len(tr_cap_ids)
        uncapped_row["excluded_either_cap"] = len(either_cap_ids)
        uncapped_row["excluded_ids"] = sorted(either_cap_ids)

    margin_ok_full = (full["delta_strict"] >= -max_drop - 1e-12) and (full["delta_lenient"] >= -max_drop - 1e-12)
    margin_ok_uncapped = True
    if uncapped_row is not None:
        margin_ok_uncapped = (uncapped_row["delta_strict"] >= -max_drop - 1e-12) and (
            uncapped_row["delta_lenient"] >= -max_drop - 1e-12
        )
    passed = (not errors) and margin_ok_full and margin_ok_uncapped
    out = {
        "decision": "NON_REGRESSION_PASS" if passed else "REGRESSION_FAIL",
        "max_allowed_drop": max_drop,
        "errors": errors,
        "margin_ok_full_strict_and_lenient": margin_ok_full,
        "margin_ok_uncapped_strict_and_lenient": margin_ok_uncapped,
        "bare_at_cap_count": bare["metrics"]["at_cap_count"],
        "bare_at_cap_rate": bare["metrics"]["at_cap_rate"],
        "trained_at_cap_count": cand["metrics"]["at_cap_count"],
        "trained_at_cap_rate": cand["metrics"]["at_cap_rate"],
        **full,
        "uncapped_both_arms": uncapped_row,
    }
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini general non-regression evaluator & comparator.")
    ap.add_argument("--compare", nargs=2, metavar=("BARE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument("--max-drop", type=float, default=0.02, help="Non-inferiority margin (default 0.02 = 2 pp).")
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    ap.add_argument("--expected-tasks-sha256", type=str, default=LOCKED_PACK_SHA256)
    ap.add_argument(
        "--skip-sha-check", action="store_true", help="Skip pinned SHA-256 check (for unit fixtures only)."
    )
    ap.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_BASE_REVISION)
    ap.add_argument("--arm", choices=("bare", "trained"), default="bare")
    ap.add_argument(
        "--model-class",
        choices=("auto", "causal_lm", "image_text_to_text"),
        default="image_text_to_text",
    )
    ap.add_argument(
        "--attn-implementation",
        choices=("eager", "inkling2_relative_flex"),
        default="eager",
    )
    ap.add_argument("--seeds", type=str, default="101")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--system-prompt", type=str, default="")
    ap.add_argument("--reasoning-effort", type=str, default="low")
    ap.add_argument("--enable-thinking-false", action="store_true")
    ap.add_argument("--task-offset", type=int, default=0)
    ap.add_argument("--task-limit", type=int, default=0)
    ap.add_argument("--merge", nargs="+", type=Path, default=None)
    ap.add_argument("--extract-capped", nargs=2, metavar=("BARE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument("--out-tasks", type=Path, default=None)
    ap.add_argument("--splice-cap-ladder", nargs=2, metavar=("BASE_RECEIPT", "CAP_RECEIPT"), default=None)
    ap.add_argument("--out-receipt", type=Path, default=None)
    ap.add_argument("--dry-run-mode", choices=("gold", "wrong"), default=None)
    args = ap.parse_args(argv)
    if args.compare:
        return compare_receipts(Path(args.compare[0]), Path(args.compare[1]), max_drop=args.max_drop)
    if args.extract_capped:
        if not args.tasks or not args.out_tasks:
            ap.error("--tasks and --out-tasks are required with --extract-capped")
        extract_capped_tasks(
            Path(args.extract_capped[0]),
            Path(args.extract_capped[1]),
            tasks_path=args.tasks,
            expected_tasks_sha256=args.expected_tasks_sha256,
            skip_sha_check=args.skip_sha_check,
            out_tasks=args.out_tasks,
        )
        return 0
    if args.splice_cap_ladder:
        if not args.tasks or not args.out_receipt:
            ap.error("--tasks and --out-receipt are required with --splice-cap-ladder")
        splice_cap_ladder_receipt(
            Path(args.splice_cap_ladder[0]),
            Path(args.splice_cap_ladder[1]),
            tasks_path=args.tasks,
            expected_tasks_sha256=args.expected_tasks_sha256,
            skip_sha_check=args.skip_sha_check,
            out_receipt=args.out_receipt,
        )
        return 0
    if args.merge:
        if not args.tasks or not args.out_receipt:
            ap.error("--tasks and --out-receipt are required with --merge")
        merge_shard_receipts(
            args.merge,
            tasks_path=args.tasks,
            expected_tasks_sha256=args.expected_tasks_sha256,
            skip_sha_check=args.skip_sha_check,
            out_receipt=args.out_receipt,
        )
        return 0
    if not args.tasks or not args.out_receipt:
        ap.error("--tasks and --out-receipt are required unless --compare is used")
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
