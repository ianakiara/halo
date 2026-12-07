"""Shared public general-capability non-regression evaluator for Halo FT tracks.

Evaluates `bare` vs `trained` on the immutable 500-item zero-OpenAI general pack
(`300` stratified `cais/mmlu @ c30699e8` MIT + `200` `deepmind/aqua_rat @ 33301c6a` Apache-2.0)
using identical decoding, batch size, chat template, and locked venv_label across arms.

Usage:
  # Run one arm:
  PYTHONPATH=. python -m scripts.ft_nemotron_sql.eval_general_regression \
    --tasks configs/ft_nemotron_sql/general_regression_500.jsonl \
    --model <hf_id_or_peft_adapter_dir> --revision <rev> --arm bare \
    --seeds 101 --max-new-tokens 2048 --batch-size 50 \
    --out-receipt bare_reg.json

  # Compare bare vs trained (default non-inferiority margin: trained >= bare - 2.0 pp on strict AND lenient):
  PYTHONPATH=. python -m scripts.ft_nemotron_sql.eval_general_regression --compare bare_reg.json trained_reg.json --max-drop 0.02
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
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

DIGEST_RE = re.compile(r"^(?:sha256:[0-9a-f]{64}|replica:[A-Za-z0-9._-]+\+venv_sha256:[0-9a-f]{64})$")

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


def _measure_venv_label() -> tuple[str, str]:
    """Use QL's canonical venv_sha.py (dc81a0bd) byte-for-byte."""
    here = Path(__file__).resolve().parent
    vpath = here / "venv_sha.py"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import venv_sha  # noqa: PLC0415

    return venv_sha.label(), _sha_file(vpath)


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


def _strip_empty_think(text: str) -> str:
    s = text.lstrip()
    for prefix in ("<think></think>", "</think>"):
        if s.startswith(prefix):
            return s[len(prefix) :].lstrip()
    return text


def extract_choice(raw_text: str, valid_choices: list[str], *, strict: bool) -> str | None:
    """Extract multiple-choice letter (`A`–`E`) under strict or lenient rules."""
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
    apply_nemotron_patches: bool,
):
    import torch  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if apply_nemotron_patches:
        from halo.models.families.nemotron_h import apply_nemotron_h_patches  # noqa: PLC0415

        apply_nemotron_h_patches()

    p = Path(model_arg)
    is_adapter = p.exists() and (p / "adapter_config.json").is_file()
    if is_adapter:
        pcfg = PeftConfig.from_pretrained(str(p))
        base_id = pcfg.base_model_name_or_path
    else:
        base_id = model_arg

    rev_kw = {"revision": revision} if revision and not Path(base_id).exists() else {}
    cfg = AutoConfig.from_pretrained(base_id, **rev_kw)
    if model_class == "auto":
        mtype = getattr(cfg, "model_type", "")
        use_vlm = mtype in {"mistral3", "gemma4", "qwen3_vl", "lfm2_vl"}
    else:
        use_vlm = model_class == "image_text_to_text"

    if use_vlm:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        loader = AutoModelForImageTextToText
    else:
        loader = AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(base_id, **rev_kw)
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "auto"}
    base_model = loader.from_pretrained(base_id, **rev_kw, **load_kw)
    model = PeftModel.from_pretrained(base_model, str(p)) if is_adapter else base_model

    if tok.pad_token is None:
        tok.pad_token = "<unk>" if "<unk>" in tok.get_vocab() else tok.eos_token
    tok.padding_side = "left"
    model.eval()
    return model, tok, base_id, is_adapter


def _render_messages(
    tokenizer: Any,
    prompt: str,
    *,
    system_prompt: str,
    enable_thinking_false: bool,
) -> str:
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    if enable_thinking_false:
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            pass
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.dry_run_mode:
        model = tokenizer = None
        resolved_base = args.model
        is_adapter = False
        tmpl_sha = _sha_text(f"dry_run_{args.dry_run_mode}")
        gencfg_sha = _sha_text("dry_run")
    else:
        model, tokenizer, resolved_base, is_adapter = _load_model_and_tokenizer(
            args.model,
            args.revision,
            model_class=args.model_class,
            apply_nemotron_patches=args.apply_nemotron_h_patches,
        )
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
                    enable_thinking_false=args.enable_thinking_false,
                )
                for t in tasks
            ]
            preds = []
            n_batches = (len(rendered) + args.batch_size - 1) // args.batch_size
            for b_idx, start in enumerate(range(0, len(rendered), args.batch_size), start=1):
                bt0 = time.time()
                chunk = rendered[start : start + args.batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=False).to(model.device)
                in_len = int(enc["input_ids"].shape[1])
                torch.manual_seed(seed + start)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + start)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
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
                pad_id = tokenizer.pad_token_id
                eos_id = tokenizer.eos_token_id
                b_caps = 0
                b_max = 0
                for row_i in range(len(chunk)):
                    toks = out_ids[row_i, in_len:].tolist()
                    while toks and toks[-1] == pad_id:
                        toks.pop()
                    n_gen = len(toks)
                    hit_cap = n_gen >= args.max_new_tokens and (not toks or toks[-1] != eos_id)
                    b_max = max(b_max, n_gen)
                    if hit_cap:
                        b_caps += 1
                    txt = tokenizer.decode(toks, skip_special_tokens=True)
                    preds.append((txt, n_gen, hit_cap))
                sys.stderr.write(
                    f"[eval_general_regression] seed={seed} batch={b_idx}/{n_batches} n={len(chunk)} "
                    f"wall={time.time() - bt0:.1f}s max_tok={b_max} caps={b_caps}\n"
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

    by_bench_s: dict[str, list[float]] = defaultdict(list)
    by_bench_l: dict[str, list[float]] = defaultdict(list)
    items_out: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        sm = sum(per_item_s[idx]) / len(seeds)
        lm = sum(per_item_l[idx]) / len(seeds)
        by_bench_s[task["benchmark"]].append(sm)
        by_bench_l[task["benchmark"]].append(lm)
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

    total_ev = len(tasks) * len(seeds)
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
        "tasks_sha256": _sha_file(args.tasks),
        "tasks_ids_sha256": _sha_text("\n".join(t["id"] for t in tasks)),
        "num_items": len(tasks),
        "seeds": seeds,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": 0,
        "batch_size": args.batch_size,
        "system_prompt_sha256": _sha_text(args.system_prompt),
        "enable_thinking_false": bool(args.enable_thinking_false),
        "apply_nemotron_h_patches": bool(args.apply_nemotron_h_patches),
        "chat_template_sha256": tmpl_sha,
        "generation_config_sha256": gencfg_sha,
        "eval_script_sha256": _sha_file(this_file),
        "env_stamp": _collect_env_stamp(),
        "wall_seconds": round(time.time() - t0, 2),
        "metrics": {
            "strict_acc": round(sum(it["strict_mean"] for it in items_out) / max(1, len(items_out)), 6),
            "lenient_acc": round(sum(it["lenient_mean"] for it in items_out) / max(1, len(items_out)), 6),
            "by_benchmark_strict": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_bench_s.items())},
            "by_benchmark_lenient": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_bench_l.items())},
            "at_cap_count": total_at_cap,
            "at_cap_rate": round(total_at_cap / max(1, total_ev), 6),
            "mean_gen_tokens": round(total_gen_tok / max(1, total_ev), 2),
            "total_evals": total_ev,
        },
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
        by_bench_s[bench] = {
            "n": len(sub),
            "bare": round(bs, 6),
            "trained": round(cs, 6),
            "delta": round(cs - bs, 6),
        }
        by_bench_l[bench] = {
            "n": len(sub),
            "bare": round(bl, 6),
            "trained": round(cl, 6),
            "delta": round(cl - bl, 6),
        }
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


def compare_receipts(bare_path: Path, trained_path: Path, *, max_drop: float) -> int:
    bare = json.loads(bare_path.read_text(encoding="utf-8"))
    cand = json.loads(trained_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for k in (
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
        "apply_nemotron_h_patches",
        "chat_template_sha256",
        "generation_config_sha256",
        "eval_script_sha256",
    ):
        if bare.get(k) != cand.get(k):
            errors.append(f"mismatch:{k}")
    for lbl, r in (("bare", bare), ("trained", cand)):
        vl = str(r.get("env_stamp", {}).get("venv_label", "")).strip()
        if not DIGEST_RE.fullmatch(vl):
            errors.append(f"venv_label_invalid:{lbl}")
        if float(r["metrics"]["at_cap_rate"]) > 0.01 + 1e-12:
            errors.append(f"at_cap_exceeds_1pct:{lbl}:{r['metrics']['at_cap_count']}")
    if bare.get("env_stamp", {}).get("venv_label") != cand.get("env_stamp", {}).get("venv_label"):
        errors.append("mismatch:venv_label")

    bm = {x["id"]: x for x in bare["items"]}
    cm = {x["id"]: x for x in cand["items"]}
    ids = sorted(set(bm) & set(cm))
    full = _subset_summary(bm, cm, ids, seed=20261205)

    has_item_caps = all(("at_cap_count" in bm[i]) and ("at_cap_count" in cm[i]) for i in ids)
    uncapped_row: dict[str, Any] | None = None
    if has_item_caps:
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
    ap = argparse.ArgumentParser(description="Shared Halo FT general non-regression evaluator & comparator.")
    ap.add_argument("--compare", nargs=2, metavar=("BARE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument(
        "--max-drop",
        type=float,
        default=0.02,
        help="Non-inferiority margin (default 0.02 = 2 pp).",
    )
    ap.add_argument("--tasks", type=Path, default=None)
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--revision", type=str, default="main")
    ap.add_argument("--arm", choices=("bare", "trained"), default="bare")
    ap.add_argument(
        "--model-class",
        choices=("auto", "causal_lm", "image_text_to_text"),
        default="auto",
    )
    ap.add_argument("--seeds", type=str, default="101")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--system-prompt", type=str, default="")
    ap.add_argument("--enable-thinking-false", action="store_true")
    ap.add_argument("--apply-nemotron-h-patches", action="store_true")
    ap.add_argument("--out-receipt", type=Path, default=None)
    ap.add_argument("--dry-run-mode", choices=("gold", "wrong"), default=None)
    args = ap.parse_args(argv)
    if args.compare:
        return compare_receipts(Path(args.compare[0]), Path(args.compare[1]), max_drop=args.max_drop)
    if not args.tasks or not args.out_receipt:
        ap.error("--tasks and --out-receipt are required unless --compare is used")
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
