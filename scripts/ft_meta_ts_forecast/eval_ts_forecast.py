"""Multi-arm, multi-seed evaluation harness for Muse-Glimmer-30B time-series forecasting & abstention."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.ft_meta_ts_forecast.classical_teacher import compute_in_sample_seasonal_mae
from scripts.ft_meta_ts_forecast.data_builder import (
    CHRONOS_REVISION,
    DOMAIN_SPECS,
    SPLIT_QUOTAS,
    SYSTEM_PROMPT_BASE,
    SYSTEM_PROMPT_PROMPTED,
)
from scripts.ft_meta_ts_forecast.metrics import (
    compute_item_metrics,
    evaluate_classical_baselines,
    extract_muse_glimmer_channels,
    paired_bootstrap_delta,
    parse_forecast_json,
    round_against,
    summarize_item_metrics,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_CHAT_TEMPLATE = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
KNOWN_ARMS = ("bare", "prompted_bare", "trained")
CI_METHOD = "paired cluster bootstrap over series_id; all seeds and items of one series resampled together"


def default_eval_out_dir() -> Path:
    """Resolve out-of-repo evaluation output dir via FT_META_OUT_DIR or tempdir."""
    root = os.environ.get("FT_META_OUT_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / "ft_meta_ts_forecast_eval"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_fingerprint(adapter_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests of PEFT adapter files for provenance pinning."""
    cfg_path = adapter_dir / "adapter_config.json"
    safe_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    weights_path = safe_path if safe_path.is_file() else bin_path
    cfg_sha = _sha256_file(cfg_path) if cfg_path.is_file() else ""
    weights_sha = _sha256_file(weights_path) if weights_path.is_file() else ""
    combined = hashlib.sha256(f"{cfg_sha}:{weights_sha}".encode()).hexdigest() if (cfg_sha and weights_sha) else ""
    return {
        "adapter_config_sha256": cfg_sha,
        "adapter_weights_sha256": weights_sha,
        "checkpoint_fingerprint_sha256": combined,
    }


def collect_env_stamp() -> dict[str, Any]:
    """Capture runtime package versions and GPU device metadata."""
    pkgs: dict[str, str] = {}
    for pkg in ("torch", "transformers", "peft", "trl", "accelerate"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"
    gpu_name = "cpu"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        gpu_name = "cpu"
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "chronos_revision": CHRONOS_REVISION,
        "packages": pkgs,
    }


def parse_seeds(raw: str | Sequence[int | str]) -> list[int]:
    """Parse comma-separated seed string or list into ordered unique integers."""
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        items = [x.strip() for item in raw for x in str(item).split(",") if x.strip()]
    if not items:
        raise ValueError("At least one seed is required")
    return list(dict.fromkeys(int(x) for x in items))


def parse_arms(raw: str | Sequence[str]) -> list[str]:
    """Parse and validate arm names."""
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        items = [x.strip() for item in raw for x in str(item).split(",") if x.strip()]
    if not items:
        raise ValueError("At least one arm is required")
    for arm in items:
        if arm not in KNOWN_ARMS:
            raise ValueError(f"Unsupported arm {arm!r}; expected subset of {KNOWN_ARMS}")
    return list(dict.fromkeys(items))


def _resolve_stop_token_ids(tokenizer: Any, model: Any) -> list[int]:
    """Include <|eot|> and model EOS ids while explicitly excluding <|eom|> so reasoning continues into to=user."""
    eom_id = tokenizer.convert_tokens_to_ids("<|eom|>")
    eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
    stop_ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        stop_ids.append(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        stop_ids.extend(int(x) for x in gen_eos)
    if isinstance(tokenizer.eos_token_id, int):
        stop_ids.append(int(tokenizer.eos_token_id))
    if isinstance(eot_id, int) and eot_id >= 0:
        stop_ids.append(int(eot_id))
    return sorted({tid for tid in stop_ids if tid >= 0 and tid != eom_id})


def _load_model_and_tokenizer(
    base_model: str,
    base_revision: str,
    adapter_path: str | None,
    template_path: Path,
    attn_implementation: str | None,
) -> tuple[Any, Any, list[int]]:
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    peft = importlib.import_module("peft")

    tok = transformers.AutoTokenizer.from_pretrained(
        base_model,
        revision=base_revision,
        trust_remote_code=False,
    )
    if template_path.is_file():
        tok.chat_template = template_path.read_text(encoding="utf-8")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cfg = transformers.AutoConfig.from_pretrained(base_model, revision=base_revision, trust_remote_code=False)
    is_vlm = getattr(cfg, "model_type", "") in ("muse_glimmer", "muse_spark") or (
        type(cfg) in transformers.AutoModelForImageTextToText._model_mapping
    )
    model_cls = transformers.AutoModelForImageTextToText if is_vlm else transformers.AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "revision": base_revision,
        "dtype": torch.bfloat16,
        "device_map": "cuda:0" if torch.cuda.is_available() else "cpu",
    }
    if attn_implementation and attn_implementation != "auto":
        load_kwargs["attn_implementation"] = attn_implementation

    model = model_cls.from_pretrained(base_model, **load_kwargs)
    if adapter_path:
        model = peft.PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    stop_ids = _resolve_stop_token_ids(tok, model)
    return model, tok, stop_ids


def _set_global_seed(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _adapter_context(model: Any, arm: str, adapter_loaded: bool) -> contextlib.AbstractContextManager[Any]:
    """Disable a loaded adapter for a bare arm and restore it on exit."""
    if adapter_loaded:
        disable_adapter = getattr(model, "disable_adapter", None)
        if not callable(disable_adapter):
            raise RuntimeError("Loaded adapter requires a model with disable_adapter()")
        if arm in ("bare", "prompted_bare"):
            return disable_adapter()
    return contextlib.nullcontext()


def _generate_arm_pass(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    records: Sequence[dict[str, Any]],
    *,
    arm: str,
    adapter_loaded: bool,
    seed: int,
    reasoning_effort: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    torch = importlib.import_module("torch")
    _set_global_seed(seed, torch)
    sys_prompt = SYSTEM_PROMPT_PROMPTED if arm == "prompted_bare" else SYSTEM_PROMPT_BASE

    prompts: list[str] = []
    for rec in records:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": rec["prompt"]},
        ]
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        prompts.append(rendered)

    raw_outputs: list[str] = []
    gen_token_counts: list[int] = []
    self_token_counts: list[int] = []
    user_token_counts: list[int] = []

    do_sample = temperature > 0.0

    t0 = time.perf_counter()
    with torch.inference_mode(), _adapter_context(model, arm, adapter_loaded):
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            prompt_width = enc["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                **enc,
                "max_new_tokens": max_new_tokens,
                "eos_token_id": stop_ids,
                "pad_token_id": tokenizer.pad_token_id,
                "use_cache": True,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            out_ids = model.generate(**gen_kwargs)
            for row_i in range(len(batch_prompts)):
                new_ids = out_ids[row_i, prompt_width:]
                # Trim trailing pad tokens
                non_pad = (new_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                trimmed = new_ids[: int(non_pad[-1].item()) + 1] if len(non_pad) > 0 else new_ids[:0]
                gen_token_counts.append(int(trimmed.numel()))
                decoded = tokenizer.decode(trimmed, skip_special_tokens=False)
                raw_outputs.append(decoded)

    wall_s = time.perf_counter() - t0
    item_metrics: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []

    for rec, raw_text, n_tok in zip(records, raw_outputs, gen_token_counts, strict=True):
        reasoning_text, user_text = extract_muse_glimmer_channels(raw_text)
        self_token_counts.append(
            len(tokenizer.encode(reasoning_text, add_special_tokens=False)) if reasoning_text else 0
        )
        user_token_counts.append(len(tokenizer.encode(user_text, add_special_tokens=False)) if user_text else 0)
        parsed = parse_forecast_json(user_text, int(rec["horizon"]))
        metrics = compute_item_metrics(rec, parsed)
        item_metrics.append(metrics)
        pred_records.append(
            {
                "id": rec["id"],
                "series_id": rec.get("series_id"),
                "domain": rec["domain"],
                "gold_decision": rec["gold_decision"],
                "trap_type": rec.get("trap_type", "none"),
                "is_hard_negative": rec.get("is_hard_negative", False),
                "n_generated_tokens": n_tok,
                "parsed": parsed,
                "metrics": metrics,
                "raw_text": raw_text,
                "reasoning_text": reasoning_text,
                "user_text": user_text,
            }
        )

    summary = summarize_item_metrics(item_metrics)
    summary["wall_seconds"] = round(wall_s, 3)
    summary["mean_generated_tokens"] = float(np.mean(gen_token_counts)) if gen_token_counts else 0.0
    summary["mean_to_self_tokens"] = float(np.mean(self_token_counts)) if self_token_counts else 0.0
    summary["mean_to_user_tokens"] = float(np.mean(user_token_counts)) if user_token_counts else 0.0
    return item_metrics, pred_records, summary


def _aggregate_arm_across_seeds(pass_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = (
        "calibrated_forecast_pass_rate",
        "strict_json_rate",
        "schema_valid_rate",
        "forecast_pass_rate",
        "beats_seasonal_naive_rate",
        "mase_below_1_rate",
        "median_mase",
        "mean_mase",
        "mean_smape",
        "median_nrmse",
        "coverage_80",
        "median_msis",
        "abstention_recall",
        "abstention_precision",
        "abstention_f1",
        "trap_reason_exact_rate",
        "abstention_reason_accuracy",
        "hallucination_rate",
        "trap_forecast_emission_rate",
        "hard_negative_false_abstain_rate",
        "mean_generated_tokens",
        "mean_to_self_tokens",
        "wall_seconds",
    )
    agg: dict[str, Any] = {"repeats": len(pass_summaries)}
    for key in scalar_keys:
        vals = [p[key] for p in pass_summaries if p.get(key) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            agg[key] = float(np.mean(arr))
            agg[f"{key}_std"] = float(np.std(arr))
            agg[f"{key}_per_seed"] = [float(v) for v in vals]
        else:
            agg[key] = None
    return agg


def _group_source_series(records: list[dict[str, Any]]) -> None:
    """Scope series names by domain and reconnect noise traps using the historical builder order."""
    for row in records:
        if row.get("series_id") is not None:
            row["_source_series"] = (row["domain"], row["series_id"])
    split = records[0].get("split") if records else None
    if split not in {"dev", "sealed"} or not any(
        str(r.get("series_id", "")).startswith("synthetic_noise_") for r in records
    ):
        return
    by_id = {r["id"]: r for r in records}
    parents = [
        by_id[f"{split}__{spec.name}__{i:04d}"]
        for spec in DOMAIN_SPECS
        if spec.split == split
        for i in range(SPLIT_QUOTAS[split]["per_domain"])
    ]
    for row in records:
        if row["gold_decision"] != "abstain":
            continue
        i = int(row["id"].split("__")[-1])
        parent = parents[(7 * i + (1 if split == "dev" else 3)) % len(parents)]
        if parent["domain"] != row["domain"] or (
            row["trap_type"] != "pure_noise" and row["series_id"] != parent["series_id"]
        ):
            raise ValueError("Historical trap parent mismatch")
        row["_source_series"] = parent["_source_series"]


def _load_eval_records(eval_jsonl: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    _group_source_series(records)
    if limit is not None and limit > 0:
        records = records[:limit]

    for rec in records:
        if rec.get("scale_s") is None:
            rec["scale_s"] = compute_in_sample_seasonal_mae(
                np.asarray([0.0 if v is None else float(v) for v in rec["input_series"]], dtype=np.float64),
                int(rec["seasonality"]),
            )
    return records


def _compare_arms(items_by_arm: Mapping[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    if "trained" not in items_by_arm:
        return comparisons

    cand_items = items_by_arm["trained"]
    cand_traps = [r for r in cand_items if r["gold_decision"] == "abstain"]
    for ref_arm in ("bare", "prompted_bare"):
        if ref_arm not in items_by_arm:
            continue
        ref_items = items_by_arm[ref_arm]
        ref_traps = [r for r in ref_items if r["gold_decision"] == "abstain"]
        comparisons[f"trained_vs_{ref_arm}"] = {
            "calibrated_forecast_pass_rate": paired_bootstrap_delta(
                ref_items, cand_items, "task_pass", cluster_key="series_id"
            ),
            "strict_json_rate": paired_bootstrap_delta(
                ref_items, cand_items, "strict_json_ok", cluster_key="series_id"
            ),
            "median_mase": paired_bootstrap_delta(
                ref_items, cand_items, "mase", agg="median", cluster_key="series_id"
            ),
            "beats_seasonal_naive": paired_bootstrap_delta(
                ref_items, cand_items, "beats_seasonal_naive", cluster_key="series_id"
            ),
            "abstention_recall": paired_bootstrap_delta(ref_traps, cand_traps, "abstained", cluster_key="series_id"),
            "hallucination_rate": paired_bootstrap_delta(
                ref_traps, cand_traps, "hallucinated", cluster_key="series_id"
            ),
        }
    return comparisons


def run_evaluation(
    *,
    eval_jsonl: Path,
    out_dir: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    adapter_path: str | None = None,
    template_path: Path = DEFAULT_CHAT_TEMPLATE,
    conformal_cal_path: Path | None = None,
    reasoning_effort: str = "low",
    batch_size: int = 64,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
    attn_implementation: str = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Run requested arms and seeds and write receipts cleanly to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_eval_records(eval_jsonl, limit)

    conformal_cal: dict[str, list[float]] = {}
    if conformal_cal_path is not None and conformal_cal_path.is_file():
        conformal_cal = json.loads(conformal_cal_path.read_text(encoding="utf-8"))
    classical = evaluate_classical_baselines(records, conformal_cal)

    adapter_loaded = bool(adapter_path)
    if "trained" in arms and not adapter_loaded:
        raise ValueError("--adapter is required when evaluating the 'trained' arm")

    model, tokenizer, stop_ids = _load_model_and_tokenizer(
        base_model,
        base_revision,
        adapter_path,
        template_path,
        attn_implementation,
    )

    torch = importlib.import_module("torch")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    results_by_arm: dict[str, Any] = {}
    all_pass_items_by_arm: dict[str, list[dict[str, Any]]] = {}

    for arm in arms:
        pass_summaries: list[dict[str, Any]] = []
        arm_all_items: list[dict[str, Any]] = []
        for seed in seeds:
            items, preds, summary = _generate_arm_pass(
                model,
                tokenizer,
                stop_ids,
                records,
                arm=arm,
                adapter_loaded=adapter_loaded,
                seed=seed,
                reasoning_effort=reasoning_effort,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            summary["seed"] = seed
            summary["adapter_active"] = arm == "trained" and adapter_loaded
            pass_summaries.append(summary)
            (out_dir / f"predictions_{arm}_seed{seed}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in preds) + "\n",
                encoding="utf-8",
            )
            tagged = [{**it, "id": f"{it['id']}__seed{seed}"} for it in items]
            arm_all_items.extend(tagged)
            logger.info(
                f"arm={arm} seed={seed} pass={summary['calibrated_forecast_pass_rate']:.4f} "
                f"med_mase={summary['median_mase']} abs_rec={summary['abstention_recall']:.4f} "
                f"json={summary['strict_json_rate']:.4f} wall={summary['wall_seconds']:.1f}s"
            )
        all_pass_items_by_arm[arm] = arm_all_items
        results_by_arm[arm] = {
            "aggregate": _aggregate_arm_across_seeds(pass_summaries),
            "per_seed": pass_summaries,
        }

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
    )

    payload = {
        "eval_jsonl": str(eval_jsonl),
        "eval_jsonl_sha256": _sha256_file(eval_jsonl),
        "n_items": len(records),
        "base_model": base_model,
        "base_revision": base_revision,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "adapter_fingerprint": adapter_fingerprint(Path(adapter_path))
        if adapter_path and Path(adapter_path).is_dir()
        else {},
        "seeds": list(seeds),
        "generation": {
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "stop_token_ids": stop_ids,
        },
        "peak_vram_mib": peak_vram_mib,
        "env": collect_env_stamp(),
        "classical_baselines": classical,
        "arms": results_by_arm,
        "ci_method": CI_METHOD,
        "comparisons": _compare_arms(all_pass_items_by_arm),
    }
    if "bare" in results_by_arm and "trained" in results_by_arm:
        b_pass = results_by_arm["bare"]["aggregate"]["calibrated_forecast_pass_rate"]
        t_pass = results_by_arm["trained"]["aggregate"]["calibrated_forecast_pass_rate"]
        payload["conservative_headline"] = {
            "metric": "calibrated_forecast_pass_rate",
            "baseline_rounded": round_against(b_pass, 4, higher_is_better=False),
            "value_rounded": round_against(t_pass, 4, higher_is_better=True),
        }

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def rescore_predictions(eval_jsonl: Path, predictions: Mapping[str, Sequence[Path]]) -> dict[str, Any]:
    """Rescore saved predictions against the eval records on CPU."""
    records = _load_eval_records(eval_jsonl)
    records_by_id = {rec["id"]: rec for rec in records}
    if len(records_by_id) != len(records):
        raise ValueError(f"{eval_jsonl}: duplicate id in eval records")

    results_by_arm: dict[str, Any] = {}
    items_by_arm: dict[str, list[dict[str, Any]]] = {}
    legacy_fallback_rows: dict[str, int] = {}
    for arm, paths in predictions.items():
        pass_summaries: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []
        seen_seeds: set[int] = set()
        for path in paths:
            match = re.search(r"_seed(\d+)", path.name)
            if match is None:
                raise ValueError(f"{path}: expected _seed followed by digits in prediction filename")
            seed = int(match.group(1))
            if seed in seen_seeds:
                raise ValueError(f"{path}: duplicate seed {seed} for arm {arm!r}")
            seen_seeds.add(seed)

            seen_ids: set[str] = set()
            items: list[dict[str, Any]] = []
            fallback_count = 0
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    item_id = row.get("id")
                    try:
                        record = records_by_id[item_id]
                    except (KeyError, TypeError) as exc:
                        raise ValueError(f"{path}: unknown id {item_id!r}") from exc
                    if item_id in seen_ids:
                        raise ValueError(f"{path}: duplicate id {item_id!r}")
                    seen_ids.add(item_id)

                    if "raw_text" in row:
                        _, user_text = extract_muse_glimmer_channels(row["raw_text"])
                    else:
                        user_text = row.get("user_text", "")
                        reasoning_text = row.get("reasoning_text", "").strip()
                        if reasoning_text and user_text.strip() == reasoning_text:
                            user_text = ""
                            fallback_count += 1
                    parsed = parse_forecast_json(user_text, int(record["horizon"]))
                    items.append(compute_item_metrics(record, parsed))

            if len(seen_ids) != len(records_by_id):
                missing_id = next(item_id for item_id in records_by_id if item_id not in seen_ids)
                raise ValueError(f"{path}: missing eval ids including {missing_id!r}")
            legacy_fallback_rows[str(path)] = fallback_count
            pass_summaries.append({"seed": seed, **summarize_item_metrics(items)})
            all_items.extend({**item, "id": f"{item['id']}__seed{seed}"} for item in items)

        items_by_arm[arm] = all_items
        results_by_arm[arm] = {
            "aggregate": _aggregate_arm_across_seeds(pass_summaries),
            "per_seed": pass_summaries,
        }

    return {
        "eval_jsonl": str(eval_jsonl),
        "eval_jsonl_sha256": _sha256_file(eval_jsonl),
        "n_items": len(records),
        "arms": results_by_arm,
        "ci_method": CI_METHOD,
        "comparisons": _compare_arms(items_by_arm),
        "legacy_fallback_rows": legacy_fallback_rows,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Muse-Glimmer-30B on time-series forecasting & abstention.")
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=default_eval_out_dir())
    parser.add_argument("--rescore", action="append", metavar="ARM=PATH", help="Rescore a prediction file on CPU")
    parser.add_argument("--arms", type=str, default="bare,prompted_bare")
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--conformal-cal", type=Path, default=None)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.rescore:
        predictions: dict[str, list[Path]] = {}
        for value in args.rescore:
            arm, sep, path = value.partition("=")
            if not sep or arm not in KNOWN_ARMS or not path:
                raise ValueError(f"Expected --rescore ARM=PATH with an arm in {KNOWN_ARMS}, got {value!r}")
            predictions.setdefault(arm, []).append(Path(path))
        summary = rescore_predictions(args.eval_jsonl, predictions)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "rescore_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        compact = {
            "eval_jsonl_sha256": summary["eval_jsonl_sha256"],
            "n_items": summary["n_items"],
            "arms": {
                arm: {key: val for key, val in result["aggregate"].items() if not key.endswith("_per_seed")}
                for arm, result in summary["arms"].items()
            },
            "ci_method": summary["ci_method"],
            "comparisons": summary["comparisons"],
            "legacy_fallback_rows": summary["legacy_fallback_rows"],
        }
        print(json.dumps(compact, separators=(",", ":")))
        return 0

    arms = parse_arms(args.arms)
    seeds = parse_seeds(args.seeds)
    summary = run_evaluation(
        eval_jsonl=args.eval_jsonl,
        out_dir=args.out_dir,
        arms=arms,
        seeds=seeds,
        base_model=args.base_model,
        base_revision=args.base_revision,
        adapter_path=args.adapter,
        template_path=args.chat_template,
        conformal_cal_path=args.conformal_cal,
        reasoning_effort=args.reasoning_effort,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        attn_implementation=args.attn_implementation,
        limit=args.limit,
    )
    compact = {
        "eval_jsonl_sha256": summary["eval_jsonl_sha256"],
        "n_items": summary["n_items"],
        "peak_vram_mib": summary["peak_vram_mib"],
        "arms": {k: v["aggregate"] for k, v in summary["arms"].items()},
        "ci_method": summary["ci_method"],
        "comparisons": summary["comparisons"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
