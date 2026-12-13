"""On-policy self-replay general anchor builder to prevent G1 catastrophic forgetting."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.ft_meta_ts_forecast.eval_ts_forecast import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    DEFAULT_CHAT_TEMPLATE,
    _load_model_and_tokenizer,
    _set_global_seed,
)
from scripts.ft_meta_ts_forecast.metrics import extract_muse_glimmer_channels

logger = logging.getLogger(__name__)

ULTRACHAT_REPO = "HuggingFaceH4/ultrachat_200k"
GSM8K_REPO = "openai/gsm8k"
DEFAULT_G1_PACK = Path("configs/ft_meta_ts_forecast/general_regression_500.jsonl")
_GSM8K_GOLD_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _default_anchor_out_dir() -> Path:
    root = os.environ.get("FT_META_DATA_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / "ft_meta_ts_forecast_data"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def _extract_gsm8k_gold(answer_field: str) -> str | None:
    m = _GSM8K_GOLD_RE.search(answer_field)
    if not m:
        return None
    return m.group(1).replace(",", "").strip()


def _extract_last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text)
    if not nums:
        return None
    return nums[-1].replace(",", "").strip()


def _numbers_match(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-4
    except ValueError:
        return a == b


def load_anchor_prompts(
    *,
    n_ultrachat: int = 200,
    n_gsm8k: int = 200,
    seed: int = 42,
    g1_pack: Path = DEFAULT_G1_PACK,
) -> list[dict[str, Any]]:
    """Sample diverse non-overlapping general instruction & math prompts from public HF datasets."""
    datasets_mod = importlib.import_module("datasets")
    rng = np.random.default_rng(seed)

    g1_norms: set[str] = set()
    if g1_pack.is_file():
        for line in g1_pack.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g1_norms.add(_norm_text(json.loads(line)["prompt"]))

    prompts: list[dict[str, Any]] = []

    uc = datasets_mod.load_dataset(ULTRACHAT_REPO, split="train_sft[:4000]")
    uc_indices = rng.permutation(len(uc))
    uc_kept = 0
    for idx in uc_indices:
        if uc_kept >= n_ultrachat:
            break
        msgs = uc[int(idx)]["messages"]
        if not msgs or msgs[0].get("role") != "user":
            continue
        text = str(msgs[0]["content"]).strip()
        if len(text) < 20 or len(text) > 1200 or _norm_text(text) in g1_norms:
            continue
        prompts.append({"id": f"anchor_uc_{uc_kept:04d}", "source": ULTRACHAT_REPO, "prompt": text, "gold": None})
        uc_kept += 1

    gsm = datasets_mod.load_dataset(GSM8K_REPO, "main", split="train")
    gsm_indices = rng.permutation(len(gsm))
    gsm_kept = 0
    for idx in gsm_indices:
        if gsm_kept >= n_gsm8k:
            break
        row = gsm[int(idx)]
        q = str(row["question"]).strip()
        gold = _extract_gsm8k_gold(str(row["answer"]))
        if not q or gold is None or _norm_text(q) in g1_norms:
            continue
        prompt = f"{q}\nSolve concisely step by step and give the final numeric answer clearly."
        prompts.append({"id": f"anchor_gsm_{gsm_kept:04d}", "source": GSM8K_REPO, "prompt": prompt, "gold": gold})
        gsm_kept += 1

    return prompts


def generate_on_policy_anchor(
    *,
    data_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    base_revision: str = DEFAULT_BASE_REVISION,
    template_path: Path = DEFAULT_CHAT_TEMPLATE,
    n_ultrachat: int = 200,
    n_gsm8k: int = 200,
    anchor_repeat: int = 2,
    seed: int = 42,
    batch_size: int = 64,
    max_new_tokens: int = 1024,
    reasoning_effort: str = "low",
    attn_implementation: str = "auto",
) -> dict[str, Any]:
    """Generate on-policy Muse-Glimmer completions and merge with train_to_self.jsonl."""
    torch = importlib.import_module("torch")
    data_dir.mkdir(parents=True, exist_ok=True)
    ts_train_path = data_dir / "train_to_self.jsonl"
    if not ts_train_path.is_file():
        raise FileNotFoundError(f"Expected {ts_train_path} before building anchored mix")

    prompts = load_anchor_prompts(n_ultrachat=n_ultrachat, n_gsm8k=n_gsm8k, seed=seed)
    model, tokenizer, stop_ids = _load_model_and_tokenizer(
        base_model,
        base_revision,
        None,
        template_path,
        attn_implementation,
    )
    _set_global_seed(seed, torch)

    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for item in prompts
    ]

    t0 = time.perf_counter()
    kept_rows: list[dict[str, Any]] = []
    dropped_trunc = 0
    dropped_gsm_wrong = 0
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_items = prompts[start : start + batch_size]
            batch_strs = rendered_prompts[start : start + batch_size]
            enc = tokenizer(
                batch_strs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            prompt_w = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                do_sample=False,
            )
            for i, item in enumerate(batch_items):
                new_ids = out_ids[i, prompt_w:]
                non_pad = (new_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                trimmed = new_ids[: int(non_pad[-1].item()) + 1] if len(non_pad) > 0 else new_ids[:0]
                if int(trimmed.numel()) >= max_new_tokens:
                    dropped_trunc += 1
                    continue
                decoded = tokenizer.decode(trimmed, skip_special_tokens=False)
                reasoning_text, user_text = extract_muse_glimmer_channels(decoded)
                if not user_text.strip():
                    dropped_trunc += 1
                    continue
                if item["gold"] is not None:
                    pred_num = _extract_last_number(user_text)
                    if not _numbers_match(pred_num, item["gold"]):
                        dropped_gsm_wrong += 1
                        continue
                asst_msg: dict[str, Any] = {"role": "assistant", "content": user_text.strip()}
                if reasoning_text.strip():
                    asst_msg["reasoning_content"] = reasoning_text.strip()
                kept_rows.append(
                    {
                        "id": item["id"],
                        "messages": [
                            {"role": "system", "content": "You are a helpful AI assistant."},
                            {"role": "user", "content": item["prompt"]},
                            asst_msg,
                        ],
                        "reasoning_effort": reasoning_effort,
                    }
                )

    anchor_path = data_dir / "anchor_replay.jsonl"
    anchor_path.write_text("\n".join(json.dumps(r) for r in kept_rows) + "\n", encoding="utf-8")

    ts_rows = [json.loads(line) for line in ts_train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    merged = list(ts_rows) + [dict(r, id=f"{r['id']}_rep{rep}") for rep in range(anchor_repeat) for r in kept_rows]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(merged))
    shuffled = [merged[int(i)] for i in perm]

    anchored_path = data_dir / "train_anchored.jsonl"
    anchored_path.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n", encoding="utf-8")

    summary = {
        "n_prompts": len(prompts),
        "n_anchor_kept": len(kept_rows),
        "anchor_repeat": anchor_repeat,
        "n_ts_rows": len(ts_rows),
        "n_merged_rows": len(shuffled),
        "anchor_share": round(len(kept_rows) * anchor_repeat / max(len(shuffled), 1), 4),
        "dropped_truncated": dropped_trunc,
        "dropped_gsm_wrong": dropped_gsm_wrong,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "anchor_replay_sha256": _sha256_file(anchor_path),
        "train_anchored_sha256": _sha256_file(anchored_path),
    }
    (data_dir / "anchor_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build on-policy general self-replay anchor mix for Muse-Glimmer-30B."
    )
    parser.add_argument("--data-dir", type=Path, default=_default_anchor_out_dir())
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--n-ultrachat", type=int, default=200)
    parser.add_argument("--n-gsm8k", type=int, default=200)
    parser.add_argument("--anchor-repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--attn-implementation", type=str, default="auto")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    summary = generate_on_policy_anchor(
        data_dir=args.data_dir,
        base_model=args.base_model,
        base_revision=args.base_revision,
        template_path=args.chat_template,
        n_ultrachat=args.n_ultrachat,
        n_gsm8k=args.n_gsm8k,
        anchor_repeat=args.anchor_repeat,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        reasoning_effort=args.reasoning_effort,
        attn_implementation=args.attn_implementation,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
