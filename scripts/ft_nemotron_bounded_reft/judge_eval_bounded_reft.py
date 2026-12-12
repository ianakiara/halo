#!/usr/bin/env python3
"""One-command judge entry point: score untouched Nemotron 3.5 Lightning or a BRICKS adapter.

Supports:
- Bare base model (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)
- Local `brick.safetensors` file or checkpoint directory containing `brick.safetensors`
- Public Hugging Face repo ID or model URL containing `brick.safetensors` (and optional `.sha256` sidecar)

Runs `--seeds` (default `101,102,103`) on `--tasks` (`realdb` or `v2` mode), verifies BRICKS
SHA-256, `off_bit_identical`, and exact `0.0` prefill drift before generation, writes atomic
non-clobbering receipts under `<scratch>/ft_nemotron_brick_judge/out` by default, and prints a JSON summary.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halo.env import env_str
from scripts.ft_nemotron_bounded_reft import eval_nemotron_bounded_reft as eval_nemotron_brick
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import DEFAULT_MODEL, DEFAULT_REVISION
from scripts.ft_nemotron_sql.eval_nemotron_sql import ModelSource
from scripts.ft_nemotron_sql_v3 import eval_v3_realdb

JUDGE_SEEDS = (101, 102, 103)
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.95
DEFAULT_BATCH_SIZE = 40
_DEFAULT_SCRATCH_ROOT = Path(env_str("HALO_DATA_ROOT") or tempfile.gettempdir()) / "ft_nemotron_brick_judge"
DEFAULT_OUT_DIR = _DEFAULT_SCRATCH_ROOT / "out"
DEFAULT_SEALED_TIER2_FRESH_PATH = _DEFAULT_SCRATCH_ROOT / "data" / "sealed_tier2_fresh.jsonl"
EXPECTED_SEALED_TIER2_FRESH_SHA256 = "903a6cf0cb8a3376c59f74e776d18cbdb0862b9afa47625817211563b1045668"
LOCKED_CHAMPION_BRICK_SHA256 = "7a5b2688015302e878fa0dff40454d930f82cbf35b0d83a1c63149cd5ba64466"
SEALED_TIER2_FRESH_SEED = 29_000_000


def ensure_sealed_tier2_fresh(path: Path = DEFAULT_SEALED_TIER2_FRESH_PATH) -> Path:
    """Ensure the clean-room `sealed_tier2_fresh.jsonl` split exists and matches its pinned SHA-256."""
    if path.is_file():
        actual = file_sha256(path)
        if actual != EXPECTED_SEALED_TIER2_FRESH_SHA256:
            raise ValueError(
                f"Existing {path} SHA-256 {actual} != expected {EXPECTED_SEALED_TIER2_FRESH_SHA256}; "
                "remove the stale file or pass --tasks explicitly."
            )
        return path

    from scripts.ft_nemotron_sql import tier2_corpus as t2c  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    orig_seed = t2c.SPLIT_SEED["calibration"]
    with tempfile.TemporaryDirectory(prefix=".tier2_fresh_", dir=path.parent) as tmp_str:
        tmp_dir = Path(tmp_str)
        try:
            t2c.SPLIT_SEED["calibration"] = SEALED_TIER2_FRESH_SEED
            t2c.write_splits(tmp_dir, "k3", only=("calibration",))
        finally:
            t2c.SPLIT_SEED["calibration"] = orig_seed
        staged = tmp_dir / "tier2_calibration.jsonl"
        actual = file_sha256(staged)
        if actual != EXPECTED_SEALED_TIER2_FRESH_SHA256:
            raise RuntimeError(
                f"Generated sealed_tier2_fresh SHA-256 mismatch: {actual} != {EXPECTED_SEALED_TIER2_FRESH_SHA256}"
            )
        staged.replace(path)
    return path


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def resolve_model_target(
    model: str,
    *,
    base_model: str = DEFAULT_MODEL,
    brick_revision: str | None = None,
    verify_sha256: bool = True,
    hf_download_fn: Any | None = None,
) -> tuple[str, Path | None]:
    """Classify `--model` as `('bare', None)` or `('trained', Path_to_brick_safetensors)`."""
    target = model.strip()
    if "://" in target:
        page = re.fullmatch(r"https://(?:www\.)?huggingface\.co/([\w.-]+/[\w.-]+)/?", target)
        if page is None or any(part in {".", ".."} for part in page[1].split("/")):
            raise ValueError("Expected a Hugging Face model URL ending in /owner/model")
        target = page[1]
        if target == base_model:
            return "bare", None
    else:
        if not target or target == base_model:
            return "bare", None

        local = Path(target)
        if local.is_file():
            if local.name.endswith(".safetensors"):
                return "trained", local
            raise ValueError(f"Expected a .safetensors BRICKS file or directory, got file: {local}")
        if local.is_dir():
            candidate = local / "brick.safetensors"
            if candidate.is_file():
                return "trained", candidate
            if (local / "config.json").is_file():
                return "bare", None
            raise FileNotFoundError(
                f"Local directory {local} contains neither brick.safetensors nor a bare model config.json"
            )

    # Reject missing local-looking paths cleanly instead of falling through to Hugging Face Hub.
    looks_local = (
        target.startswith(("/", "./", "../", "~")) or target.endswith(".safetensors") or target.count("/") != 1
    )
    if looks_local:
        raise FileNotFoundError(f"Local model path does not exist and is not a valid Hugging Face repo ID: {target}")

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", target) or any(part in {".", ".."} for part in target.split("/")):
        raise ValueError("Expected a Hugging Face repo ID in owner/model format")

    downloader = hf_download_fn
    if downloader is None:
        from functools import partial  # noqa: PLC0415

        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        downloader = partial(hf_hub_download, token=False)

    # Keep the un-resolved HF snapshot path so sibling `brick.safetensors.sha256` stays next to `brick.safetensors`.
    brick_file = Path(downloader(repo_id=target, filename="brick.safetensors", revision=brick_revision))
    if verify_sha256:
        downloader(repo_id=target, filename="brick.safetensors.sha256", revision=brick_revision)
    else:
        with contextlib.suppress(Exception):
            downloader(repo_id=target, filename="brick.safetensors.sha256", revision=brick_revision)
    return "trained", brick_file


def publish_atomic(staged_receipt: Path, staged_rollouts: Path, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Atomically publish `<stem>[-n].json` and `<stem>[-n]_rollouts.jsonl` without replacing existing files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        name = stem if n == 1 else f"{stem}-{n}"
        targets = (
            (staged_receipt, out_dir / f"{name}.json"),
            (staged_rollouts, out_dir / f"{name}_rollouts.jsonl"),
        )
        claimed: list[Path] = []
        try:
            for staged, final in targets:
                if staged.exists():
                    os.link(staged, final)
                    claimed.append(final)
        except OSError as exc:
            for final in claimed:
                final.unlink(missing_ok=True)
            if isinstance(exc, FileExistsError):
                n += 1
                continue
            raise
        for staged, _ in targets:
            staged.unlink(missing_ok=True)
        return targets[0][1], targets[1][1]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Base model ID (scores bare) or local path / public HF model ID or URL with brick.safetensors (scores trained).",
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL, help="Pinned base model ID.")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="Pinned base model revision.")
    parser.add_argument(
        "--brick-revision",
        "--adapter-revision",
        dest="brick_revision",
        type=str,
        default=None,
        help="Optional HF revision for BRICKS repo.",
    )
    parser.add_argument("--mode", choices=("realdb", "v2"), default="v2", help="Evaluation harness mode.")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=None,
        help="JSONL evaluation split to score (defaults to clean-room sealed_tier2_fresh.jsonl under --mode v2).",
    )
    parser.add_argument("--v2-repo", type=Path, default=None, help="Optional eval repo path for `--mode v2`.")
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in JUDGE_SEEDS))
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Default 1536 (realdb) or 4096 (v2).")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--expected-brick-sha256",
        type=str,
        default=None,
        help="Optional pinned SHA-256 digest to enforce on brick.safetensors before evaluation.",
    )
    parser.add_argument("--skip-sha256-verify", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.tasks is None:
        if args.mode != "v2":
            raise ValueError("--tasks is required when --mode realdb")
        args.tasks = ensure_sealed_tier2_fresh()
    elif not args.tasks.is_file():
        raise FileNotFoundError(f"--tasks file not found: {args.tasks}")

    arm, brick_path = resolve_model_target(
        args.model,
        base_model=args.base_model,
        brick_revision=args.brick_revision,
        verify_sha256=not args.skip_sha256_verify,
    )
    tasks_sha = file_sha256(args.tasks)
    max_new_tokens = args.max_new_tokens or (1536 if args.mode == "realdb" else 4096)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.strip("/"))[:64] or "model"
    stem = f"{arm}_{args.mode}_{safe_model}_{tasks_sha[:8]}_{utc_stamp()}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".stage_") as stage_dir_str:
        stage_dir = Path(stage_dir_str)
        staged_receipt = stage_dir / "receipt.json"
        staged_rollouts = stage_dir / "rollouts.jsonl"

        if arm == "trained":
            assert brick_path is not None
            if args.expected_brick_sha256 is not None:
                expected_brick_sha = args.expected_brick_sha256.strip().lower()
                if not expected_brick_sha:
                    raise ValueError("--expected-brick-sha256 must be a non-empty SHA-256 hex digest.")
                actual_brick_sha = file_sha256(brick_path)
                if actual_brick_sha != expected_brick_sha:
                    raise ValueError(
                        f"BRICKS checkpoint SHA-256 mismatch for {brick_path}: "
                        f"{actual_brick_sha} != {expected_brick_sha}"
                    )
            brick_ns = argparse.Namespace(
                brick=brick_path,
                mode=args.mode,
                tiny=False,
                tasks=args.tasks,
                v2_repo=args.v2_repo,
                base_model=args.base_model,
                base_lora=None,
                revision=args.revision,
                arm="trained",
                seeds=",".join(str(s) for s in seeds),
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                batch_size=args.batch_size,
                enable_thinking=False,
                attn_impl=None,
                limit=args.limit,
                out_receipt=staged_receipt,
                out_rollouts=staged_rollouts,
                skip_sha256_verify=args.skip_sha256_verify,
            )
            if args.mode == "realdb":
                receipt = eval_nemotron_brick.evaluate_realdb_brick(brick_ns)
            else:
                receipt = eval_nemotron_brick.evaluate_v2_brick(brick_ns)
        else:
            if args.expected_brick_sha256 is not None:
                raise ValueError(
                    "--expected-brick-sha256 requires a BRICKS adapter target, "
                    f"but --model resolved to bare base model ({args.model!r})."
                )
            bare_base_model = args.model if Path(args.model).is_dir() else args.base_model
            if args.mode == "realdb":
                receipt = eval_v3_realdb.evaluate_realdb_split(
                    tasks_path=args.tasks,
                    source=ModelSource(base_model=bare_base_model, adapter=None),
                    revision=args.revision,
                    arm="bare",
                    seeds=seeds,
                    max_new_tokens=max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    batch_size=args.batch_size,
                    enable_thinking=False,
                    out_receipt=staged_receipt,
                    out_rollouts=staged_rollouts,
                    limit=args.limit,
                )
            else:
                with eval_nemotron_brick._import_v2_eval_module(args.v2_repo) as v2_eval:
                    receipt = v2_eval.evaluate_split(
                        tasks_path=args.tasks,
                        source=v2_eval.ModelSource(base_model=bare_base_model, adapter=None),
                        revision=args.revision,
                        arm="bare",
                        seeds=seeds,
                        max_new_tokens=max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        batch_size=args.batch_size,
                        out_receipt=staged_receipt,
                        out_rollouts=staged_rollouts,
                        limit=args.limit,
                    )

        final_receipt, final_rollouts = publish_atomic(staged_receipt, staged_rollouts, args.out_dir, stem)

    summary = {
        "arm": arm,
        "mode": args.mode,
        "model": args.model,
        "tasks_sha256": tasks_sha,
        "metrics": receipt.get("metrics"),
        "brick_sanity": receipt.get("brick_sanity"),
        "receipt_path": str(final_receipt),
        "rollouts_path": str(final_rollouts),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
