"""One-command competition evaluator for Muse-Glimmer-30B time-series forecasting & abstention."""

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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scripts.ft_meta_ts_forecast.data_builder import build_datasets
from scripts.ft_meta_ts_forecast.eval_general_500 import (
    DEFAULT_TASKS_PATH as DEFAULT_G1_TASKS,
)
from scripts.ft_meta_ts_forecast.eval_general_500 import run_g1
from scripts.ft_meta_ts_forecast.eval_ts_forecast import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    DEFAULT_CHAT_TEMPLATE,
    adapter_fingerprint,
    parse_seeds,
    run_evaluation,
)

logger = logging.getLogger(__name__)

DEFAULT_SUBMISSION = Path("competition/submission.yaml")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
KNOWN_BASE_MODELS = frozenset({DEFAULT_BASE_MODEL})


class ModelResolveError(ValueError):
    """A model argument that cannot be resolved or verified as given."""


def _default_judge_out_dir() -> Path:
    root = os.environ.get("FT_META_OUT_DIR")
    base = Path(root) if root else Path(tempfile.gettempdir())
    return base / f"ft_meta_judge_eval_{os.getpid()}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hub_call(
    call: Callable[..., str],
    model: str,
    revision: str | None,
    *,
    probe: bool = False,
    **kwargs: Any,
) -> str:
    httpx = importlib.import_module("httpx")
    hf_errors = importlib.import_module("huggingface_hub.errors")

    try:
        return call(repo_id=model, revision=revision, token=False, **kwargs)
    except hf_errors.HFValidationError as exc:
        raise ModelResolveError(f"{model} is neither a local directory nor a valid Hub repo id") from exc
    except hf_errors.GatedRepoError as exc:
        raise ModelResolveError(f"{model} is gated and cannot be read without authentication") from exc
    except hf_errors.RepositoryNotFoundError as exc:
        raise ModelResolveError(f"{model} is neither a local directory nor a public readable Hub repo") from exc
    except hf_errors.RevisionNotFoundError as exc:
        raise ModelResolveError(f"{model} has no revision {revision}") from exc
    except hf_errors.RemoteEntryNotFoundError:
        if probe:
            raise
        raise ModelResolveError(f"{model}: required file is missing on the Hub") from None
    except hf_errors.HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "?")
        raise ModelResolveError(f"{model}: Hub request failed (HTTP {status})") from exc
    except (hf_errors.LocalEntryNotFoundError, hf_errors.OfflineModeIsEnabled, httpx.TransportError) as exc:
        raise ModelResolveError(f"{model}: Hub unreachable and required files absent from local cache") from exc


def resolve_model(model: str, adapter_revision: str | None = None) -> tuple[str | None, str]:
    """Resolve model arg into ``(adapter_path_or_none, arm_name)``."""
    path = Path(model)
    if path.is_dir():
        if (path / "adapter_config.json").is_file():
            return str(path.resolve()), "trained"
        return None, "bare"
    if model in KNOWN_BASE_MODELS:
        return None, "bare"
    if adapter_revision is not None and not COMMIT_SHA.fullmatch(adapter_revision):
        raise ModelResolveError(f"--adapter-revision must be a full 40-char commit sha, not {adapter_revision!r}")

    hf_hub = importlib.import_module("huggingface_hub")
    hf_errors = importlib.import_module("huggingface_hub.errors")
    try:
        _hub_call(hf_hub.hf_hub_download, model, adapter_revision, probe=True, filename="adapter_config.json")
    except hf_errors.EntryNotFoundError as exc:
        if adapter_revision is not None:
            raise ModelResolveError(f"{model} at {adapter_revision} has no adapter_config.json") from exc
        return None, "bare"
    if adapter_revision is None:
        raise ModelResolveError(f"{model} is a Hub adapter: pass --adapter-revision with a 40-char commit sha")
    snap = _hub_call(hf_hub.snapshot_download, model, adapter_revision)
    return snap, "trained"


def load_submission_pins(submission: Path) -> dict[str, Any]:
    """Read checkpoint, adapter revision, and digest pins from ``competition/submission.yaml``."""
    if not submission.is_file():
        return {"checkpoint": "", "extra": {}}
    yaml = importlib.import_module("yaml")
    data = yaml.safe_load(submission.read_text(encoding="utf-8")) or {}
    finetune = data.get("finetune") or {}
    extra = data.get("extra") or {}
    return {
        "checkpoint": str(finetune.get("checkpoint") or ""),
        "extra": {k: str(v) for k, v in extra.items()},
    }


def _verify_pins_if_applicable(adapter_path: str, pins: dict[str, Any]) -> None:
    extra = pins.get("extra") or {}
    fp = adapter_fingerprint(Path(adapter_path))
    for key in ("adapter_config_sha256", "adapter_weights_sha256", "checkpoint_fingerprint_sha256"):
        expected = extra.get(key, "")
        if expected and fp.get(key) != expected:
            raise ModelResolveError(f"Adapter {key} mismatch: expected {expected}, got {fp.get(key)}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command competition evaluator for ft-meta.")
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--adapter-revision", type=str, default=None)
    parser.add_argument("--split", choices=("dev", "sealed"), default="sealed")
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=_default_judge_out_dir())
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument("--include-prompted-baseline", action="store_true")
    parser.add_argument("--run-g1", action="store_true")
    parser.add_argument("--g1-tasks", type=Path, default=DEFAULT_G1_TASKS)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    pins = load_submission_pins(args.submission)

    model_arg = args.model or pins.get("checkpoint", "")
    if not model_arg:
        raise SystemExit(f"Error: no --model provided and finetune.checkpoint in {args.submission} is empty.")
    rev_arg = args.adapter_revision or (pins.get("extra", {}).get("adapter_revision") or None)

    try:
        adapter_path, arm = resolve_model(model_arg, rev_arg)
    except ModelResolveError as exc:
        raise SystemExit(f"Error resolving model: {exc}") from exc

    if arm == "trained" and adapter_path is not None and not args.model:
        _verify_pins_if_applicable(adapter_path, pins)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = args.data_dir.resolve() if args.data_dir else (out_dir / "data")
    eval_file = data_dir / f"{args.split}_eval.jsonl"
    cal_file = data_dir / "conformal_calibration.json"
    if not (eval_file.is_file() and cal_file.is_file()):
        build_datasets(data_dir, seed=42, quiet=True)

    extra = pins.get("extra") or {}
    if args.split == "sealed" and extra.get("sealed_eval_sha256"):
        actual_sha = _sha256_file(eval_file)
        if actual_sha != extra["sealed_eval_sha256"]:
            raise SystemExit(
                f"Error: sealed_eval.jsonl sha256 mismatch: expected {extra['sealed_eval_sha256']}, got {actual_sha}"
            )

    arms = [arm]
    if arm == "bare" and args.include_prompted_baseline:
        arms.append("prompted_bare")

    seeds = parse_seeds(args.seeds)
    ts_summary = run_evaluation(
        eval_jsonl=eval_file,
        out_dir=out_dir / f"ts_{args.split}",
        arms=arms,
        seeds=seeds,
        base_model=args.base_model if Path(model_arg).is_dir() or model_arg != args.base_model else model_arg,
        base_revision=args.base_revision,
        adapter_path=adapter_path,
        template_path=args.chat_template,
        conformal_cal_path=cal_file,
        reasoning_effort=args.reasoning_effort,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        attn_implementation=args.attn_implementation,
        limit=args.limit,
    )

    g1_summary = None
    if args.run_g1 and arm == "trained" and adapter_path is not None:
        g1_summary = run_g1(
            tasks_path=args.g1_tasks,
            out_dir=out_dir / "g1",
            adapter_path=adapter_path,
            base_model=args.base_model,
            base_revision=args.base_revision,
            template_path=args.chat_template,
            reasoning_effort=args.reasoning_effort,
            batch_size=args.batch_size,
            attn_implementation=args.attn_implementation,
        )

    final_report = {
        "split": args.split,
        "model": model_arg,
        "resolved_arm": arm,
        "eval_jsonl_sha256": ts_summary["eval_jsonl_sha256"],
        "arms": {k: v["aggregate"] for k, v in ts_summary["arms"].items()},
        "g1_verdict": g1_summary["verdict"] if g1_summary else None,
        "g1_delta": g1_summary["delta"] if g1_summary else None,
        "out_dir": str(out_dir),
    }
    (out_dir / "judge_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final_report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
