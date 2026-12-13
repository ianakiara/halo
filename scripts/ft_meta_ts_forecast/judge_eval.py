"""One-command competition evaluator for Muse-Glimmer-30B time-series forecasting & abstention."""

from __future__ import annotations

import argparse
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
from scripts.ft_meta_ts_forecast.pinned_data import load_manifest, resolve, verify
from scripts.ft_meta_ts_forecast.restore_eval import scoring_file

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


def _hub_call(
    call: Callable[..., str],
    model: str,
    revision: str | None,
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
        raise ModelResolveError("Local model path must be a PEFT adapter directory")
    if model in KNOWN_BASE_MODELS or model == "base":
        return None, "bare"
    if not adapter_revision or not COMMIT_SHA.fullmatch(adapter_revision):
        raise ModelResolveError(f"--adapter-revision must be a full 40-char commit sha, not {adapter_revision!r}")

    hf_hub = importlib.import_module("huggingface_hub")
    _hub_call(hf_hub.hf_hub_download, model, adapter_revision, filename="adapter_config.json")
    snap = _hub_call(
        hf_hub.snapshot_download,
        model,
        adapter_revision,
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"],
    )
    return snap, "trained"


def _verify_adapter(adapter_path: str, pins: dict[str, Any]) -> None:
    extra = pins.get("extra") or {}
    fp = adapter_fingerprint(Path(adapter_path))
    for key in ("adapter_config_sha256", "adapter_weights_sha256", "checkpoint_fingerprint_sha256"):
        expected = extra.get(key, "")
        if not expected or fp.get(key) != expected:
            raise ModelResolveError(f"Adapter {key} mismatch: expected {expected}, got {fp.get(key)}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command competition evaluator for ft-meta.")
    parser.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("--model", help="base for the base alone, otherwise a local adapter or pinned Hub ID")
    parser.add_argument("--paired", action="store_true", help="Score base and adapter on identical batches")
    parser.add_argument("--check-inputs", action="store_true", help="Check the requested inputs without inference")
    parser.add_argument("--adapter-revision", type=str, default=None)
    parser.add_argument("--split", choices=("dev", "sealed", "confirmation", "screened"), default="sealed")
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=_default_judge_out_dir())
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--base-revision", type=str, default=DEFAULT_BASE_REVISION)
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--attn-implementation", type=str, default="auto")
    parser.add_argument("--include-prompted-baseline", action="store_true")
    parser.add_argument("--run-g1", action="store_true")
    parser.add_argument("--g1-tasks", type=Path, default=DEFAULT_G1_TASKS)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    with tempfile.TemporaryDirectory(prefix="ft-meta-input-") as work:
        return _run(argv, Path(work))


def _run(argv: Sequence[str] | None, replay_dir: Path) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    pins = load_manifest(args.submission)
    extra = pins["extra"]
    if (args.base_model, args.base_revision) != (extra["model"], extra["base_revision"]):
        raise ModelResolveError("Base model or revision mismatch")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Batch size and limit must be positive")
    if args.limit and args.paired:
        raise ValueError("A paired report requires the entire split")
    seeds = parse_seeds(args.seeds)
    if args.split == "screened":
        if not args.paired or args.data_dir is None:
            raise ValueError("Screened evaluation needs --paired and the screened --data-dir")
        eval_file = verify(args.data_dir / "sealed_eval.jsonl", extra["screened_eval_sha256"])
    elif args.split == "confirmation":
        if args.data_dir is None:
            raise ValueError("Supply the confirmation bundle via --data-dir")
        if (
            not args.paired
            or args.model
            or args.include_prompted_baseline
            or args.run_g1
            or seeds != [101]
            or args.reasoning_effort != "low"
            or args.batch_size != 32
            or args.max_new_tokens != 1024
            or args.temperature != 0
            or args.attn_implementation != "auto"
        ):
            raise ValueError(
                "Confirmation needs the original paired adapter, --seeds 101 --batch-size 32 and default decoding"
            )
        eval_file = verify(args.data_dir / "confirmation_eval.jsonl", extra["confirmation_eval_sha256"])
    elif args.split == "sealed":
        eval_file = scoring_file(pins, args.data_dir, replay_dir)
    else:
        eval_file = resolve(pins, f"{args.split}_eval.jsonl", args.data_dir)
    cal_file = resolve(pins, "conformal_calibration.json", args.data_dir)
    verify(args.chat_template, extra["template_sha256"])
    if args.run_g1:
        verify(args.g1_tasks, extra["g1_pack_sha256"])

    checkpoint = pins["finetune"]["checkpoint"]
    model_arg = args.model or checkpoint
    if not model_arg:
        raise ModelResolveError("Missing checkpoint")
    rev_arg = args.adapter_revision
    if model_arg == checkpoint:
        if rev_arg and rev_arg != extra["adapter_revision"]:
            raise ModelResolveError("Submitted adapter revision mismatch")
        rev_arg = extra["adapter_revision"]
    adapter_path, arm = resolve_model(model_arg, rev_arg)
    # A local retraining can produce different bytes. Never describe it as the submitted checkpoint.
    submitted = model_arg == checkpoint
    if submitted:
        if not adapter_path:
            raise ModelResolveError("Submitted checkpoint did not resolve to an adapter")
        _verify_adapter(adapter_path, pins)
    if arm == "bare" and (args.paired or args.run_g1):
        raise ModelResolveError("A paired or G1 evaluation requires an adapter")
    arms = ["bare", "trained"] if args.paired else [arm]
    if args.include_prompted_baseline and "bare" in arms:
        arms.insert(1, "prompted_bare")
    if args.check_inputs:
        print(
            json.dumps(
                {
                    "checked": [eval_file.name, cal_file.name, args.chat_template.name],
                    "arms": arms,
                    "verified_submission_adapter": submitted,
                    "inference": False,
                }
            )
        )
        return 0
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_summary = run_evaluation(
        eval_jsonl=eval_file,
        out_dir=out_dir / f"ts_{args.split}",
        arms=arms,
        seeds=seeds,
        base_model=args.base_model,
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
        "resolved_arm": "paired" if args.paired else arm,
        "verified_submission_adapter": submitted,
        "batch_size": args.batch_size,
        "seeds": seeds,
        "scoring": "strict_user_channel",
        "calibration_sha256": extra["conformal_calibration_sha256"],
        "eval_dataset_revision": extra[
            "chronos_revision" if args.split in {"confirmation", "screened"} else "eval_dataset_revision"
        ],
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
