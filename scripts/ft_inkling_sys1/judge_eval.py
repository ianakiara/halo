"""One-command competition evaluator for Inkling-2-Mini System-1 on `LocalLLaMA/typed-decisions`.

Scores bare and fine-tuned Inkling-2-Mini adapters across `logprob` and `json_case` modes,
binding Hub revisions and frozen adapter SHA-256 digests from `competition/submission.yaml`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

try:
    from scripts.ft_inkling_sys1 import build_mvp_dataset
    from scripts.ft_inkling_sys1 import eval_general_regression_inkling as g1_eval
    from scripts.ft_inkling_sys1 import eval_typed_decisions_inkling as evaluator
except ImportError:
    import build_mvp_dataset  # type: ignore[no-redef]
    import eval_general_regression_inkling as g1_eval  # type: ignore[no-redef]
    import eval_typed_decisions_inkling as evaluator  # type: ignore[no-redef]

DEFAULT_SUBMISSION = Path("competition/submission.yaml")
DEFAULT_MODES = ("logprob", "json_case")
DEFAULT_JSON_CASE_SEEDS = ("101",)
DEFAULT_TRAIN_FIT_SHA256 = "2ac8ce2041fce297f0a60a8b3de3552d246f3c4974870b1dcdbc250f3937cfbe"
DEFAULT_G1_TASKS = g1_eval.DEFAULT_TASKS_PATH
KNOWN_BASE_MODELS = frozenset({evaluator.DEFAULT_BASE_MODEL})
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
SUMMARY_METRICS = ("accuracy", "kl_from_gold", "brier", "ece")


class ModelResolveError(ValueError):
    """A model argument that cannot be resolved or verified as given."""


def parse_modes(raw: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        parts = [p.strip() for item in raw for p in str(item).split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one mode is required")
    for mode in parts:
        if mode not in evaluator.MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {evaluator.MODES}")
    return tuple(dict.fromkeys(parts))


def _hub_call(
    call: Callable[..., str], model: str, revision: str | None, *, probe: bool = False, **kwargs: str
) -> str:
    """Wrap one Hub call so HTTP, offline, and missing-revision failures surface as a single-line error."""
    httpx = importlib.import_module("httpx")
    hf_errors = importlib.import_module("huggingface_hub.errors")

    try:
        return call(repo_id=model, revision=revision, **kwargs)
    except hf_errors.HFValidationError as exc:
        raise ModelResolveError(f"{model} is neither a local directory nor a valid Hub repo id") from exc
    except hf_errors.GatedRepoError as exc:
        raise ModelResolveError(
            f"{model} is gated and cannot be read: accept its terms on the Hub or pass a local directory"
        ) from exc
    except hf_errors.RepositoryNotFoundError as exc:
        raise ModelResolveError(f"{model} is neither a local directory nor a readable Hub repo") from exc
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
        raise ModelResolveError(
            f"{model}: Hub is offline or unreachable and needed files are missing from cache"
        ) from exc


def resolve_model(model: str, adapter_revision: str | None = None) -> tuple[str, str]:
    """Resolve a base ID, local dir, or Hub repo ID into `(resolved_path_or_id, arm)`."""
    path = Path(model)
    if path.is_dir():
        return model, "trained" if (path / "adapter_config.json").is_file() else "bare"
    if model in KNOWN_BASE_MODELS:
        return model, "bare"
    if adapter_revision is not None and not COMMIT_SHA.fullmatch(adapter_revision):
        raise ModelResolveError(f"--adapter-revision must be a full 40-character commit sha, not {adapter_revision!r}")
    hf_hub = importlib.import_module("huggingface_hub")
    hf_errors = importlib.import_module("huggingface_hub.errors")

    try:
        _hub_call(hf_hub.hf_hub_download, model, adapter_revision, probe=True, filename="adapter_config.json")
    except hf_errors.EntryNotFoundError as exc:
        if adapter_revision is not None:
            raise ModelResolveError(f"{model} at {adapter_revision} has no adapter_config.json") from exc
        return model, "bare"
    if adapter_revision is None:
        raise ModelResolveError(f"{model} is a Hub adapter: pass --adapter-revision with a 40-char commit sha")
    return _hub_call(hf_hub.snapshot_download, model, adapter_revision), "trained"


def manifest_checkpoint(submission: Path) -> str:
    yaml = importlib.import_module("yaml")

    checkpoint = yaml.safe_load(submission.read_text(encoding="utf-8"))["finetune"]["checkpoint"]
    if not checkpoint:
        raise ValueError(f"finetune.checkpoint in {submission} is empty (set when the adapter is uploaded)")
    return str(checkpoint)


def manifest_adapter_pins(submission: Path) -> dict[str, str]:
    """Read frozen adapter revision and digest pins from `competition/submission.yaml`."""
    yaml = importlib.import_module("yaml")

    data = yaml.safe_load(submission.read_text(encoding="utf-8")) or {}
    finetune = data.get("finetune") or {}
    extra = data.get("extra") or {}
    return {
        "checkpoint": str(finetune.get("checkpoint") or "").strip(),
        "adapter_revision": str(extra.get("adapter_revision") or "").strip(),
        "adapter_config_sha256": str(extra.get("adapter_config_sha256") or "").strip(),
        "adapter_weights_sha256": str(extra.get("adapter_weights_sha256") or "").strip(),
        "checkpoint_fingerprint_sha256": str(extra.get("checkpoint_fingerprint_sha256") or "").strip(),
    }


def verify_adapter_digests(
    adapter_dir: Path,
    *,
    expected_config_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
    expected_fingerprint: str | None = None,
    revision: str = evaluator.DEFAULT_BASE_REVISION,
    require_all: bool = False,
) -> None:
    """Verify frozen adapter file SHA-256 digests and checkpoint fingerprint fail-closed."""
    if require_all:
        missing = [
            name
            for name, val in (
                ("adapter_config_sha256", expected_config_sha256),
                ("adapter_weights_sha256", expected_weights_sha256),
                ("checkpoint_fingerprint_sha256", expected_fingerprint),
            )
            if not val
        ]
        if missing:
            raise ModelResolveError(
                f"Missing required adapter digest pin(s) ({', '.join(missing)}); "
                "set in competition/submission.yaml extra, pass CLI flags, or use --skip-adapter-sha-check"
            )
    if not any((expected_config_sha256, expected_weights_sha256, expected_fingerprint)):
        return
    if not adapter_dir.is_dir():
        raise ModelResolveError(f"{adapter_dir} is not a local adapter directory for digest verification")
    if expected_config_sha256:
        cfg_path = adapter_dir / "adapter_config.json"
        if not cfg_path.is_file():
            raise ModelResolveError(f"{adapter_dir} missing adapter_config.json for SHA check")
        got_cfg = evaluator.sha256_file(cfg_path)
        if got_cfg != expected_config_sha256:
            raise ModelResolveError(f"{cfg_path} sha256 {got_cfg} != expected {expected_config_sha256}")
    if expected_weights_sha256:
        weights_path = adapter_dir / "adapter_model.safetensors"
        if not weights_path.is_file():
            raise ModelResolveError(f"{adapter_dir} missing adapter_model.safetensors for SHA check")
        got_w = evaluator.sha256_file(weights_path)
        if got_w != expected_weights_sha256:
            raise ModelResolveError(f"{weights_path} sha256 {got_w} != expected {expected_weights_sha256}")
    if expected_fingerprint:
        got_fp = evaluator._checkpoint_fingerprint(str(adapter_dir), revision)
        if got_fp != expected_fingerprint:
            raise ModelResolveError(f"{adapter_dir} fingerprint {got_fp} != expected {expected_fingerprint}")


def resolve_train_data(args: argparse.Namespace, tmp_dir: Path) -> Path | None:
    """Resolve and verify the frozen train_fit.parquet input for decontamination checking."""
    if args.skip_train_overlap or (args.dry_run is not None and args.train_data is None):
        return None
    if args.train_data is not None:
        if not args.train_data.is_file():
            raise ModelResolveError(f"Training data file not found: {args.train_data}")
        if not args.skip_sha_check and args.expected_train_sha256:
            got_sha = evaluator.sha256_file(args.train_data)
            if got_sha != args.expected_train_sha256:
                raise ModelResolveError(f"{args.train_data} sha256 {got_sha} != expected {args.expected_train_sha256}")
        return args.train_data

    split_dir = tmp_dir / "train_split"
    build_mvp_dataset.build_dataset(
        out_dir=split_dir,
        conf_decimals=2,
        json_case_repeat=2,
        skip_sha_check=args.skip_sha_check,
    )
    train_fit = split_dir / "train_fit.parquet"
    if not train_fit.is_file():
        raise ModelResolveError(f"Failed to materialize train_fit.parquet under {split_dir}")
    if not args.skip_sha_check and args.expected_train_sha256:
        got_sha = evaluator.sha256_file(train_fit)
        if got_sha != args.expected_train_sha256:
            raise ModelResolveError(f"{train_fit} sha256 {got_sha} != expected {args.expected_train_sha256}")
    return train_fit


def _seeds_for_mode(
    mode: str,
    logprob_seeds: tuple[int, ...],
    json_case_seeds: tuple[int, ...],
) -> tuple[int, ...]:
    return logprob_seeds if mode == "logprob" else json_case_seeds


def _apply_adapter_digest_check(
    resolved_dir: str,
    arm: str,
    args: argparse.Namespace,
    pins: dict[str, str],
    *,
    from_manifest: bool,
) -> None:
    explicit_digest_cli = any(
        (
            args.expected_adapter_config_sha256,
            args.expected_adapter_weights_sha256,
            args.expected_checkpoint_fingerprint,
        )
    )
    has_manifest_pins = from_manifest and any(
        (
            pins.get("adapter_revision"),
            pins.get("adapter_config_sha256"),
            pins.get("adapter_weights_sha256"),
            pins.get("checkpoint_fingerprint_sha256"),
        )
    )
    if arm != "trained":
        if (
            args.adapter_revision is not None
            or explicit_digest_cli
            or (has_manifest_pins and not args.skip_adapter_sha_check)
        ):
            raise ModelResolveError(
                f"{resolved_dir} resolved to arm={arm!r}, incompatible with adapter revision or digest pins"
            )
        return
    if args.skip_adapter_sha_check:
        return
    pinned_ckpt = pins.get("checkpoint", "")
    use_pins = from_manifest or (not pinned_ckpt and Path(resolved_dir).is_dir())
    exp_cfg = args.expected_adapter_config_sha256 or (pins.get("adapter_config_sha256") if use_pins else None)
    exp_w = args.expected_adapter_weights_sha256 or (pins.get("adapter_weights_sha256") if use_pins else None)
    exp_fp = args.expected_checkpoint_fingerprint or (pins.get("checkpoint_fingerprint_sha256") if use_pins else None)
    require_all = (args.dry_run is None) or from_manifest
    if args.dry_run is not None and not explicit_digest_cli and not any((exp_cfg, exp_w, exp_fp)) and not require_all:
        return
    verify_adapter_digests(
        Path(resolved_dir),
        expected_config_sha256=exp_cfg or None,
        expected_weights_sha256=exp_w or None,
        expected_fingerprint=exp_fp or None,
        revision=args.revision,
        require_all=require_all,
    )


def score_mode(
    model: str,
    arm: str,
    mode: str,
    args: argparse.Namespace,
    out_receipt: Path,
    *,
    seeds: tuple[int, ...],
    train_data: Path | None = None,
) -> dict[str, Any]:
    argv = [
        "--mode",
        mode,
        "--arm",
        arm,
        "--revision",
        args.revision,
        "--seeds",
        ",".join(str(s) for s in seeds),
        "--attn-implementation",
        args.attn_implementation,
        "--reasoning-effort",
        args.reasoning_effort,
        "--batch-size",
        str(args.batch_size),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--out-receipt",
        str(out_receipt),
    ]
    if arm == "trained":
        argv += ["--model", evaluator.DEFAULT_BASE_MODEL, "--adapter", model]
        if args.adapter_revision is not None and not Path(model).is_dir():
            argv += ["--adapter-revision", args.adapter_revision]
    else:
        argv += ["--model", model]
    if args.parquet is not None:
        argv += ["--parquet", str(args.parquet)]
    if train_data is not None:
        argv += ["--train-data", str(train_data)]
    if args.skip_sha_check:
        argv.append("--skip-sha-check")
    if args.dry_run is not None:
        argv += ["--dry-run", args.dry_run]

    status = evaluator.main(argv)
    if status != 0:
        raise RuntimeError(f"evaluation of {model} ({arm}, mode={mode}) failed with status {status}")
    return json.loads(out_receipt.read_text(encoding="utf-8"))


def _print_comparison(label: str, mode: str, cmp_res: dict[str, Any]) -> None:
    paired = cmp_res["paired_trained_minus_bare"]
    deltas = ", ".join(
        f"{k}={paired[k]['delta']:+.4f} [{paired[k]['ci95'][0]:+.4f},{paired[k]['ci95'][1]:+.4f}]"
        for k in SUMMARY_METRICS
    )
    sys.stdout.write(f"[judge_eval] {label} ({mode}): {deltas}\n")


def _run_g1_eval(args: argparse.Namespace, *, trained_model: str, g1_dir: Path) -> int:
    g1_dir.mkdir(parents=True, exist_ok=True)
    bare_out = g1_dir / "bare_g1.json"
    trained_out = g1_dir / "trained_g1.json"
    for arm, model_arg, out_p in (
        ("bare", evaluator.DEFAULT_BASE_MODEL, bare_out),
        ("trained", trained_model, trained_out),
    ):
        g1_argv = [
            "--tasks",
            str(args.g1_tasks),
            "--model",
            model_arg,
            "--revision",
            args.revision,
            "--arm",
            arm,
            "--model-class",
            "image_text_to_text",
            "--attn-implementation",
            args.attn_implementation,
            "--seeds",
            "101",
            "--max-new-tokens",
            str(args.g1_max_new_tokens),
            "--temperature",
            "0.0",
            "--top-p",
            "1.0",
            "--batch-size",
            "32",
            "--reasoning-effort",
            "low",
            "--out-receipt",
            str(out_p),
        ]
        if args.skip_sha_check:
            g1_argv.append("--skip-sha-check")
        if args.dry_run is not None:
            g1_argv += ["--dry-run-mode", "gold" if args.dry_run == "gold" else "wrong"]
        rc = g1_eval.main(g1_argv)
        if rc != 0:
            return rc
    return g1_eval.main(["--compare", str(bare_out), str(trained_out), "--max-drop", "0.02"])


def _format_metrics(metrics: dict[str, Any]) -> str:
    return ", ".join(f"{k}={metrics[k]:.4f}" for k in SUMMARY_METRICS)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="One-command competition eval for Inkling-2-Mini System-1.")
    ap.add_argument("--model", default=None, help="score this model only: base id, adapter dir, or Hub repo id")
    ap.add_argument("--adapter", default=None, help="adapter for trained arm (default: finetune.checkpoint)")
    ap.add_argument("--adapter-revision", default=None, help="40-char commit sha for a Hub adapter repo")
    ap.add_argument("--expected-adapter-config-sha256", default=None, help="expected sha256 for adapter_config.json")
    ap.add_argument(
        "--expected-adapter-weights-sha256", default=None, help="expected sha256 for adapter_model.safetensors"
    )
    ap.add_argument(
        "--expected-checkpoint-fingerprint", default=None, help="expected _checkpoint_fingerprint digest for adapter"
    )
    ap.add_argument("--skip-adapter-sha-check", action="store_true", help="skip manifest adapter digest verification")
    ap.add_argument(
        "--arm",
        choices=("auto", "bare", "prompted_bare", "trained"),
        default="auto",
        help="override arm label when scoring a single --model",
    )
    ap.add_argument("--no-prompted-bare", action="store_true", help="skip prompted_bare baseline in comparison mode")
    ap.add_argument("--seeds", nargs="+", default=["101,102,103"], help="logprob seeds (comma- or space-separated)")
    ap.add_argument(
        "--json-case-seeds", nargs="+", default=list(DEFAULT_JSON_CASE_SEEDS), help="json_case seeds (default 101)"
    )
    ap.add_argument("--modes", default="logprob,json_case", help="comma-separated eval modes (logprob,json_case)")
    ap.add_argument("--parquet", type=Path, default=None, help="pinned LocalLLaMA/typed-decisions test parquet")
    ap.add_argument("--train-data", type=Path, default=None, help="pinned train_fit.parquet for overlap checking")
    ap.add_argument("--expected-train-sha256", default=DEFAULT_TRAIN_FIT_SHA256)
    ap.add_argument(
        "--skip-train-overlap", action="store_true", help="skip train_fit decontamination check (unit fixtures only)"
    )
    ap.add_argument(
        "--run-g1", action="store_true", help="also evaluate Halo general_regression_500 G1 non-regression"
    )
    ap.add_argument("--g1-tasks", type=Path, default=DEFAULT_G1_TASKS, help="pinned general_regression_500.jsonl path")
    ap.add_argument("--g1-max-new-tokens", type=int, default=1024)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--revision", default=evaluator.DEFAULT_BASE_REVISION)
    ap.add_argument(
        "--attn-implementation",
        choices=evaluator.ATTN_IMPLEMENTATIONS,
        default=evaluator.DEFAULT_ATTN_IMPLEMENTATION,
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=evaluator.REASONING_EFFORT_CHOICES,
        default=evaluator.DEFAULT_REASONING_EFFORT,
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--submission", type=Path, default=DEFAULT_SUBMISSION)
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "ft_inkling_sys1_eval")
    ap.add_argument("--out-receipt", type=Path, default=None, help="receipt path when --model and 1 mode are given")
    ap.add_argument("--dry-run", choices=evaluator.DRY_RUN_MODES, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.model is not None and args.run_g1:
        ap.error("--run-g1 requires comparison mode (omit --model)")
    logprob_seeds = evaluator.parse_seeds(args.seeds)
    json_case_seeds = evaluator.parse_seeds(args.json_case_seeds)
    modes = parse_modes(args.modes)
    pins = manifest_adapter_pins(args.submission) if args.submission.is_file() else {}
    pinned_ckpt = pins.get("checkpoint", "")

    with tempfile.TemporaryDirectory(prefix="ft_inkling_judge_") as tmp_name:
        tmp_dir = Path(tmp_name)
        try:
            train_data = resolve_train_data(args, tmp_dir)
        except ModelResolveError as exc:
            sys.stderr.write("[judge_eval] error: " + " ".join(str(exc).splitlines()) + "\n")
            return 2

        if args.model is not None:
            if args.out_receipt is not None and len(modes) != 1:
                ap.error("--out-receipt requires exactly one mode in --modes")
            adapter_rev = args.adapter_revision
            from_manifest = bool(pinned_ckpt and args.model == pinned_ckpt)
            if adapter_rev is None and from_manifest and COMMIT_SHA.fullmatch(pins.get("adapter_revision", "")):
                adapter_rev = pins["adapter_revision"]
            try:
                resolved, arm = resolve_model(args.model, adapter_rev)
                if args.arm != "auto":
                    if arm == "trained" and args.arm != "trained":
                        raise ModelResolveError(
                            f"{args.model} resolved to an adapter, incompatible with --arm {args.arm}"
                        )
                    if arm != "trained" and args.arm == "trained":
                        raise ModelResolveError(f"{args.model} is not a PEFT adapter")
                    arm = args.arm
                _apply_adapter_digest_check(resolved, arm, args, pins, from_manifest=from_manifest)
            except ModelResolveError as exc:
                sys.stderr.write("[judge_eval] error: " + " ".join(str(exc).splitlines()) + "\n")
                return 2
            for mode in modes:
                mode_seeds = _seeds_for_mode(mode, logprob_seeds, json_case_seeds)
                out_path = args.out_receipt or (args.out_dir / f"{arm}_{mode}.json")
                receipt = score_mode(resolved, arm, mode, args, out_path, seeds=mode_seeds, train_data=train_data)
                sys.stdout.write(f"[judge_eval] {arm} ({mode}): {_format_metrics(receipt['metrics'])}\n")
            return 0

        try:
            adapter = args.adapter or manifest_checkpoint(args.submission)
            from_manifest = bool(pinned_ckpt and adapter == pinned_ckpt)
            adapter_rev = args.adapter_revision
            if adapter_rev is None and from_manifest and COMMIT_SHA.fullmatch(pins.get("adapter_revision", "")):
                adapter_rev = pins["adapter_revision"]
            trained_model, trained_arm = resolve_model(adapter, adapter_rev)
            if trained_arm != "trained":
                raise ModelResolveError(f"{adapter} is not an adapter (missing adapter_config.json)")
            _apply_adapter_digest_check(trained_model, trained_arm, args, pins, from_manifest=from_manifest)
        except ModelResolveError as exc:
            sys.stderr.write("[judge_eval] error: " + " ".join(str(exc).splitlines()) + "\n")
            return 2

        args.out_dir.mkdir(parents=True, exist_ok=True)
        for mode in modes:
            mode_seeds = _seeds_for_mode(mode, logprob_seeds, json_case_seeds)
            bare_receipt = score_mode(
                evaluator.DEFAULT_BASE_MODEL,
                "bare",
                mode,
                args,
                args.out_dir / f"bare_{mode}.json",
                seeds=mode_seeds,
                train_data=train_data,
            )
            prompted_receipt: dict[str, Any] | None = None
            if not args.no_prompted_bare:
                prompted_receipt = score_mode(
                    evaluator.DEFAULT_BASE_MODEL,
                    "prompted_bare",
                    mode,
                    args,
                    args.out_dir / f"prompted_bare_{mode}.json",
                    seeds=mode_seeds,
                    train_data=train_data,
                )
            trained_receipt = score_mode(
                trained_model,
                "trained",
                mode,
                args,
                args.out_dir / f"trained_{mode}.json",
                seeds=mode_seeds,
                train_data=train_data,
            )
            cmp_bare = evaluator.compare_receipts(bare_receipt, trained_receipt)
            (args.out_dir / f"compare_vs_bare_{mode}.json").write_text(
                json.dumps(cmp_bare, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            sys.stdout.write(f"[judge_eval] bare ({mode}): {_format_metrics(bare_receipt['metrics'])}\n")
            if prompted_receipt is not None:
                sys.stdout.write(
                    f"[judge_eval] prompted_bare ({mode}): {_format_metrics(prompted_receipt['metrics'])}\n"
                )
            sys.stdout.write(f"[judge_eval] trained ({mode}): {_format_metrics(trained_receipt['metrics'])}\n")
            _print_comparison("delta_vs_bare", mode, cmp_bare)
            if prompted_receipt is not None:
                cmp_prompted = evaluator.compare_receipts(prompted_receipt, trained_receipt)
                (args.out_dir / f"compare_vs_prompted_{mode}.json").write_text(
                    json.dumps(cmp_prompted, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                _print_comparison("delta_vs_prompted", mode, cmp_prompted)
        if args.run_g1:
            return _run_g1_eval(args, trained_model=trained_model, g1_dir=args.out_dir / "g1")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
