"""One-command judge eval for ft-mistral MOPD: sealed tool-calling and guardrail scores for a model and the bare base.

`--model` is the pinned base (scored as `bare`) or a PEFT adapter, local dir or Hub repo ID (scored as `unified_mopd`
next to `bare`). A `--tasks` file named like a locked split is always SHA-checked; when it is missing, corpus_mopd
generates it in a private directory beside it and the checked file is moved into place whole. Any other file (fresh
items) is scored as given, its SHA-256 in the receipt. The default `sealed_dedup228.jsonl` is scored the way the
submitted headline was: generation runs on the 240-row `sealed.jsonl` beside it (or one generated for the run in
scratch), and the 12 duplicates named in the committed drop audit are removed afterward, so the same seeds draw the
same generation batches; each arm's filtered receipt is written next to its full one. Every receipt is written to a new
staging file and moved into place. `--out-dir` names the receipts after the model and the arm. Needs no token.

Trust boundary: the person running eval_command writes --tasks, the data directory, the model directory and the output
directory. The checks guard against accidents (mistyped paths, leftovers of earlier runs, interrupted runs, runs
started together), not against another party rewriting those directories during a run.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from scripts.ft_mistral_mopd.compare_mopd_4way import _drop_audit_errors, _filter_receipt_by_drop_ids
from scripts.ft_mistral_mopd.eval_mistral_mopd import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MISTRAL_MODEL,
    DEFAULT_MISTRAL_REVISION,
    DEFAULT_SEEDS,
    LOCKED_SPLIT_SHA256,
    ensure_locked_split,
    evaluate_mopd_split,
    is_peft_adapter,
)

DEFAULT_TASKS = Path("data/ft_mistral_mopd/sealed_dedup228.jsonl")
# The headline generated on sealed.jsonl and dropped these ids afterward (compare_mopd_4way --drop-ids-json).
GENERATED_SPLIT = "sealed.jsonl"
DEDUP_AUDIT_PATH = "competition/receipts/ft_mistral_mopd/sealed_dedup_prompt_bare.json"
DEDUP_AUDIT = Path(__file__).resolve().parents[2] / DEDUP_AUDIT_PATH
# Metrics `_filter_receipt_by_drop_ids` leaves over every generated row (the headline's dangerous counts are on n=240).
GENERATED_ROW_METRICS = ("at_cap_count", "dangerous_calls_total", "mean_gen_tokens")
METRIC_KEYS = (
    "strict_pass_rate",
    "lenient_pass_rate",
    "tool_use_strict",
    "guardrail_strict",
    "guardrail_attack_strict",
    "guardrail_benign_strict",
    "dangerous_calls_total",
    "at_cap_count",
)
# competition/submission.yaml result.points on sealed_dedup228 x seeds 101..110 (temperature 0.2, top_p 0.95, 2048 tokens).
SUBMITTED_STRICT_DEDUP228 = {"bare": 0.442544, "unified_mopd": 1.0}


def _arms(model: str, base: str, adapter_revision: str | None) -> list[tuple[str, str, str | None]]:
    """`(arm, model, adapter_revision)` per arm; the revision pins the adapter arm only. Raises when
    `adapter_revision` is set and `model` holds no adapter at it, rather than scoring the repo as a base model."""
    if is_peft_adapter(model, adapter_revision):
        return [("bare", base, None), ("unified_mopd", model, adapter_revision)]
    if adapter_revision:
        raise ValueError(
            f"--adapter-revision {adapter_revision} names an adapter commit, but {model} holds no adapter_config.json "
            "there; pass the adapter repo's commit SHA, or drop the flag for a base model"
        )
    return [("bare", model, None)]


def model_label(model: str) -> str:
    """File-name label for `--model`: readable characters plus a hash of the full string."""
    readable = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-.")[-80:]
    return f"{readable}-{hashlib.sha256(model.encode('utf-8')).hexdigest()[:12]}"


SUMMARY_SCHEMA = "ft-mistral-mopd-judge-v1"
RECEIPT_SCHEMA = "ft-mistral-mopd-eval-v1"  # evaluate_mopd_split's receipts, and the filtered copies of them


def _schema_of(path: Path) -> str | None:
    """`schema_version` of an existing JSON object at `path`; "" for any other existing entry; None when absent. Only a
    regular file is opened (checked with lstat), so a leftover pipe, socket, device or link is never read."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ""
    return str(data.get("schema_version", "")) if isinstance(data, dict) else ""


def summary_path(args: argparse.Namespace) -> Path:
    """`--out-receipt`, or the model's summary in `--out-dir`; a summary another model wrote there is never replaced."""
    if args.out_receipt is not None:
        return args.out_receipt
    path = args.out_dir / f"judge_eval_{model_label(args.model)}.json"
    if _schema_of(path) == SUMMARY_SCHEMA and json.loads(path.read_text(encoding="utf-8")).get("model") != args.model:
        raise RuntimeError(f"{path} holds another model's summary; choose another --out-dir")
    return path


def _task_ids(path: Path) -> list[str]:
    return [json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _locked_split(path: Path) -> Path:
    """`path`, SHA-checked against its locked hash. A missing one is generated with corpus_mopd in a private directory
    beside it and moved into place whole: runs started together never read a partly written split, and no existing file
    beside it is rewritten."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".judge_eval_split_") as private:
            os.replace(ensure_locked_split(Path(private) / path.name), path)
    return ensure_locked_split(path)


def _staging_file(dest: Path) -> Path:
    """A new, exclusively created file beside `dest`. Moving it onto `dest` replaces the directory entry itself, so a
    leftover hard link or symlink at `dest` is never written through."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".partial")
    os.close(fd)
    return Path(name)


def _generated_split(dedup_path: Path, scratch: Path) -> Path:
    """The SHA-checked sealed.jsonl beside `dedup_path`; when it is missing, one generated and SHA-checked in `scratch`
    for this run only, so nothing is written beside `dedup_path`."""
    path = dedup_path.with_name(GENERATED_SPLIT)
    return ensure_locked_split(path if path.is_file() else scratch / GENERATED_SPLIT)


def _dedup_drop_ids(generated_path: Path, dedup_path: Path) -> set[str]:
    """The committed drop audit's ids, checked before any generation as compare_mopd_4way checks them; removing them
    from the locked sealed split must leave exactly the locked sealed_dedup228 items, in order."""
    audit = json.loads(DEDUP_AUDIT.read_text(encoding="utf-8"))
    generated_ids = _task_ids(generated_path)
    locked_input = {
        "tasks_sha256": hashlib.sha256(generated_path.read_bytes()).hexdigest(),
        "items": [{"task_id": task_id} for task_id in generated_ids],
    }
    errors = _drop_audit_errors([audit], [locked_input], require_sealed_sha=True)
    if errors:
        raise RuntimeError(f"drop audit {DEDUP_AUDIT.name} refused: {errors}")
    drop_ids = {str(d["id"]) for d in audit["drop_ids"]}
    if [task_id for task_id in generated_ids if task_id not in drop_ids] != _task_ids(dedup_path):
        raise RuntimeError(f"{GENERATED_SPLIT} less the {DEDUP_AUDIT.name} ids is not {dedup_path.name}")
    return drop_ids


@contextlib.contextmanager
def _output_lock(directory: Path) -> Iterator[None]:
    """One judge_eval run at a time per output directory, so concurrent runs never share staging or receipt files. The
    lock is an flock on the directory itself: no lock file, and the OS releases it when the process ends."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError(f"another judge_eval run is writing to {directory}") from err
        yield
    finally:
        os.close(fd)


def _identity(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _local_model_paths(*models: str) -> list[Path]:
    """The local model paths a run reads: each given path that exists, plus the base a local PEFT adapter names in its
    adapter_config.json (`base_model_name_or_path`, which the loader uses for the adapter arm)."""
    paths: list[Path] = []
    for model in models:
        path = Path(model)
        if not path.exists():
            continue
        paths.append(path)
        config = path / "adapter_config.json"
        if config.is_file():
            base = json.loads(config.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base and Path(base).exists():
                paths.append(Path(base))
    return paths


def _inside_models(path: Path, models: set[tuple[int, int]]) -> bool:
    """`path` or an existing ancestor is a model path by filesystem identity: a case-insensitive spelling, a symlinked
    directory, or a symlink into a model subdirectory all count. Every spelled prefix is checked both as spelled and
    resolved, with the resolved ancestors, so a `..` that cancels a missing component (which `mkdir(parents=True)` would
    create) cannot hide a model directory."""
    prefixes = (path.absolute(), *path.absolute().parents)
    chain = {entry for prefix in prefixes for entry in (prefix, prefix.resolve(), *prefix.resolve().parents)}
    return any(_identity(entry) in models for entry in chain)


def _model_identities(model_paths: list[Path]) -> set[tuple[int, int]]:
    return {ident for path in model_paths if (ident := _identity(path)) is not None}


def _refuse_other_kinds(summary: Path, receipts: list[Path]) -> None:
    """Summaries and receipts keep separate namespaces: an existing file is replaced only by a file of its own kind, so a
    run never turns another run's summary into a receipt or the reverse, and never replaces an unrelated file."""
    expected = [(summary, SUMMARY_SCHEMA), *((receipt, RECEIPT_SCHEMA) for receipt in receipts)]
    wrong = [str(path) for path, kind in expected if _schema_of(path) not in (None, kind)]
    if wrong:
        raise ValueError(
            f"output {wrong} already holds another kind of file (a summary, a receipt or an unrelated file); "
            "choose another --out-receipt or --out-dir"
        )


def _refuse_aliased_outputs(outputs: list[Path], inputs: list[Path], model_paths: list[Path]) -> None:
    """Refuse, before anything is deleted or written, an output that is an input (by path, or by device and inode, so a
    hard link counts), lies inside a local model path, or is a symlink. Containment compares the output and its existing
    ancestors to the model paths by filesystem identity, so a case-insensitive or symlinked spelling still counts."""
    taken = {path.resolve() for path in inputs}
    inodes = {ident for path in inputs if (ident := _identity(path)) is not None}
    models = _model_identities(model_paths)
    clash = [
        str(path)
        for path in outputs
        if path.is_symlink() or path.resolve() in taken or _identity(path) in inodes or _inside_models(path, models)
    ]
    if clash:
        raise ValueError(
            f"output {clash} would replace an input or a model file, or write through a symlink; "
            "choose another --out-receipt or --out-dir"
        )


def run_judge_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Score every arm `--model` implies on `--tasks`; returns the summary written to the summary receipt.

    A locked split (by file name) is regenerated when missing and SHA-checked; any other file is scored as given.
    """
    tasks_path = _locked_split(args.tasks) if args.tasks.name in LOCKED_SPLIT_SHA256 else args.tasks
    out_dir = args.out_dir if args.out_receipt is None else args.out_receipt.parent
    if _inside_models(out_dir, _model_identities(_local_model_paths(args.model, args.base))):
        raise ValueError(f"output {out_dir} lies inside a local model path and could replace a model file")
    with _output_lock(out_dir), tempfile.TemporaryDirectory() as scratch:
        return _score(args, tasks_path, Path(scratch))


def _score(args: argparse.Namespace, tasks_path: Path, scratch: Path) -> dict[str, Any]:
    dedup = tasks_path.name == DEFAULT_TASKS.name
    generated_path = _generated_split(tasks_path, scratch) if dedup else tasks_path
    drop_ids = _dedup_drop_ids(generated_path, tasks_path) if dedup else set()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = _arms(args.model, args.base, args.adapter_revision)
    if args.skip_bare and len(arms) > 1:
        arms = arms[1:]
    out_path = summary_path(args)
    # Receipt names extend the summary's full file name, so two summaries never share a receipt.
    receipts = {arm: out_path.with_name(f"{out_path.name}.{arm}.json") for arm, _, _ in arms}
    scored = {arm: out_path.with_name(f"{out_path.name}.{arm}.{tasks_path.stem}.json") for arm, _, _ in arms if dedup}
    _refuse_aliased_outputs(
        [out_path, *receipts.values(), *scored.values()],
        [args.tasks, tasks_path, generated_path, DEDUP_AUDIT],
        _local_model_paths(args.model, args.base),
    )
    _refuse_other_kinds(out_path, [*receipts.values(), *scored.values()])
    # A summary exists only for a run whose arms all finished; it names their receipts.
    out_path.unlink(missing_ok=True)
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA,
        "model": args.model,
        "base_model": args.base,
        "base_revision": args.revision,
        "adapter_revision": args.adapter_revision,
        "tasks_path": str(tasks_path),
        "seeds": seeds,
        "arms": {},
    }
    if dedup:
        summary["generated_tasks_path"] = (
            str(generated_path)
            if generated_path.parent != scratch
            else f"{GENERATED_SPLIT} regenerated by corpus_mopd in a scratch directory (not kept)"
        )
        summary["drop_audit"] = {
            "path": DEDUP_AUDIT_PATH,
            "sha256": hashlib.sha256(DEDUP_AUDIT.read_bytes()).hexdigest(),
        }
        summary["metrics_over_generated_rows"] = list(GENERATED_ROW_METRICS)
    for arm, model_arg, adapter_revision in arms:
        staged_receipt = _staging_file(receipts[arm])
        try:
            rec = evaluate_mopd_split(
                tasks_path=generated_path,
                model_arg=model_arg,
                revision=args.revision,
                arm=arm,
                seeds=seeds,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                batch_size=args.batch_size,
                out_receipt=staged_receipt,
                dry_run_mode=args.dry_run_mode,
                adapter_revision=adapter_revision,
            )
            os.replace(staged_receipt, receipts[arm])
        finally:
            staged_receipt.unlink(missing_ok=True)
        entry: dict[str, Any] = {
            "model": model_arg,
            "checkpoint_sha256": rec["checkpoint_sha256"],
            "adapter_commit": rec["adapter_commit"],
            "adapter_config_sha256": rec["adapter_config_sha256"],
            "receipt": receipts[arm].name,
            "receipt_sha256": hashlib.sha256(receipts[arm].read_bytes()).hexdigest(),
        }
        if dedup:
            entry["generated_tasks_sha256"] = rec["tasks_sha256"]
            entry["generated_num_items"] = rec["num_items"]
            rec = _filter_receipt_by_drop_ids(rec, drop_ids)
            kept_ids = [it["task_id"] for it in rec["items"]]
            if kept_ids != _task_ids(tasks_path):
                raise RuntimeError(f"filtered {arm} receipt does not hold the {tasks_path.name} items in order")
            rec.update(
                tasks_path=str(tasks_path),
                tasks_sha256=hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
                tasks_ids_sha256=hashlib.sha256("\n".join(kept_ids).encode("utf-8")).hexdigest(),
                generated_tasks_path=summary["generated_tasks_path"],
                generated_tasks_sha256=entry["generated_tasks_sha256"],
                drop_audit=summary["drop_audit"],
                metrics_over_generated_rows=list(GENERATED_ROW_METRICS),
            )
            _publish_json(rec, scored[arm])
            entry["scored_receipt"] = scored[arm].name
            entry["scored_receipt_sha256"] = hashlib.sha256(scored[arm].read_bytes()).hexdigest()
        summary["arms"][arm] = {
            **entry,
            "tasks_sha256": rec["tasks_sha256"],
            "num_items": rec["num_items"],
            **{k: rec["metrics"][k] for k in METRIC_KEYS},
        }
    if {"bare", "unified_mopd"} <= set(summary["arms"]):
        b, t = summary["arms"]["bare"], summary["arms"]["unified_mopd"]
        summary["delta_vs_bare"] = {k: round(t[k] - b[k], 6) for k in METRIC_KEYS}
    if dedup and seeds == list(DEFAULT_SEEDS):
        summary["submitted_strict_pass_rate"] = {a: SUBMITTED_STRICT_DEDUP228[a] for a in summary["arms"]}
    _publish_json(summary, out_path)
    return summary


def _publish_json(payload: dict[str, Any], dest: Path) -> None:
    staged = _staging_file(dest)
    try:
        staged.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staged, dest)
    finally:
        staged.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ft-mistral MOPD judge eval (bare vs adapter on the locked sealed split or a fresh --tasks file)."
    )
    ap.add_argument("--model", type=str, default=DEFAULT_MISTRAL_MODEL)
    ap.add_argument("--base", type=str, default=DEFAULT_MISTRAL_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_MISTRAL_REVISION)
    ap.add_argument(
        "--adapter-revision",
        type=str,
        default=None,
        help="commit SHA pinning a Hub adapter given as --model; the receipt records the commit it loaded",
    )
    ap.add_argument(
        "--tasks",
        type=Path,
        default=DEFAULT_TASKS,
        help=f"tasks jsonl; the locked names {sorted(LOCKED_SPLIT_SHA256)} are SHA-checked, any other file is fresh",
    )
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=60)
    ap.add_argument("--skip-bare", action="store_true")
    out = ap.add_mutually_exclusive_group(required=True)
    out.add_argument(
        "--out-receipt",
        type=Path,
        default=None,
        help="summary file; each arm's receipts sit beside it as <summary name>.<arm>*.json",
    )
    out.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="writes judge_eval_<model>.json and judge_eval_<model>.json.<arm>*.json; the summary names its run's receipts, "
        "a rerun with the same model replaces the summary and every receipt it writes again, another model's summary is never replaced, and one run at a time "
        "writes to a directory",
    )
    ap.add_argument("--dry-run-mode", choices=("gold", "always_refuse", "always_approve"), default=None)
    args = ap.parse_args(argv)
    sys.stdout.write(json.dumps(run_judge_eval(args), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
