"""Cold out-of-repo evaluator for ft-gemma v2 (reuses fall_stream scorer & rule engine)."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
FALL_ROOT = HERE.parent / "fall_stream"
FALL_CFG = FALL_ROOT / "configs"
FALL_LIB = FALL_ROOT / "lib"

for p in (str(REPO_ROOT), str(FALL_LIB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.fall_stream.lib import pin  # noqa: E402
from scripts.fall_stream_v2 import build_upfall_dataset as bud  # noqa: E402

DEFAULT_MODEL_ID = "google/gemma-4-E2B"
DEFAULT_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
EVAL_DATASET = "Anivashisht/halo-upfall-stream-v2-eval"
EVAL_DATASET_REVISION = "d1b63523e5c850815cabe85732f48cca76e566f3"
ADAPTER_REPO = "Anivashisht/halo-gemma-4-e2b-upfall-v2-lora"
ADAPTER_REVISION = "7673ab02339ad14691576649ce05daedca9b6dc4"
DATA_MANIFEST = REPO_ROOT / "competition" / "receipts_v2" / "manifest.json"
POSE_CANDIDATE = "vitpose-b-rot"
NATIVE_ZERO_RULE = {
    "stride": 0.25,
    "k": 1,
    "n": 1,
    "thr": 0.0,
    "clear_s": 10.0,
    "tol_s": 2.0,
    "startup": "full",
    "strong": None,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_eval_data(source: str, revision: str | None, out: Path) -> tuple[Path, str | None]:
    data = Path(source)
    if data.is_dir():
        if revision is not None:
            raise ValueError("--eval-data-revision applies to a Hub dataset only")
        return data.resolve(), None
    if source != EVAL_DATASET or revision not in (None, EVAL_DATASET_REVISION):
        raise ValueError(f"use {EVAL_DATASET}@{EVAL_DATASET_REVISION} or a local copy of its evaluation files")
    hf_hub = importlib.import_module("huggingface_hub")
    snapshot = Path(
        hf_hub.snapshot_download(
            repo_id=source,
            repo_type="dataset",
            revision=EVAL_DATASET_REVISION,
            cache_dir=out / "hf_eval_data",
            token=False,
        )
    )
    if snapshot.name != EVAL_DATASET_REVISION:
        raise RuntimeError(f"Hub evaluation snapshot does not match revision {EVAL_DATASET_REVISION}")
    return snapshot, EVAL_DATASET_REVISION


def _pose_cache_matches(pose_dir: Path, inputs: dict[str, Any], clip_ids: set[str]) -> bool:
    try:
        record = json.loads((pose_dir / "provenance.json").read_text(encoding="utf-8"))
        files = record["files_sha256"]
        return (
            record["inputs"] == inputs
            and files.keys() == clip_ids
            and all(_sha256_file(pose_dir / f"{cid}.json") == digest for cid, digest in files.items())
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _prepare_pose(
    cached: Path,
    out: Path,
    data: Path,
    windows_path: Path,
    clip_ids: set[str],
    split: str,
    device: str,
    metadata_sha256: dict[str, str],
) -> tuple[Path, dict[str, Any]]:
    sparse_script = HERE / "pose_sparse.py"
    inputs = {
        "models": {repo: {"revision": rev, "weights_sha256": digest} for repo, (rev, digest) in pin.PINS.items()},
        "candidate": POSE_CANDIDATE,
        "device": device,
        "split": split,
        "pose_run_sha256": _sha256_file(FALL_LIB / "pose_run.py"),
        "pose_sparse_sha256": _sha256_file(sparse_script),
        "windows_sha256": metadata_sha256[windows_path.name],
        "frame_checksums_sha256": metadata_sha256["SHA256SUMS"],
    }
    if _pose_cache_matches(cached, inputs, clip_ids):
        pose_dir = cached
    else:
        pose_dir = Path(tempfile.mkdtemp(prefix="pose_", dir=out))
        with tempfile.TemporaryDirectory(prefix="pose_hf_", dir=out) as cache:
            subprocess.run(
                [sys.executable, "-I", "-B", str(FALL_LIB / "pin.py"), cache, str(out / "pose_pin.json")],
                env={**os.environ, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"},
                check=True,
            )
            hub = str(Path(cache) / "hub")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(sparse_script),
                    "--frames",
                    str(data / "frames"),
                    "--windows",
                    str(windows_path),
                    "--pose-dir",
                    str(pose_dir),
                    "--splits",
                    split,
                    "--cand",
                    POSE_CANDIDATE,
                    "--device",
                    device,
                ],
                env={
                    **os.environ,
                    "HF_HOME": cache,
                    "HF_HUB_CACHE": hub,
                    "HUGGINGFACE_HUB_CACHE": hub,
                    "TORCH_HOME": str(Path(cache) / "torch"),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
                check=True,
            )
        record = {
            "inputs": inputs,
            "files_sha256": {cid: _sha256_file(pose_dir / f"{cid}.json") for cid in sorted(clip_ids)},
        }
        (pose_dir / "provenance.json").write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return pose_dir, {**inputs, "provenance_sha256": _sha256_file(pose_dir / "provenance.json")}


def _prepare_budget_model_dir(work: Path, budget: int = 70) -> Path:
    pick = json.loads((FALL_CFG / "pick_stext_s42_timing.json").read_text(encoding="utf-8"))
    md = work / f"model_b{budget}"
    if (md / "processor_config.json").is_file() and (md / "chat_template.jinja").is_file():
        return md
    hf_hub = importlib.import_module("huggingface_hub")
    gi = importlib.import_module("gemma_input")
    snap = Path(
        hf_hub.snapshot_download(
            pick["model_id"],
            revision=pick["revision"],
            allow_patterns=["*.json", "*.safetensors"],
            token=False,
        )
    )
    tmpl = work / "model_tmpl"
    tmpl.mkdir(parents=True, exist_ok=True)
    for f_ in sorted(snap.iterdir()):
        dst = tmpl / f_.name
        if not dst.exists():
            os.symlink(f_.resolve(), dst)
    (tmpl / "chat_template.jinja").write_bytes((FALL_CFG / pick["chat_template"]).read_bytes())
    gi.make_budget_dir(tmpl, md, budget)
    got = {k: _sha256_file(md / k) for k in pick["model_dir_sha256"]}
    if got != pick["model_dir_sha256"]:
        raise RuntimeError(f"model_dir_sha256 mismatch: {got}")
    return md


def activity_breakdown(
    per_clip: dict[str, dict[str, Any]],
    clips: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute UP-Fall per-activity caught / false-alarm rates from tune_rule per_clip outcomes."""
    by_act: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    meta = {c["clip_id"]: c for c in clips}
    for cid, outcome in per_clip.items():
        act = int(meta[cid].get("activity", 0))
        by_act[act].append(outcome)

    out: dict[str, dict[str, Any]] = {}
    for act, items in sorted(by_act.items()):
        falls = [float(o["caught"]) for o in items if o["is_fall"]]
        nofalls = [float(o["fa_clip"]) for o in items if not o["is_fall"]]
        caught = sum(falls, 0.0)
        fa = sum(nofalls, 0.0)
        activity_type = "fall" if falls else "adl"
        if falls and nofalls:
            activity_type = "mixed"
        out[f"activity_{act:02d}"] = {
            "clips": len(items),
            "type": activity_type,
            "fall_clips": len(falls),
            "caught": round(caught, 4),
            "recall": round(caught / len(falls), 4) if falls else None,
            "nofall_clips": len(nofalls),
            "fa_clips": round(fa, 4),
            "fa_rate": round(fa / len(nofalls), 4) if nofalls else None,
        }
    return out


def _load_scoring_inputs(
    clips_path: Path, windows_path: Path, split: str
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, float, str]]]:
    """Read clips and dense looks, checking subject partition and complete clip coverage."""
    clips_by_id = {}
    for line in clips_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        clip = json.loads(line)
        clip_id, subject = clip["clip_id"], clip["subject"]
        if clip_id in clips_by_id:
            raise ValueError(f"duplicate clip ID {clip_id!r}")
        if type(subject) is not int or clip["split"] != bud.subject_to_split(subject):
            raise ValueError(f"clip {clip_id!r} has invalid subject/split metadata")
        clips_by_id[clip_id] = clip

    split_clips = [clip for clip in clips_by_id.values() if clip["split"] == split]
    expected_looks = {}
    covered_clips = set()
    for line in windows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        look_id, clip_id = row["id"], row["clip_id"]
        clip = clips_by_id.get(clip_id)
        if (
            clip is None
            or row["split"] != split
            or clip["split"] != split
            or type(row["subject"]) is not int
            or row["subject"] != clip["subject"]
        ):
            raise ValueError(f"look {look_id!r} does not match {split} clip/subject metadata for {clip_id!r}")
        if not isinstance(look_id, str) or not look_id or look_id in expected_looks:
            raise ValueError(f"invalid or duplicate look ID {look_id!r}")
        t0, t1, label = row["t0"], row["t1"], row["label"]
        if (
            type(t0) not in (int, float)
            or not math.isfinite(t0)
            or t0 < 0
            or type(t1) not in (int, float)
            or not math.isfinite(t1)
            or t1 != round(t0 + bud.LOOK_SEC, 4)
            or label not in ("fall", "not_fall")
        ):
            raise ValueError(f"look {look_id!r} has an invalid timestamp or label")
        indices = bud.require_window_frame_indices(row, clip["n_frames"])
        if row["frame_times"] != [round(index / bud.BASE_FPS, 4) for index in indices]:
            raise ValueError(f"look {look_id!r} frame times do not match its frame indices")
        expected_looks[look_id] = (clip_id, t1, label)
        covered_clips.add(clip_id)

    missing = {clip["clip_id"] for clip in split_clips} - covered_clips
    if not expected_looks or missing:
        raise ValueError(f"{split} looks lack clip coverage, missing {len(missing)} clips: {sorted(missing)[:3]}")
    return split_clips, expected_looks


def _load_covered_margins(
    tune_rule_mod: Any, margins_file: Path, expected_looks: dict[str, tuple[str, float, str]]
) -> tuple[Any, Any]:
    """Load margins only if every look matches the expected clip, timestamp and label."""
    remaining = expected_looks.copy()

    def require_look_label(clip_id: str, look_id: str, *, t1: float, base_label: str) -> str:
        if look_id not in remaining:
            raise ValueError(f"unexpected or duplicate margin look ID {look_id!r}")
        if (clip_id, t1, base_label) != remaining.pop(look_id):
            raise ValueError(f"margin look {look_id!r} has a mismatched clip ID, timestamp or label")
        return base_label

    series, labels = tune_rule_mod.load_margins([margins_file], relabel=require_look_label)
    if remaining:
        raise ValueError(f"margins are missing {len(remaining)} look IDs: {list(remaining)[:3]}")
    return series, labels


def _evaluate_rule(
    tune_rule_mod: Any,
    rule_dict: dict[str, Any],
    series: Any,
    labels: Any,
    clips_map: dict[str, dict[str, Any]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rule_obj = tune_rule_mod.Rule(
        stride=float(rule_dict["stride"]),
        k=int(rule_dict["k"]),
        n=int(rule_dict["n"]),
        thr=float(rule_dict["thr"]),
        clear_s=float(rule_dict.get("clear_s", 10.0)),
        tol_s=float(rule_dict.get("tol_s", 2.0)),
        startup=str(rule_dict.get("startup", "full")),
        strong=rule_dict.get("strong"),
    )
    step = tune_rule_mod.dense_step(series)
    prep = tune_rule_mod.prepare(series, step, rule_obj.stride, "mean")
    outcomes = tune_rule_mod.outcomes_for(rule_obj, prep, clips_map)
    metrics = tune_rule_mod.summarize(outcomes)
    metrics["auroc"] = tune_rule_mod.auroc(series, labels)
    ci95 = tune_rule_mod.bootstrap(outcomes, series, labels, n_boot=n_boot, seed=seed)
    return {"rule": rule_dict, "metrics": metrics, "ci95": ci95, "per_clip": outcomes}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="Pinned Hub evaluation dataset or local copy")
    ap.add_argument("--eval-data-revision", default=None, help="Explicit Hub evaluation dataset commit")
    ap.add_argument("--split", choices=("dev", "sealed"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=str, default="", help="Adapter dir or Hub repo_id; empty = bare Gemma-4-E2B")
    ap.add_argument("--adapter-revision", type=str, default=None)
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument("--rule-json", type=Path, default=None, help="Frozen rule.json to apply when scoring")
    ap.add_argument("--tune", action="store_true", help="Tune rule threshold & k-of-n on split (DEV only!)")
    ap.add_argument("--pose-dir", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument(
        "--margins-path", type=Path, default=None, help="Optional existing margins jsonl to skip GPU scoring"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12, help="Workers for fetching missing frames")
    ap.add_argument("--budget", type=int, default=70)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--allow-sealed", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split == "sealed":
        if args.tune:
            raise SystemExit("STOP: --tune is forbidden on sealed")
        if not args.allow_sealed:
            raise SystemExit("STOP: --allow-sealed required for sealed split")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, eval_revision = _load_eval_data(args.data, args.eval_data_revision, out)
    dataset_manifest = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    metadata_sha256 = bud.verify_split_metadata(data, args.split, dataset_manifest["sha256"])
    windows_path = data / bud.split_window_name(args.split)
    clips_split, expected_looks = _load_scoring_inputs(data / "clips.jsonl", windows_path, args.split)
    clips_split_path = out / f"clips_{args.split}.jsonl"
    clips_bytes = "".join(json.dumps(c) + "\n" for c in clips_split).encode("utf-8")
    clips_sha256 = hashlib.sha256(clips_bytes).hexdigest()
    if clips_sha256 != dataset_manifest["sha256"][clips_split_path.name]:
        raise RuntimeError(f"sha256 mismatch for derived {clips_split_path.name}")
    clips_split_path.write_bytes(clips_bytes)
    score_stream = importlib.import_module("score_stream")
    tune_rule = importlib.import_module("tune_rule")

    adapter_arg = args.adapter.strip()
    adapter_revision = None
    if adapter_arg and not Path(adapter_arg).is_dir():
        adapter_revision = args.adapter_revision or (ADAPTER_REVISION if adapter_arg == ADAPTER_REPO else None)
        if not adapter_revision or not re.fullmatch(r"[0-9a-f]{40}", adapter_revision):
            raise SystemExit("STOP: Hub adapter requires a 40-character --adapter-revision commit pin")
        hf_hub = importlib.import_module("huggingface_hub")
        adapter_arg = hf_hub.snapshot_download(repo_id=adapter_arg, revision=adapter_revision, token=False)

    arm = args.arm or (f"trained_s{args.seed}" if adapter_arg else f"base_s{args.seed}")
    timing: dict[str, float] = {}
    t_total0 = time.perf_counter()

    pose_provenance = None
    margins_file = args.margins_path
    if margins_file is None:
        frames = bud.ensure_split_frames(
            data,
            args.split,
            out / "eval_data",
            workers=args.workers,
            reuse_complete_source=True,
            metadata_sha256=metadata_sha256,
        )
        t0 = time.perf_counter()
        pose_dir, pose_provenance = _prepare_pose(
            args.pose_dir or data / "pose",
            out,
            Path(frames["out_dir"]),
            windows_path,
            {c["clip_id"] for c in clips_split},
            args.split,
            args.device,
            metadata_sha256,
        )
        timing["pose"] = round(time.perf_counter() - t0, 2)
        md = args.model_dir or _prepare_budget_model_dir(out / "work", budget=args.budget)
        t0 = time.perf_counter()
        scorer = score_stream.HFScorer(
            str(md),
            DEFAULT_REVISION,
            adapter_arg or None,
            "p0",
            args.budget,
            "mmss_rel",
            Path(frames["out_dir"]),
            device=args.device,
            pose_dir=str(pose_dir),
            logit_precision="fp32",
        )
        score_rec = score_stream.score_file(
            scorer,
            windows_path,
            out / "margins",
            arm,
            batch_size=args.batch_size,
            overwrite=True,
            allow_sealed=args.allow_sealed,
        )
        timing["score"] = round(time.perf_counter() - t0, 2)
        margins_file = out / "margins" / score_rec["margins"]

    series, labels = _load_covered_margins(tune_rule, margins_file, expected_looks)
    clips_map = tune_rule.load_clips(clips_split_path, owner=None)

    t0 = time.perf_counter()
    if args.tune:
        step = tune_rule.dense_step(series)
        strides, _ = tune_rule.usable_strides(step, tune_rule.STRIDES)
        candidates = []
        for s in strides:
            prep = tune_rule.prepare(series, step, s, "mean")
            for k, n in tune_rule.KOFN:
                scored_shape = []
                for thr in tune_rule.threshold_grid(series, tune_rule.STRONG_STEP):
                    r = tune_rule.Rule(stride=s, k=k, n=n, thr=thr)
                    outc = tune_rule.outcomes_for(r, prep, clips_map)
                    m = tune_rule.summarize(outc)
                    scored_shape.append((thr, tune_rule.sort_key(m)))
                best_key = min(k_ for _, k_ in scored_shape)
                mid_thr, _ = tune_rule.plateau_thr(scored_shape)
                candidates.append(
                    (
                        best_key,
                        {
                            "stride": s,
                            "k": k,
                            "n": n,
                            "thr": mid_thr,
                            "clear_s": 10.0,
                            "tol_s": 2.0,
                            "startup": "full",
                            "strong": None,
                        },
                    )
                )
        best_rule = min(candidates, key=lambda x: x[0])[1]
        (out / "tuned_rule.json").write_text(json.dumps(best_rule, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        if args.rule_json is None or not args.rule_json.is_file():
            raise SystemExit("STOP: --rule-json required unless --tune is set")
        best_rule = json.loads(args.rule_json.read_text(encoding="utf-8"))

    res = _evaluate_rule(tune_rule, best_rule, series, labels, clips_map, n_boot=args.bootstrap, seed=0)
    native_res = _evaluate_rule(
        tune_rule, dict(NATIVE_ZERO_RULE), series, labels, clips_map, n_boot=args.bootstrap, seed=0
    )
    timing["rule"] = round(time.perf_counter() - t0, 2)
    timing["total"] = round(time.perf_counter() - t_total0, 2)

    video_min = sum(float(c["duration"]) for c in clips_split) / 60.0
    report = {
        "arm": arm,
        "split": args.split,
        "seed": args.seed,
        "clips": len(clips_split),
        "video_minutes": round(video_min, 2),
        "looks": sum(len(v) for v in series.values()),
        "rule": res["rule"],
        "metrics": res["metrics"],
        "ci95": res["ci95"],
        "by_activity": activity_breakdown(res["per_clip"], clips_split),
        "native_zero": {
            "rule": native_res["rule"],
            "metrics": native_res["metrics"],
            "ci95": native_res["ci95"],
            "by_activity": activity_breakdown(native_res["per_clip"], clips_split),
        },
        "timing_s": timing,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "alerts.jsonl").write_text(
        "".join(
            json.dumps({"clip_id": cid, **o}, sort_keys=True) + "\n" for cid, o in sorted(res["per_clip"].items())
        ),
        encoding="utf-8",
    )
    receipt = {
        "split": args.split,
        "seed": args.seed,
        "windows_sha256": metadata_sha256[windows_path.name],
        "clips_sha256": clips_sha256,
        "dataset_sha256": metadata_sha256,
        "eval_dataset_revision": eval_revision,
        "dataset_sources": dataset_manifest["sources"],
        "pose": pose_provenance,
        "margins_file": str(margins_file),
        "margins_sha256": _sha256_file(margins_file),
        "adapter": args.adapter or None,
        "adapter_revision": adapter_revision,
        "adapter_sha256": score_stream.adapter_sha(adapter_arg or None),
        "model_id": DEFAULT_MODEL_ID,
        "revision": DEFAULT_REVISION,
        "timing_s": timing,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
