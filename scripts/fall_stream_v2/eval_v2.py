"""Cold out-of-repo evaluator for ft-gemma v2 (reuses fall_stream scorer & rule engine)."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import os
import sys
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

from scripts.fall_stream_v2.pose_sparse import run_sparse_pose  # noqa: E402

DEFAULT_MODEL_ID = "google/gemma-4-E2B"
DEFAULT_REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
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
    by_act: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    meta = {c["clip_id"]: c for c in clips}
    for cid, outcome in per_clip.items():
        act = int(meta[cid].get("activity", 0))
        by_act[act].append((meta[cid], outcome))

    out: dict[str, dict[str, Any]] = {}
    for act in sorted(by_act):
        items = by_act[act]
        n = len(items)
        is_fall = any(bool(o["is_fall"]) for _, o in items)
        caught = sum(float(o["caught"]) for _, o in items)
        fa = sum(float(o["fa_clip"]) for _, o in items)
        out[f"activity_{act:02d}"] = {
            "clips": n,
            "type": "fall" if is_fall else "adl",
            "caught": round(caught, 4) if is_fall else 0.0,
            "recall": round(caught / n, 4) if is_fall else None,
            "fa_clips": round(fa, 4) if not is_fall else 0.0,
            "fa_rate": round(fa / n, 4) if not is_fall else None,
        }
    return out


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
    ap.add_argument(
        "--data", type=Path, required=True, help="Dataset dir with clips.jsonl & windows_W2_F4_dense_<split>.jsonl"
    )
    ap.add_argument("--split", choices=("dev", "sealed"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=str, default="", help="Adapter dir or Hub repo_id; empty = bare Gemma-4-E2B")
    ap.add_argument("--adapter-revision", type=str, default=None)
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument(
        "--rule-json", type=Path, default=None, help="Frozen rule.json to apply (required on sealed unless --tune)"
    )
    ap.add_argument("--tune", action="store_true", help="Tune rule threshold & k-of-n on split (DEV only!)")
    ap.add_argument("--pose-dir", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument(
        "--margins-path", type=Path, default=None, help="Optional existing margins jsonl to skip GPU scoring"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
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

    score_stream = importlib.import_module("score_stream")
    tune_rule = importlib.import_module("tune_rule")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = args.data.resolve()
    windows_path = data / f"windows_W2_F4_dense_{args.split}.jsonl"
    clips_all = [
        json.loads(ln) for ln in (data / "clips.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    clips_split = [c for c in clips_all if c["split"] == args.split]
    clips_split_path = out / f"clips_{args.split}.jsonl"
    clips_split_path.write_text("".join(json.dumps(c) + "\n" for c in clips_split), encoding="utf-8")

    adapter_arg = args.adapter.strip()
    if adapter_arg and not Path(adapter_arg).is_dir():
        hf_hub = importlib.import_module("huggingface_hub")
        if not args.adapter_revision:
            raise SystemExit("STOP: Hub adapter requires --adapter-revision")
        adapter_arg = hf_hub.snapshot_download(repo_id=adapter_arg, revision=args.adapter_revision, token=False)

    arm = args.arm or (f"trained_s{args.seed}" if adapter_arg else f"base_s{args.seed}")
    timing: dict[str, float] = {}
    t_total0 = time.perf_counter()

    pose_dir = args.pose_dir
    if pose_dir is None:
        pose_dir = data / "pose"
    if not (pose_dir.is_dir() and all((pose_dir / f"{c['clip_id']}.json").is_file() for c in clips_split)):
        pose_dir = out / "pose"
        t0 = time.perf_counter()
        run_sparse_pose(
            data / "frames",
            [windows_path],
            pose_dir,
            splits={args.split},
            cand="vitpose-b-rot",
            device=args.device,
        )
        timing["pose"] = round(time.perf_counter() - t0, 2)

    margins_file = args.margins_path
    if margins_file is None:
        md = args.model_dir or _prepare_budget_model_dir(out / "work", budget=args.budget)
        t0 = time.perf_counter()
        scorer = score_stream.HFScorer(
            str(md),
            DEFAULT_REVISION,
            adapter_arg or None,
            "p0",
            args.budget,
            "mmss_rel",
            data,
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

    series, labels = tune_rule.load_margins([margins_file])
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
        "windows_sha256": _sha256_file(windows_path),
        "clips_sha256": _sha256_file(clips_split_path),
        "margins_file": str(margins_file),
        "margins_sha256": _sha256_file(margins_file),
        "adapter": args.adapter or None,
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
