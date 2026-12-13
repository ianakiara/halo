"""Sparse pose extractor reusing David's pinned RT-DETR + ViTPose models on referenced frames only."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FALL_LIB = HERE.parent / "fall_stream" / "lib"
FPS = 8.0


def collect_needed_indices(window_files: list[Path], splits: set[str] | None) -> dict[str, list[int]]:
    """Collect sorted unique 8fps frame indices per clip_id across the given window files."""
    by_clip: dict[str, set[int]] = collections.defaultdict(set)
    for wf in window_files:
        for line in wf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if splits and row["split"] not in splits:
                continue
            for k in row["frame_idx"]:
                by_clip[row["clip_id"]].add(int(k))
    return {cid: sorted(ks) for cid, ks in sorted(by_clip.items())}


def run_sparse_pose(
    frames_root: Path,
    window_files: list[Path],
    pose_dir: Path,
    *,
    cand: str = "vitpose-b-rot",
    device: str = "cuda",
    splits: set[str] | None = None,
) -> dict[str, object]:
    """Run David's pose_run.VitPose strictly on referenced frame indices and write POSE_DIR/<clip_id>.json."""
    if str(FALL_LIB) not in sys.path:
        sys.path.insert(0, str(FALL_LIB))
    pose_run = importlib.import_module("pose_run")
    pil = importlib.import_module("PIL.Image")

    needed = collect_needed_indices(window_files, splits)
    model = pose_run.VitPose(cand, device)
    sha = hashlib.sha256((FALL_LIB / "pose_run.py").read_bytes()).hexdigest()
    pose_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    done_frames = 0
    skipped = 0
    for cid, ks in needed.items():
        dst = pose_dir / f"{cid}.json"
        if dst.is_file():
            existing = {e["k"] for e in json.loads(dst.read_text(encoding="utf-8"))["frames"]}
            if all(k in existing for k in ks):
                skipped += 1
                continue
        entries = []
        for k in ks:
            img_path = frames_root / cid / f"{k:06d}.jpg"
            with pil.open(img_path) as im:
                people, _, _ = model(im.convert("RGB"))
            entries.append({"k": k, "t": k / FPS, "people": people})
            done_frames += 1
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"cand": cand, "pose_run_sha256": sha, "fps": FPS, "frames": entries}),
            encoding="utf-8",
        )
        tmp.replace(dst)

    summary = {
        "stage": "pose_sparse",
        "cand": cand,
        "clips_processed": len(needed) - skipped,
        "clips_skipped": skipped,
        "frames_processed": done_frames,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(summary), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--windows", type=Path, nargs="+", required=True)
    ap.add_argument("--pose-dir", type=Path, required=True)
    ap.add_argument("--splits", type=str, default=None)
    ap.add_argument("--cand", default="vitpose-b-rot")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    splits = {s.strip() for s in args.splits.split(",") if s.strip()} if args.splits else None
    run_sparse_pose(
        args.frames,
        args.windows,
        args.pose_dir,
        cand=args.cand,
        device=args.device,
        splits=splits,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
