"""Pose over the eval's 8 fps frame store: POSE_DIR/<clip_id>.json, the format of the dev seeds' pose cache.

The loop is skeleton/tools/pose_cache.py run_pose (845b5e21) unchanged, without its lab guard that refuses sealed rows
("same pose code" = pose_run cbfc6238 + pose_text 2154561c + the pinned weights; the guard stays out of
the shipped eval). Both now ship ruff-formatted for Halo's lint gate (pose_text AST-identical; pose_run adds only
zip(strict=False), with-blocks for its files and noqa on its lazy imports), so the pose output is unchanged and each
pose file stamps the new pose_run sha256. Output: {"cand", "pose_run_sha256", "fps": 8.0, "frames": [{"k", "t", "people"}]}, one entry per
store frame. Resume-safe: a clip whose output is complete is skipped.
Usage: python -I eval_pose.py FRAMES CLIPS_JSONL POSE_DIR [--cand vitpose-b-rot] [--device cuda]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FPS = 8.0


def run_pose(a: argparse.Namespace) -> None:
    import pose_run  # noqa: PLC0415, I001 (pose_cache.py order; first- or third-party depends on the lint root)
    from PIL import Image  # noqa: PLC0415

    model = (pose_run.KpRcnn if a.cand == "kprcnn" else pose_run.VitPose)(a.cand, a.device)
    sha = hashlib.sha256((HERE / "pose_run.py").read_bytes()).hexdigest()
    out = Path(a.pose_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_fr = 0
    t_start = time.time()
    ms = []
    with open(a.clips) as f:
        clip_rows = [json.loads(ln) for ln in f if ln.strip()]
    for c in clip_rows:
        dst = out / f"{c['clip_id']}.json"
        if dst.exists() and len(read_json(dst)["frames"]) == c["n_frames"]:
            continue
        frames = []
        for k in range(c["n_frames"]):
            people, md, mp = model(Image.open(Path(a.frames) / c["clip_id"] / f"{k:06d}.jpg").convert("RGB"))
            frames.append({"k": k, "t": k / FPS, "people": people})
            ms.append(md + mp)
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({"cand": a.cand, "pose_run_sha256": sha, "fps": FPS, "frames": frames}, f)
        tmp.rename(dst)
        n_fr += len(frames)
        print(
            c["clip_id"],
            c["split"],
            len(frames),
            "frames,",
            sum(bool(f["people"]) for f in frames),
            "with a person",
            flush=True,
        )
    ms.sort()
    print(json.dumps({"stage": "pose", "cand": a.cand, "frames": n_fr, "wall_s": round(time.time() - t_start, 1),
                      "median_ms_frame": round(ms[len(ms) // 2], 1) if ms else None}))  # fmt: skip


def read_json(p):
    with open(p) as f:
        return json.load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("clips")
    ap.add_argument("pose_dir")
    ap.add_argument("--cand", default="vitpose-b-rot")
    ap.add_argument("--device", default="cuda")
    run_pose(ap.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
