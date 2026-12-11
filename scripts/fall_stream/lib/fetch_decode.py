"""The training frame store, rebuilt on this machine from the pinned public videos (train.sh step 2).

fetch  : each video at its pinned HF dataset revision (public, token=False), checked against its sha256 and size.
decode : the eval's own decoder, eval_stream.extract (8 fps base store, MAX_SIDE 1280, JPEG q92), so training frames and
         eval frames come from the same code on the same machine; per clip the jpg count must equal the clip row's n_frames.
sums   : OUT/SHA256SUMS, lines "<sha256>  frames/<clip>/<name>" (the layout pod_tools.py sft-rows checks every frame against).
Usage: python fetch_decode.py --entry SCRIPTS_FALL_STREAM_DIR --pins PINS.jsonl --clips CLIPS.jsonl --out OUT [--workers 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(pins: list[dict], cache: Path) -> dict[str, Path]:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    paths: dict[str, Path] = {}
    for repo, rev in sorted({(p["repo"], p["revision"]) for p in pins}):
        want = sorted(p["path_in_repo"] for p in pins if p["repo"] == repo)
        snap = Path(
            snapshot_download(
                repo, repo_type="dataset", revision=rev, allow_patterns=want, cache_dir=str(cache), token=False
            )
        )
        for p in pins:
            if p["repo"] == repo:
                paths[p["clip_id"]] = snap / p["path_in_repo"]
    bad = [
        p["clip_id"]
        for p in pins
        if paths[p["clip_id"]].stat().st_size != p["bytes"] or sha256_file(paths[p["clip_id"]]) != p["sha256"]
    ]
    if bad:
        sys.exit(f"STOP: {len(bad)} videos differ from their pins: {bad[:5]}")
    return paths


def _decode(args: tuple[str, str, str]) -> tuple[str, int, int]:
    entry, video, outdir = args
    sys.path.insert(0, entry)
    import eval_stream  # noqa: PLC0415

    n, wrote = eval_stream.extract(video, outdir)
    return Path(outdir).name, n, wrote


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", type=Path, required=True, help="scripts/fall_stream (holds eval_stream.py)")
    ap.add_argument("--pins", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with open(a.pins) as f:
        pins = [json.loads(ln) for ln in f if ln.strip()]
    with open(a.clips) as f:
        clips = {c["clip_id"]: c for c in (json.loads(ln) for ln in f if ln.strip())}
    if any(c["split"] == "sealed" for c in clips.values()) or {p["clip_id"] for p in pins} != set(clips):
        sys.exit("STOP: the pins and the clip rows must name the same clips, none sealed")
    if (a.out / "frames").exists():
        sys.exit(f"STOP: {a.out}/frames exists")
    paths = fetch(pins, a.out / "hf_videos")
    jobs = [(str(a.entry), str(paths[c]), str(a.out / "frames" / c)) for c in sorted(clips)]
    with ProcessPoolExecutor(a.workers) as ex:
        got = {cid: w for cid, _, w in ex.map(_decode, jobs)}
    bad = [cid for cid, c in clips.items() if got[cid] != int(c["n_frames"])]
    if bad:
        sys.exit(f"STOP: decoded frame counts differ from the clip rows: {bad[:5]}")
    lines = [
        f"{sha256_file(f)}  frames/{cid}/{f.name}\n"
        for cid in sorted(clips)
        for f in sorted((a.out / "frames" / cid).iterdir())
    ]
    (a.out / "SHA256SUMS").write_text("".join(lines))
    print(json.dumps({"clips": len(clips), "files": len(lines), "sums_sha256": sha256_file(a.out / "SHA256SUMS")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
