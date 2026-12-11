"""Fetch the two pose models at their pinned commits into an empty HF cache and make that cache resolve only to them.

The pose models pinned (rev + sha) and the same pose code as the dev seeds. pose_run.py loads both models by repo id at "main" (its sha256 is stamped into every pose file); rather than change
how it loads them, this script downloads each repo at the pinned commit, checks the weight file's sha256, and writes
refs/main = the pinned commit, so from_pretrained(repo) under HF_HUB_OFFLINE=1 can only load that snapshot.
Usage: python -I pin.py HF_HOME OUT_JSON. Exit 1 on any mismatch.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

PINS = {
    "PekingU/rtdetr_r50vd_coco_o365": (
        "457857cec8ac28ddede40ecee9eed2beca321af8",
        "59abc0b00bea0cc8f7e9ce053c29189a348605bb337123609a7fe02e4ea830a0",
    ),
    "usyd-community/vitpose-base-simple": (
        "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
        "85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",
    ),
}

# What from_pretrained reads (config, preprocessor config, weights) + the model card at the rev (the licence line).
ALLOW = ["config.json", "preprocessor_config.json", "model.safetensors", "README.md"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    from huggingface_hub import snapshot_download, try_to_load_from_cache  # noqa: PLC0415

    hf_home, out = Path(sys.argv[1]), Path(sys.argv[2])
    hub = hf_home / "hub"
    if hub.exists() and any(hub.iterdir()):
        sys.exit(f"STOP: {hub} is not empty (a cold, pinned cache is required)")
    res, ok = {}, True
    for repo, (rev, wsha) in PINS.items():
        t0 = time.time()
        snap = Path(
            snapshot_download(repo_id=repo, revision=rev, cache_dir=str(hub), allow_patterns=ALLOW, token=False)
        )
        dt = time.time() - t0
        files = sorted(p for p in snap.iterdir())
        nbytes = sum(p.resolve().stat().st_size for p in files)
        got = sha256(snap / "model.safetensors")
        refs = hub / ("models--" + repo.replace("/", "--")) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(rev)
        resolved = try_to_load_from_cache(repo, "config.json", cache_dir=str(hub), revision="main")
        resolves_to_pin = isinstance(resolved, str) and f"/snapshots/{rev}/" in resolved
        good = snap.name == rev and got == wsha and resolves_to_pin
        ok &= good
        res[repo] = {
            "revision": rev,
            "snapshot": snap.name,
            "weights_sha256": got,
            "want_weights_sha256": wsha,
            "files": [p.name for p in files],
            "bytes": nbytes,
            "download_s": round(dt, 2),
            "main_resolves_to": resolved if isinstance(resolved, str) else None,
            "ok": good,
        }
        print(
            f"pin {repo}@{rev[:8]}: {'OK' if good else 'MISMATCH'} weights {got[:8]} {nbytes} B in {dt:.1f} s",
            flush=True,
        )
    out.write_text(json.dumps({"pins": res, "ok": ok}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
