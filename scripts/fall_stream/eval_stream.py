"""Fall-stream eval (Gemma 4 E2B fall entry, finetune.eval_command): videos -> 8 fps frame store -> [pose] -> dense looks ->
one margin per look -> the frozen alert rule -> report.json, alerts.jsonl, margins, receipt.json.

  python3 scripts/fall_stream/eval_stream.py --data DIR --pick scripts/fall_stream/configs/pick.json --out OUT \
      [--adapter DIR] [--seed N] [--splits dev,screen] [--work DIR] [--device cuda] [--workers 4]

DIR holds clips.jsonl (clip_id, split, duration, n_frames, video, video_fps, video_n_frames, fall_spans, ...) and the
videos at DIR/<video>. --adapter empty = the base model. Stages, each timed in receipt.json "timing_s":
  decode: every clip decoded in order into WORK/frames/<clip_id>/<k:06d>.jpg (data/build_windows.py _extract: 8 fps,
          nearest source frame half-up, long side <= 1280, JPEG q92); counts must equal clips.jsonl.
  pose  : pick "pose" on: lib/pin.py fetches the pose models at their pinned commits, then lib/eval_pose.py (the
          pose_cache.py 845b5e21 loop without its lab sealed guard) + pose_run.py (cbfc6238 ruff-formatted, same output) runs offline.
  looks : a look every 0.25 s (build_windows dense_starts + frame_idx, minus excluded_ranges) -> WORK/windows_<cfg>_<split>.jsonl;
          ids, times and frames equal the builder's windows files on dev and screen (labels: see looks()).
  model : WORK/model_b<budget> = the base snapshot + configs/<chat_template> + gemma_input budget-dir; sha-checked
          against pick "model_dir_sha256" (the dir the adapters were trained and scored with).
  score : lib/score_stream.py score, fp32 logits, on that model dir with pick's prompt, budget, time format, pose dir, adapter.
  rule  : lib/tune_rule.py apply with pick's frozen rule -> alerts, clip F1, false alarms, time to alert, look AUROC.
          With --adapter: pick "rule". Without one (the base model): pick "rule_base" when the pick has it (every arm
          gets its own dev-tuned rule), else "rule". report.json "rule_key" names the one used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE / "lib"
BASE_FPS, STRIDE, EPS = 8.0, 0.25, 1e-3
# build_windows.py:58: a dropped look excludes a window it covers by >= DROP_FRAC * min(W, 2 s)
DROP_FRAC, LOOK_SEC = 0.5, 2.0
MAX_SIDE, JPEG_Q = 1280, 92  # data/build_windows.py:56


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def rule_key(pick: dict, adapter: str) -> str:
    """The pick key of the frozen rule for this run: "rule" with an adapter; "rule_base" for the base model (no adapter)
    when the pick has one, else "rule"."""
    return "rule_base" if not adapter and "rule_base" in pick else "rule"


def write_rule(pick: dict, adapter: str, path: Path) -> str:
    """Write this run's frozen rule (pick[rule_key]) to path, the file tune_rule apply reads; returns the key."""
    rk = rule_key(pick, adapter)
    path.write_text(json.dumps(pick[rk], indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rk


def apply_rule(
    py: str, pick: dict, adapter: str, data: Path, clips_file: Path, margins: list[Path], out: Path
) -> tuple[str, dict]:
    """The rule stage: this run's frozen rule to OUT/rule.json (write_rule), then tune_rule apply with that file on
    exactly MARGINS (this run's). Returns the pick key used and tune_rule's result (OUT/rule_apply.json)."""
    rule_file = out / "rule.json"
    rk = write_rule(pick, adapter, rule_file)
    label_args = [x.replace("{DATA}", str(data)) for x in pick.get("rule_label_args", ["--labels", "base"])]
    # no -I here: tune_rule imports its sibling owner_labels
    cmd = [py, str(LIB / "tune_rule.py"), "apply", "--rule", str(rule_file), "--margins", *map(str, margins)]
    cmd += ["--clips", str(clips_file), "--out", str(out / "rule_apply.json"), "--bootstrap", "1000", *label_args]
    run(cmd, out / "rule.log")
    return rk, json.loads((out / "rule_apply.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------- decode, as build_windows.py's
def count_frames(path: str) -> tuple[int, float]:
    """(frames, fps), every frame decoded in order (data/vendor/build_grid4.py count_frames)."""
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    if n == 0:
        raise RuntimeError(f"no frames: {path}")
    return n, fps


def base_src_idx(n: int, fps: float) -> list[int]:
    """Source frame of each base frame k (time k / BASE_FPS), nearest half-up; k < n / fps * BASE_FPS."""
    return [min(n - 1, int(math.floor(k / BASE_FPS * fps + 0.5))) for k in range(int(n / fps * BASE_FPS + 1e-6))]


def extract(path: str, outdir: str) -> tuple[int, int]:
    """The clip's whole base frame store, decoded in order (no seeking). Returns (n_base_frames, frames written)."""
    import cv2  # noqa: PLC0415

    n, fps = count_frames(path)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    src = base_src_idx(n, fps)
    if len(set(src)) != len(src):
        raise RuntimeError(f"{path}: video fps {fps} too low for the {BASE_FPS} fps store")
    (out / "times.json").write_text(json.dumps([round(i / fps, 4) for i in src]) + "\n")
    todo = {i: k for k, i in enumerate(src) if not (out / f"{k:06d}.jpg").exists()}
    cap = cv2.VideoCapture(path)
    i = wrote = 0
    while todo and i <= max(todo):
        ok, img = cap.read()
        if not ok:
            break
        if i in todo:
            h, w = img.shape[:2]
            if max(h, w) > MAX_SIDE:
                k = MAX_SIDE / max(h, w)
                img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(out / f"{todo[i]:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q]):
                raise RuntimeError(f"{path}: cannot write frame {i}")
            wrote += 1
        i += 1
    cap.release()
    if wrote != len(todo):
        raise RuntimeError(f"{path}: wrote {wrote} of {len(todo)} frames")
    return len(src), wrote


# ------------------------------------------------------------------------------------ looks, as build_windows.py's
def frame_idx(t0: float, w: float, f: int, k_count: int) -> list[int]:
    """Base-store index of each of the window's F centres (nearest, half-up)."""
    return [
        min(k_count - 1, max(0, int(math.floor((t0 + (j + 0.5) * w / f) * BASE_FPS + 0.5 + 1e-6)))) for j in range(f)
    ]


def dense_starts(dur: float, w: float) -> list[float]:
    last = int((dur - w) / STRIDE + 1e-6)
    starts = [round(k * STRIDE, 4) for k in range(last + 1)] if dur >= w else [0.0]
    tail = round(max(0.0, dur - w), 4)
    if tail - starts[-1] > 1e-6:
        starts.append(tail)
    return starts


def looks(clip: dict, w: float, f: int, cfg: str) -> list[dict]:
    """Dense looks of one clip, minus those a dropped look (clips.jsonl excluded_ranges) covers by >= DROP_FRAC * min(W, 2 s),
    as the builder's excluded_<cfg>_<split>.jsonl; label = the window overlaps a fall span (fall_spans) by > 1 ms."""
    rows = []
    for t0 in dense_starts(float(clip["duration"]), w):
        t1 = t0 + w
        if any(min(t1, b) - max(t0, a) >= DROP_FRAC * min(w, LOOK_SEC) for a, b in clip.get("excluded_ranges", [])):
            continue
        idx = frame_idx(t0, w, f, int(clip["n_frames"]))
        fall = any(min(t1, b) - max(t0, a) > EPS for a, b in clip.get("fall_spans", []))
        rows.append(
            {
                "id": f"{cfg}|{clip['clip_id']}|{t0:.3f}",
                "split": clip["split"],
                "clip_id": clip["clip_id"],
                "t0": round(t0, 4),
                "t1": round(t1, 4),
                "frame_times": [round(i / BASE_FPS, 4) for i in idx],
                "frames": [f"frames/{clip['clip_id']}/{i:06d}.jpg" for i in idx],
                "frame_idx": idx,
                "frame_fps": BASE_FPS,
                "label": "fall" if fall else "not_fall",
                "down_now": None,
            }
        )
    return rows


# ----------------------------------------------------------------------------------------------------------- driver
def run(cmd: list[str], log: Path, env: dict | None = None) -> None:
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False).returncode
    if rc:
        sys.exit(f"STOP: {cmd[1] if len(cmd) > 1 else cmd[0]} rc {rc} (see {log})")


def git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pick", type=Path, default=HERE / "configs" / "pick.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", default="", help="PEFT adapter dir; empty = the base model")
    ap.add_argument(
        "--seed", type=int, default=0, help="recorded; the margin is one forward pass per look (no sampling)"
    )
    ap.add_argument("--splits", default=None, help="comma list (default: every split in clips.jsonl but train)")
    ap.add_argument("--work", type=Path, default=None, help="scratch (default OUT/work)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4, help="decode processes")
    a = ap.parse_args()
    pick = json.loads(a.pick.read_text(encoding="utf-8"))
    w, f = float(pick["window_s"]), int(pick["frames"])
    cfg = f"W{pick['window_s']}_F{f}_dense"
    work = a.work or a.out / "work"
    for d in (
        a.out,
        work,
    ):  # every run is cold: nothing (frames, pose, pins, model dir, margins) comes from another run
        if d.exists() and any(d.iterdir()):
            sys.exit(f"STOP: {d} is not empty: every run uses a new OUT and work dir (eval.sh makes both per call)")
    for d in (a.out, work):
        d.mkdir(parents=True, exist_ok=True)
    py, timing = sys.executable, {}
    clips = [c for c in read_jsonl(a.data / "clips.jsonl")
             if (c["split"] in a.splits.split(",") if a.splits else c["split"] != "train")]  # fmt: skip
    if not clips:
        sys.exit("STOP: no clips for the requested splits")
    splits = sorted({c["split"] for c in clips})
    clips_file = work / "clips_eval.jsonl"
    clips_file.write_text("".join(json.dumps(c) + "\n" for c in clips), encoding="utf-8")

    t = time.time()  # decode
    with ProcessPoolExecutor(a.workers) as ex:
        got = list(
            ex.map(
                extract,
                [str(a.data / c["video"]) for c in clips],
                [str(work / "frames" / c["clip_id"]) for c in clips],
            )
        )
    bad = [(c["clip_id"], k, c["n_frames"]) for c, (k, _) in zip(clips, got, strict=True) if k != int(c["n_frames"])]
    if bad:
        sys.exit(f"STOP: decoded frame counts differ from clips.jsonl: {bad[:3]}")
    timing["decode"] = round(time.time() - t, 1)

    pose_dir = None
    if pick.get("pose"):
        # lib/pin.py: the two pose models at their pinned commits in this run's own empty cache (weights sha-checked,
        # refs/main = the pin); the pose stage then runs offline, so pose_run.py can only load the pinned snapshots.
        t = time.time()
        pose_hf = work / "pose_hf"
        run(
            [py, "-I", "-B", str(LIB / "pin.py"), str(pose_hf), str(a.out / "pose_pin.json")],
            a.out / "pose_pin.log",
            dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"),
        )  # the one online step: the pinned fetch
        timing["pose_pin"] = round(time.time() - t, 1)
        t = time.time()
        pose_dir = work / "pose"
        env = dict(os.environ, HF_HOME=str(pose_hf), HF_HUB_CACHE=str(pose_hf / "hub"), HUGGINGFACE_HUB_CACHE=str(pose_hf / "hub"),
                   TORCH_HOME=str(pose_hf / "torch"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")  # fmt: skip
        run([py, "-I", "-B", str(LIB / "eval_pose.py"), str(work / "frames"), str(clips_file), str(pose_dir),
             "--cand", pick["pose"]["cand"], "--device", a.device], a.out / "pose.log", env)  # fmt: skip
        timing["pose"] = round(time.time() - t, 1)

    t = time.time()  # looks
    wfiles = []
    for s in splits:
        p = work / f"windows_{cfg}_{s}.jsonl"
        p.write_text(
            "".join(json.dumps(r) + "\n" for c in clips if c["split"] == s for r in looks(c, w, f, cfg)),
            encoding="utf-8",
        )
        wfiles.append(p)
    timing["looks"] = round(time.time() - t, 1)

    t = time.time()  # model dir: the base snapshot + the E2B-it chat template (no user-part trim) + the vision token
    # budget in processor_config.json, as the runs that made the adapters (sweep_run.sh tmpl-dir + gemma_input budget-dir)
    # The snapshot comes from the HF cache at the pinned commit (snapshot_download(revision=<sha>)), staged anew each run.
    md = work / f"model_b{pick['budget']}"
    snap = subprocess.run([py, "-I", "-c", "import sys;from huggingface_hub import snapshot_download as s;"
                           "print(s(sys.argv[1], revision=sys.argv[2], allow_patterns=['*.json', '*.safetensors'], token=False))",
                           pick["model_id"], pick["revision"]], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]  # fmt: skip
    tmpl = work / "model_tmpl"
    tmpl.mkdir(parents=True)
    for f_ in sorted(Path(snap).iterdir()):
        os.symlink(f_.resolve(), tmpl / f_.name)
    (tmpl / "chat_template.jinja").write_bytes((HERE / "configs" / pick["chat_template"]).read_bytes())
    run([py, str(LIB / "gemma_input.py"), "budget-dir", "--src", str(tmpl), "--dst", str(md), "--budget", str(pick["budget"])],
        a.out / "model_dir.log")  # fmt: skip
    got = {k: sha256_file(md / k) for k in pick["model_dir_sha256"]}
    if got != pick["model_dir_sha256"]:
        sys.exit(f"STOP: model dir differs from the runs that made the adapters: {got}")
    timing["model_dir"] = round(time.time() - t, 1)

    t = time.time()  # score
    arm = pick["arm"] + ("" if a.adapter else "_base")
    cmd = [py, str(LIB / "score_stream.py"), "score", "--windows", *map(str, wfiles), "--frames-root", str(work),
           "--out-dir", str(a.out / "margins"), "--arm", arm, "--model-id", str(md), "--revision", pick["revision"],
           "--prompt", pick["prompt"], "--budget", str(pick["budget"]), "--time-format", pick["time_format"],
           "--logit-precision", "fp32", "--batch-size", str(pick.get("batch_size", 16)), "--device", a.device,
           "--t0-grid", str(pick["t0_grid"])]  # looks on the rule's grid (drops each clip's off-grid tail window), as the dev runs  # fmt: skip
    if a.adapter:
        cmd += ["--adapter", a.adapter]
    if pose_dir:
        cmd += ["--pose-dir", str(pose_dir)]
    if "sealed" in splits:
        cmd += ["--allow-sealed"]
    run(cmd, a.out / "score.log")
    margins = sorted((a.out / "margins").glob(f"margins_{arm}_{cfg}_*.jsonl"))
    if len(margins) != len(splits):  # OUT is new, so these are this run's files: one per split
        sys.exit(f"STOP: {len(margins)} margins files for splits {splits}")
    timing["score"] = round(time.time() - t, 1)

    t = time.time()  # rule
    rk, res = apply_rule(py, pick, a.adapter, a.data, clips_file, margins, a.out)
    timing["rule"] = round(time.time() - t, 1)
    timing["total"] = round(sum(timing.values()), 1)

    (a.out / "alerts.jsonl").write_text("".join(json.dumps({"clip_id": c, **o}) + "\n" for c, o in sorted(res["per_clip"].items())),
                                        encoding="utf-8")  # fmt: skip
    video_min = sum(float(c["duration"]) for c in clips) / 60
    report = {"arm": arm, "splits": splits, "clips": len(clips), "video_minutes": round(video_min, 2),
              "looks": res["looks"], "rule_key": rk, "rule": res["rule"], "metrics": res["metrics"], "ci95": res.get("ci95"),
              "label_source": res.get("label_source"), "eval_s_per_video_min": round(timing["total"] / video_min, 1)}  # fmt: skip
    (a.out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    ad = Path(a.adapter) / "adapter_model.safetensors" if a.adapter else None
    scripts = [HERE / "eval_stream.py", *sorted(LIB.glob("*.py"))]
    receipt = {"pick_sha256": sha256_file(a.pick), "scripts_sha256": {p.name: sha256_file(p) for p in scripts},
               "clips_sha256": sha256_file(clips_file), "data_clips_jsonl_sha256": sha256_file(a.data / "clips.jsonl"),
               "adapter": a.adapter or None, "adapter_sha256": sha256_file(ad) if ad else None,
               "model_id": pick["model_id"], "revision": pick["revision"], "pose_models": (pick.get("pose") or {}).get("models"),
               "seed": a.seed, "git_head": git_head(), "timing_s": timing, "margins_sha256": {p.name: sha256_file(p) for p in margins},
               "hardware": os.environ.get("EVAL_HARDWARE"), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({**report, "timing_s": timing}, sort_keys=True))  # every metric and CI of report.json
    return 0


if __name__ == "__main__":
    sys.exit(main())
