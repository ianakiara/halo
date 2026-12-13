"""Subject-disjoint UP-Fall dataset builder compatible with scripts/fall_stream.

Pinned public sources (zero gated repos, zero tokens):
  - hanhutdev/UP_fall_dataset @ 840cc48eed1503982f64f77ffb023853a06d9058
  - simplexsigil2/omnifall @ 83572a37b9e3081df8c06a56874b1d1f2a19386c (labels/up_fall.csv)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import importlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UPFALL_REPO = "hanhutdev/UP_fall_dataset"
UPFALL_REV = "840cc48eed1503982f64f77ffb023853a06d9058"
OMNIFALL_REPO = "simplexsigil2/omnifall"
OMNIFALL_REV = "83572a37b9e3081df8c06a56874b1d1f2a19386c"

BASE_FPS = 8.0
LOOK_SEC = 2.0
FRAMES_PER_LOOK = 4
STRIDE = 0.25
EPS = 1e-3
MAX_SIDE = 1280
JPEG_Q = 92
DEFAULT_MAX_ADL_DURATION = 12.0
SOURCE_INDICES_NAME = "frame_source_indices.json"

TRAIN_SUBJECTS = frozenset({1, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14})
DEV_SUBJECTS = frozenset({11, 17})
SEALED_SUBJECTS = frozenset({2, 4, 15, 16})

STATIC_LONG_ACTIVITIES = frozenset({6, 7, 8, 10, 11})
FALL_ACTIVITIES = frozenset({1, 2, 3, 4, 5})
HARD_NEG_WEIGHT = {9: 4, 11: 4, 10: 3, 8: 2, 6: 2, 7: 1}


@dataclass(frozen=True)
class ClipSpec:
    """One camera clip from UP-Fall with exact frame mapping."""

    clip_id: str
    split: str
    subject: int
    activity: int
    trial: int
    cam: int
    hf_dir: str
    raw_n_frames: int
    raw_fps: float
    raw_duration: float
    duration: float
    n_frames: int
    fall_spans: tuple[tuple[float, float], ...]
    src_indices: tuple[int, ...]


def subject_to_split(subject: int) -> str:
    """Map subject ID 1..17 strictly to train / dev / sealed."""
    if subject in TRAIN_SUBJECTS:
        return "train"
    if subject in DEV_SUBJECTS:
        return "dev"
    if subject in SEALED_SUBJECTS:
        return "sealed"
    raise ValueError(f"Unexpected UP-Fall subject id: {subject}")


def _check_split_partition() -> None:
    all_s = TRAIN_SUBJECTS | DEV_SUBJECTS | SEALED_SUBJECTS
    if TRAIN_SUBJECTS & DEV_SUBJECTS or TRAIN_SUBJECTS & SEALED_SUBJECTS or DEV_SUBJECTS & SEALED_SUBJECTS:
        raise AssertionError("UP-Fall subject splits overlap")
    if all_s != frozenset(range(1, 18)):
        raise AssertionError(f"Subject partition incomplete: {sorted(all_s)}")


def wanfall_to_hf_dir(wanfall_path: str) -> tuple[str, int, int, int, int]:
    """Convert 'Subject1/Activity1/Trial1/Subject1Activity1Trial1Camera1' -> ('Subject1/Activity1/Trial1/Camera1', 1, 1, 1, 1)."""
    parts = wanfall_path.strip().split("/")
    if len(parts) != 4 or not parts[0].startswith("Subject") or not parts[1].startswith("Activity"):
        raise ValueError(f"Unexpected wanfall UP-Fall path: {wanfall_path!r}")
    subj = int(parts[0].removeprefix("Subject"))
    act = int(parts[1].removeprefix("Activity"))
    tri = int(parts[2].removeprefix("Trial"))
    cam = int(parts[3].split("Camera")[-1])
    return f"Subject{subj}/Activity{act}/Trial{tri}/Camera{cam}", subj, act, tri, cam


def clip_src_indices(n_raw: int, raw_fps: float, duration: float) -> list[int]:
    """Nearest half-up source frame indices (0-based) mapped onto 8.0 fps store."""
    n_8 = max(1, int(duration * BASE_FPS + 1e-6))
    return [min(n_raw - 1, int(math.floor(k / BASE_FPS * raw_fps + 0.5))) for k in range(n_8)]


def window_frame_idx(t0: float, n_frames: int, w: float = LOOK_SEC, f: int = FRAMES_PER_LOOK) -> list[int]:
    """Match scripts/fall_stream/eval_stream.py frame_idx exactly."""
    return [
        min(n_frames - 1, max(0, int(math.floor((t0 + (j + 0.5) * w / f) * BASE_FPS + 0.5 + 1e-6)))) for j in range(f)
    ]


def dense_starts(dur: float, w: float = LOOK_SEC, stride: float = STRIDE) -> list[float]:
    """Match scripts/fall_stream/eval_stream.py dense_starts exactly."""
    last = int((dur - w) / stride + 1e-6)
    starts = [round(k * stride, 4) for k in range(last + 1)] if dur >= w else [0.0]
    tail = round(max(0.0, dur - w), 4)
    if tail - starts[-1] > 1e-6:
        starts.append(tail)
    return starts


def dense_looks(clip: ClipSpec, cfg: str = "W2_F4_dense") -> list[dict[str, Any]]:
    """Dense 0.25s stride windows matching scripts/fall_stream/eval_stream.py looks()."""
    rows: list[dict[str, Any]] = []
    for t0 in dense_starts(clip.duration):
        t1 = t0 + LOOK_SEC
        idx = window_frame_idx(t0, clip.n_frames)
        fall = any(min(t1, b) - max(t0, a) > EPS for a, b in clip.fall_spans)
        rows.append(
            {
                "id": f"{cfg}|{clip.clip_id}|{t0:.3f}",
                "split": clip.split,
                "clip_id": clip.clip_id,
                "subject": clip.subject,
                "activity": clip.activity,
                "t0": round(t0, 4),
                "t1": round(t1, 4),
                "frame_times": [round(i / BASE_FPS, 4) for i in idx],
                "frames": [f"frames/{clip.clip_id}/{i:06d}.jpg" for i in idx],
                "frame_idx": idx,
                "frame_fps": BASE_FPS,
                "label": "fall" if fall else "not_fall",
                "down_now": None,
            }
        )
    return rows


def parse_up_fall_csv(
    csv_text: str,
    dir_frame_counts: dict[str, int],
    *,
    max_adl_duration: float = DEFAULT_MAX_ADL_DURATION,
) -> list[ClipSpec]:
    """Build deterministic ClipSpecs from pinned labels/up_fall.csv and HF dir frame counts."""
    _check_split_partition()
    by_path: dict[str, list[tuple[int, float, float, int, int, int, int, str]]] = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(csv_text)):
        hf_dir, subj, act, tri, cam = wanfall_to_hf_dir(row["path"])
        by_path[row["path"]].append(
            (int(row["label"]), float(row["start"]), float(row["end"]), subj, act, tri, cam, hf_dir)
        )

    clips: list[ClipSpec] = []
    for wpath in sorted(by_path):
        entries = by_path[wpath]
        _, _, _, subj, act, tri, cam, hf_dir = entries[0]
        raw_n = dir_frame_counts.get(hf_dir, 0)
        if raw_n <= 0:
            continue
        raw_dur = max(e for _, _, e, *_ in entries)
        if raw_dur < LOOK_SEC:
            continue
        raw_fps = raw_n / raw_dur
        if raw_fps < BASE_FPS:
            continue
        fall_spans = tuple(sorted((round(s, 4), round(e, 4)) for lbl, s, e, *_ in entries if lbl == 1 and e > s))
        dur = raw_dur
        if not fall_spans and act in STATIC_LONG_ACTIVITIES and max_adl_duration > 0:
            dur = min(raw_dur, max_adl_duration)
        src_idx = clip_src_indices(raw_n, raw_fps, dur)
        clip_id = f"upfall__s{subj:02d}_a{act:02d}_t{tri:02d}_c{cam}"
        clips.append(
            ClipSpec(
                clip_id=clip_id,
                split=subject_to_split(subj),
                subject=subj,
                activity=act,
                trial=tri,
                cam=cam,
                hf_dir=hf_dir,
                raw_n_frames=raw_n,
                raw_fps=round(raw_fps, 4),
                raw_duration=round(raw_dur, 4),
                duration=round(dur, 4),
                n_frames=len(src_idx),
                fall_spans=fall_spans,
                src_indices=tuple(src_idx),
            )
        )
    return clips


def sample_train_windows(
    clips: list[ClipSpec],
    *,
    seed: int = 42,
    neg_to_pos_ratio: float = 1.10,
    max_pos_per_clip: int = 3,
    max_neg_per_adl_clip: int = 4,
    cfg: str = "W2_F4_train",
) -> list[dict[str, Any]]:
    """Sample high-signal balanced train windows across UP-Fall train subjects only."""
    rng = random.Random(seed)
    pos_rows: list[dict[str, Any]] = []
    prefall_negs: list[dict[str, Any]] = []
    adl_negs: list[dict[str, Any]] = []

    for clip in clips:
        if clip.split != "train":
            continue
        if clip.fall_spans:
            starts: list[float] = []
            for s, e in clip.fall_spans:
                lo = max(0.0, s - 1.0)
                hi = min(clip.duration - LOOK_SEC, e - 0.5)
                if hi < lo:
                    hi = lo = max(0.0, min(clip.duration - LOOK_SEC, 0.5 * (s + e) - 1.0))
                cur = round(math.floor(lo / 0.25) * 0.25, 4)
                while cur <= hi + 1e-6:
                    t0 = min(max(0.0, cur), max(0.0, clip.duration - LOOK_SEC))
                    overlap = min(t0 + LOOK_SEC, e) - max(t0, s)
                    if overlap >= 0.45:
                        starts.append(round(t0, 4))
                    cur = round(cur + 0.5, 4)
                if not starts:
                    t0 = round(max(0.0, min(clip.duration - LOOK_SEC, 0.5 * (s + e) - 1.0)), 4)
                    starts.append(t0)
            uniq_starts = sorted(set(starts))
            if max_pos_per_clip > 0 and len(uniq_starts) > max_pos_per_clip:
                step_idx = [
                    int(round(i * (len(uniq_starts) - 1) / max(1, max_pos_per_clip - 1)))
                    for i in range(max_pos_per_clip)
                ]
                uniq_starts = [uniq_starts[i] for i in sorted(set(step_idx))]
            for t0 in uniq_starts:
                idx = window_frame_idx(t0, clip.n_frames)
                pos_rows.append(
                    _window_row(clip, t0, t0 + LOOK_SEC, idx, "fall", cfg),
                )
            first_fall = min(s for s, _ in clip.fall_spans)
            if first_fall >= LOOK_SEC + 0.5:
                t0 = 0.0
                while t0 + LOOK_SEC <= first_fall - 0.5 + 1e-6:
                    idx = window_frame_idx(t0, clip.n_frames)
                    prefall_negs.append(_window_row(clip, round(t0, 4), round(t0 + LOOK_SEC, 4), idx, "not_fall", cfg))
                    t0 += 1.0
        else:
            cand_t0: list[float] = []
            step = 2.0 if clip.activity in (9, 11, 10) else 2.5
            t0 = 0.0
            while t0 + LOOK_SEC <= clip.duration + 1e-6:
                cand_t0.append(round(t0, 4))
                t0 += step
            rng.shuffle(cand_t0)
            weight = HARD_NEG_WEIGHT.get(clip.activity, 1)
            take = min(len(cand_t0), max(1, min(max_neg_per_adl_clip, weight)))
            for sel_t0 in sorted(cand_t0[:take]):
                idx = window_frame_idx(sel_t0, clip.n_frames)
                adl_negs.append(_window_row(clip, sel_t0, round(sel_t0 + LOOK_SEC, 4), idx, "not_fall", cfg))

    target_neg = max(1, int(round(len(pos_rows) * neg_to_pos_ratio)))
    selected_negs: list[dict[str, Any]] = []
    if len(prefall_negs) > target_neg // 4:
        rng.shuffle(prefall_negs)
        selected_negs.extend(prefall_negs[: target_neg // 4])
    else:
        selected_negs.extend(prefall_negs)
    need_adl = max(0, target_neg - len(selected_negs))
    rng.shuffle(adl_negs)
    selected_negs.extend(adl_negs[:need_adl])

    combined = pos_rows + selected_negs
    rng.shuffle(combined)
    return combined


def _window_row(
    clip: ClipSpec,
    t0: float,
    t1: float,
    idx: list[int],
    label: str,
    cfg: str,
) -> dict[str, Any]:
    return {
        "id": f"{cfg}|{clip.clip_id}|{t0:.3f}",
        "split": clip.split,
        "clip_id": clip.clip_id,
        "subject": clip.subject,
        "activity": clip.activity,
        "t0": round(t0, 4),
        "t1": round(t1, 4),
        "frame_times": [round(i / BASE_FPS, 4) for i in idx],
        "frames": [f"frames/{clip.clip_id}/{i:06d}.jpg" for i in idx],
        "frame_idx": idx,
        "frame_fps": BASE_FPS,
        "label": label,
        "down_now": None,
    }


def require_window_frame_indices(row: dict[str, Any], n_frames: int) -> list[int]:
    """Return the window's indices after verifying bounds and frame paths."""
    cid = row["clip_id"]
    indices = row.get("frame_idx")
    if (
        not isinstance(cid, str)
        or re.fullmatch(r"[A-Za-z0-9_-]+", cid) is None
        or not isinstance(indices, list)
        or len(indices) != FRAMES_PER_LOOK
        or any(type(k) is not int or not 0 <= k < n_frames for k in indices)
        or row.get("frames") != [f"frames/{cid}/{k:06d}.jpg" for k in indices]
    ):
        raise ValueError(f"Invalid frame indices or paths for window {row.get('id', cid)}")
    return indices


def _collect_required_indices(
    clip_sizes: Mapping[str, int],
    window_lists: list[list[dict[str, Any]]],
) -> dict[str, list[int]]:
    needed_k: dict[str, set[int]] = collections.defaultdict(set)
    for wlist in window_lists:
        for row in wlist:
            cid = row["clip_id"]
            needed_k[cid].update(require_window_frame_indices(row, clip_sizes[cid]))
    return {cid: sorted(ks) for cid, ks in sorted(needed_k.items())}


def collect_required_frames(
    clips: list[ClipSpec],
    window_lists: list[list[dict[str, Any]]],
) -> dict[str, list[tuple[int, int]]]:
    """Map clip ID to (stored frame index, upstream index) pairs needed by windows."""
    by_id = {c.clip_id: c for c in clips}
    required = _collect_required_indices({cid: c.n_frames for cid, c in by_id.items()}, window_lists)
    return {cid: [(k, by_id[cid].src_indices[k]) for k in ks] for cid, ks in required.items()}


def verify_zero_leakage(
    clips: list[ClipSpec],
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    sealed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Enforce zero subject, clip, frame-path, or split contamination across train/dev/sealed."""
    _check_split_partition()
    split_subjects: dict[str, set[int]] = collections.defaultdict(set)
    split_clips: dict[str, set[str]] = collections.defaultdict(set)
    for c in clips:
        split_subjects[c.split].add(c.subject)
        split_clips[c.split].add(c.clip_id)

    for a, b in (("train", "dev"), ("train", "sealed"), ("dev", "sealed")):
        if split_subjects[a] & split_subjects[b]:
            raise AssertionError(f"Subject leakage between {a} and {b}: {split_subjects[a] & split_subjects[b]}")
        if split_clips[a] & split_clips[b]:
            raise AssertionError(f"Clip leakage between {a} and {b}")

    if any(r["split"] != "train" for r in train_rows):
        raise AssertionError("Non-train row in train_rows")
    if any(r["split"] != "dev" for r in dev_rows):
        raise AssertionError("Non-dev row in dev_rows")
    if any(r["split"] != "sealed" for r in sealed_rows):
        raise AssertionError("Non-sealed row in sealed_rows")

    tr_frames = {p for r in train_rows for p in r["frames"]}
    dv_frames = {p for r in dev_rows for p in r["frames"]}
    se_frames = {p for r in sealed_rows for p in r["frames"]}
    if (tr_frames & dv_frames) or (tr_frames & se_frames) or (dv_frames & se_frames):
        raise AssertionError("Frame path overlap across splits")

    return {
        "subject_overlap": 0,
        "clip_overlap": 0,
        "frame_overlap": 0,
        "train_subjects": sorted(split_subjects["train"]),
        "dev_subjects": sorted(split_subjects["dev"]),
        "sealed_subjects": sorted(split_subjects["sealed"]),
        "passed": True,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_omnifall_csv() -> str:
    url = f"https://huggingface.co/datasets/{OMNIFALL_REPO}/resolve/{OMNIFALL_REV}/labels/up_fall.csv"
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def _resize_and_save_jpg(src_path: Path, dst_path: Path) -> None:
    pil = importlib.import_module("PIL.Image")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with pil.open(src_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / max(w, h)
            rgb = rgb.resize((round(w * scale), round(h * scale)), pil.Resampling.LANCZOS)
        rgb.save(dst_path, format="JPEG", quality=JPEG_Q)


def _load_upfall_tree_counts(files_txt: Path | None, tmp_dir: Path) -> dict[str, int]:
    if files_txt is None or not files_txt.is_file():
        clone_dir = tmp_dir / "upfall_tree_clone"
        if clone_dir.exists():
            shutil.rmtree(clone_dir)
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                f"https://huggingface.co/datasets/{UPFALL_REPO}",
                str(clone_dir),
            ],
            check=True,
        )
        out = subprocess.run(
            ["git", "-C", str(clone_dir), "ls-tree", "-r", "--name-only", UPFALL_REV],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        lines = out.splitlines()
        shutil.rmtree(clone_dir, ignore_errors=True)
    else:
        lines = files_txt.read_text(encoding="utf-8").splitlines()

    counts: dict[str, int] = collections.Counter()
    for ln in lines:
        p = ln.strip()
        if p.endswith(".jpg"):
            parts = p.split("/")
            if len(parts) == 5:
                counts["/".join(parts[:4])] += 1
    return dict(counts)


def _verify_frame_digest(path: Path, rel: str, expected: Mapping[str, str] | None) -> str:
    digest = _sha256_file(path)
    if expected is not None and digest != expected[rel]:
        raise RuntimeError(f"Frame sha256 mismatch for {rel}: expected {expected[rel]}, got {digest}")
    return digest


def download_required_frames(
    required: Mapping[str, list[int]],
    out_dir: Path,
    *,
    load_clips: Callable[[], list[ClipSpec]],
    workers: int = 12,
    expected: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Fetch missing frames from pinned UP-Fall and verify all required JPEGs when given hashes."""
    sums: dict[str, str] = {}
    missing: list[tuple[str, int, str]] = []
    for cid, indices in required.items():
        for k in indices:
            rel = f"frames/{cid}/{k:06d}.jpg"
            if expected is not None and rel not in expected:
                raise RuntimeError(f"Missing SHA-256 checksum for {rel}")
            dst = out_dir / rel
            if dst.is_file():
                sums[rel] = _verify_frame_digest(dst, rel, expected)
            else:
                missing.append((cid, k, rel))

    if missing:
        by_id = {c.clip_id: c for c in load_clips()}
        hf_hub = importlib.import_module("huggingface_hub")

        def _fetch(item: tuple[str, int, str]) -> tuple[str, str]:
            cid, k, rel = item
            clip = by_id[cid]
            hf_rel = f"{clip.hf_dir}/frame_{clip.src_indices[k] + 1:04d}.jpg"
            dst = out_dir / rel
            local = hf_hub.hf_hub_download(
                repo_id=UPFALL_REPO,
                repo_type="dataset",
                revision=UPFALL_REV,
                filename=hf_rel,
                token=False,
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                _resize_and_save_jpg(Path(local), tmp_path)
                digest = _verify_frame_digest(tmp_path, rel, expected)
                tmp_path.replace(dst)
            finally:
                tmp_path.unlink(missing_ok=True)
            return rel, digest

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            sums.update(ex.map(_fetch, missing))

    return [(digest, rel) for rel, digest in sorted(sums.items())]


def _clip_record(c: ClipSpec) -> dict[str, Any]:
    return {
        "clip_id": c.clip_id,
        "split": c.split,
        "subject": c.subject,
        "activity": c.activity,
        "trial": c.trial,
        "cam": c.cam,
        "duration": c.duration,
        "n_frames": c.n_frames,
        "fps": BASE_FPS,
        "raw_n_frames": c.raw_n_frames,
        "raw_fps": c.raw_fps,
        "fall_spans": [list(sp) for sp in c.fall_spans],
        "hf_dir": c.hf_dir,
    }


def build_upfall_dataset(
    out_dir: Path,
    *,
    seed: int = 42,
    max_adl_duration: float = DEFAULT_MAX_ADL_DURATION,
    files_txt: Path | None = None,
    workers: int = 12,
    metadata_only: bool = False,
) -> dict[str, Any]:
    """End-to-end deterministic builder for UP-Fall train/dev/sealed datasets."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_text = _load_omnifall_csv()
    dir_counts = _load_upfall_tree_counts(files_txt, out_dir)
    clips = parse_up_fall_csv(csv_text, dir_counts, max_adl_duration=max_adl_duration)

    train_rows = sample_train_windows(clips, seed=seed)
    dev_rows = [r for c in clips if c.split == "dev" for r in dense_looks(c)]
    sealed_rows = [r for c in clips if c.split == "sealed" for r in dense_looks(c)]
    leakage = verify_zero_leakage(clips, train_rows, dev_rows, sealed_rows)

    all_required = _collect_required_indices(
        {c.clip_id: c.n_frames for c in clips}, [train_rows, dev_rows, sealed_rows]
    )
    clip_records = [_clip_record(c) for c in clips]

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        return _sha256_file(path)

    hashes = {
        "clips.jsonl": _write_jsonl(out_dir / "clips.jsonl", clip_records),
        "clips_dev.jsonl": _write_jsonl(out_dir / "clips_dev.jsonl", [c for c in clip_records if c["split"] == "dev"]),
        "clips_sealed.jsonl": _write_jsonl(
            out_dir / "clips_sealed.jsonl", [c for c in clip_records if c["split"] == "sealed"]
        ),
        "windows_W2_F4_train_balanced.jsonl": _write_jsonl(out_dir / "windows_W2_F4_train_balanced.jsonl", train_rows),
        "windows_W2_F4_dense_dev.jsonl": _write_jsonl(out_dir / "windows_W2_F4_dense_dev.jsonl", dev_rows),
        "windows_W2_F4_dense_sealed.jsonl": _write_jsonl(out_dir / "windows_W2_F4_dense_sealed.jsonl", sealed_rows),
    }

    if not metadata_only:
        sums = download_required_frames(all_required, out_dir, load_clips=lambda: clips, workers=workers)
        (out_dir / "SHA256SUMS").write_text("".join(f"{h}  {rel}\n" for h, rel in sums), encoding="utf-8")
        hashes["SHA256SUMS"] = _sha256_file(out_dir / "SHA256SUMS")

    indices_path = out_dir / SOURCE_INDICES_NAME
    indices_path.write_text(
        json.dumps({c.clip_id: c.src_indices for c in clips}, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    hashes[SOURCE_INDICES_NAME] = _sha256_file(indices_path)

    train_fall = sum(1 for r in train_rows if r["label"] == "fall")
    dev_fall = sum(1 for r in dev_rows if r["label"] == "fall")
    sealed_fall = sum(1 for r in sealed_rows if r["label"] == "fall")
    manifest = {
        "sources": {
            "up_fall_dataset": {"repo_id": UPFALL_REPO, "revision": UPFALL_REV},
            "omnifall_labels": {"repo_id": OMNIFALL_REPO, "revision": OMNIFALL_REV, "file": "labels/up_fall.csv"},
        },
        "seed": seed,
        "max_adl_duration": max_adl_duration,
        "clips": {
            "total": len(clips),
            "train": sum(1 for c in clips if c.split == "train"),
            "dev": sum(1 for c in clips if c.split == "dev"),
            "sealed": sum(1 for c in clips if c.split == "sealed"),
        },
        "windows": {
            "train": {"total": len(train_rows), "fall": train_fall, "not_fall": len(train_rows) - train_fall},
            "dev": {"total": len(dev_rows), "fall": dev_fall, "not_fall": len(dev_rows) - dev_fall},
            "sealed": {"total": len(sealed_rows), "fall": sealed_fall, "not_fall": len(sealed_rows) - sealed_fall},
        },
        "unique_required_frames": sum(len(v) for v in all_required.values()),
        "leakage": leakage,
        "sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def split_window_name(split: str) -> str:
    if split not in {"train", "dev", "sealed"}:
        raise ValueError(f"Unknown UP-Fall split: {split}")
    return "windows_W2_F4_train_balanced.jsonl" if split == "train" else f"windows_W2_F4_dense_{split}.jsonl"


def _verify_file_digest(path: Path, expected: str) -> str:
    digest = _sha256_file(path)
    if digest != expected:
        raise RuntimeError(f"Metadata sha256 mismatch for {path.name}: expected {expected}, got {digest}")
    return digest


def verify_split_metadata(
    data_dir: Path,
    split: str,
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Verify clip, window, and checksum metadata against trusted digests."""
    files = ["clips.jsonl", split_window_name(split), "SHA256SUMS"]
    if SOURCE_INDICES_NAME in expected_sha256:
        files.append(SOURCE_INDICES_NAME)
    digests = {}
    for name in files:
        if name not in expected_sha256:
            raise RuntimeError(f"Missing trusted metadata SHA-256 for {name}")
        digests[name] = _verify_file_digest(data_dir / name, expected_sha256[name])

    name = f"clips_{split}.jsonl"
    if split != "train" and (data_dir / name).is_file():
        if name not in expected_sha256:
            raise RuntimeError(f"Missing trusted metadata SHA-256 for {name}")
        digests[name] = _verify_file_digest(data_dir / name, expected_sha256[name])
    return digests


def _load_clip_specs(
    by_id: Mapping[str, dict[str, Any]],
    data_dir: Path,
    metadata_sha256: Mapping[str, str],
    max_adl_duration: float,
) -> list[ClipSpec]:
    if SOURCE_INDICES_NAME not in metadata_sha256:
        counts = {row["hf_dir"]: row["raw_n_frames"] for row in by_id.values()}
        specs = parse_up_fall_csv(_load_omnifall_csv(), counts, max_adl_duration=max_adl_duration)
        if {c.clip_id: _clip_record(c) for c in specs} != by_id:
            raise RuntimeError("Pinned UP-Fall labels and raw frame counts do not reproduce the legacy clip metadata")
        return specs

    indices_path = data_dir / SOURCE_INDICES_NAME
    _verify_file_digest(indices_path, metadata_sha256[SOURCE_INDICES_NAME])
    indices = json.loads(indices_path.read_bytes())
    if not isinstance(indices, dict) or set(indices) != set(by_id):
        raise RuntimeError("Source index map does not cover exactly the recorded clips")
    specs = []
    for cid, row in by_id.items():
        src_idx = indices[cid]
        if (
            not isinstance(src_idx, list)
            or len(src_idx) != row["n_frames"]
            or any(type(k) is not int or not 0 <= k < row["raw_n_frames"] for k in src_idx)
        ):
            raise RuntimeError(f"Invalid source indices for {cid}")
        specs.append(
            ClipSpec(
                clip_id=cid,
                split=str(row["split"]),
                subject=int(row["subject"]),
                activity=int(row["activity"]),
                trial=int(row["trial"]),
                cam=int(row["cam"]),
                hf_dir=str(row["hf_dir"]),
                raw_n_frames=int(row["raw_n_frames"]),
                raw_fps=float(row["raw_fps"]),
                raw_duration=float(row.get("raw_duration", row["duration"])),
                duration=float(row["duration"]),
                n_frames=int(row["n_frames"]),
                fall_spans=tuple((float(a), float(b)) for a, b in row["fall_spans"]),
                src_indices=tuple(src_idx),
            )
        )
    return specs


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return
    src = src.resolve(strict=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        return
    except OSError:
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            copy = Path(tmp) / dst.name
            shutil.copy2(src, copy)
            copy.replace(dst)


def _load_frame_checksums(path: Path) -> dict[str, str]:
    expected = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        entry = re.fullmatch(r"([0-9a-f]{64}) [ *](frames/[A-Za-z0-9_-]+/[0-9]{6}\.jpg)", line)
        if entry is None:
            raise RuntimeError(f"Invalid SHA256SUMS entry on line {line_no}")
        digest, rel = entry.groups()
        if rel in expected:
            raise RuntimeError(f"Duplicate SHA-256 checksum for {rel}")
        expected[rel] = digest
    return expected


def ensure_split_frames(
    data_dir: Path,
    split: str,
    out_dir: Path,
    *,
    workers: int = 12,
    reuse_complete_source: bool = False,
    metadata_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify every requested JPEG and fetch missing frames from pinned UP-Fall."""
    src_dir = data_dir.resolve()
    dst_dir = out_dir.resolve()
    win_name = split_window_name(split)
    win_path = src_dir / win_name
    max_adl_duration = DEFAULT_MAX_ADL_DURATION
    if metadata_sha256 is None:
        manifest_path = src_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
        metadata_sha256 = verify_split_metadata(src_dir, split, manifest["sha256"]) if "sha256" in manifest else {}
        max_adl_duration = manifest.get("max_adl_duration", DEFAULT_MAX_ADL_DURATION)

    expected = _load_frame_checksums(src_dir / "SHA256SUMS")
    clip_rows = [
        json.loads(line) for line in (src_dir / "clips.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    by_id = {row["clip_id"]: row for row in clip_rows}
    if len(by_id) != len(clip_rows):
        raise RuntimeError("Duplicate clip ID in clips metadata")
    win_rows = [json.loads(line) for line in win_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = _collect_required_indices({cid: row["n_frames"] for cid, row in by_id.items()}, [win_rows])
    paths = [f"frames/{cid}/{k:06d}.jpg" for cid, indices in required.items() for k in indices]
    if reuse_complete_source and all((src_dir / rel).is_file() for rel in paths):
        dst_dir = src_dir

    if dst_dir != src_dir:
        metadata_names = (
            "clips.jsonl",
            f"clips_{split}.jsonl",
            win_name,
            "manifest.json",
            "SHA256SUMS",
        )
        if SOURCE_INDICES_NAME in metadata_sha256:
            metadata_names += (SOURCE_INDICES_NAME,)
        for name in metadata_names:
            src, dst = src_dir / name, dst_dir / name
            if src.is_file():
                _link_or_copy(src, dst)
                if not src.samefile(dst):
                    _verify_file_digest(dst, metadata_sha256.get(name) or _sha256_file(src))

        for rel in paths:
            existing = src_dir / rel
            if existing.is_file():
                _link_or_copy(existing, dst_dir / rel)

    sums = download_required_frames(
        required,
        dst_dir,
        load_clips=lambda: _load_clip_specs(by_id, src_dir, metadata_sha256, max_adl_duration),
        workers=workers,
        expected=expected,
    )
    return {
        "split": split,
        "out_dir": str(dst_dir),
        "windows": len(win_rows),
        "frames_ready": len(sums),
        "sha256_verified": len(sums),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None, help="Existing metadata dir for --ensure-frames-for")
    ap.add_argument(
        "--ensure-frames-for",
        choices=("train", "dev", "sealed"),
        default=None,
        help="Populate missing frames/<clip_id>/<k>.jpg only for the requested split",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-adl-duration", type=float, default=DEFAULT_MAX_ADL_DURATION)
    ap.add_argument("--files-txt", type=Path, default=None, help="Optional cached git ls-tree file list")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--metadata-only", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.ensure_frames_for:
        res = ensure_split_frames(
            args.data_dir or args.out_dir,
            args.ensure_frames_for,
            args.out_dir,
            workers=args.workers,
        )
        print(json.dumps(res, indent=2))
        return 0
    manifest = build_upfall_dataset(
        args.out_dir,
        seed=args.seed,
        max_adl_duration=args.max_adl_duration,
        files_txt=args.files_txt,
        workers=args.workers,
        metadata_only=args.metadata_only,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
