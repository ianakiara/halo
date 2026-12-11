"""S-text arm: one short English pose line per frame (stdlib). A copy of A3's pose_line / main_person / _mid
(skeleton/tools/skeleton_arm.py:20-62, which imports Pillow only for its drawing arm) so the scorer, the training-row builder and
the tests run without Pillow, plus the loader for A3's pose cache (pose_cache.py: POSE_DIR/<clip_id>.json -> frames with `k`,
`people` {score, box, kp}). Line example: "t=1.25s torso 78deg hips y0.81 box w/h 2.10 head below hips" or "t=1.25s no person".
Times are relative to the look start, like the frame labels (never clip-absolute). English/ASCII only."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

THR = 0.3


def main_person(entry: dict[str, Any]) -> dict[str, Any] | None:
    people = [p for p in entry.get("people", []) if p.get("score", 0) >= 0.5]
    return max(people, key=lambda p: p["score"] * p["box"][2] * p["box"][3]) if people else None


def _mid(kp, a, b, thr):
    pa, pb = kp[a], kp[b]
    pts = [q for q in (pa, pb) if q[2] >= thr]
    return (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)) if pts else None


def pose_line(t: float, entry: dict[str, Any], thr: float = THR, aspect: float = 16 / 9) -> str:
    p = main_person(entry)
    if p is None:
        return f"t={t:.2f}s no person"
    kp = p["kp"]
    sh = _mid(kp, "left_shoulder", "right_shoulder", thr)
    hp = _mid(kp, "left_hip", "right_hip", thr)
    parts = [f"t={t:.2f}s"]
    if sh and hp:  # angle of the hips->shoulders line from vertical, in pixel space (x scaled by the frame aspect)
        dx, dy = (sh[0] - hp[0]) * aspect, hp[1] - sh[1]
        parts.append(f"torso {abs(math.degrees(math.atan2(dx, dy))):.0f}deg")
    if hp:
        parts.append(f"hips y{hp[1]:.2f}")
    xs = [v[0] for v in kp.values() if v[2] >= thr]
    ys = [v[1] for v in kp.values() if v[2] >= thr]
    if len(xs) >= 3 and max(ys) > min(ys):
        parts.append(f"box w/h {(max(xs) - min(xs)) * aspect / (max(ys) - min(ys)):.2f}")
    if kp["nose"][2] >= thr and hp:
        parts.append("head below hips" if kp["nose"][1] > hp[1] else "head above hips")
    return " ".join(parts)


@lru_cache(maxsize=256)
def load_pose(pose_dir: str, clip_id: str) -> dict[int, dict[str, Any]]:
    """POSE_DIR/<clip_id>.json -> {k: frame entry}."""
    return {e["k"]: e for e in json.loads((Path(pose_dir) / f"{clip_id}.json").read_text(encoding="utf-8"))["frames"]}


def look_pose_lines(row: dict[str, Any], pose: dict[int, dict[str, Any]]) -> list[str]:
    """One line per frame of a windows row (frame_idx = k; frame_fps defaults to the 8 fps store). Same output as A3's
    skeleton_arm.look_lines. The cache holds one entry per store frame, so a missing k is an error, never a silent 'no person'."""
    fps = float(row.get("frame_fps", 8.0))
    missing = [k for k in row["frame_idx"] if k not in pose]
    if missing:
        raise KeyError(
            f"pose cache has no entry for frames {missing[:5]} of clip {row.get('clip_id')} (look {row.get('id')})"
        )
    return [pose_line(k / fps - float(row["t0"]), pose[k]) for k in row["frame_idx"]]
