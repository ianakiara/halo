"""Owner labels for the tuner and the analysis: D/data labels plus A4's owner overlay (stdlib).

The overlay (D/data/label_queue/owner_overlay, built by apply_owner.py; OVERLAY.json carries the sha256 of every output file, checked on
load) holds the owner's answers: fall_answers.jsonl (B: native fall spans confirmed or not, optional owner fall start), fall_starts.jsonl
(C: fall start of each CAUCAFall fall clip), floor_answers.jsonl (A: on the floor at a moment). This module turns them into
  * clip spans: B fall_span rows replace [a, b] inside the clip's spans (same operation as apply_owner.spans_new: cut [a, b], add it back
    when the owner said yes); C sets the CAUCAFall clip's span to [fall start, clip end] (was the whole clip), which gives time-to-alert on
    `outside`. Spans that touch are merged; `fall_events` are rebuilt aligned with the spans (an event whose span did not change is kept,
    a changed span gets outcome "unknown").
  * look labels: a look whose [t0, t1] overlaps the base spans differently from the owner spans (overlap > 1 ms, apply_owner's rule) is
    relabelled fall / not_fall; every other look keeps its label.
Scope: splits screen, dev and outside only (train stays on the pod store, sealed is never touched). Margins are unchanged.
b_start "span" (default, matches A4's CHANGES.json window counts): a yes row adds [a, b]; "owner": adds [owner fall start, b] when the owner's
start lies inside [a, b] (time-to-alert from the owner's start). C spans come from A4's outside_fall_spans.jsonl when present (fall start to
clip end), else from fall_starts.jsonl by the same rule.
a_mode (A answers -> the per-look down_now of the stage-2 evaluation): "off" leaves down_now untouched; floor_only, include_going_down and
per_item read A4's per-frame floor_labels__<mode>.jsonl ({"clip_id", "k", "on_floor"} rows, owner answers over the teacher floor points) and
recompute a look's down_now as A4's build_windows does (floor_at on the look's last frame, else the native posture). "auto" (default) takes
OVERLAY.json's own a_mode, so the default becomes per_item the moment A4 switches the manifest to it (LEDGER 15: section A per item, "A-13 is a
fall, A-14 is sitting on the floor, not a fall"). A mode without its floor_labels file fails loudly. A fall_clip row answered yes (a fall in a
daily-activity clip) has no span rule yet and raises.
filter_drop.json (A4, owner LEDGER 16: A is filter-only, no relabeling): window ids whose floor truth is unreliable; they stay in the alert stream but
leave the look AUROC, the floor_no_fall cases and the stage-2 labels (`--keep-dropped` turns that off). B and C stay owner-wins.
C pre-start window: an alert up to c_lead_s (1.5 s) before the owner's fall-start mark counts as a catch with time-to-alert <= 0."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

EPS = 1e-3
OWNER_SPLITS = ("screen", "dev", "outside")
A_MODES = ("auto", "off", "floor_only", "include_going_down", "per_item")
B_STARTS = ("span", "owner")
C_LEAD_S = 1.5  # A4: the owner's CAUCAFall fall-start marks lag the visible fall by 0.1-1.3 s
DEFAULT_OVERLAY = (
    Path.home() / "workspace/artifacts/agent-center/gemma-fall-stream_2026-12-10/data/label_queue/owner_overlay"
)
_OUTPUTS = ("fall_answers.jsonl", "fall_starts.jsonl", "floor_answers.jsonl", "CHANGES.json")
_WIN = re.compile(r"^W(\d+(?:\.\d+)?)_")
_CFG = re.compile(r"^W(\d+(?:\.\d+)?)_F(\d+)_")
BASE_FPS, FLOOR_EXACT, FLOOR_GAP = 8.0, 0.07, 1.0  # A4's build_windows.py:65-66 and BASE_FPS


def floor_at(points: list, t: float):
    """Copy of build_windows.floor_at (data/build_windows.py:296-310): a point within FLOOR_EXACT of t, else the common label of the two
    neighbouring points when they agree and lie no more than FLOOR_GAP apart; None = no answer here."""
    if not points:
        return None
    hit = [(abs(pt - t), lab) for pt, lab in points if abs(pt - t) <= FLOOR_EXACT]
    if hit:
        return (min(hit, key=lambda h: h[0])[1],)
    before = [p for p in points if p[0] < t]
    after = [p for p in points if p[0] > t]
    if before and after:
        a, b = max(before), min(after)
        if a[1] is not None and a[1] == b[1] and b[0] - a[0] <= FLOOR_GAP + 1e-9:
            return (a[1],)
    return None


def frame_idx(t0: float, w: float, f: int, k_count: int) -> list[int]:
    """Copy of build_windows.frame_idx (:313-315): base-store index of each of a window's F frame centres."""
    return [
        min(k_count - 1, max(0, int(math.floor((t0 + (j + 0.5) * w / f) * BASE_FPS + 0.5 + 1e-6)))) for j in range(f)
    ]


def _posture_module(data_dir: Path):
    spec = importlib.util.spec_from_file_location("owner_posture", data_dir / "posture.py")
    if spec is None or spec.loader is None or not (data_dir / "posture.py").exists():
        raise FileNotFoundError(f"{data_dir}/posture.py (A4's native posture rule) is needed to recompute down_now")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def overlaps(spans, a: float, b: float) -> bool:
    return any(min(b, y) - max(a, x) > EPS for x, y in spans)


def _cut(spans: list[list[float]], a: float, b: float) -> list[list[float]]:
    out = []
    for x, y in spans:
        if y <= a or x >= b:
            out.append([x, y])
            continue
        if x < a:
            out.append([x, a])
        if y > b:
            out.append([b, y])
    return out


def _merge(spans: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for x, y in sorted(spans):
        if out and x <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], y)
        else:
            out.append([x, y])
    return out


def look_window(look_id: str, t1: float) -> tuple[float, float]:
    """(t0, t1) of a look from its id '<cfg>|<clip>|<t0>' (cfg W<seconds>_F<frames>_...); checked against t1 so a changed id format fails."""
    m = _WIN.match(look_id)
    if not m:
        raise ValueError(f"cannot read the window length from look id {look_id!r}")
    t0 = float(look_id.rsplit("|", 1)[-1])
    if abs(t0 + float(m.group(1)) - t1) > EPS:
        raise ValueError(f"look id {look_id!r}: t0 + W = {t0 + float(m.group(1))} but t1 = {t1}")
    return t0, t1


class OwnerLabels:
    def __init__(self, overlay_dir: Path | str | None = None, b_start: str = "span", a_mode: str = "auto",
                 splits: tuple[str, ...] = OWNER_SPLITS, c_lead_s: float = C_LEAD_S, filter_drop: bool = True) -> None:  # fmt: skip
        if b_start not in B_STARTS:
            raise ValueError(f"b_start must be one of {B_STARTS}")
        if a_mode not in A_MODES:
            raise ValueError(f"a_mode must be one of {A_MODES}")
        self.dir = Path(overlay_dir) if overlay_dir else DEFAULT_OVERLAY
        if not (self.dir / "OVERLAY.json").exists():
            raise FileNotFoundError(f"owner overlay not found at {self.dir} (pass --overlay DIR, or --labels base)")
        self.manifest = json.loads((self.dir / "OVERLAY.json").read_text(encoding="utf-8"))
        self.manifest_sha256 = _sha(self.dir / "OVERLAY.json")
        missing = [n for n in _OUTPUTS if n not in self.manifest["outputs"]]
        if missing:
            raise ValueError(f"OVERLAY.json lists no outputs {missing}")
        for name, want in self.manifest["outputs"].items():  # every listed output must match its sha256
            if _sha(self.dir / name) != want:
                raise ValueError(
                    f"overlay file {name} does not match OVERLAY.json (sha256 differs): rebuild with apply_owner.py"
                )
        if a_mode == "auto":
            a_mode = self.manifest.get("a_mode", "off")
        self.b_start, self.a_mode, self.splits, self.c_lead_s = b_start, a_mode, tuple(splits), float(c_lead_s)
        self.drop_ids: set[str] = set()
        if (
            filter_drop and (self.dir / "filter_drop.json").exists()
        ):  # A4's A filter list (owner LEDGER 16): windows whose floor truth is unreliable
            wid = json.loads((self.dir / "filter_drop.json").read_text(encoding="utf-8"))["window_ids"]
            self.drop_ids = {i for sp in self.splits for i in wid.get(sp, [])}
        self.fall_answers = sorted(_rows(self.dir / "fall_answers.jsonl"), key=lambda r: r["id"])
        self.fall_starts = {r["clip_id"]: r for r in _rows(self.dir / "fall_starts.jsonl")}
        self.floor: dict[str, list[tuple[float, Any]]] = {}
        self.clip_info: dict[str, tuple[int, list]] = {}
        self.owner_floor_clips: set[str] = set()
        self._posture = None
        if a_mode != "off":
            f = self.dir / f"floor_labels__{a_mode}.jsonl"
            if not f.exists():
                raise FileNotFoundError(f"a_mode {a_mode!r} needs {f} (A4 writes it); use a_mode off")
            data_dir = self.dir.parents[1]
            owner = {(r["clip_id"], r["k"]): r["on_floor"] for r in _rows(f)}
            for r in _rows(data_dir / "teacher_floor" / "floor_points.jsonl"):
                self.floor.setdefault(r["clip_id"], []).append(
                    (r["k"] / BASE_FPS, owner.get((r["clip_id"], r["k"]), r["label"]))
                )
            for k in self.floor:
                self.floor[k].sort()
            self.owner_floor_clips = {c for c, _ in owner}
            self._posture = _posture_module(data_dir)
        self.fall_spans_outside = {r["clip_id"]: r for r in _rows(self.dir / "outside_fall_spans.jsonl")} \
            if (self.dir / "outside_fall_spans.jsonl").exists() else {}  # fmt: skip
        self.base_spans: dict[str, list[list[float]]] = {}
        self.new_spans: dict[str, list[list[float]]] = {}
        self.label_spans: dict[
            str, list[list[float]]
        ] = {}  # owner spans, C clips widened by c_lead_s: what a look is labelled against
        self.report: dict[str, Any] = {"b_applied": 0, "b_not_in_scope": 0, "c_applied": 0, "c_not_in_scope": 0, "clips_changed": [],
                                       "clips_flipped_to_fall": [], "clips_flipped_to_nofall": [], "looks_relabelled": 0}  # fmt: skip

    # ---- clips
    def clip_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Copies of the clip rows with owner spans and rebuilt fall_events for the clips in scope; other rows are returned as is."""
        by_clip: dict[str, list[dict[str, Any]]] = {}
        for r in self.fall_answers:
            by_clip.setdefault(r["clip_id"], []).append(r)
        have = {r["clip_id"]: r for r in rows}
        for cid, rs in by_clip.items():
            for _r in rs:
                if cid in have and have[cid]["split"] in self.splits:
                    self.report["b_applied"] += 1
                else:
                    self.report["b_not_in_scope"] += 1
        out = []
        for row in rows:
            cid = row["clip_id"]
            if row["split"] in self.splits and "n_frames" in row:
                self.clip_info[cid] = (int(row["n_frames"]), row.get("posture") or [])
            if row["split"] not in self.splits or (cid not in by_clip and cid not in self.fall_starts):
                out.append(row)
                continue
            spans = [[float(s), float(e)] for s, e in row["fall_spans"]]
            events = row.get("fall_events")
            new = copy.deepcopy(spans)
            origin = {}
            for r in by_clip.get(cid, []):
                if r["kind"] != "fall_span":
                    if r["fall"]:
                        raise ValueError(
                            f"{r['id']}: a fall in a daily-activity clip (fall_clip yes) has no span rule yet"
                        )
                    continue
                a, b = r["span"]
                new = _cut(new, a, b)
                if r["fall"]:
                    s0 = r.get("fall_start_t")
                    s = s0 if (self.b_start == "owner" and s0 is not None and a - EPS <= s0 <= b + EPS) else a
                    new.append([s, b])
                    origin[(s, b)] = r["id"]
            if cid in self.fall_starts:
                c = self.fall_starts[cid]
                dur = float(row["duration"])
                if not row["fall_spans"]:
                    raise ValueError(f"{c['id']}: C fall start for {cid} but the clip has no fall span")
                if not (0 <= c["fall_start_t"] <= dur + EPS):
                    raise ValueError(f"{c['id']}: fall start {c['fall_start_t']} outside the clip (0..{dur})")
                new = [[float(c["fall_start_t"]), dur]]
                if (
                    cid in self.fall_spans_outside
                ):  # A4's per-clip spans (fall start to clip end) win over the rule above
                    o = self.fall_spans_outside[cid]
                    if len(o["fall_spans"]) != 1 or abs(o["fall_spans"][0][0] - c["fall_start_t"]) > EPS:
                        raise ValueError(f"{cid}: outside_fall_spans.jsonl disagrees with fall_starts.jsonl")
                    new = [[float(o["fall_spans"][0][0]), float(o["fall_spans"][0][1])]]
                origin[(new[0][0], new[0][1])] = c["id"]
                self.report["c_applied"] += 1
            new = _merge(new)
            is_c = cid in self.fall_starts
            same = [[round(x, 6), round(y, 6)] for x, y in new] == [[round(x, 6), round(y, 6)] for x, y in spans]
            if same and not (is_c and self.c_lead_s > 0):
                out.append(row)
                continue
            self.base_spans[cid], self.new_spans[cid] = spans, new
            self.label_spans[cid] = [[max(0.0, x - self.c_lead_s), y] for x, y in new] if is_c else new
            self.report["clips_changed"].append(cid)
            if not spans and new:
                self.report["clips_flipped_to_fall"].append(cid)
            if spans and not new:
                self.report["clips_flipped_to_nofall"].append(cid)
            r2 = dict(row)
            r2["fall_spans"] = [[round(x, 6), round(y, 6)] for x, y in new]
            r2["fall_events"] = [self._event(s, e, spans, events, origin) for s, e in new]
            r2["labels"] = "owner"
            if is_c and self.c_lead_s > 0:
                r2["lead_s"] = self.c_lead_s
            out.append(r2)
        self.report["c_not_in_scope"] = len(self.fall_starts) - self.report["c_applied"]
        return out

    @staticmethod
    def _event(s: float, e: float, base_spans, base_events, origin) -> dict[str, Any]:
        for i, (x, y) in enumerate(base_spans):
            if abs(x - s) < EPS and abs(y - e) < EPS and base_events and i < len(base_events) and base_events[i]:
                return base_events[i]
        return {"fall_start": s, "fall_end": e, "outcome": "unknown", "up_t": None, "owner_item": origin.get((s, e))}

    # ---- looks
    def relabel(self, clip_id: str, look_id: str, t1: float, base_label: str) -> str:
        """The look's label under the owner spans (the base label when the clip is unchanged or the overlap answer is the same)."""
        if clip_id not in self.label_spans:
            return base_label
        t0, t1 = look_window(look_id, t1)
        old, new = overlaps(self.base_spans[clip_id], t0, t1), overlaps(self.label_spans[clip_id], t0, t1)
        if old == new:
            return base_label
        self.report["looks_relabelled"] += 1
        return "fall" if new else "not_fall"

    def down_now_for(self, look_id: str, base: Any) -> Any:
        """down_now of a look under a_mode: unchanged for off and for clips without owner floor answers; else A4's rule on the
        owner-updated floor points (floor_at on the look's last frame, else the native posture)."""
        if self.a_mode == "off":
            return base
        clip_id = look_id.split("|")[1] if look_id.count("|") >= 2 else None
        if clip_id not in self.owner_floor_clips or clip_id not in self.clip_info:
            return base
        m = _CFG.match(look_id)
        if not m:
            raise ValueError(f"cannot read W and F from look id {look_id!r}")
        t0, k_count = float(look_id.rsplit("|", 1)[-1]), self.clip_info[clip_id][0]
        tl = frame_idx(t0, float(m.group(1)), int(m.group(2)), k_count)[-1] / BASE_FPS
        fl = floor_at(self.floor.get(clip_id, []), tl)
        return fl[0] if fl is not None else self._posture.down_now(self.clip_info[clip_id][1], tl)[0]

    def dropped(self, look_id: str) -> bool:
        """A4's filter list: the look stays in the stream (alerts need every look) but leaves look-level labels, the floor cases and
        the stage-2 labels."""
        return look_id in self.drop_ids

    def provenance(self) -> dict[str, Any]:
        return {"labels": "owner", "overlay_manifest_sha256": self.manifest_sha256, "overlay_dir": str(self.dir), "b_start": self.b_start,
                "a_mode": self.a_mode, "c_lead_s": self.c_lead_s, "filter_drop_ids": len(self.drop_ids), "splits": list(self.splits), "owner_labels_sha256": _sha(Path(__file__)),
                "report": {k: (v if not isinstance(v, list) else len(v)) for k, v in self.report.items()}}  # fmt: skip
