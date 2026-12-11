"""Decision-rule tuner and clip metrics (CPU, stdlib only).

Input: dense margins (margins_<arm>_<cfg>_<split>.jsonl, a look every 0.25 s) + clips_<split>.jsonl (SCHEMA.md).
A rule = (stride, k of n, threshold): the stream is read every `stride` s (a sub-sample of the dense looks, every phase
averaged unless --phase 0), an alert fires when k of the last n looks have margin >= threshold, then stays latched until
`clear_s` s pass without a high look (Vigil's ALERT -> CLEAR hold, decision.py in the showcase engine).
  tune : sweep stride x k-of-n x threshold on the TUNING split only, pick by the DAG pick rule, write rule.json
  apply: run a frozen rule.json on another split (alerts come from margins alone; labels only score them afterwards)
  pick : rank arms (tune outputs) by the same pick rule
Clip metrics: a fall clip is caught if an alert fires inside [fall start, fall end + tol_s]; any alert in a no-fall clip
is a false alarm; clip F1 = F1 of (caught, false-alarm clips); false alarms per monitored hour count alert events outside
every fall window; time to alert = alert time - fall start (median); look-level AUROC over all dense looks.
Clip-bootstrap 95% CIs (resampling clips, seed 0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STRIDES = (0.25, 0.5, 0.75, 1.0)
KOFN = ((1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (3, 5), (4, 6))
TOL_S = 2.0
CLEAR_S = 10.0
EPS = 1e-6

Series = dict[str, list[tuple[float, float]]]  # clip_id -> [(t1, margin)] sorted; carries NO labels


@dataclass(frozen=True)
class Rule:
    """stride/k/n/thr as before. startup: "full" = no vote before n looks are seen since the stream start or the last
    re-arm (offline eval_vote.py voted(): the semantics of Vigil's gated 27/38 baseline); "partial" = vote on the looks seen
    so far (online decision.py deque, fires at look 2 of 2-of-3: GMDCSA replay 27 -> 28/38). strong: None, or one look >=
    this bar alerts on its own (PREREG 82 R82), whatever the startup."""

    stride: float
    k: int
    n: int
    thr: float
    clear_s: float = CLEAR_S
    tol_s: float = TOL_S
    startup: str = "full"
    strong: float | None = None


# ----------------------------------------------------------------------------------------------------- loading
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_margins(paths: list[Path], relabel=None, skip=None) -> tuple[Series, dict[str, list[int]]]:
    """(series without labels, look labels per clip aligned to the series: 1 fall / 0 not_fall).
    relabel(clip_id, look_id, t1, label) -> label: the owner overlay's look labels (OwnerLabels.relabel); None keeps the file's labels.
    skip(look_id) -> bool: A4's filter list; the look stays in the series but its label is None and leaves the look-level AUROC."""
    pts: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    seen: set[str] = set()
    for p in paths:
        for r in read_jsonl(p):
            m, t = float(r["margin"]), float(r["t1"])
            if not (math.isfinite(m) and math.isfinite(t)):
                raise ValueError(f"{p}: non-finite margin or time in {r.get('id')}")
            if r["label"] not in ("fall", "not_fall"):
                raise ValueError(f"{p}: bad label {r['label']!r}")
            if relabel is not None:
                r = {**r, "label": relabel(r["clip_id"], r["id"], t1=float(r["t1"]), base_label=r["label"])}
            if r["id"] in seen:
                raise ValueError(f"duplicate look id {r['id']}")
            seen.add(r["id"])
            pts[r["clip_id"]].append(
                (t, m, None if (skip is not None and skip(r["id"])) else int(r["label"] == "fall"))
            )
    series: Series = {}
    labels: dict[str, list[int]] = {}
    for clip, rows in pts.items():
        rows.sort()
        series[clip] = [(t, m) for t, m, _ in rows]
        labels[clip] = [y for _, _, y in rows]
    return series, labels


def load_clips(path: Path, owner=None) -> dict[str, dict[str, Any]]:
    """Clips with fall spans. owner (owner_labels.OwnerLabels) replaces the spans and fall_events of the clips the owner overlay covers
    (screen, dev, outside) and sets labels="owner" on them."""
    clips = {}
    rows = read_jsonl(path)
    if owner is not None:
        rows = owner.clip_rows(rows)
    for r in rows:
        clips[r["clip_id"]] = {"split": r["split"], "duration": float(r["duration"]),
                               "fall_spans": [(float(s), float(e)) for s, e in r["fall_spans"]]}  # fmt: skip
        if (
            r.get("fall_events") is not None
        ):  # A4's events aligned with the spans (the owner overlay rebuilds them for the clips it changes)
            clips[r["clip_id"]]["fall_events"] = r["fall_events"]
        if r.get("labels") == "owner":
            clips[r["clip_id"]]["labels"] = "owner"
        if r.get("lead_s"):
            clips[r["clip_id"]]["lead_s"] = float(r["lead_s"])
    return clips


def add_label_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--labels",
        choices=("base", "owner"),
        default="owner",
        help="owner (default): D/data labels plus the owner overlay for screen, dev and outside; base: D/data only",
    )
    p.add_argument(
        "--overlay", type=Path, default=None, help="owner overlay dir (default: D/data/label_queue/owner_overlay)"
    )
    p.add_argument(
        "--keep-dropped",
        action="store_true",
        help="keep A4's filter_drop.json windows in the look AUROC / floor cases / stage-2 labels",
    )
    p.add_argument(
        "--c-lead-s",
        type=float,
        default=1.5,
        help="owner C clips (outside): an alert up to this many s before the owner's fall-start mark counts as a catch with time-to-alert <= 0",
    )
    p.add_argument(
        "--b-start",
        choices=("span", "owner"),
        default="span",
        help="a confirmed fall span starts at the span start (default, as A4's window counts) or at the owner's fall start",
    )
    p.add_argument(
        "--a-mode",
        choices=("auto", "off", "floor_only", "include_going_down", "per_item"),
        default="auto",
        help="owner floor answers -> down_now: auto = per_item once A4's down_now_per_item.jsonl exists, else off (down_now untouched)",
    )


def owner_from_args(a: argparse.Namespace):
    """OwnerLabels for --labels owner, None for base."""
    if getattr(a, "labels", "owner") == "base":
        return None
    import owner_labels  # noqa: PLC0415

    return owner_labels.OwnerLabels(
        a.overlay, a.b_start, a.a_mode, c_lead_s=a.c_lead_s, filter_drop=not a.keep_dropped
    )


def label_note(owner) -> dict[str, Any]:
    return {"labels": "base"} if owner is None else owner.provenance()


def dense_step(series: Series) -> float:
    counts: dict[float, int] = defaultdict(int)
    for pts in series.values():
        for (a, _), (b, _) in zip(pts, pts[1:], strict=False):
            counts[round(b - a, 4)] += 1
    if not counts:
        raise ValueError("need at least two looks in a clip")
    return max(counts, key=counts.get)


def ratio_for(stride: float, step: float) -> int:
    r = stride / step
    if abs(r - round(r)) > 1e-6 or round(r) < 1:
        raise ValueError(f"stride {stride} is not a multiple of the dense step {step}")
    return int(round(r))


def usable_strides(step: float, strides) -> tuple[list[float], list[float]]:
    """(strides that are whole multiples of the margins' step, the ones skipped). 0.5 s margins keep 0.5 and 1.0."""
    ok, skipped = [], []
    for s in strides:
        r = s / step
        (ok if abs(r - round(r)) < 1e-6 and round(r) >= 1 else skipped).append(s)
    if not ok:
        raise ValueError(f"no stride in {list(strides)} is a multiple of the margins' step {step}")
    return ok, skipped


# ----------------------------------------------------------------------------------------------------- the rule
def alert_events(times: list[float], margins: list[float], rule: Rule) -> list[float]:
    """Alert episodes of the rule on one stream (times of the ALERT transitions). Uses margins and times only (no labels
    exist here). The state machine is Vigil's decision.py Decision.step (copy: _ref/vigil/decision.py, parity-tested):
    a vote of k of the last n looks >= thr, or one look >= rule.strong, enters ALERT; ALERT holds until clear_s seconds
    without a look >= thr, then the vote buffer is emptied (re-arm: with startup "full" it needs n fresh looks)."""
    thr, k, n, clear_s, strong, full = rule.thr, rule.k, rule.n, rule.clear_s, rule.strong, rule.startup == "full"
    if rule.startup not in ("full", "partial"):
        raise ValueError("startup must be full or partial")
    top = max(margins, default=-math.inf)
    if top < thr and (strong is None or top < strong):
        return []
    events: list[float] = []
    recent: list[bool] = []
    seen, alert, last_high = 0, False, 0.0
    for t, m in zip(times, margins, strict=False):
        high = m >= thr
        recent.append(high)
        seen += 1
        if len(recent) > n:
            recent.pop(0)
        if alert:
            if high:
                last_high = t
            if t - last_high >= clear_s - EPS:
                alert, seen = False, 0
                recent.clear()
        elif (sum(recent) >= k and (not full or seen >= n)) or (strong is not None and m >= strong):
            events.append(t)
            alert, last_high = True, t
    return events


def clip_outcome(
    events: list[float], spans: list[tuple[float, float]], tol_s: float, duration: float, lead_s: float = 0.0
) -> dict[str, Any]:
    """lead_s (owner C clips): the owner's fall-start mark lags the visible fall by 0.1-1.3 s, so an alert up to lead_s before the span start
    counts as a catch (time-to-alert <= 0), never as a false alarm; `pre_start` counts those alerts. Other clips use lead_s 0."""
    hit = lambda t, s, e: s - lead_s - EPS <= t <= e + tol_s + EPS  # noqa: E731
    inside = [(t, s) for t in events for (s, e) in spans if hit(t, s, e)]
    outside = [t for t in events if not any(hit(t, s, e) for s, e in spans)]
    tta = min(t - s for t, s in inside) if inside else None
    pre = [t for t in outside if spans and t < min(s for s, _ in spans)]
    pre_start = [t for t in events if lead_s > 0 and any(s - lead_s - EPS <= t < s - EPS for s, _ in spans)]
    return {"is_fall": bool(spans), "caught": 1.0 if inside else 0.0, "tta": tta, "fa_events": float(len(outside)),
            "fa_clip": 1.0 if (not spans and events) else 0.0, "hours": duration / 3600.0,
            "pre_onset": float(len(pre)), "episodes": float(len(events)), "pre_start": float(len(pre_start))}  # fmt: skip


def prepare(
    series: Series, step: float, stride: float, phases: str
) -> dict[tuple[str, int], tuple[list[float], list[float]]]:
    ratio = ratio_for(stride, step)
    out = {}
    for clip, pts in series.items():
        for ph in range(ratio) if phases == "mean" else (0,):
            sub = pts[ph::ratio]
            out[(clip, ph)] = ([t for t, _ in sub], [m for _, m in sub])
    return out


def outcomes_for(rule: Rule, prepared, clips) -> dict[str, dict[str, Any]]:
    """Per-clip outcome averaged over phases."""
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (clip, _ph), (ts, ms) in prepared.items():
        c = clips[clip]
        per[clip].append(
            clip_outcome(alert_events(ts, ms, rule), c["fall_spans"], rule.tol_s, c["duration"], c.get("lead_s", 0.0))
        )
    out = {}
    for clip, lst in per.items():
        tt = [o["tta"] for o in lst if o["tta"] is not None]
        out[clip] = {"is_fall": lst[0]["is_fall"], "hours": lst[0]["hours"],
                     "caught": sum(o["caught"] for o in lst) / len(lst),
                     "fa_events": sum(o["fa_events"] for o in lst) / len(lst),
                     "fa_clip": sum(o["fa_clip"] for o in lst) / len(lst),
                     "pre_onset": sum(o["pre_onset"] for o in lst) / len(lst),
                     "episodes": sum(o["episodes"] for o in lst) / len(lst),
                     "pre_start": sum(o["pre_start"] for o in lst) / len(lst),
                     "tta": sum(tt) / len(tt) if tt else None}  # fmt: skip
    return out


def weighted_median(vals: list[float], wts: list[float]) -> float | None:
    pairs = sorted((v, w) for v, w in zip(vals, wts, strict=False) if w > 0)
    total = sum(w for _, w in pairs)
    if not pairs:
        return None
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2 - 1e-12:
            return v
    return pairs[-1][0]


def summarize(outcomes: dict[str, dict[str, Any]], weights: dict[str, float] | None = None) -> dict[str, Any]:
    w = weights or {c: 1.0 for c in outcomes}
    nf = sum(w.get(c, 0) for c, o in outcomes.items() if o["is_fall"])
    nn = sum(w.get(c, 0) for c, o in outcomes.items() if not o["is_fall"])
    tp = sum(w.get(c, 0) * o["caught"] for c, o in outcomes.items() if o["is_fall"])
    fp = sum(w.get(c, 0) * o["fa_clip"] for c, o in outcomes.items() if not o["is_fall"])
    hours = sum(w.get(c, 0) * o["hours"] for c, o in outcomes.items())
    events = sum(w.get(c, 0) * o["fa_events"] for c, o in outcomes.items())
    rec = tp / nf if nf else None
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if rec is not None and (prec + rec) > 0 else 0.0
    tv = [(o["tta"], w.get(c, 0) * o["caught"]) for c, o in outcomes.items() if o["is_fall"] and o["tta"] is not None]
    return {"fall_clips": nf, "caught": tp, "recall": rec, "nofall_clips": nn, "fa_clips": fp,
            "fa_clip_rate": fp / nn if nn else None, "precision": prec, "f1": f1,
            "fa_per_hour": events / hours if hours else None, "monitored_hours": hours,
            "alert_episodes": sum(w.get(c, 0) * o["episodes"] for c, o in outcomes.items()),
            "pre_onset_alerts": sum(w.get(c, 0) * o["pre_onset"] for c, o in outcomes.items()),
            "pre_start_alerts": sum(w.get(c, 0) * o.get("pre_start", 0.0) for c, o in outcomes.items()),
            "caught_before_start": sum(w.get(c, 0) * o["caught"] for c, o in outcomes.items() if o["is_fall"] and o["tta"] is not None and o["tta"] <= 0),
            "median_tta_s": weighted_median([v for v, _ in tv], [x for _, x in tv])}  # fmt: skip


def auroc_groups(series: Series, labels: dict[str, list[int]]) -> list[list[tuple[tuple[str, int], int]]]:
    """Looks grouped by margin value (ascending), as ((clip, label), count): built once, reused by every bootstrap draw."""
    groups: dict[float, dict[tuple[str, int], int]] = defaultdict(lambda: defaultdict(int))
    for clip, pts in series.items():
        for (_, m), y in zip(pts, labels[clip], strict=False):
            if y is not None:
                groups[m][(clip, y)] += 1
    return [list(groups[m].items()) for m in sorted(groups)]


def auroc_from_groups(groups, weights: dict[str, float] | None = None) -> float | None:
    neg_below = pos = neg = num = 0.0
    for group in groups:
        gp = gn = 0.0
        for (clip, y), cnt in group:
            wt = cnt * (1.0 if weights is None else weights.get(clip, 0))
            if y:
                gp += wt
            else:
                gn += wt
        num += gp * (neg_below + 0.5 * gn)
        neg_below += gn
        pos += gp
        neg += gn
    return num / (pos * neg) if pos and neg else None


def auroc(series: Series, labels: dict[str, list[int]], weights: dict[str, float] | None = None) -> float | None:
    """Look-level AUROC over all dense looks (tie-aware); weights = clip multiplicities for the bootstrap."""
    return auroc_from_groups(auroc_groups(series, labels), weights)


# ----------------------------------------------------------------------------------------------------- bootstrap
def bootstrap(
    outcomes, series, labels, n_boot: int, seed: int = 0, with_auroc: bool = True
) -> dict[str, list[float | None]]:
    rng = random.Random(seed)
    clips = sorted(outcomes)
    groups = auroc_groups(series, labels) if with_auroc else None
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        w: dict[str, float] = defaultdict(float)
        for c in rng.choices(clips, k=len(clips)):
            w[c] += 1.0
        s = summarize(outcomes, w)
        s["auroc"] = auroc_from_groups(groups, w) if with_auroc else None
        for key in ("recall", "fa_clip_rate", "precision", "f1", "fa_per_hour", "median_tta_s", "auroc"):
            if s[key] is not None:
                samples[key].append(s[key])
    ci = {}
    for key, vals in samples.items():
        vals.sort()
        ci[key] = [
            round(vals[int(0.025 * (len(vals) - 1))], 4),
            round(vals[int(math.ceil(0.975 * (len(vals) - 1)))], 4),
        ]
    return ci


# ----------------------------------------------------------------------------------------------------- tuning
def sort_key(m: dict[str, Any]) -> tuple:
    """DAG pick rule: F1 up, then fewer false alarms (clips, then per hour), then shorter median time to alert."""
    tta = m["median_tta_s"] if m["median_tta_s"] is not None else 1e9
    return (-round(m["f1"], 9), round(m["fa_clips"], 9), round(m["fa_per_hour"] or 0.0, 9), round(tta, 9))


def threshold_grid(series: Series, step: float) -> list[float]:
    vals = sorted(m for pts in series.values() for _, m in pts)
    lo, hi = vals[int(0.005 * (len(vals) - 1))], vals[-1]
    first = math.floor(lo / step) * step
    n = int(math.ceil((hi - first) / step)) + 1
    return [round(first + i * step, 6) for i in range(n)]


STRONG_STEP = 0.125  # Vigil's output step: the strong bar is one step above the highest tuning negative (PREREG 82)


def strong_bar(series: Series, clips) -> float | None:
    """One output step above the highest look of any no-fall tuning clip (prereg82.md: +3.625 + 0.125 = +3.75)."""
    vals = [m for c, pts in series.items() if not clips[c]["fall_spans"] for _, m in pts]
    return max(vals) + STRONG_STEP if vals else None


def plateau_thr(scored: list[tuple[float, tuple]]) -> tuple[float, list[float]]:
    """(middle threshold, [lo, hi]) of the widest contiguous run of grid thresholds that tie on the best key."""
    best = min(k for _, k in scored)
    runs: list[list[float]] = []
    prev = -2
    for i, (thr, key) in enumerate(scored):
        if key == best:
            if i == prev + 1:
                runs[-1].append(thr)
            else:
                runs.append([thr])
            prev = i
    run = max(runs, key=len)
    return run[len(run) // 2], [run[0], run[-1]]


def threshold_band(
    scored: list[tuple[float, dict[str, dict[str, Any]]]], n_boot: int, seed: int = 0
) -> list[float] | None:
    """90% band [5%, 95%] of the line over clip-bootstrap re-tunings (Vigil: the hub line's band was +1.1..+3.0 on one
    video). scored = [(thr, per-clip outcomes)] of one rule shape."""
    if not n_boot or not scored:
        return None
    rng, clips = random.Random(seed), sorted(scored[0][1])
    picks = []
    for _ in range(n_boot):
        w: dict[str, float] = defaultdict(float)
        for c in rng.choices(clips, k=len(clips)):
            w[c] += 1.0
        picks.append(plateau_thr([(thr, sort_key(summarize(oc, w))) for thr, oc in scored])[0])
    picks.sort()
    return [picks[int(0.05 * (len(picks) - 1))], picks[int(math.ceil(0.95 * (len(picks) - 1)))]]


def tune(series: Series, clips, strides=STRIDES, kofn=KOFN, thr_step: float = 0.25, phases: str = "mean",
         clear_s: float = CLEAR_S, tol_s: float = TOL_S, startup: str = "full", strong: bool = True,
         band_boot: int = 200) -> list[dict[str, Any]]:  # fmt: skip
    """One row per (stride, k, n): the threshold chosen on THIS split, with its metrics, tie plateau and bootstrap band.
    With strong=True each shape is also tried as 'vote at the chosen line OR one look >= bar' (bar from the tuning
    negatives only, above the line); the variant replaces the plain vote only with a strictly better key."""
    step = dense_step(series)
    grid = threshold_grid(series, thr_step)
    bar = strong_bar(series, clips) if strong else None
    rows = []
    for stride in usable_strides(step, strides)[0]:
        prepared = prepare(series, step, stride, phases)
        for k, n in kofn:
            scored = []
            for thr in grid:
                oc = outcomes_for(Rule(stride, k, n, thr, clear_s, tol_s, startup, None), prepared, clips)
                scored.append((thr, summarize(oc), oc))
            thr, plateau = plateau_thr([(t, sort_key(m)) for t, m, _ in scored])
            m, sv = next(m for t, m, _ in scored if t == thr), None
            if (
                bar is not None and bar > thr
            ):  # R82: the chosen vote line stays; one look >= bar adds an alert (strictly better key only)
                mv = summarize(outcomes_for(Rule(stride, k, n, thr, clear_s, tol_s, startup, bar), prepared, clips))
                if sort_key(mv) < sort_key(m):
                    m, sv = mv, bar
            band = threshold_band([(t, oc) for t, _, oc in scored], band_boot)
            rows.append({"stride": stride, "k": k, "n": n, "thr": thr, "strong": sv, "plateau": plateau, "metrics": m,
                         "key": list(sort_key(m)), "band90": band, "band_width": None if band is None else round(band[1] - band[0], 4)})  # fmt: skip
    return rows


def pick_rule(rows: list[dict[str, Any]], stable: bool = True) -> dict[str, Any]:
    """Best row by the pick key. stable=True (Vigil's lesson: its line rested on one video): among rows within one fall
    clip of the best F1 (F1 effect of one clip ~ 0.5 / fall clips) and with no more false-alarm clips, take the one with
    the narrowest bootstrap band; then the key, the larger stride (less compute), the smaller n."""
    order = lambda r: (tuple(r["key"]), -r["stride"], r["n"])  # noqa: E731
    best = min(rows, key=order)
    f1, nf = best["metrics"].get("f1"), best["metrics"].get("fall_clips")
    if not stable or f1 is None or not nf:
        return best
    tol = 0.5 / nf
    near = [
        r for r in rows if r["metrics"]["f1"] >= f1 - tol and r["metrics"]["fa_clips"] <= best["metrics"]["fa_clips"]
    ]
    return min(near, key=lambda r: (r["band_width"] if r.get("band_width") is not None else math.inf,) + order(r))


def check_not_sealed(clips: dict[str, dict[str, Any]], what: str) -> None:
    if any(c["split"] == "sealed" for c in clips.values()):
        raise SystemExit(f"{what}: sealed clips never enter tuning")


def evaluate_frozen(rule: Rule, series: Series, labels: dict[str, list[int]], clips, phases: str = "mean",
                    n_boot: int = 1000, info=None) -> dict[str, Any]:  # fmt: skip
    """Apply a frozen rule: nothing here chooses anything from this split. Alerts come from margins and times only;
    spans and labels score them afterwards."""
    missing = sorted(set(series) - set(clips))
    if missing:
        raise ValueError(f"margins for clips missing from the clips file: {missing[:3]}")
    step = dense_step(series)
    prepared = prepare(series, step, rule.stride, phases)
    outcomes = outcomes_for(rule, prepared, {c: clips[c] for c in series})
    metrics = summarize(outcomes)
    metrics["auroc"] = auroc(series, labels)
    out = {
        "rule": asdict(rule),
        "metrics": metrics,
        "n_clips": len(series),
        "looks": sum(len(p) for p in series.values()),
    }
    if info is not None:
        out["floor_no_fall"] = floor_no_fall_cases(rule, series, info, phases)
    if n_boot:
        out["ci95"] = bootstrap(outcomes, series, labels, n_boot)
    out["per_clip"] = {
        c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()} for c, o in outcomes.items()
    }
    return out


def load_look_info(paths: list[Path], owner=None) -> dict[str, dict[float, tuple[int, int | None]]]:
    """clip -> {round(t1, 4): (fall label 0/1 under the chosen labels, down_now 0/1/None)} from the margins files (the scorer carries down_now)."""
    info: dict[str, dict[float, tuple[int, int | None]]] = defaultdict(dict)
    for p in paths:
        for r in read_jsonl(p):
            label = owner.relabel(r["clip_id"], r["id"], float(r["t1"]), r["label"]) if owner else r["label"]
            d = r.get("down_now")
            if owner is not None:
                d = owner.down_now_for(r["id"], d)
            if owner is not None and owner.dropped(r["id"]):
                d = None  # a dropped look is not a case
            info[r["clip_id"]][round(float(r["t1"]), 4)] = (int(label == "fall"), None if d is None else int(bool(d)))
    return info


def floor_no_fall_cases(rule: Rule, series: Series, info, phases: str = "mean") -> dict[str, Any]:
    """On the floor without a fall (sat or lay down on purpose: down_now true, label not_fall). Stage 2 never raises an alert (it only
    clears or escalates a stage-1 alert), so these are the stage-1 alerts, strong single look included, whose last look is such a look."""
    step = dense_step(series)
    prepared = prepare(series, step, rule.stride, phases)
    cases = {(c, t) for c, d in info.items() if c in series for t, (y, dn) in d.items() if dn == 1 and y == 0}
    per_clip: dict[str, list[float]] = defaultdict(list)
    for (clip, _ph), (ts, ms) in prepared.items():
        per_clip[clip].append(float(sum((clip, round(t, 4)) in cases for t in alert_events(ts, ms, rule))))
    hit = {c: sum(v) / len(v) for c, v in per_clip.items()}
    return {
        "looks": len(cases),
        "clips": len({c for c, _ in cases}),
        "alerts": sum(hit.values()),
        "clips_alerting": sum(1 for v in hit.values() if v > 0),
        "alerts_by_clip": {c: round(v, 3) for c, v in sorted(hit.items()) if v > 0},
    }


# ----------------------------------------------------------------------------------------------------- arm ranking
def matched_curve(
    series: Series, clips, shape: Rule, thr_step: float = 0.25
) -> list[tuple[float, dict[str, dict[str, Any]]]]:
    """Per-threshold clip outcomes of one fixed rule shape (the Vigil serving shape by default): the operating curve."""
    step = dense_step(series)
    prepared = prepare(series, step, shape.stride, "mean")
    return [(thr, outcomes_for(Rule(shape.stride, shape.k, shape.n, thr, shape.clear_s, shape.tol_s, shape.startup, None), prepared, clips))
            for thr in threshold_grid(series, thr_step)]  # fmt: skip


def catches_at(curve, max_fa: float, w: dict[str, float] | None = None) -> tuple[float, float | None]:
    """(most fall clips caught, the lowest line that gets it) among lines with at most max_fa false-alarm clips: catches at
    matched alarms (Vigil lesson: AUROC gains can cost stream catches, MCFD 81 -> 67)."""
    best, best_thr = -1.0, None
    for thr, oc in curve:
        s = summarize(oc, w)
        if s["fa_clips"] <= max_fa + 1e-9 and s["caught"] > best + 1e-9:
            best, best_thr = s["caught"], thr
    return max(best, 0.0), best_thr


def rank_arms(arms: dict[str, tuple[Series, dict[str, list[int]]]], clips, n_boot: int = 1000, seed: int = 0, top: int = 3,
              max_fa: float = 1.0, shape: Rule | None = None, thr_step: float = 0.25) -> list[dict[str, Any]]:  # fmt: skip
    """Rank arms (same looks, same clips) by fall clips caught at <= max_fa false-alarm clips on a fixed rule shape
    (default 0.5 s, 2 of 3), then by look-level AUROC. Paired clip-bootstrap 95% CIs of both and p_top = the share of
    draws in which the arm is among the best `top` by that same order. No rule is tuned beyond the line on the curve."""
    shape = shape or Rule(0.5, 2, 3, 0.0)
    curves = {a: matched_curve(s, clips, shape, thr_step) for a, (s, _) in arms.items()}
    groups = {a: auroc_groups(s, lab) for a, (s, lab) in arms.items()}
    pool = sorted(set().union(*[set(s) for s, _ in arms.values()]))
    point = {a: (catches_at(curves[a], max_fa)[0], auroc_from_groups(groups[a])) for a in arms}
    rng = random.Random(seed)
    draws: dict[str, list[tuple[float, float]]] = {a: [] for a in arms}
    in_top = {a: 0 for a in arms}
    for _ in range(n_boot):
        w: dict[str, float] = defaultdict(float)
        for c in rng.choices(pool, k=len(pool)):
            w[c] += 1.0
        vals = {a: (catches_at(curves[a], max_fa, w)[0], auroc_from_groups(groups[a], w)) for a in arms}
        if any(v[1] is None for v in vals.values()):
            continue
        for a, v in vals.items():
            draws[a].append(v)
        for a in sorted(vals, key=lambda x: (-vals[x][0], -vals[x][1]))[:top]:
            in_top[a] += 1

    def ci(xs: list[float]) -> list[float] | None:
        xs = sorted(xs)
        return (
            [round(xs[int(0.025 * (len(xs) - 1))], 4), round(xs[int(math.ceil(0.975 * (len(xs) - 1)))], 4)]
            if xs
            else None
        )

    out = []
    for a in arms:
        out.append({"arm": a, "catches": point[a][0], "catches_ci95": ci([d[0] for d in draws[a]]), "max_fa": max_fa,
                    "auroc": point[a][1], "auroc_ci95": ci([d[1] for d in draws[a]]), "p_top": in_top[a] / max(1, len(draws[a])),
                    "fall_clips": sum(1 for c in arms[a][0] if clips[c]["fall_spans"]), "looks": sum(len(p) for p in arms[a][0].values())})  # fmt: skip
    out.sort(key=lambda r: (-r["catches"], -(r["auroc"] or 0)))
    return out


def answer_on_top_rate(path: Path) -> float | None:
    rows = read_jsonl(path)
    flags = [r["top_is_answer"] for r in rows if "top_is_answer" in r]
    return sum(map(bool, flags)) / len(flags) if flags else None


def cmd_rank(a: argparse.Namespace) -> int:
    owner = owner_from_args(a)
    clips = load_clips(a.clips, owner)
    check_not_sealed(clips, "rank")
    arms = {}
    for p in a.margins:
        series, labels = load_margins([p], owner.relabel if owner else None, owner.dropped if owner else None)
        keep = [c for c in series if c in clips]
        arms[p.name.removeprefix("margins_").removesuffix(".jsonl")] = (
            {c: series[c] for c in keep},
            {c: labels[c] for c in keep},
        )
    ranked = rank_arms(arms, clips, a.bootstrap, top=a.top, max_fa=a.alarms, thr_step=a.thr_step)
    rate = {p.name.removeprefix("margins_").removesuffix(".jsonl"): answer_on_top_rate(p) for p in a.margins}
    lines = [
        f"| rank | arm | falls caught at <= {a.alarms:g} FA clips | 95% CI | look AUROC | 95% CI | in top {a.top} | answer-on-top |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(ranked, 1):
        lines.append(f"| {i}{'*' if i <= a.top else ''} | {r['arm']} | {r['catches']:g}/{r['fall_clips']} | {r['catches_ci95']} | {r['auroc']:.3f} | "
                     f"{r['auroc_ci95']} | {r['p_top']:.2f} | {fmt(rate[r['arm']])} |")  # fmt: skip
    print("\n".join(lines))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                {
                    "top": [r["arm"] for r in ranked[: a.top]],
                    "ranked": ranked,
                    "answer_on_top": rate,
                    "alarms": a.alarms,
                    "shape": "0.5 s stride, 2 of 3, full startup, no strong look",
                    "thr_step": a.thr_step,
                    "margins_sha256": {p.name: sha256_file(p) for p in a.margins},
                    "clips_sha256": sha256_file(a.clips),
                    **label_note(owner),
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


# ----------------------------------------------------------------------------------------------------- CLI
def fmt(x: Any) -> str:
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def table_md(rows: list[dict[str, Any]], top: int = 12) -> str:
    out = [
        "| stride | k/n | thr | strong | band90 | F1 | recall | FA clips | FA/h | episodes | med TTA s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (tuple(r["key"]), -r["stride"], r["n"]))[:top]:
        m = r["metrics"]
        band = r.get("band90")
        out.append(f"| {r['stride']} | {r['k']}/{r['n']} | {r['thr']:+.3f} | {'-' if r.get('strong') is None else format(r['strong'], '+.3f')} | "
                   f"{'-' if band is None else f'{band[0]:+.2f}..{band[1]:+.2f}'} | {fmt(m['f1'])} | {fmt(m['recall'])} | {fmt(m['fa_clips'])} | "
                   f"{fmt(m['fa_per_hour'])} | {fmt(m['alert_episodes'])} | {fmt(m['median_tta_s'])} |")  # fmt: skip
    return "\n".join(out)


def cmd_tune(a: argparse.Namespace) -> int:
    owner = owner_from_args(a)
    clips = load_clips(a.clips, owner)
    check_not_sealed(clips, "tune")
    series, labels = load_margins(a.margins, owner.relabel if owner else None, owner.dropped if owner else None)
    series = {c: p for c, p in series.items() if c in clips}
    strides, kofn = (tuple(a.strides), tuple(KOFN if not a.kofn else [tuple(map(int, x.split("/"))) for x in a.kofn]))
    if a.anchor:  # the Vigil serving shape: 0.5 s stride, 2 of 3, plain vote; only its line is tuned
        strides, kofn = (0.5,), ((2, 3),)
    rows = tune(series, clips, strides, kofn, a.thr_step, a.phase, a.clear_s, a.tol_s, a.startup,
                not (a.no_strong or a.anchor), a.band_boot)  # fmt: skip
    best = pick_rule(rows)
    skipped = usable_strides(dense_step(series), a.strides)[1]
    if skipped:
        print(f"margins step {dense_step(series)} s: strides {skipped} skipped (not whole multiples)")
    rule = Rule(best["stride"], best["k"], best["n"], best["thr"], a.clear_s, a.tol_s, a.startup, best["strong"])
    ev = evaluate_frozen(rule, series, labels, clips, a.phase, a.bootstrap, load_look_info(a.margins, owner))
    result = {
        "arm": a.arm, "frames_per_look": a.frames_per_look, "rule": asdict(rule), "phase": a.phase,
        "tuned_on": {"splits": sorted({c["split"] for c in clips.values()}), "clips": len(series),
                     "margins_sha256": [sha256_file(p) for p in a.margins], "clips_sha256": sha256_file(a.clips)},
        "label_source": label_note(owner), "margins_step_s": dense_step(series), "strides_skipped": skipped,
        "plateau": best["plateau"], "band90": best["band90"], "anchor": bool(a.anchor), "dev_metrics": ev["metrics"], "dev_ci95": ev.get("ci95"), "floor_no_fall": ev.get("floor_no_fall"),
        "table": rows, "tuner_sha256": sha256_file(Path(__file__)),
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    a.out.with_suffix(".rule.json").write_text(json.dumps({**asdict(rule), "arm": a.arm, "phase": a.phase,
        "tuned_on": result["tuned_on"]}, indent=1, sort_keys=True) + "\n", encoding="utf-8")  # fmt: skip
    print(table_md(rows))
    print(
        f"\nPICK {a.arm}: stride {rule.stride} s, {rule.k} of {rule.n}, thr {rule.thr:+.3f} (plateau {best['plateau']}, "
        f"90% band {best['band90']}), strong {rule.strong}, startup {rule.startup}; "
        f"dev {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev['metrics'].items()})}"
    )
    return 0


def rule_from_json(d: dict[str, Any]) -> Rule:
    return Rule(
        d["stride"],
        d["k"],
        d["n"],
        d["thr"],
        d.get("clear_s", CLEAR_S),
        d.get("tol_s", TOL_S),
        d.get("startup", "full"),
        d.get("strong"),
    )


def cmd_apply(a: argparse.Namespace) -> int:
    frozen = json.loads(a.rule.read_text(encoding="utf-8"))
    rule = rule_from_json(frozen)
    owner = owner_from_args(a)
    clips = load_clips(a.clips, owner)
    series, labels = load_margins(a.margins, owner.relabel if owner else None, owner.dropped if owner else None)
    res = evaluate_frozen(
        rule, series, labels, clips, frozen.get("phase", "mean"), a.bootstrap, load_look_info(a.margins, owner)
    )
    splits = sorted({clips[c]["split"] for c in series})
    res["applied_to"] = {"splits": splits, "margins_sha256": [sha256_file(p) for p in a.margins], "clips_sha256": sha256_file(a.clips),
                         "overlaps_tuning_split": bool(set(splits) & set(frozen.get("tuned_on", {}).get("splits", [])))}  # fmt: skip
    res["rule_file_sha256"] = sha256_file(a.rule)
    res["label_source"] = label_note(owner)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rule": res["rule"], "metrics": res["metrics"], "ci95": res.get("ci95")}, indent=1))
    return 0


def floor_cases_in_windows(rows: list[dict[str, Any]], owner=None) -> dict[str, Any]:
    """Looks that are down without a fall (down_now true, label not_fall) in a windows file: the people sat or lay down on purpose.
    A stage-1 alert on one of them is the false alert the owner's per-item answers (LEDGER 15) say must not happen."""
    looks, clips = 0, defaultdict(int)
    for r in rows:
        lab = owner.relabel(r["clip_id"], r["id"], float(r["t1"]), r["label"]) if owner else r["label"]
        d = r.get("down_now")
        if owner is not None:
            d = owner.down_now_for(r["id"], d)
        if owner is not None and owner.dropped(r["id"]):
            continue
        if (d is True or d == 1) and lab == "not_fall":
            looks += 1
            clips[r["clip_id"]] += 1
    return {"looks": looks, "clips": len(clips), "windows": len(rows), "by_clip": dict(sorted(clips.items()))}


def cmd_cases(a: argparse.Namespace) -> int:
    owner = owner_from_args(a)
    if owner is not None:
        owner.clip_rows(read_jsonl(a.clips))
    out = {"labels": label_note(owner), "splits": {}}
    for p in a.windows:
        rows = read_jsonl(p)
        out["splits"][p.name] = floor_cases_in_windows(rows, owner)
        print(
            f"{p.name}: {out['splits'][p.name]['looks']} looks on the floor without a fall in {out['splits'][p.name]['clips']} clips "
            f"(of {len(rows)} looks)"
        )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def cmd_pick(a: argparse.Namespace) -> int:
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in a.results]

    def key(r):
        m = r["dev_metrics"]
        return sort_key(m) + (r.get("frames_per_look") or 0,)

    arms.sort(key=key)
    lines = [
        "| arm | F1 | recall | FA clips | FA/h | med TTA s | frames/look | rule |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in arms:
        m, ru = r["dev_metrics"], r["rule"]
        lines.append(f"| {r['arm']} | {fmt(m['f1'])} | {fmt(m['recall'])} | {fmt(m['fa_clips'])} | {fmt(m['fa_per_hour'])} | "
                     f"{fmt(m['median_tta_s'])} | {r.get('frames_per_look')} | {ru['stride']} s, {ru['k']}/{ru['n']}, {ru['thr']:+.3f} |")  # fmt: skip
    print("\n".join(lines))
    print(f"\nPICK: {arms[0]['arm']}")
    return 0


def main_args(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--margins", type=Path, nargs="+", required=True)
    t.add_argument("--clips", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--arm", default="arm")
    t.add_argument("--frames-per-look", type=int, default=None)
    t.add_argument("--strides", type=float, nargs="+", default=list(STRIDES))
    t.add_argument("--kofn", nargs="+", default=None, help="e.g. 2/3 3/5 (default: 1/1 2/2 2/3 3/3 3/4 3/5 4/6)")
    t.add_argument("--thr-step", type=float, default=0.25)
    t.add_argument(
        "--startup",
        choices=("full", "partial"),
        default="full",
        help="full = eval_vote.py (needs n looks); partial = decision.py deque",
    )
    t.add_argument("--no-strong", action="store_true", help="skip the 'vote OR one look >= bar' variant (PREREG 82)")
    t.add_argument(
        "--anchor",
        action="store_true",
        help="Vigil serving shape only: 0.5 s stride, 2 of 3, plain vote; tunes the line",
    )
    t.add_argument(
        "--band-boot", type=int, default=200, help="bootstrap draws for each row's 90%% line band (0 = off)"
    )
    t.add_argument("--phase", choices=("mean", "0"), default="mean")
    t.add_argument("--clear-s", type=float, default=CLEAR_S)
    t.add_argument("--tol-s", type=float, default=TOL_S)
    t.add_argument("--bootstrap", type=int, default=1000)
    add_label_args(t)
    t.set_defaults(fn=cmd_tune)
    p = sub.add_parser("apply")
    p.add_argument("--rule", type=Path, required=True)
    p.add_argument("--margins", type=Path, nargs="+", required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    add_label_args(p)
    p.set_defaults(fn=cmd_apply)
    r = sub.add_parser("rank", help="rank margins files (arms) by look-level AUROC; the prompt pre-screen")
    r.add_argument("--margins", type=Path, nargs="+", required=True)
    r.add_argument("--clips", type=Path, required=True)
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--top", type=int, default=3)
    r.add_argument(
        "--alarms",
        type=float,
        default=1.0,
        help="matched false-alarm budget in clips (the anchor's count; 0 ties too often on 10 no-fall clips)",
    )
    r.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument(
        "--thr-step", type=float, default=0.25, help="line grid step (the bf16 margins sit on a 0.125 grid)"
    )
    add_label_args(r)
    r.set_defaults(fn=cmd_rank)
    c = sub.add_parser("cases", help="count looks down without a fall (sat or lay down on purpose) in windows files")
    c.add_argument("--windows", type=Path, nargs="+", required=True)
    c.add_argument(
        "--clips", type=Path, required=True, help="the clips file(s) of the same split (owner spans need them)"
    )
    c.add_argument("--out", type=Path, default=None)
    add_label_args(c)
    c.set_defaults(fn=cmd_cases)
    k = sub.add_parser("pick")
    k.add_argument("--results", type=Path, nargs="+", required=True)
    k.set_defaults(fn=cmd_pick)
    a = ap.parse_args(argv)
    return a.fn(a)


def main() -> int:
    return main_args()


if __name__ == "__main__":
    sys.exit(main())
