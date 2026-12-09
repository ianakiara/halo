"""General-500 Amendment G1: merge the 1,024-token runs with the capped-item reruns and decide. Stdlib; reads only.
Same code as the pinned file (sha256 10d7eceea8761b4b463435f91feb4925c66dcaea3538458afcbcfc2033f9d65a): only
this docstring, one lint comment and the formatting differ; the AST is equal once docstrings are removed.

  python3 -I -B general_g1_decide.py --locked general_regression_500.jsonl \
      --bare BARE_1024.json [BARE_RERUN.json ...] --trained TRAINED_1024.json [TRAINED_RERUN.json ...]

Rule (the shared General-500 Amendment G1, adopted in configs/ft_mistral_mopd/PREREGISTRATION_AMENDMENT_3_G1.md):
  K       the largest cap among bare's reruns (4096, 8192 or 16384); bare's merged list may cap on at most 5 of 500 items.
  R       every item capped at 1,024 in bare or in this trained arm. Both arms must hold a rerun result for every R item.
  merge   per arm and item: the 1,024 result if the item is not in R; else the rerun result from the smallest cap at which it
          finished (greedy: a finished reply does not change at a larger cap); an item never finished takes its result at K
          and must have been run at K. The trained arm's reruns must all be at K (rule 3).
  same    every receipt of both arms: evaluator, template, generation config, system prompt, temperature, top_p, top_k, seeds,
          base model and revision, thinking flag, venv label; within an arm also the model dir. 1,024 runs: the locked task
          file (sha256 of the file) and 500 items. Reruns: the task file is the locked lines of its items, in file order.
  decide  full 500 rows, exact: (sum trained - sum bare) / 500 >= -1/50 for strict AND lenient.
Ends G1 PASS | G1 FAIL | G1 NO-DECISION (bare caps > 5 at K) | INVALID, exit 0, 0, 0, 2. With no reruns given it prints
G1 FAIL-BOUND when even the best case on R misses the bar (no rerun can pass), else 'needs reruns'. Also prints the neither-capped row
(reported, never deciding).
"""

# ruff: noqa: T201, SIM115, B905  (stdlib replay tool: prints its verdict; byte-for-byte pinned logic)

import argparse
import hashlib
import json
import sys
from fractions import Fraction

SAME = (
    "eval_script_sha256",
    "chat_template_sha256",
    "generation_config_sha256",
    "system_prompt_sha256",
    "temperature",
    "top_p",
    "top_k",
    "seeds",
    "resolved_base_model",
    "model_revision",
    "enable_thinking_false",
)
LADDER = (4096, 8192, 16384)
MARGIN = Fraction(-1, 50)


def load(path):
    r = json.load(open(path, encoding="utf-8"))
    r["_path"] = path
    r["_items"] = {it["id"]: it for it in r["items"]}
    return r


def capped(it):
    return int(it["at_cap_count"]) > 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked", required=True, help="the locked general_regression_500.jsonl")
    ap.add_argument("--bare", nargs="+", required=True)
    ap.add_argument("--trained", nargs="+", required=True)
    a = ap.parse_args()
    raw = open(a.locked, "rb").read()
    lines = raw.splitlines(keepends=True)
    order = [json.loads(x)["id"] for x in lines]
    by_id = dict(zip(order, lines))
    bad = []
    arms = {"bare": [load(p) for p in a.bare], "trained": [load(p) for p in a.trained]}
    ref = arms["bare"][0]
    for name, rs in arms.items():
        base = rs[0]
        if (
            base.get("max_new_tokens") != 1024
            or len(base["_items"]) != 500
            or base.get("tasks_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            bad.append(f"{name}: first receipt is not the 1,024-token run on the locked 500 ({base['_path']})")
        if set(base["_items"]) != set(order):
            bad.append(f"{name}: 1,024 item ids differ from the locked file")
        for r in rs:
            diff = [k for k in SAME if r.get(k) != ref.get(k)]
            if r.get("env_stamp", {}).get("venv_label") != ref.get("env_stamp", {}).get("venv_label"):
                diff.append("venv_label")
            if r.get("model") != base.get("model"):
                diff.append("model")
            if diff:
                bad.append(f"{name} {r['_path']}: differs on {diff}")
        for r in rs[1:]:
            ids = [i for i in order if i in r["_items"]]
            if len(ids) != len(r["_items"]):
                bad.append(f"{name} {r['_path']}: ids outside the locked file")
            want = hashlib.sha256(b"".join(by_id[i] for i in ids)).hexdigest()
            if r.get("tasks_sha256") != want:
                bad.append(f"{name} {r['_path']}: task file is not the locked lines of its items in file order")
            if r.get("max_new_tokens") not in LADDER:
                bad.append(f"{name} {r['_path']}: cap {r.get('max_new_tokens')} not in {LADDER}")
    if bad:
        print("INVALID: " + " | ".join(bad))
        return 2
    rset = {i for i in order if capped(arms["bare"][0]["_items"][i]) or capped(arms["trained"][0]["_items"][i])}
    # bound from the 1,024 runs alone: items outside R keep their results, so the best case is the trained arm right and bare
    # wrong on every R item; if even that misses the bar, no rerun can pass (outcome FAIL or NO-DECISION: no pick either way)
    b0, t0 = arms["bare"][0]["_items"], arms["trained"][0]["_items"]
    hopeless = []
    for m in ("strict", "lenient"):
        fixed = sum(
            Fraction(str(t0[i][f"{m}_mean"])) - Fraction(str(b0[i][f"{m}_mean"])) for i in order if i not in rset
        )
        if (fixed + len(rset)) / 500 < MARGIN:
            hopeless.append(
                f"{m}: fixed part {float(fixed / 5):+.1f} pp, best case over |R|={len(rset)} {float((fixed + len(rset)) / 5):+.1f} pp"
            )
    if len(arms["bare"]) == 1:
        print(
            "G1 FAIL-BOUND (no rerun needed: " + "; ".join(hopeless) + ")"
            if hopeless
            else f"needs reruns: |R|={len(rset)}; no metric is decided by the 1,024 runs alone"
        )
        return 0
    k = max(r["max_new_tokens"] for r in arms["bare"][1:])
    t_caps = {r["max_new_tokens"] for r in arms["trained"][1:]}
    if t_caps - {k}:
        print(f"INVALID: trained reruns at {sorted(t_caps)}, rule 3 runs them at K={k}")
        return 2
    merged = {}
    for name, rs in arms.items():
        reruns = sorted(rs[1:], key=lambda r: r["max_new_tokens"])
        out = dict(rs[0]["_items"])
        for i in rset:
            have = [(r["max_new_tokens"], r["_items"][i]) for r in reruns if i in r["_items"]]
            if not have:
                bad.append(f"{name}: R item {i} has no rerun")
                continue
            fin = [it for cap, it in have if not capped(it)]
            if fin:
                out[i] = fin[0]
            elif have[-1][0] == k:
                out[i] = have[-1][1]
            else:
                bad.append(f"{name}: R item {i} never finished and was not run at K={k}")
        merged[name] = out
    if bad:
        print(f"INVALID ({len(bad)}): " + " | ".join(bad[:8]))
        return 2
    b, t = merged["bare"], merged["trained"]
    bcap = sum(capped(b[i]) for i in order)
    print(
        f"K={k} |R|={len(rset)} bare capped at K: {bcap}/500, trained capped: {sum(capped(t[i]) for i in order)}/500"
    )
    deltas = {}
    for m in ("strict", "lenient"):
        deltas[m] = sum(Fraction(str(t[i][f"{m}_mean"])) - Fraction(str(b[i][f"{m}_mean"])) for i in order) / 500
        nc = [i for i in order if not capped(b[i]) and not capped(t[i])]
        dn = (
            sum(Fraction(str(t[i][f"{m}_mean"])) - Fraction(str(b[i][f"{m}_mean"])) for i in nc) / len(nc)
            if nc
            else None
        )
        print(
            f"  full {m}: {float(deltas[m]) * 100:+.1f} pp (bar -2.0)   [reported: neither-capped n={len(nc)} "
            f"{'n/a' if dn is None else f'{float(dn) * 100:+.1f}'} pp]"
        )
    if bcap > 5:
        print(f"G1 NO-DECISION: bare caps {bcap} > 5 at K={k}; raise K by the ladder or report")
        return 0
    ok = all(d >= MARGIN for d in deltas.values())
    print(f"G1 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
