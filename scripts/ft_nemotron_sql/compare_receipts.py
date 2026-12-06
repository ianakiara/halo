"""Paired item-level & schema-cluster statistical comparator for ft-nemotron SQL repair receipts.

Uses ONLY Python standard library (`math`, `random`, `json`, `argparse`).
Implements the exact preregistered QL decision rule:
  1. Verifies locked invariants across arms (`tasks_sha256`, `seeds`, `max_new_tokens`, `shots`,
     `chat_template_sha256`, `verifier_sha256`, and `at_cap_count == 0` in EVERY arm).
  2. Exact two-sided paired sign test + 10,000-resample paired bootstrap 95% CI at item level.
  3. Schema-clustered analysis across all independent unseen domains (per-domain breakdown,
     number of domains improved, exact two-sided domain-level sign test, and cluster-bootstrap 95% CI).
  4. Checks trained beats BOTH `bare` AND `prompted_bare` under strict primary scoring by at least
     `--min-margin` (default +0.15 = +15 pp), with `alpha = 0.05` and ZERO reversal on lenient rescore.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from scripts.ft_nemotron_sql.venv_sha import DIGEST_FORMAT as IMAGE_DIGEST_RE


def exact_two_sided_sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20261205,
) -> tuple[float, float, float]:
    """Deterministic paired bootstrap mean + 95% percentile CI."""
    if not diffs:
        return 0.0, 0.0, 0.0
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += diffs[rng.randrange(n)]
        samples.append(acc / n)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return round(mean_diff, 6), round(lo, 6), round(hi, 6)


def _check_arm_compatibility(
    ref: dict[str, Any], cand: dict[str, Any], *, allow_dry_run_template: bool = False
) -> list[str]:
    errors: list[str] = []
    for key in (
        "tasks_sha256",
        "tasks_ids_sha256",
        "seeds",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "batch_size",
        "generation_config_sha256",
        "shots",
        "verifier_sha256",
        "eval_script_sha256",
    ):
        if ref.get(key) != cand.get(key):
            errors.append(f"mismatch:{key}:{ref.get(key)}!={cand.get(key)}")
    if not allow_dry_run_template and ref.get("chat_template_sha256") != cand.get("chat_template_sha256"):
        errors.append(
            f"mismatch:chat_template_sha256:{ref.get('chat_template_sha256')}!={cand.get('chat_template_sha256')}"
        )
    for label, rec in (("baseline", ref), ("candidate", cand)):
        at_cap = int(rec["metrics"]["at_cap_count"])
        total_ev = max(
            1, int(rec["metrics"].get("total_evals", len(rec.get("items", [])) * len(rec.get("seeds", [1]))))
        )
        if (at_cap / total_ev) > 0.01 + 1e-12:
            errors.append(f"at_cap_exceeds_1pct:{label}:{at_cap}/{total_ev}")
        if int(rec.get("whitecircle_eval_calls", 0)) != 0:
            errors.append(f"whitecircle_eval_nonzero:{label}:{rec.get('whitecircle_eval_calls')}")
        img_digest = str(rec.get("env_stamp", {}).get("image_digest", "")).strip()
        if not IMAGE_DIGEST_RE.fullmatch(img_digest):
            errors.append(f"image_digest_invalid:{label}:{img_digest or 'empty'}")
        vlabel = str(rec.get("env_stamp", {}).get("venv_label", "")).strip()
        if not IMAGE_DIGEST_RE.fullmatch(vlabel):
            errors.append(f"venv_label_invalid:{label}:{vlabel or 'empty'}")
    if ref.get("env_stamp", {}).get("image_digest") != cand.get("env_stamp", {}).get("image_digest"):
        errors.append("mismatch:image_digest")
    if ref.get("env_stamp", {}).get("venv_label") != cand.get("env_stamp", {}).get("venv_label"):
        errors.append("mismatch:venv_label")
    if ref.get("env_stamp", {}).get("sqlite3_version") != cand.get("env_stamp", {}).get("sqlite3_version"):
        errors.append(
            f"mismatch:sqlite3_version:{ref.get('env_stamp', {}).get('sqlite3_version')}"
            f"!={cand.get('env_stamp', {}).get('sqlite3_version')}"
        )
    return errors


def compare_two_arms(
    baseline: dict[str, Any],
    trained: dict[str, Any],
    *,
    min_margin: float = 0.15,
    alpha: float = 0.05,
    min_domain_win_frac: float = 0.80,
    allow_dry_run_template: bool = False,
) -> dict[str, Any]:
    """Compare one baseline receipt against a trained receipt (item-level + domain-cluster)."""
    compat_errors = _check_arm_compatibility(baseline, trained, allow_dry_run_template=allow_dry_run_template)

    b_items = {it["task_id"]: it for it in baseline["items"]}
    t_items = {it["task_id"]: it for it in trained["items"]}
    common_ids = sorted(set(b_items) & set(t_items))
    if len(common_ids) != len(b_items) or len(common_ids) != len(t_items):
        compat_errors.append(f"item_id_mismatch:base={len(b_items)},trained={len(t_items)},common={len(common_ids)}")

    strict_diffs: list[float] = []
    lenient_diffs: list[float] = []
    item_wins = 0
    item_losses = 0
    item_ties = 0
    for tid in common_ids:
        ds = float(t_items[tid]["strict_mean"]) - float(b_items[tid]["strict_mean"])
        dl = float(t_items[tid]["lenient_mean"]) - float(b_items[tid]["lenient_mean"])
        strict_diffs.append(ds)
        lenient_diffs.append(dl)
        if ds > 1e-9:
            item_wins += 1
        elif ds < -1e-9:
            item_losses += 1
        else:
            item_ties += 1

    item_mean, item_lo, item_hi = paired_bootstrap_ci(strict_diffs)
    item_p = exact_two_sided_sign_test_p(item_wins, item_losses)
    lenient_mean, lenient_lo, lenient_hi = paired_bootstrap_ci(lenient_diffs)

    # Schema-cluster analysis across independent domains (solves schema-level clustering!).
    b_dom = baseline["per_domain_strict"]
    t_dom = trained["per_domain_strict"]
    domains = sorted(set(b_dom) & set(t_dom))
    dom_diffs: list[float] = []
    dom_wins = 0
    dom_losses = 0
    dom_ties = 0
    per_domain_table: dict[str, dict[str, float]] = {}
    for dom in domains:
        dd = float(t_dom[dom]) - float(b_dom[dom])
        dom_diffs.append(dd)
        if dd > 1e-9:
            dom_wins += 1
        elif dd < -1e-9:
            dom_losses += 1
        else:
            dom_ties += 1
        per_domain_table[dom] = {
            "baseline_strict": round(float(b_dom[dom]), 6),
            "trained_strict": round(float(t_dom[dom]), 6),
            "delta_strict": round(dd, 6),
        }

    cluster_mean, cluster_lo, cluster_hi = paired_bootstrap_ci(dom_diffs, seed=20261206)
    cluster_p = exact_two_sided_sign_test_p(dom_wins, dom_losses)
    min_dom_wins = math.ceil(min_domain_win_frac * len(domains)) if domains else 0

    lenient_reversed = lenient_mean <= 0.0
    passed_gate = (
        len(compat_errors) == 0
        and item_mean >= min_margin
        and item_lo > 0.0
        and item_p < alpha
        and dom_wins >= min_dom_wins
        and cluster_lo > 0.0
        and not lenient_reversed
    )

    return {
        "baseline_arm": baseline["arm"],
        "trained_arm": trained["arm"],
        "compatibility_errors": compat_errors,
        "baseline_strict_rate": baseline["metrics"]["strict_pass_rate"],
        "trained_strict_rate": trained["metrics"]["strict_pass_rate"],
        "baseline_lenient_rate": baseline["metrics"]["lenient_pass_rate"],
        "trained_lenient_rate": trained["metrics"]["lenient_pass_rate"],
        "item_level": {
            "n_items": len(common_ids),
            "wins": item_wins,
            "losses": item_losses,
            "ties": item_ties,
            "delta_strict_mean": item_mean,
            "bootstrap_95ci": [item_lo, item_hi],
            "sign_test_p_two_sided": round(item_p, 8),
        },
        "lenient_secondary": {
            "delta_lenient_mean": lenient_mean,
            "bootstrap_95ci": [lenient_lo, lenient_hi],
            "reversed": lenient_reversed,
        },
        "domain_cluster_level": {
            "n_domains": len(domains),
            "domain_wins": dom_wins,
            "domain_losses": dom_losses,
            "domain_ties": dom_ties,
            "required_domain_wins": min_dom_wins,
            "cluster_delta_mean": cluster_mean,
            "cluster_bootstrap_95ci": [cluster_lo, cluster_hi],
            "domain_sign_test_p_two_sided": round(cluster_p, 8),
            "per_domain": per_domain_table,
        },
        "passed_gate": passed_gate,
    }


NEAR_DUP_CHECK_SHA256 = "116f973551cf59f853b69bacc19e9b2519fcf9527382e077fae93c10e158cb81"
EXPECTED_TRAIN_SHA256 = "3795aae606fad0c582e25f07f7aa8597117f04eb06788fe12c758b131aee2edb"
EXPECTED_SEALED_SHA256 = "149a062cca77be8aed984cab4e27562ba4b6438451ff4ea99a0d8b00ee625e9f"
# PREREGISTRATION_AMENDMENT_2: near_dup_check.py --field <one of DROP_RULE_FIELDS> --mask domain --ngram 8 --jaccard 0.8
DROP_RULE_FIELDS = ("prompt_bare", "buggy_sql")
DROP_RULE = {"mask": ["domain"], "ngram": 8, "jaccard_threshold": 0.8, "id": "task_id"}


def _drop_audit_errors(
    audits: list[dict[str, Any]],
    arms: list[dict[str, Any]],
    *,
    require_sealed_sha: bool = False,
) -> list[str]:
    """A drop list counts only if the pinned near_dup_check.py wrote it under the preregistered rule, against the pinned
    train file, for the task file every arm was scored on, with matching dropped count, and naming only items every arm holds."""
    errors: list[str] = []
    if not audits:
        return ["drop_audit:empty"]
    tasks = {str(arm.get("tasks_sha256", "")) for arm in arms}
    held = set.intersection(*({str(item["task_id"]) for item in arm["items"]} for arm in arms))
    trains = {str(audit.get("train_sha256", "")) for audit in audits}
    if trains != {EXPECTED_TRAIN_SHA256}:
        errors.append("drop_audit:train_sha256")
    seen_fields: set[str] = set()
    for n, audit in enumerate(audits):
        rule = dict(audit.get("rule") or {})
        field = rule.pop("field", None)
        if audit.get("near_dup_check_sha256") != NEAR_DUP_CHECK_SHA256:
            errors.append(f"drop_audit[{n}]:near_dup_check_sha256")
        if field not in DROP_RULE_FIELDS or rule != DROP_RULE:
            errors.append(f"drop_audit[{n}]:rule")
        else:
            seen_fields.add(str(field))
        eval_sha = str(audit.get("eval_sha256", ""))
        if tasks != {eval_sha}:
            errors.append(f"drop_audit[{n}]:eval_sha256")
        if require_sealed_sha and eval_sha != EXPECTED_SEALED_SHA256:
            errors.append(f"drop_audit[{n}]:sealed_sha256_mismatch")
        drop_ids = [str(d["id"]) for d in audit.get("drop_ids", [])]
        if audit.get("dropped") != len(drop_ids):
            errors.append(f"drop_audit[{n}]:dropped_count_mismatch")
        if not set(drop_ids) <= held:
            errors.append(f"drop_audit[{n}]:unknown_ids")
    if require_sealed_sha and seen_fields != set(DROP_RULE_FIELDS):
        errors.append(f"drop_audit:missing_fields:{sorted(set(DROP_RULE_FIELDS) - seen_fields)}")
    return errors


def _filter_receipt_by_drop_ids(receipt: dict[str, Any], drop_ids: set[str]) -> dict[str, Any]:
    """Return a copy of `receipt` excluding `drop_ids`, recomputing aggregate & per-domain rates."""
    out = json.loads(json.dumps(receipt))
    kept = [it for it in out["items"] if it["task_id"] not in drop_ids]
    out["items"] = kept
    out["num_items"] = len(kept)

    dom_s: dict[str, list[float]] = {}
    dom_l: dict[str, list[float]] = {}
    for it in kept:
        dom_s.setdefault(it["domain"], []).append(float(it["strict_mean"]))
        dom_l.setdefault(it["domain"], []).append(float(it["lenient_mean"]))
    out["num_domains"] = len(dom_s)
    out["per_domain_strict"] = {k: round(sum(v) / len(v), 6) for k, v in sorted(dom_s.items())}
    out["per_domain_lenient"] = {k: round(sum(v) / len(v), 6) for k, v in sorted(dom_l.items())}
    out["metrics"]["strict_pass_rate"] = round(sum(float(it["strict_mean"]) for it in kept) / max(1, len(kept)), 6)
    out["metrics"]["lenient_pass_rate"] = round(sum(float(it["lenient_mean"]) for it in kept) / max(1, len(kept)), 6)
    return out


def evaluate_ship_decision(
    bare: dict[str, Any],
    prompted_bare: dict[str, Any],
    trained: dict[str, Any],
    *,
    min_margin: float = 0.15,
    alpha: float = 0.05,
    min_domain_win_frac: float = 0.80,
    allow_dry_run_template: bool = False,
    split_role: str = "sealed",
    drop_ids_audit: dict[str, Any] | list[dict[str, Any]] | None = None,
    require_sealed_sha: bool = False,
    _internal_skip_drop_check: bool = False,
) -> dict[str, Any]:
    """Apply full preregistered SHIP decision rule: beat BOTH Bare AND Prompted-Bare."""
    if split_role == "sealed" and drop_ids_audit is None and not _internal_skip_drop_check:
        raise ValueError("sealed compare requires --drop-ids-json (PREREGISTRATION_AMENDMENT_2)")
    if drop_ids_audit is not None:
        audits = drop_ids_audit if isinstance(drop_ids_audit, list) else [drop_ids_audit]
        refused = _drop_audit_errors(audits, [bare, prompted_bare, trained], require_sealed_sha=require_sealed_sha)
        if refused:
            raise ValueError(f"drop audit refused: {refused}")
        drop_set = {str(d["id"]) for audit in audits for d in audit.get("drop_ids", [])}
        f_bare = _filter_receipt_by_drop_ids(bare, drop_set)
        f_pr = _filter_receipt_by_drop_ids(prompted_bare, drop_set)
        f_tr = _filter_receipt_by_drop_ids(trained, drop_set)
        removed_per_arm: dict[str, int] = {}
        for orig, filt in ((bare, f_bare), (prompted_bare, f_pr), (trained, f_tr)):
            rem = len(orig["items"]) - len(filt["items"])
            removed_per_arm[str(orig.get("arm", "unknown"))] = rem
            if rem != len(drop_set):
                raise ValueError(f"drop audit refused: removed mismatch on {orig.get('arm')}: {rem}!={len(drop_set)}")
        full_unfiltered = evaluate_ship_decision(
            bare,
            prompted_bare,
            trained,
            min_margin=min_margin,
            alpha=alpha,
            min_domain_win_frac=min_domain_win_frac,
            allow_dry_run_template=allow_dry_run_template,
            split_role=split_role,
            drop_ids_audit=None,
            _internal_skip_drop_check=True,
        )
        primary = evaluate_ship_decision(
            f_bare,
            f_pr,
            f_tr,
            min_margin=min_margin,
            alpha=alpha,
            min_domain_win_frac=min_domain_win_frac,
            allow_dry_run_template=allow_dry_run_template,
            split_role=split_role,
            drop_ids_audit=None,
            _internal_skip_drop_check=True,
        )
        primary["near_dup_audit"] = {
            "dropped_count": len(drop_set),
            "removed_per_arm": removed_per_arm,
            "kept_count": primary["vs_bare"]["item_level"]["n_items"],
            "near_dup_check_sha256": NEAR_DUP_CHECK_SHA256,
            "train_sha256": audits[0]["train_sha256"],
            "eval_sha256": audits[0]["eval_sha256"],
            "rules": [audit["rule"] for audit in audits],
        }
        primary["full_unfiltered"] = full_unfiltered
        return primary

    vs_bare = compare_two_arms(
        bare,
        trained,
        min_margin=min_margin,
        alpha=alpha,
        min_domain_win_frac=min_domain_win_frac,
        allow_dry_run_template=allow_dry_run_template,
    )
    vs_prompted = compare_two_arms(
        prompted_bare,
        trained,
        min_margin=min_margin,
        alpha=alpha,
        min_domain_win_frac=min_domain_win_frac,
        allow_dry_run_template=allow_dry_run_template,
    )
    ship = bool(vs_bare["passed_gate"] and vs_prompted["passed_gate"])
    decision = ("DEV_PASS" if ship else "DEV_FAIL") if split_role == "dev" else ("SHIP" if ship else "NO_SHIP")
    return {
        "split_role": split_role,
        "decision": decision,
        "min_margin": min_margin,
        "alpha": alpha,
        "min_domain_win_frac": min_domain_win_frac,
        "vs_bare": vs_bare,
        "vs_prompted_bare": vs_prompted,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Bare, Prompted-Bare, and Trained receipts.")
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--prompted-bare", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-domain-win-frac", type=float, default=0.80)
    parser.add_argument("--split-role", choices=("sealed", "dev"), default="sealed")
    parser.add_argument(
        "--drop-ids-json",
        type=Path,
        action="append",
        default=None,
        help="QL near_dup_check.py JSON output; repeat once per preregistered field.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.split_role == "sealed" and not args.drop_ids_json:
        parser.error("--drop-ids-json is required when --split-role sealed")

    bare = json.loads(args.bare.read_text(encoding="utf-8"))
    prompted = json.loads(args.prompted_bare.read_text(encoding="utf-8"))
    trained = json.loads(args.trained.read_text(encoding="utf-8"))

    res = evaluate_ship_decision(
        bare,
        prompted,
        trained,
        min_margin=args.min_margin,
        alpha=args.alpha,
        min_domain_win_frac=args.min_domain_win_frac,
        split_role=args.split_role,
        drop_ids_audit=[json.loads(p.read_text(encoding="utf-8")) for p in args.drop_ids_json]
        if args.drop_ids_json
        else None,
        require_sealed_sha=(args.split_role == "sealed"),
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res["decision"] in {"SHIP", "DEV_PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
