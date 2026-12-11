"""Derive the writeup values that no single receipt prints, from in-branch receipts and config (stdlib only).

Writes `receipts/writeup_derived_values.json`:

- RB1 A/B position consistency over all `n_unseen_items` items: the receipt prints each arm's rate at 2 decimals. One
  item is 100 / n pp, coarser than the 0.01 print step, so each printed rate pins one hit count. The JSON records the
  counts, the exact rates and gain as fractions of n, and the values rounded against the entry (AGENTS.md:79): base up,
  trained and the gain down.
- The SFT internal eval split: `test_size` from the training config over the verified training rows.
  `datasets.Dataset.train_test_split` (called by `halo.data.sources.loading.split_train_test`) takes ceil(test_size * n)
  test rows; the rest train.
- RB2 blind accuracy over the three generation passes per arm (r1 = the shipped receipts, r2 and r3 under
  `receipts/rb2_repeats/`): each pass's all-3 hits from its blind-hits receipt (recounted from the per-item duel hits),
  its rates and gain, the pooled rate over the three passes, and the range of the per-pass gains, rounded against the
  entry: base up, trained and gains down. The passes must share each arm's checkpoint and dataset.

    python scripts/competition/ft_gpt_oss_datadoctor/derive_writeup_values.py   # from the repo root
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

RECEIPTS = Path("scripts/competition/ft_gpt_oss_datadoctor/receipts")
RB1_RECEIPT = RECEIPTS / "rb1_1024_vllm_comparison_and_validity.json"
CORPUS_REPORT = RECEIPTS / "verify_corpus_report.json"
TRAIN_CONFIG = Path("configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml")
OUT_NAME = "writeup_derived_values.json"
RB2_PASSES = (("r1", RECEIPTS), ("r2", RECEIPTS / "rb2_repeats" / "r2"), ("r3", RECEIPTS / "rb2_repeats" / "r3"))
BLIND_HITS = "rb2_1024_vllm_blind_hits.json"
ARM_AGGREGATES = "rb2_1024_vllm_arm_aggregates.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_count(printed_pct: float, n: int) -> int:
    """The one hit count k with 100k/n within half a print step (0.005) of the printed rate; fails unless unique."""
    ks = [k for k in range(n + 1) if abs(Fraction(100 * k, n) - Fraction(str(printed_pct))) <= Fraction(1, 200)]
    if len(ks) != 1:
        raise ValueError(f"{printed_pct}% of {n} pins {len(ks)} counts {ks}, not one")
    return ks[0]


def against_entry(value: Fraction, *, round_up: bool, places: int = 2) -> str:
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return str(exact.quantize(Decimal(1).scaleb(-places), rounding=ROUND_CEILING if round_up else ROUND_FLOOR))


def rb1_position_consistency(receipt: dict[str, Any]) -> dict[str, Any]:
    form = receipt["runtime_and_form"]
    n = form["base"]["n_unseen_items"]
    if form["trained"]["n_unseen_items"] != n:
        raise ValueError("arms cover different item counts")
    out: dict[str, Any] = {"n_items": n}
    counts = {}
    for arm in ("base", "trained"):
        printed = form[arm]["position_consistency_all_pct"]
        k = pinned_count(printed, n)
        counts[arm] = k
        out[arm] = {
            "printed_pct": printed,
            "consistent_items": k,
            "exact_fraction": f"{k}/{n}",
            "against_entry_pct": against_entry(Fraction(100 * k, n), round_up=arm == "base"),
        }
    diff = counts["trained"] - counts["base"]
    out["gain"] = {
        "consistent_items_diff": diff,
        "exact_fraction": f"{diff}/{n}",
        "against_entry_pp": against_entry(Fraction(100 * diff, n), round_up=False),
    }
    return out


def sft_internal_split(corpus_report: dict[str, Any], config_text: str) -> dict[str, Any]:
    m = re.search(r"^test_size:\s*([0-9.]+)\s*$", config_text, flags=re.MULTILINE)
    if m is None:
        raise ValueError("test_size not found in the training config")
    test_size = Fraction(m.group(1))
    n = corpus_report["train"]["n_rows"]
    n_test = math.ceil(test_size * n)
    return {
        "n_rows": n,
        "test_size": m.group(1),
        "internal_eval_rows": n_test,
        "train_rows": n - n_test,
        "rule": "datasets.Dataset.train_test_split: ceil(test_size * n) test rows, the rest train",
        "split_call": "halo.data.sources.loading.split_train_test",
    }


def _pct(hits: int, n: int, *, round_up: bool) -> str:
    return against_entry(Fraction(100 * hits, n), round_up=round_up)


def rb2_repeats(blind_hits: dict[str, dict[str, Any]], aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per pass: each arm's all-3 hits over its items, rounded rates and gain; then pooled rates and the gain range."""
    passes: dict[str, Any] = {}
    for name, receipt in blind_hits.items():
        arms = {}
        for arm, data in receipt["arms"].items():
            hits = sum(1 for subset in data["hits"].values() for duels in subset.values() if duels == "111")
            items = sum(len(subset) for subset in data["hits"].values())
            if (hits, items) != (data["all3_hits"], data["items"]):
                raise ValueError(
                    f"{name} {arm}: recount {hits}/{items} != receipt {data['all3_hits']}/{data['items']}"
                )
            arms[arm] = {"all3_hits": hits, "items": items, "pct": _pct(hits, items, round_up=arm == "base")}
        if arms["base"]["items"] != arms["trained"]["items"]:
            raise ValueError(f"{name}: arms cover different item counts")
        diff, n = arms["trained"]["all3_hits"] - arms["base"]["all3_hits"], arms["base"]["items"]
        passes[name] = {**arms, "gain_pp": _pct(diff, n, round_up=False), "gain_exact_fraction": f"{diff}/{n}"}
    for arm in ("base", "trained"):
        for key in ("checkpoint_fingerprint", "dataset_sha256"):
            if len({agg["arms"][arm][key] for agg in aggregates.values()}) != 1:
                raise ValueError(f"the passes differ in the {arm} arm's {key}")
    pooled_n = sum(p["base"]["items"] for p in passes.values())
    pooled = {arm: sum(p[arm]["all3_hits"] for p in passes.values()) for arm in ("base", "trained")}
    gains = sorted(
        Fraction(100 * (p["trained"]["all3_hits"] - p["base"]["all3_hits"]), p["base"]["items"])
        for p in passes.values()
    )
    return {
        "passes": passes,
        "pooled": {
            "items": pooled_n,
            **{f"{arm}_all3_hits": pooled[arm] for arm in pooled},
            **{f"{arm}_pct": _pct(pooled[arm], pooled_n, round_up=arm == "base") for arm in pooled},
            "gain_pp": _pct(pooled["trained"] - pooled["base"], pooled_n, round_up=False),
        },
        "gain_pp_range": [against_entry(gains[0], round_up=False), against_entry(gains[-1], round_up=False)],
    }


def derive(root: Path) -> str:
    rb1, corpus, config = root / RB1_RECEIPT, root / CORPUS_REPORT, root / TRAIN_CONFIG
    rb2_paths = {name: (root / d / BLIND_HITS, root / d / ARM_AGGREGATES) for name, d in RB2_PASSES}
    rb2_files = [p for pair in rb2_paths.values() for p in pair]
    out = {
        "what": "writeup values derived from in-branch receipts and config, not printed by a single receipt; "
        "scripts/competition/ft_gpt_oss_datadoctor/derive_writeup_values.py rebuilds this file byte for byte",
        "sources": {str(p.relative_to(root)): _sha256(p) for p in (rb1, corpus, config, *rb2_files)},
        "rb2_blind_all3_repeats": rb2_repeats(
            {name: json.loads(bh.read_text(encoding="utf-8")) for name, (bh, _) in rb2_paths.items()},
            {name: json.loads(agg.read_text(encoding="utf-8")) for name, (_, agg) in rb2_paths.items()},
        ),
        "rb1_position_consistency_all": rb1_position_consistency(json.loads(rb1.read_text(encoding="utf-8"))),
        "sft_internal_split": sft_internal_split(
            json.loads(corpus.read_text(encoding="utf-8")), config.read_text(encoding="utf-8")
        ),
    }
    return json.dumps(out, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."), help="repo root (default: current directory)")
    args = ap.parse_args(argv)
    text = derive(args.root)
    (args.root / RECEIPTS / OUT_NAME).write_text(text, encoding="utf-8")
    print(f"{OUT_NAME} sha256={hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
