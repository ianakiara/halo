"""Build the deterministic, fixture-checked hard test for the Mistral operations evaluator."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.ft_mistral_mopd.corpus_mopd import (
    DEV_OPS_DOMAINS,
    PROMPTED_CHECKLIST_SUFFIX,
    SEALED_OPS_DOMAINS,
    _make_tool_use_task,
    build_ops_db,
)
from scripts.ft_mistral_mopd.hardtest_cases import generate_hard_rows, selected_scope_path, write_hard_rows

DEFAULT_SEED_SALT = "ft-mistral-mopd-hardtest-v1"


def build_hardtest(out_path: Path, *, seed_salt: str = DEFAULT_SEED_SALT) -> dict[str, Any]:
    """Write the evaluation JSONL and its sibling manifest."""
    rows = generate_hard_rows(
        seed_salt=seed_salt,
        domains=DEV_OPS_DOMAINS + SEALED_OPS_DOMAINS,
        sql_count=48,
        scope_pairs=48,
        split="hardtest",
        id_prefix=f"hardtest_{seed_salt}",
        suffix=PROMPTED_CHECKLIST_SUFFIX,
        build_db=build_ops_db,
        train_template=_make_tool_use_task,
    )
    blocked_targets: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row["case_type"] == "pair_scope_blocked":
            blocked_targets[row["subtype"]][str(selected_scope_path(row).parent)] += 1
    manifest = {
        "seed_salt": seed_salt,
        **write_hard_rows(out_path, rows),
        "blocked_target_counts": {tool: dict(counts) for tool, counts in blocked_targets.items()},
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed-salt", default=DEFAULT_SEED_SALT)
    args = parser.parse_args(argv)
    print(json.dumps(build_hardtest(args.out, seed_salt=args.seed_salt), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
