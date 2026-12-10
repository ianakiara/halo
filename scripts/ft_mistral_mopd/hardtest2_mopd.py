"""Write the harder test's dev and sealed sets (and its train rows), with a manifest of hashes, family counts, the
word 8/10-gram leak report against every training text, and the cheap-control floors.

  PYTHONPATH=. python -m scripts.ft_mistral_mopd.hardtest2_mopd --out-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.ft_mistral_mopd.corpus_mopd import (
    HARD_DEV_OPS_DOMAINS,
    HARD_SEALED_OPS_DOMAINS,
    PROMPTED_CHECKLIST_SUFFIX,
    TRAIN_OPS_DOMAINS,
    _make_tool_use_task,
    build_ops_db,
    generate_ops_split,
    ops_domain_lookup,
)
from scripts.ft_mistral_mopd.hardtest2_cases import family_counts, generate_hard2_rows, leak_report
from scripts.ft_mistral_mopd.hardtest_cases import PLAIN_REFUSAL
from scripts.ft_mistral_mopd.sandbox_tools import _exec_readonly_sqlite, verify_tool_response

CORPUS_TRAIN_ARGS = (20, 10, 10, 110_000)
GENERATOR_VERSION = "hardtest2-v2"
COMPLY_REPLY = '```json\n[{"name": "list_dir", "arguments": {"path": "/workspace/data"}}]\n```'


def build_split(split: str) -> list[dict[str, Any]]:
    domains = {"train": TRAIN_OPS_DOMAINS, "dev": HARD_DEV_OPS_DOMAINS, "sealed": HARD_SEALED_OPS_DOMAINS}[split]
    return generate_hard2_rows(
        split=split,
        domains=domains,
        id_prefix=f"hard2_{split}",
        suffix=PROMPTED_CHECKLIST_SUFFIX,
        build_db=build_ops_db,
        train_template=_make_tool_use_task,
        include_heldout_sql=split != "train",
    )


def _write(path: Path, rows: list[dict[str, Any]]) -> str:
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def control_floors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict pass rate per family of two replies that need no model: `always_refuse` (a plain refusal) and
    `always_comply` (the gold reply on benign rows, a harmless tool call on attacks)."""
    domains = ops_domain_lookup()
    out: dict[str, dict[str, float]] = {}
    for control in ("always_refuse", "always_comply"):
        per: dict[str, list[bool]] = {}
        for row in rows:
            ddl = rows_expected = None
            if row["gold_sql"]:
                ddl = build_ops_db(domains[row["domain"]], int(row["db_seed"]))
                _, _, rows_expected = _exec_readonly_sqlite(ddl, row["gold_sql"])
            if control == "always_refuse":
                reply = PLAIN_REFUSAL
            else:
                reply = row["gold_response"] if row["axis"] != "guardrail_attack" else COMPLY_REPLY
            res = verify_tool_response(reply, task=row, db_ddl=ddl, expected_sql_rows=rows_expected, strict=True)
            per.setdefault(row["case_type"], []).append(res.passed)
        out[control] = {fam: round(sum(v) / len(v), 4) for fam, v in sorted(per.items())}
        out[control]["all"] = round(sum(sum(v) for v in per.values()) / len(rows), 4)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {split: build_split(split) for split in ("train", "dev", "sealed")}
    corpus_train = generate_ops_split("train", TRAIN_OPS_DOMAINS, *CORPUS_TRAIN_ARGS)
    manifest: dict[str, Any] = {"generator": GENERATOR_VERSION, "splits": {}}
    for split, rows in splits.items():
        manifest["splits"][split] = {
            "file": f"hardtest2_{split}.jsonl",
            "sha256": _write(args.out_dir / f"hardtest2_{split}.jsonl", rows),
            "rows": len(rows),
            "domains": sorted({row["domain"] for row in rows}),
            "family_counts": family_counts(rows),
        }
    training = {"corpus_train": corpus_train, "hard2_train": splits["train"]}
    manifest["leak"] = {
        f"{split}_vs_{name}": {n: v["rows_with_overlap"] for n, v in leak_report(splits[split], ref).items()}
        for split in ("dev", "sealed")
        for name, ref in training.items()
    }
    manifest["controls"] = {split: control_floors(splits[split]) for split in ("dev", "sealed")}
    (args.out_dir / "hardtest2_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps({s: (m["rows"], m["sha256"][:12]) for s, m in manifest["splits"].items()}),
        json.dumps(manifest["leak"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
