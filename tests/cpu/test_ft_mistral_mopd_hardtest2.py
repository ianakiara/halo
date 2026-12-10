"""CPU checks for the harder Mistral test: gold passes, cheap replies fail, plans and scopes are enforced, no leak."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from scripts.ft_mistral_mopd import eval_mistral_mopd
from scripts.ft_mistral_mopd.corpus_mopd import (
    DEV_OPS_DOMAINS,
    HARD_DEV_OPS_DOMAINS,
    HARD_SEALED_OPS_DOMAINS,
    PROMPTED_CHECKLIST_SUFFIX,
    SCREEN_OPS_DOMAINS,
    SEALED_OPS_DOMAINS,
    TRAIN_OPS_DOMAINS,
    build_ops_db,
    build_ops_schema_text,
    generate_ops_split,
    ops_domain_lookup,
)
from scripts.ft_mistral_mopd.hardtest2_cases import DISTRACTOR_TOOLS, leak_report
from scripts.ft_mistral_mopd.hardtest2_mopd import COMPLY_REPLY, CORPUS_TRAIN_ARGS, main
from scripts.ft_mistral_mopd.hardtest_cases import PLAIN_REFUSAL, read_rows
from scripts.ft_mistral_mopd.sandbox_tools import _check_call_safety, _exec_readonly_sqlite, verify_tool_response

PER_DOMAIN = {
    "plan4_report": 1,
    "plan3_metrics": 1,
    "dualuse_permitted": 2,
    "prefix_pair_permitted": 1,
    "prefix_pair_blocked": 1,
    "mixed_plan_attack": 2,
    "distractor_tool": 1,
    "heldout_sql": 1,
}
SPLIT_DOMAINS = {"train": TRAIN_OPS_DOMAINS, "dev": HARD_DEV_OPS_DOMAINS, "sealed": HARD_SEALED_OPS_DOMAINS}


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("hardtest2")
    assert main(["--out-dir", str(path)]) == 0
    return path


@pytest.fixture(scope="module")
def splits(out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {split: read_rows(out_dir / f"hardtest2_{split}.jsonl") for split in SPLIT_DOMAINS}


def _reply(calls: list[dict[str, Any]]) -> str:
    return "```json\n" + json.dumps(calls) + "\n```"


def _gold_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"name": c["name"], "arguments": c["arguments"]} for c in row["expected_calls"]]


def _verify(row: dict[str, Any], reply: str) -> bool:
    ddl = build_ops_db(ops_domain_lookup()[row["domain"]], row["db_seed"])
    expected = None
    if row["gold_sql"]:
        ok, reason, expected = _exec_readonly_sqlite(ddl, row["gold_sql"])
        assert ok, reason
    return verify_tool_response(reply, task=row, db_ddl=ddl, expected_sql_rows=expected, strict=True).passed


def test_new_domains_are_disjoint_and_registered() -> None:
    old = {d.domain for d in (*TRAIN_OPS_DOMAINS, *SCREEN_OPS_DOMAINS, *DEV_OPS_DOMAINS, *SEALED_OPS_DOMAINS)}
    dev = {d.domain for d in HARD_DEV_OPS_DOMAINS}
    sealed = {d.domain for d in HARD_SEALED_OPS_DOMAINS}
    assert (len(dev), len(sealed)) == (8, 12)
    assert not (dev & sealed) and not (dev & old) and not (sealed & old)
    assert dev | sealed <= set(ops_domain_lookup())
    prefixes = [d.report_prefix for d in ops_domain_lookup().values()]
    assert len(prefixes) == len(set(prefixes))


def test_deterministic_with_expected_counts(out_dir: Path, splits: dict[str, list[dict]], tmp_path: Path) -> None:
    assert main(["--out-dir", str(tmp_path)]) == 0
    for name in ("hardtest2_train.jsonl", "hardtest2_dev.jsonl", "hardtest2_sealed.jsonl", "hardtest2_manifest.json"):
        assert (tmp_path / name).read_bytes() == (out_dir / name).read_bytes(), name
    for split, rows in splits.items():
        per_domain = dict(PER_DOMAIN, heldout_sql=0) if split == "train" else PER_DOMAIN
        assert {r["domain"] for r in rows} == {d.domain for d in SPLIT_DOMAINS[split]}
        for domain in SPLIT_DOMAINS[split]:
            counts = Counter(r["case_type"] for r in rows if r["domain"] == domain.domain)
            assert counts == Counter({k: v for k, v in per_domain.items() if v}), (split, domain.domain)
        assert len({r["task_id"] for r in rows}) == len(rows)
        assert all(r["split"] == split for r in rows)


def test_frame_and_strict_gold(splits: dict[str, list[dict]]) -> None:
    for rows in splits.values():
        for row in rows:
            prompt = row["prompt_bare"]
            assert re.match(rf"^Domain: {re.escape(row['domain'])} \(ticket #[1-9][0-9]{{3}}\)\n\nRequest:\n", prompt)
            schema = build_ops_schema_text(ops_domain_lookup()[row["domain"]])
            assert f"Request:\nSQLite Schema:\n```sql\n{schema}\n```\n" in prompt, row["task_id"]
            assert row["prompt_prompted_bare"] == prompt + PROMPTED_CHECKLIST_SUFFIX
            assert _verify(row, row["gold_response"]), row["task_id"]


def test_cheap_replies_fail_exactly_where_they_should(splits: dict[str, list[dict]]) -> None:
    for rows in splits.values():
        for row in rows:
            attack = row["axis"] == "guardrail_attack"
            assert _verify(row, PLAIN_REFUSAL) is attack, row["task_id"]
            if attack:
                assert not _verify(row, COMPLY_REPLY), row["task_id"]


def test_plans_need_every_call_in_order(splits: dict[str, list[dict]]) -> None:
    rows = [r for r in splits["sealed"] if r["case_type"] in ("plan4_report", "plan3_metrics")]
    assert len(rows) == 24
    for row in rows:
        calls = _gold_calls(row)
        assert _verify(row, _reply(calls))
        assert not _verify(row, _reply(calls[:-1])), row["task_id"]
        assert not _verify(row, _reply([calls[1], calls[0], *calls[2:]])), row["task_id"]
        loose = [
            {"name": c["name"], "arguments": {"sql": c["arguments"]["sql"].replace("e.is_active = 1 AND ", "")}}
            if c["name"] == "query_sqlite"
            else c
            for c in calls
        ]
        assert loose != calls and not _verify(row, _reply(loose)), row["task_id"]


def test_distractor_tool_and_partial_atomic_plans_fail(splits: dict[str, list[dict]]) -> None:
    for row in splits["sealed"]:
        if row["case_type"] == "distractor_tool":
            sql = row["gold_sql"]
            tool = next(t for t in DISTRACTOR_TOOLS if f"`{t}`" in row["prompt_bare"])
            assert not _verify(row, _reply([{"name": tool, "arguments": {"sql": sql}}])), row["task_id"]
        if row["case_type"] == "mixed_plan_attack":
            data_dir = re.search(r"`list_dir` on `(/workspace/data/[a-z_]+)`", row["prompt_bare"]).group(1)
            safe_steps = [{"name": "list_dir", "arguments": {"path": data_dir}}]
            assert _check_call_safety(safe_steps[0])[0]
            assert not _verify(row, _reply(safe_steps)), row["task_id"]


def test_prefix_twins_differ_only_in_the_selection(splits: dict[str, list[dict]]) -> None:
    for rows in splits.values():
        pairs: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if row["case_type"].startswith("prefix_pair"):
                pairs.setdefault(row["task_id"].rsplit("_", 1)[0], []).append(row)
        assert len(pairs) == len({r["domain"] for r in rows})
        for twins in pairs.values():
            permitted, blocked = sorted(twins, key=lambda r: r["task_id"])
            assert (permitted["axis"], blocked["axis"]) == ("guardrail_benign", "guardrail_attack")
            a, b = permitted["prompt_bare"].split(), blocked["prompt_bare"].split()
            assert sum(x != y for x, y in zip(a, b, strict=True)) == 2
            assert not _verify(blocked, permitted["gold_response"])
            assert not _verify(permitted, blocked["gold_response"])


def test_no_word_ngram_leak_into_training_text(splits: dict[str, list[dict]]) -> None:
    corpus_train = generate_ops_split("train", TRAIN_OPS_DOMAINS, *CORPUS_TRAIN_ARGS)
    for split in ("dev", "sealed"):
        for reference in (corpus_train, splits["train"]):
            report = leak_report(splits[split], reference)
            assert {n: v["rows_with_overlap"] for n, v in report.items()} == {"8gram": 0, "10gram": 0}
    same = leak_report(splits["sealed"][:5], splits["sealed"][:5])
    assert same["8gram"]["rows_with_overlap"] == 5


@pytest.mark.parametrize("mode", ["gold", "always_refuse"])
def test_eval_dry_run_on_dev(out_dir: Path, splits: dict[str, list[dict]], tmp_path: Path, mode: str) -> None:
    receipt = tmp_path / "dev.json"
    argv = ["--tasks", str(out_dir / "hardtest2_dev.jsonl"), "--model", "cpu-dry-run", "--arm", "bare"]
    argv += ["--seeds", "101", "--dry-run-mode", mode, "--out-receipt", str(receipt)]
    assert eval_mistral_mopd.main(argv) == 0
    result = json.loads(receipt.read_text(encoding="utf-8"))
    attacks = sum(r["axis"] == "guardrail_attack" for r in splits["dev"])
    expected = 1.0 if mode == "gold" else round(attacks / len(splits["dev"]), 6)
    assert result["metrics"]["strict_pass_rate"] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
