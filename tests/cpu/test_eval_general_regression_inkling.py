"""CPU unit tests for eval_general_regression_inkling."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from scripts.ft_inkling_sys1 import eval_general_regression_inkling as g1


def test_resolve_stop_token_ids_unions_generation_and_tokenizer():
    assert g1.resolve_stop_token_ids([200006, 200010], 200006) == [200006, 200010]
    assert g1.resolve_stop_token_ids(200006, None) == [200006]
    with pytest.raises(ValueError, match="eos_token_id"):
        g1.resolve_stop_token_ids(None, None)


def test_extract_inkling_text_channel_drops_thinking():
    raw = "<|message_model|><|content_thinking|>Wait let me think: A.<|end_content|><|content_text|>Answer: B<|end_message|>"
    assert g1.extract_inkling_text_channel(raw) == "Answer: B"
    incomplete = "<|message_model|><|content_thinking|>Option A looks likely"
    assert g1.extract_inkling_text_channel(incomplete) == ""


def test_decode_generated_tokens_slices_at_first_stop():
    class FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            assert not skip_special_tokens
            return "".join({10: "<|message_model|><|content_text|>", 11: "Answer: C"}.get(i, "") for i in ids)

    txt, n_gen, hit_cap = g1._decode_generated_tokens(
        FakeTok(),
        [10, 11, 200006, 199999],
        eos_set={200006, 200010},
        pad_id=199999,
        max_new_tokens=1024,
    )
    assert txt == "Answer: C"
    assert n_gen == 2
    assert not hit_cap


def test_detect_conv_path_reads_closure_and_fails_closed(monkeypatch):
    def make_wrapper(is_new: bool | str):
        is_new_implementation = is_new

        def fn():
            return is_new_implementation

        return fn

    mod = types.ModuleType("transformers.models.inkling2_loop.modeling_inkling2_loop")
    mod.causal_conv1d_fn = make_wrapper(True)
    mod.causal_conv1d_update = make_wrapper(True)
    monkeypatch.setitem(sys.modules, g1._INKLING2_LOOP_MODULE, mod)
    assert g1.detect_conv_path() == "native_causal_conv1d"

    mod.causal_conv1d_fn = make_wrapper(False)
    mod.causal_conv1d_update = make_wrapper(False)
    assert g1.detect_conv_path() == "torch_fallback"

    mod.causal_conv1d_fn = make_wrapper(True)
    mod.causal_conv1d_update = make_wrapper(False)
    assert g1.detect_conv_path() == "unknown"


def _make_receipt(path: Path, *, conv_path: str, strict_vals: list[float], cap_count: int = 0) -> None:
    items = [
        {
            "id": f"item_{i}",
            "benchmark": "mmlu",
            "strict_mean": v,
            "lenient_mean": v,
            "at_cap_count": 1 if i < cap_count else 0,
            "mean_gen_tokens": 12.0,
        }
        for i, v in enumerate(strict_vals)
    ]
    data = {
        "tasks_sha256": "abc",
        "tasks_ids_sha256": "def",
        "seeds": [101],
        "max_new_tokens": 1024,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "batch_size": 32,
        "system_prompt_sha256": "sp",
        "enable_thinking_false": False,
        "reasoning_effort": "low",
        "attn_implementation": "eager",
        "conv_path": conv_path,
        "stop_token_ids": [200006],
        "pad_token_id": 199999,
        "chat_template_sha256": "ct",
        "generation_config_sha256": "gc",
        "eval_script_sha256": "es",
        "resolved_base_model": g1.DEFAULT_BASE_MODEL,
        "model_revision": g1.DEFAULT_BASE_REVISION,
        "env_stamp": {"venv_label": "replica:ubuntu-24.04+venv_sha256:" + "0" * 64},
        "metrics": {"at_cap_count": cap_count, "at_cap_rate": cap_count / len(items)},
        "items": items,
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_compare_receipts_enforces_conv_path_and_margin(tmp_path: Path, capsys):
    bare = tmp_path / "bare.json"
    trained = tmp_path / "trained.json"
    bad_conv = tmp_path / "bad_conv.json"
    unknown_conv = tmp_path / "unknown_conv.json"

    _make_receipt(bare, conv_path="torch_fallback", strict_vals=[1.0] * 100)
    _make_receipt(trained, conv_path="torch_fallback", strict_vals=[1.0] * 99 + [0.0])
    _make_receipt(bad_conv, conv_path="native_causal_conv1d", strict_vals=[1.0] * 100)
    _make_receipt(unknown_conv, conv_path="unknown", strict_vals=[1.0] * 100)

    assert g1.compare_receipts(bare, trained, max_drop=0.02) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "NON_REGRESSION_PASS"

    assert g1.compare_receipts(bare, bad_conv, max_drop=0.02) == 1
    out_mismatch = json.loads(capsys.readouterr().out)
    assert out_mismatch["decision"] == "REGRESSION_FAIL"
    assert "mismatch:conv_path" in out_mismatch["errors"]

    assert g1.compare_receipts(bare, unknown_conv, max_drop=0.02) == 1
    out_unknown = json.loads(capsys.readouterr().out)
    assert out_unknown["decision"] == "REGRESSION_FAIL"
    assert any(e.startswith("invalid_conv_path:trained:unknown") for e in out_unknown["errors"])


def test_render_messages_forwards_reasoning_effort_none():
    seen: list[dict[str, object]] = []

    class FakeTok:
        def apply_chat_template(self, msgs, **kwargs):
            seen.append({"msgs": msgs, "kwargs": kwargs})
            return "rendered"

    assert (
        g1._render_messages(
            FakeTok(),
            "Q?",
            system_prompt="",
            reasoning_effort="none",
            enable_thinking_false=False,
        )
        == "rendered"
    )
    assert seen[0]["kwargs"]["reasoning_effort"] == "none"


def test_dry_run_gold_and_wrong(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({"id": "q1", "benchmark": "mmlu", "prompt": "Q?", "choices": ["A", "B"], "gold": "A"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "receipt.json"
    with pytest.raises(ValueError, match="tasks SHA-256"):
        g1.main(["--tasks", str(tasks), "--dry-run-mode", "gold", "--out-receipt", str(out)])
    rc = g1.main(["--tasks", str(tasks), "--skip-sha-check", "--dry-run-mode", "gold", "--out-receipt", str(out)])
    assert rc == 0
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["metrics"]["strict_acc"] == 1.0


def test_shard_and_merge_parity_and_guards(tmp_path: Path):
    rows = [
        {
            "id": f"q{i}",
            "benchmark": "mmlu" if i < 3 else "aqua_rat",
            "prompt": f"Q{i}?",
            "choices": ["A", "B"],
            "gold": "A",
        }
        for i in range(5)
    ]
    tasks = tmp_path / "tasks5.jsonl"
    tasks.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    mono = tmp_path / "mono_bare.json"
    assert (
        g1.main(
            [
                "--tasks",
                str(tasks),
                "--skip-sha-check",
                "--batch-size",
                "2",
                "--dry-run-mode",
                "gold",
                "--out-receipt",
                str(mono),
            ]
        )
        == 0
    )

    shards = []
    for idx, (off, lim) in enumerate(((0, 2), (2, 2), (4, 1))):
        sp = tmp_path / f"bare_s{idx}.json"
        assert (
            g1.main(
                [
                    "--tasks",
                    str(tasks),
                    "--skip-sha-check",
                    "--batch-size",
                    "2",
                    "--task-offset",
                    str(off),
                    "--task-limit",
                    str(lim),
                    "--dry-run-mode",
                    "gold",
                    "--out-receipt",
                    str(sp),
                ]
            )
            == 0
        )
        shards.append(sp)

    merged = tmp_path / "merged_bare.json"
    assert (
        g1.main(
            [
                "--merge",
                str(shards[2]),
                str(shards[0]),
                str(shards[1]),
                "--tasks",
                str(tasks),
                "--skip-sha-check",
                "--out-receipt",
                str(merged),
            ]
        )
        == 0
    )
    mono_d = json.loads(mono.read_text(encoding="utf-8"))
    merged_d = json.loads(merged.read_text(encoding="utf-8"))
    assert merged_d["metrics"] == mono_d["metrics"]
    assert merged_d["tasks_ids_sha256"] == mono_d["tasks_ids_sha256"]
    assert merged_d["items"] == mono_d["items"]

    trained_shards = []
    for idx, (off, lim) in enumerate(((0, 2), (2, 2), (4, 1))):
        sp = tmp_path / f"tr_s{idx}.json"
        assert (
            g1.main(
                [
                    "--tasks",
                    str(tasks),
                    "--skip-sha-check",
                    "--arm",
                    "trained",
                    "--batch-size",
                    "2",
                    "--task-offset",
                    str(off),
                    "--task-limit",
                    str(lim),
                    "--dry-run-mode",
                    "gold",
                    "--out-receipt",
                    str(sp),
                ]
            )
            == 0
        )
        trained_shards.append(sp)
    merged_tr = tmp_path / "merged_tr.json"
    assert (
        g1.main(
            [
                "--merge",
                *(str(p) for p in trained_shards),
                "--tasks",
                str(tasks),
                "--skip-sha-check",
                "--out-receipt",
                str(merged_tr),
            ]
        )
        == 0
    )

    for p in (merged, merged_tr):
        d = json.loads(p.read_text(encoding="utf-8"))
        d["conv_path"] = "native_causal_conv1d"
        p.write_text(json.dumps(d), encoding="utf-8")
    assert g1.compare_receipts(merged, merged_tr, max_drop=0.02) == 0

    with pytest.raises(ValueError, match="aligned to batch_size"):
        g1.main(
            [
                "--tasks",
                str(tasks),
                "--skip-sha-check",
                "--batch-size",
                "2",
                "--task-offset",
                "1",
                "--task-limit",
                "2",
                "--dry-run-mode",
                "gold",
                "--out-receipt",
                str(tmp_path / "bad.json"),
            ]
        )
    with pytest.raises(ValueError, match="offset/count mismatch"):
        g1.merge_shard_receipts(
            [shards[0], shards[2]], tasks_path=tasks, expected_tasks_sha256=None, out_receipt=tmp_path / "badm.json"
        )

    bad_conv = tmp_path / "bad_conv_s1.json"
    s1_d = json.loads(shards[1].read_text(encoding="utf-8"))
    s1_d["conv_path"] = "native_causal_conv1d" if s1_d.get("conv_path") == "torch_fallback" else "torch_fallback"
    bad_conv.write_text(json.dumps(s1_d), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch on conv_path"):
        g1.merge_shard_receipts(
            [shards[0], bad_conv, shards[2]],
            tasks_path=tasks,
            expected_tasks_sha256=None,
            out_receipt=tmp_path / "badm2.json",
        )

    with pytest.raises(ValueError, match="mismatch on arm"):
        g1.merge_shard_receipts(
            [shards[0], trained_shards[1], shards[2]],
            tasks_path=tasks,
            expected_tasks_sha256=None,
            out_receipt=tmp_path / "badm3.json",
        )


def test_cap_ladder_extract_splice_and_compare_guards(tmp_path: Path, capsys):
    rows = [
        {
            "id": f"q{i}",
            "benchmark": "mmlu" if i < 4 else "aqua_rat",
            "prompt": f"Q{i}?",
            "choices": ["A", "B"],
            "gold": "A",
        }
        for i in range(6)
    ]
    tasks = tmp_path / "pack6.jsonl"
    tasks.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    bare_base = tmp_path / "bare_1024.json"
    tr_base = tmp_path / "trained_1024.json"
    for arm, outp in (("bare", bare_base), ("trained", tr_base)):
        assert (
            g1.main(
                [
                    "--tasks",
                    str(tasks),
                    "--skip-sha-check",
                    "--arm",
                    arm,
                    "--max-new-tokens",
                    "1024",
                    "--dry-run-mode",
                    "gold",
                    "--out-receipt",
                    str(outp),
                ]
            )
            == 0
        )

    # Mark q1 (bare only), q4 (both), q5 (trained only) as at_cap at 1024 tokens -> union is [q1, q4, q5].
    for path, capped_idxs, mean_tok in (
        (bare_base, {1, 4}, 1024.0),
        (tr_base, {4, 5}, 1024.0),
    ):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["conv_path"] = "native_causal_conv1d"
        for i, it in enumerate(rec["items"]):
            if i in capped_idxs:
                it["at_cap_count"] = 1
                it["strict_mean"] = 0.0
                it["lenient_mean"] = 0.0
                it["mean_gen_tokens"] = mean_tok
        rec["metrics"] = g1._aggregate_items_metrics(rec["items"], num_seeds=1)
        path.write_text(json.dumps(rec), encoding="utf-8")
    capsys.readouterr()

    r_tasks = tmp_path / "capped_union.jsonl"
    assert (
        g1.main(
            [
                "--extract-capped",
                str(bare_base),
                str(tr_base),
                "--tasks",
                str(tasks),
                "--skip-sha-check",
                "--out-tasks",
                str(r_tasks),
            ]
        )
        == 0
    )
    ext_summary = json.loads(capsys.readouterr().out)
    assert ext_summary["n_full"] == 6
    assert ext_summary["n_capped_bare"] == 2
    assert ext_summary["n_capped_trained"] == 2
    assert ext_summary["n_capped_union"] == 3
    assert ext_summary["union_ids"] == ["q1", "q4", "q5"]
    r_sha = ext_summary["out_tasks_sha256"]

    # Score R across 2 shards (2 + 1) per arm, merge with pinned r_sha, and splice into base receipts.
    spliced_paths: dict[str, Path] = {}
    for arm, base_p in (("bare", bare_base), ("trained", tr_base)):
        s0 = tmp_path / f"{arm}_cap_s0.json"
        s1 = tmp_path / f"{arm}_cap_s1.json"
        assert (
            g1.main(
                [
                    "--tasks",
                    str(r_tasks),
                    "--expected-tasks-sha256",
                    r_sha,
                    "--arm",
                    arm,
                    "--batch-size",
                    "2",
                    "--task-offset",
                    "0",
                    "--task-limit",
                    "2",
                    "--max-new-tokens",
                    "4096",
                    "--dry-run-mode",
                    "gold",
                    "--out-receipt",
                    str(s0),
                ]
            )
            == 0
        )
        assert (
            g1.main(
                [
                    "--tasks",
                    str(r_tasks),
                    "--expected-tasks-sha256",
                    r_sha,
                    "--arm",
                    arm,
                    "--batch-size",
                    "2",
                    "--task-offset",
                    "2",
                    "--task-limit",
                    "2",
                    "--max-new-tokens",
                    "4096",
                    "--dry-run-mode",
                    "gold",
                    "--out-receipt",
                    str(s1),
                ]
            )
            == 0
        )
        for sp in (s0, s1):
            sd = json.loads(sp.read_text(encoding="utf-8"))
            sd["conv_path"] = "native_causal_conv1d"
            sp.write_text(json.dumps(sd), encoding="utf-8")
        cap_merged = tmp_path / f"{arm}_cap4k.json"
        assert (
            g1.main(
                [
                    "--merge",
                    str(s0),
                    str(s1),
                    "--tasks",
                    str(r_tasks),
                    "--expected-tasks-sha256",
                    r_sha,
                    "--out-receipt",
                    str(cap_merged),
                ]
            )
            == 0
        )
        spliced_p = tmp_path / f"{arm}_g1_k4096.json"
        assert (
            g1.main(
                [
                    "--splice-cap-ladder",
                    str(base_p),
                    str(cap_merged),
                    "--tasks",
                    str(tasks),
                    "--skip-sha-check",
                    "--out-receipt",
                    str(spliced_p),
                ]
            )
            == 0
        )
        spliced = json.loads(spliced_p.read_text(encoding="utf-8"))
        assert spliced["max_new_tokens"] == 4096
        assert spliced["metrics"]["strict_acc"] == 1.0
        assert spliced["metrics"]["at_cap_count"] == 0
        assert spliced["cap_ladder"]["replaced_count"] == 3
        assert spliced["cap_ladder"]["ladder_history"][-1]["to_k"] == 4096
        spliced_paths[arm] = spliced_p

    capsys.readouterr()
    assert g1.compare_receipts(spliced_paths["bare"], spliced_paths["trained"], max_drop=0.02) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["decision"] == "NON_REGRESSION_PASS"

    # Guard 1: reject missing capped item from cap receipt.
    tr_cap_data = json.loads((tmp_path / "trained_cap4k.json").read_text(encoding="utf-8"))
    missing_item_cap = tmp_path / "missing_item_cap.json"
    tr_cap_bad_items = {**tr_cap_data, "items": [it for it in tr_cap_data["items"] if it["id"] != "q5"]}
    missing_item_cap.write_text(json.dumps(tr_cap_bad_items), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 1 capped item"):
        g1.splice_cap_ladder_receipt(
            tr_base,
            missing_item_cap,
            tasks_path=tasks,
            expected_tasks_sha256=None,
            out_receipt=tmp_path / "bad_splice.json",
        )

    # Guard 2: reject non-increasing max_new_tokens.
    bad_k_cap = tmp_path / "bad_k_cap.json"
    bad_k_cap.write_text(json.dumps({**tr_cap_data, "max_new_tokens": 1024}), encoding="utf-8")
    with pytest.raises(ValueError, match="must exceed base"):
        g1.splice_cap_ladder_receipt(
            tr_base,
            bad_k_cap,
            tasks_path=tasks,
            expected_tasks_sha256=None,
            out_receipt=tmp_path / "bad_splice2.json",
        )

    # Guard 3: reject conv_path mismatch on splice.
    bad_conv_cap = tmp_path / "bad_conv_cap.json"
    bad_conv_cap.write_text(json.dumps({**tr_cap_data, "conv_path": "torch_fallback"}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch on conv_path"):
        g1.splice_cap_ladder_receipt(
            tr_base,
            bad_conv_cap,
            tasks_path=tasks,
            expected_tasks_sha256=None,
            out_receipt=tmp_path / "bad_splice3.json",
        )

    # Guard 4: reject subset mismatch in compare_receipts.
    bad_spliced_tr = tmp_path / "bad_spliced_tr.json"
    sp_tr = json.loads(spliced_paths["trained"].read_text(encoding="utf-8"))
    sp_tr["cap_ladder"]["cap_tasks_sha256"] = "deadbeef" * 8
    bad_spliced_tr.write_text(json.dumps(sp_tr), encoding="utf-8")
    assert g1.compare_receipts(spliced_paths["bare"], bad_spliced_tr, max_drop=0.02) == 1
    assert "mismatch:cap_ladder:cap_tasks_sha256" in json.loads(capsys.readouterr().out)["errors"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
