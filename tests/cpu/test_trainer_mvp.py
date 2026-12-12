"""CPU tests for Arm A/B configs, exact FP32 Option-KL loss/gradients, and reproduce.sh."""

import ast
import dataclasses
import importlib
import importlib.util
import json
import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import transformers
import yaml

_HERE = Path(__file__).resolve()
if (_HERE.parent / "train_option_kl.py").is_file():
    _CONFIG_DIR = _HERE.parent
    _SCRIPT_PATH = _HERE.parent / "train_option_kl.py"
    _REPRODUCE_PATH = _HERE.parent / "reproduce.sh"
    _SUBMISSION_PATH = _HERE.parents[1] / "prereg/submission.yaml"
else:
    _REPO_ROOT = _HERE.parents[2]
    _CONFIG_DIR = _REPO_ROOT / "configs/ft_inkling_sys1"
    _SCRIPT_PATH = _REPO_ROOT / "scripts/ft_inkling_sys1/train_option_kl.py"
    _REPRODUCE_PATH = _REPO_ROOT / "scripts/ft_inkling_sys1/reproduce.sh"
    _SUBMISSION_PATH = _REPO_ROOT / "competition/submission.yaml"

_SPEC = importlib.util.spec_from_file_location("train_option_kl", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
train_option_kl = importlib.util.module_from_spec(_SPEC)
sys.modules["train_option_kl"] = train_option_kl
_SPEC.loader.exec_module(train_option_kl)

# Pinned Halo db5cca3f config dataclass fields from halo/configs/*.py and TRL SFTConfig/ModelConfig.
_HALO_EXTRA_CONFIG_FIELDS = {
    "PROJECT_NAME",
    "added_special_tokens",
    "allow_cross_document_linear_attention",
    "allow_optimizer_warm_restart",
    "assistant_message_template",
    "assistant_only_loss",
    "bf16_optimizer",
    "bnb_4bit_quant_storage",
    "bnb_4bit_quant_type",
    "bos_token",
    "chat_template",
    "chat_template_path",
    "completion_only_loss",
    "context_parallel_size",
    "conversation_field",
    "dataset",
    "dataset_kwargs",
    "dataset_num_proc",
    "dataset_ratio",
    "dataset_text_field",
    "dtype",
    "enable_efficiency_metrics",
    "enable_moe_metrics",
    "enable_torch_profiler",
    "eos_token",
    "ep_buffer_backend",
    "ep_lazy_loading",
    "ep_scope",
    "eval_packing",
    "eval_token_sources",
    "expert_parallel_size",
    "expert_tensor_parallel_size",
    "force_chat_template",
    "fp32_experts",
    "fp32_grad_reduce",
    "fp32_non_ep_params",
    "fp32_router",
    "freeze_layers_patterns",
    "freeze_vision_tower",
    "frozen_quantized_experts",
    "fsdp_defer_grad_sync",
    "fsdp_reshard_after_backward",
    "fsdp_reshard_after_forward",
    "fsdp_shard_ep1_experts",
    "generate_eval_examples",
    "gradient_checkpointing_plan",
    "images_field",
    "init_from_scratch",
    "interleaved_thinking",
    "load_in_4bit",
    "load_in_8bit",
    "log_decoded_samples",
    "lora_alpha",
    "lora_dropout",
    "lora_modules_to_save",
    "lora_r",
    "lora_target_modules",
    "lora_target_parameters",
    "lora_task_type",
    "lowp_apply_dense_mlp",
    "lowp_apply_moe_experts",
    "lowp_backend",
    "lowp_backward_precision",
    "lowp_keep_first_blocks",
    "lowp_keep_last_blocks",
    "lowp_precision",
    "max_concurrent_loading",
    "max_consecutive_nonfinite_steps",
    "max_length",
    "max_pixels",
    "merge_expert_lora_on_save",
    "min_pixels",
    "model_init_kwargs",
    "model_name_or_path",
    "model_revision",
    "model_supports_system_role",
    "moe_balancing",
    "mtp_head_source",
    "mtp_loss_type",
    "mtp_loss_weight",
    "mtp_min_acceptance_gain",
    "mtp_train_scope",
    "num_eval_examples",
    "num_full_model_params",
    "nvlink_domain_size",
    "overwrite_output_dir",
    "packing",
    "packing_strategy",
    "pad_to_multiple_of",
    "pad_token",
    "padding_free",
    "pipeline_microbatches",
    "pipeline_parallel_size",
    "pipeline_schedule",
    "pipeline_split",
    "profiler_active",
    "profiler_output_dir",
    "profiler_ranks",
    "profiler_record_memory_snapshot",
    "profiler_wait",
    "profiler_warmup",
    "project_name",
    "reasoning_effort_field",
    "report_mfu_diagnostics",
    "reset_sinks",
    "router_aux_loss_coef",
    "router_balancing_rate",
    "save_completions",
    "save_max_shard_size",
    "save_sharded_ep",
    "shuffle_dataset",
    "system_prompt",
    "tensor_parallel_size",
    "test_size",
    "text_only_model",
    "token_sources",
    "tokenizer_backend",
    "tools_field",
    "train_on_completions_only",
    "train_on_last_assistant_only",
    "train_sinks",
    "tree_full_attention",
    "tree_packing",
    "tree_share_markers",
    "tree_share_requires",
    "truncation_mode",
    "trust_remote_code",
    "unfreeze_layers_patterns",
    "use_bnb_nested_quant",
    "use_dora",
    "use_grouped_gemm",
    "use_hsdp",
    "use_peft",
    "use_rslora",
    "attn_implementation",
    "loss_type",
}
_FORBIDDEN_TRL_OR_INERT_KEYS = {
    "completion_only_loss",
    "assistant_only_loss",
    "dataset_text_field",
    "dataset_kwargs",
    "chat_template_path",
    "group_by_length",
    "tree_packing",
    "mtp_loss_weight",
    "allow_cross_document_linear_attention",
}
_INTERNAL_LEAK_PATTERNS = (
    re.compile(r"\b" + "HALO" + r"-\d+\b", re.IGNORECASE),
    re.compile(r"\b" + "AC" + r"-\d+\b", re.IGNORECASE),
    re.compile("/" + "Users" + "/"),
    re.compile("/(?:" + "home" + "|" + "private" + ")/"),
)
_ARM_CONFIGS = ("inkling2_mini_sys1_sft_naive.yaml", "inkling2_mini_sys1_kl.yaml")
_ARM_B_EXTRA_KEYS = {"json_loss_weight", "json_value_weight", "json_syntax_weight"}


def _extract_halo_ast_fields() -> set[str] | None:
    """Read real Halo config dataclass fields via AST if the halo package root is discoverable."""
    spec = importlib.util.find_spec("halo")
    halo_pkg = Path(spec.origin).parent if spec and spec.origin else (_HERE.parents[2] / "halo")
    cfg_dir = halo_pkg / "configs"
    if not (cfg_dir / "sft.py").is_file():
        return None
    names: set[str] = set()
    for fname in ("sft.py", "script_arguments.py", "parallelism_arguments.py"):
        tree = ast.parse((cfg_dir / fname).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        names.add(stmt.target.id)
    return names


class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab = {
            "<|message_model|>": 200001,
            "<|content_text|>": 200004,
            **{chr(ord("A") + i): 32 + i for i in range(8)},
            **{" " + chr(ord("A") + i): 100 + i for i in range(8)},
        }

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._vocab:
            return [self._vocab[text]]
        return [999, 998]


def test_yaml_keys_against_halo_schema() -> None:
    ta_fields = {f.name for f in dataclasses.fields(transformers.TrainingArguments)}
    allowed = ta_fields | _HALO_EXTRA_CONFIG_FIELDS
    halo_ast = _extract_halo_ast_fields()
    if halo_ast is not None:
        missing_ast = halo_ast - allowed
        assert not missing_ast, f"Schema map drift vs halo/configs AST: {sorted(missing_ast)}"

    for cfg_name in _ARM_CONFIGS:
        cfg = yaml.safe_load((_CONFIG_DIR / cfg_name).read_text(encoding="utf-8"))
        assert isinstance(cfg, dict) and cfg, f"Expected non-empty dict in {cfg_name}"
        extra = _ARM_B_EXTRA_KEYS if cfg_name == _ARM_CONFIGS[1] else set()
        unknown = set(cfg.keys()) - (allowed | extra)
        assert not unknown, f"{cfg_name} contains unknown Halo/SFTConfig keys: {sorted(unknown)}"
        forbidden = set(cfg.keys()) & _FORBIDDEN_TRL_OR_INERT_KEYS
        assert not forbidden, f"{cfg_name} sets refused/inert keys: {sorted(forbidden)}"

    if (
        importlib.util.find_spec("trl") is not None
        and importlib.util.find_spec("halo") is not None
        and importlib.util.find_spec("halo.configs.parser") is not None
    ):
        trl = importlib.import_module("trl")
        parser_mod = importlib.import_module("halo.configs.parser")
        sft_mod = importlib.import_module("halo.configs.sft")
        sa_mod = importlib.import_module("halo.configs.script_arguments")
        pa_mod = importlib.import_module("halo.configs.parallelism_arguments")
        for cfg_name in _ARM_CONFIGS:
            dataclasses_tuple = (
                sft_mod.SFTScriptArguments,
                trl.SFTConfig,
                sa_mod.ModelArguments,
                pa_mod.ParallelismArguments,
            )
            if cfg_name == _ARM_CONFIGS[1]:
                dataclasses_tuple = (*dataclasses_tuple, train_option_kl.OptionKLArguments)
            parser = parser_mod.HaloArgumentParser(dataclasses_tuple)
            parsed = parser.parse_dict(parser.load_values([str(_CONFIG_DIR / cfg_name)]))
            assert len(parsed) == len(dataclasses_tuple)
            if cfg_name == _ARM_CONFIGS[1]:
                assert parsed[1].train_sampling_strategy == "random"
                assert parsed[1].max_steps == 140 and parsed[1].save_steps == 70
                assert parsed[4].json_loss_weight == 2.5
                assert parsed[4].json_value_weight == 4.0
                assert parsed[4].json_syntax_weight == 0.25
            overridden = parser.parse_dict(
                parser.load_values(
                    [
                        str(_CONFIG_DIR / cfg_name),
                        "--output_dir=/tmp/out",
                        "--save_steps=40",
                        "--eval_steps=40",
                    ]
                )
            )
            assert overridden[1].save_steps == 40
            assert overridden[1].eval_steps == 40
            with pytest.raises(ValueError, match="CLI override --dataset is not supported"):
                parser.load_values([str(_CONFIG_DIR / cfg_name), "--dataset=/tmp/x.jsonl"])


def test_yaml_inkling_sys1_invariants_and_hygiene() -> None:
    expected_regex = (
        r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    )
    compiled = re.compile(expected_regex)
    assert compiled.fullmatch("language_model.layers.6.self_attn.relative_position_bias.linear")
    assert compiled.fullmatch("language_model.layers.0.self_attn.o_proj.linear")
    assert not compiled.fullmatch("vision_tower.encoder.layers.0.self_attn.q_proj")
    assert not compiled.fullmatch("language_model.layers.6.mlp.experts.0.gate_up_proj")

    arm_a = yaml.safe_load((_CONFIG_DIR / _ARM_CONFIGS[0]).read_text(encoding="utf-8"))
    arm_b = yaml.safe_load((_CONFIG_DIR / _ARM_CONFIGS[1]).read_text(encoding="utf-8"))
    for cfg in (arm_a, arm_b):
        assert cfg["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
        assert cfg["model_revision"] == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
        assert cfg["attn_implementation"] == "eager"
        assert cfg["pad_token"] == "<|endoftext|>"
        assert cfg["moe_balancing"] == "none"
        assert cfg["use_peft"] is True and cfg["lora_r"] == 16 and cfg["lora_alpha"] == 32
        assert cfg["lora_target_modules"] == expected_regex
        assert cfg["assistant_message_template"] == "<|message_model|>"
        assert cfg["reasoning_effort_field"] == "reasoning_effort"
        assert cfg["max_length"] == 2048

    assert arm_a["max_steps"] == 160 and arm_a["save_steps"] == 80 and arm_a["save_total_limit"] >= 2
    assert arm_a["packing"] is True and arm_a["per_device_train_batch_size"] == 1
    assert arm_b["max_steps"] == 140 and arm_b["save_steps"] == 70 and arm_b["save_total_limit"] >= 2
    assert arm_b["packing"] is False and arm_b["use_liger_kernel"] is False
    assert arm_b["loss_type"] == "nll" and arm_b["remove_unused_columns"] is False
    assert arm_b["train_sampling_strategy"] == "random" and "length_column_name" not in arm_b
    assert arm_b["json_loss_weight"] == 2.5 and arm_b["json_value_weight"] == 4.0
    assert arm_b["json_syntax_weight"] == 0.25

    for path in (_CONFIG_DIR / _ARM_CONFIGS[0], _CONFIG_DIR / _ARM_CONFIGS[1], _SCRIPT_PATH, _REPRODUCE_PATH, _HERE):
        text = path.read_text(encoding="utf-8")
        for pat in _INTERNAL_LEAK_PATTERNS:
            assert not pat.search(text), f"Forbidden internal pattern {pat.pattern} found in {path.name}"


def test_option_kl_loss_exact_math_and_invariance() -> None:
    vocab_size, seq_len = 120, 6
    option_pairs = [[32 + i, 100 + i] for i in range(8)]
    gold_probs = torch.tensor(
        [
            [0.65, 0.25, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.20, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    n_options = torch.tensor([3, 2], dtype=torch.long)
    answer_pos = torch.tensor([4, 5], dtype=torch.long)
    opt_tensor = torch.tensor([option_pairs, option_pairs], dtype=torch.long)

    # Construct exact logits where log(exp(bare) + exp(spaced)) + shift == log(gold_probs).
    logits_calibrated = torch.full((2, seq_len, vocab_size), -30.0, dtype=torch.bfloat16)
    for row_idx, k in enumerate((3, 2)):
        pos = int(answer_pos[row_idx].item()) - 1
        for opt_idx in range(k):
            p = float(gold_probs[row_idx, opt_idx].item())
            bare_id, sp_id = option_pairs[opt_idx]
            # Split mass unevenly (75% bare / 25% spaced) and add constant offset +4.0.
            logits_calibrated[row_idx, pos, bare_id] = math.log(0.75 * p) + 4.0
            logits_calibrated[row_idx, pos, sp_id] = math.log(0.25 * p) + 4.0
        # Plant large logits on padded slots >= k; mask must completely zero them out.
        for unused_idx in range(k, 8):
            bare_id, sp_id = option_pairs[unused_idx]
            logits_calibrated[row_idx, pos, bare_id] = 25.0
            logits_calibrated[row_idx, pos, sp_id] = 25.0

    loss_cal = train_option_kl.compute_option_kl_loss(logits_calibrated, answer_pos, n_options, gold_probs, opt_tensor)
    assert math.isfinite(float(loss_cal.item()))
    assert abs(float(loss_cal.item())) < 2e-3

    # Miscalibrated logits in FP32: compare against analytic sum(g * log(g / p)).
    logits_bad = torch.zeros((1, 4, vocab_size), dtype=torch.float32)
    ans = torch.tensor([2], dtype=torch.long)
    n_opt = torch.tensor([3], dtype=torch.long)
    gold1 = torch.tensor([[0.7, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    opt1 = torch.tensor([option_pairs], dtype=torch.long)
    raw_scores = [(1.2, 0.4), (0.3, -0.5), (-1.1, -0.2)]
    opt_logp = []
    for opt_idx, (lb, ls) in enumerate(raw_scores):
        b_id, s_id = option_pairs[opt_idx]
        logits_bad[0, 1, b_id] = lb
        logits_bad[0, 1, s_id] = ls
        opt_logp.append(math.log(math.exp(lb) + math.exp(ls)))
    z = math.log(sum(math.exp(x) for x in opt_logp))
    expected_kl = sum(
        g * (math.log(g) - (lp - z)) for g, lp in zip(gold1[0, :3].tolist(), opt_logp, strict=True) if g > 0
    )
    loss_bad = train_option_kl.compute_option_kl_loss(logits_bad, ans, n_opt, gold1, opt1)
    assert float(loss_bad.item()) > 0.0
    assert abs(float(loss_bad.item()) - expected_kl) < 1e-6


def test_option_kl_loss_finite_difference_gradients() -> None:
    torch.manual_seed(7)
    vocab_size, seq_len = 24, 4
    option_pairs = [[i, 8 + i] for i in range(8)]
    logits = (0.3 * torch.randn(2, seq_len, vocab_size, dtype=torch.float32)).requires_grad_(True)
    answer_pos = torch.tensor([2, 3], dtype=torch.long)
    n_options = torch.tensor([3, 2], dtype=torch.long)
    gold_probs = torch.tensor(
        [
            [0.6, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.25, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    opt_tensor = torch.tensor([option_pairs, option_pairs], dtype=torch.long)

    loss = train_option_kl.compute_option_kl_loss(logits, answer_pos, n_options, gold_probs, opt_tensor)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Exact zero gradient on non-answer time positions and masked option slots (>= n_options).
    assert torch.all(logits.grad[0, 0, :] == 0.0)
    assert torch.all(logits.grad[1, 1, :] == 0.0)
    assert torch.all(logits.grad[1, 2, 2:8] == 0.0)
    assert torch.all(logits.grad[1, 2, 10:16] == 0.0)
    assert torch.all(logits.grad[:, :, 16:] == 0.0)

    eps = 1e-3
    with torch.no_grad():
        for row_idx, k in enumerate((3, 2)):
            pos = int(answer_pos[row_idx].item()) - 1
            for opt_idx in range(k):
                for tok_id in option_pairs[opt_idx]:
                    lp = logits.detach().clone()
                    lm = logits.detach().clone()
                    lp[row_idx, pos, tok_id] += eps
                    lm[row_idx, pos, tok_id] -= eps
                    fd = (
                        train_option_kl.compute_option_kl_loss(lp, answer_pos, n_options, gold_probs, opt_tensor)
                        - train_option_kl.compute_option_kl_loss(lm, answer_pos, n_options, gold_probs, opt_tensor)
                    ) / (2.0 * eps)
                    analytic = float(logits.grad[row_idx, pos, tok_id].item())
                    assert abs(analytic - float(fd.item())) < 1e-4


def test_mixed_batch_collator_and_trainer_compute_loss() -> None:
    vocab_size = 120
    option_pairs = [[32 + i, 100 + i] for i in range(8)]

    def fake_base_collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [0] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append([-100] * max(len(f["input_ids"]) - 2, 0) + f["input_ids"][-2:] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    collator = train_option_kl.OptionKLDataCollator(fake_base_collator)
    features = [
        {
            "input_ids": [1, 2, 33, 4],
            "attention_mask": [1, 1, 1, 1],
            "length": 4,
            "kl_mask": True,
            "answer_pos": 2,
            "n_options": 2,
            "gold_probs": [0.25, 0.75] + [0.0] * 6,
            "option_token_ids": option_pairs,
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6],
            "attention_mask": [1, 1, 1, 1, 1, 1],
            "length": 6,
            "kl_mask": False,
            "answer_pos": 0,
            "n_options": 0,
            "gold_probs": [0.0] * 8,
            "option_token_ids": option_pairs,
        },
    ]
    batch = collator(features)
    assert batch["input_ids"].shape == (2, 6)
    assert batch["kl_mask"].tolist() == [True, False]
    assert batch["gold_probs"].dtype == torch.float32

    seen_keys: set[str] = set()
    seen_use_cache: list[object] = []
    weight = torch.nn.Parameter(torch.randn(vocab_size, 1, dtype=torch.float32))

    class _MockModel:
        training = True

        def __call__(self, **kwargs):
            seen_keys.update(kwargs.keys())
            seen_use_cache.append(kwargs.get("use_cache"))
            bsz, seq = kwargs["input_ids"].shape
            logits = weight.view(1, 1, vocab_size).expand(bsz, seq, vocab_size).clone()
            return type("Out", (), {"logits": logits})()

    trainer = object.__new__(train_option_kl.OptionKLSFTTrainer)
    trainer.model = _MockModel()
    loss, outputs = trainer.compute_loss(trainer.model, {**batch, "_prediction_loss_only": True}, return_outputs=True)

    assert seen_keys == {"input_ids", "attention_mask", "use_cache"}
    assert seen_use_cache == [False]
    expected_kl = train_option_kl.compute_option_kl_loss(
        outputs.logits[:1],
        batch["answer_pos"][:1],
        batch["n_options"][:1],
        batch["gold_probs"][:1],
        batch["option_token_ids"][:1],
    )
    shift_logits = outputs.logits[1:, :-1, :].reshape(-1, vocab_size)
    shift_labels = batch["labels"][1:, 1:].reshape(-1)
    expected_ce = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)
    assert abs(float(loss.item()) - float((0.5 * (expected_kl + expected_ce)).item())) < 1e-6

    loss.backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()


def test_locate_answer_position_and_option_pairs() -> None:
    tok = _MockTokenizer()
    pairs = train_option_kl.resolve_option_token_pairs(tok)
    assert len(pairs) == 8 and pairs[1] == [33, 101]

    ids = [10, 200001, 200004, 32, 200001, 200004, 33, 200006]
    assert train_option_kl.locate_answer_position(ids, [200001, 200004]) == 6

    with pytest.raises(ValueError):
        train_option_kl.locate_answer_position([10, 20, 30], [200001, 200004])
    with pytest.raises(ValueError):
        train_option_kl.locate_answer_position([10, 200001, 200004], [200001, 200004])


def test_reproduce_sh_syntax_and_fail_loud_without_branch(tmp_path: Path) -> None:
    syntax = subprocess.run(["bash", "-n", str(_REPRODUCE_PATH)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    # Simulate running reproduce.sh on base commit without branch scripts.
    bare_repro = tmp_path / "scripts/ft_inkling_sys1/reproduce.sh"
    bare_repro.parent.mkdir(parents=True)
    bare_repro.write_text(_REPRODUCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    proc = subprocess.run(["bash", str(bare_repro)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert "missing required ft-inkling branch files" in proc.stderr


def test_reproduce_sh_rewrites_dataset_yaml_without_cli_override(tmp_path: Path) -> None:
    repro_src = _REPRODUCE_PATH.read_text(encoding="utf-8")
    assert "--dataset=" not in repro_src

    (tmp_path / "scripts/training").mkdir(parents=True)
    (tmp_path / "scripts/ft_inkling_sys1").mkdir(parents=True)
    (tmp_path / "configs/ft_inkling_sys1").mkdir(parents=True)

    (tmp_path / "scripts/training/sft.py").write_text("print('stub sft')\n", encoding="utf-8")
    (tmp_path / "scripts/ft_inkling_sys1/train_option_kl.py").write_text("print('stub kl')\n", encoding="utf-8")
    fake_repro = tmp_path / "scripts/ft_inkling_sys1/reproduce.sh"
    fake_repro.write_text(repro_src, encoding="utf-8")

    (tmp_path / "scripts/ft_inkling_sys1/build_mvp_dataset.py").write_text(
        "import argparse, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--out-dir', required=True)\n"
        "p.add_argument('--quiet', action='store_true')\n"
        "a, _ = p.parse_known_args()\n"
        "d = pathlib.Path(a.out_dir)\n"
        "d.mkdir(parents=True, exist_ok=True)\n"
        "(d / 'arm_a_train.jsonl').write_text('{}\\n', encoding='utf-8')\n"
        "(d / 'arm_b_train.jsonl').write_text('{}\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    for cfg_name in _ARM_CONFIGS:
        (tmp_path / "configs/ft_inkling_sys1" / cfg_name).write_text(
            (_CONFIG_DIR / cfg_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    record_path = tmp_path / "recorded_call.json"
    stub_torchrun = tmp_path / "stub_torchrun.sh"
    stub_torchrun.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys, yaml\n"
        "argv = sys.argv[1:]\n"
        "cfg_arg = next(a for a in argv if a.endswith(('.yaml', '.yml')))\n"
        "cfg_data = yaml.safe_load(pathlib.Path(cfg_arg).read_text(encoding='utf-8'))\n"
        f"pathlib.Path({str(record_path)!r}).write_text(json.dumps({{'argv': argv, 'cfg': cfg_data}}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    stub_torchrun.chmod(stub_torchrun.stat().st_mode | stat.S_IXUSR)

    custom_data = tmp_path / "custom_data"
    out_dir = tmp_path / "out"
    env = {
        **os.environ,
        "ARM": "A",
        "DATA_DIR": str(custom_data),
        "OUT_DIR": str(out_dir),
        "TORCHRUN": str(stub_torchrun),
        "PYTHON": sys.executable,
    }
    res = subprocess.run(
        ["bash", str(fake_repro), "--save_steps=40", "--eval_steps=40"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert f"arm A adapter checkpoint (step 80): {out_dir}/checkpoint-80" in res.stdout
    assert "checkpoint-70" not in res.stdout
    recorded = json.loads(record_path.read_text(encoding="utf-8"))
    argv = recorded["argv"]
    assert not any(arg.startswith("--dataset") for arg in argv), argv
    assert f"--output_dir={out_dir}" in argv
    assert "--save_steps=40" in argv
    assert "--eval_steps=40" in argv
    cfg_arg = next(a for a in argv if a.endswith(".yaml"))
    assert recorded["cfg"]["dataset"] == str((custom_data / "arm_a_train.jsonl").resolve())
    assert not Path(cfg_arg).exists(), "Temporary rewritten YAML config should be cleaned up on exit"


def test_reproduce_sh_isolates_default_scratch_and_guards_existing_out_dir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts/training").mkdir(parents=True)
    (repo / "scripts/ft_inkling_sys1").mkdir(parents=True)
    (repo / "configs/ft_inkling_sys1").mkdir(parents=True)
    (repo / "scripts/training/sft.py").write_text("print('stub sft')\n", encoding="utf-8")
    (repo / "scripts/ft_inkling_sys1/train_option_kl.py").write_text("print('stub kl')\n", encoding="utf-8")
    fake_repro = repo / "scripts/ft_inkling_sys1/reproduce.sh"
    fake_repro.write_text(_REPRODUCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "scripts/ft_inkling_sys1/build_mvp_dataset.py").write_text(
        "import argparse, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--out-dir', required=True)\n"
        "a, _ = p.parse_known_args()\n"
        "d = pathlib.Path(a.out_dir)\n"
        "d.mkdir(parents=True, exist_ok=True)\n"
        "(d / 'arm_a_train.jsonl').write_text('{}\\n', encoding='utf-8')\n"
        "(d / 'arm_b_train.jsonl').write_text('{}\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    for cfg_name in _ARM_CONFIGS:
        (repo / "configs/ft_inkling_sys1" / cfg_name).write_text(
            (_CONFIG_DIR / cfg_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    runs_log = tmp_path / "runs.jsonl"
    stub_torchrun = tmp_path / "stub_torchrun.py"
    stub_torchrun.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys, yaml\n"
        "argv = sys.argv[1:]\n"
        "cfg_arg = next(a for a in argv if a.endswith('.yaml'))\n"
        "out_dir = next(a.split('=', 1)[1] for a in argv if a.startswith('--output_dir='))\n"
        "pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)\n"
        "pathlib.Path(out_dir, 'marker.txt').write_text('ok', encoding='utf-8')\n"
        "dataset = yaml.safe_load(pathlib.Path(cfg_arg).read_text(encoding='utf-8'))['dataset']\n"
        f"with open({str(runs_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'dataset': dataset, 'out_dir': out_dir}) + '\\n')\n",
        encoding="utf-8",
    )
    stub_torchrun.chmod(stub_torchrun.stat().st_mode | stat.S_IXUSR)

    scratch_base = tmp_path / "scratch_base"
    scratch_base.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "DATA_DIR",
            "OUT_DIR",
            "DATASET",
            "CONFIG",
            "ARM",
            "ALLOW_EXISTING_OUT_DIR",
            "PYTHONDONTWRITEBYTECODE",
        }
    }
    env.update({"TMPDIR": str(scratch_base), "TORCHRUN": str(stub_torchrun), "PYTHON": sys.executable})

    for _ in range(2):
        res = subprocess.run(["bash", str(fake_repro)], capture_output=True, text=True, env=env)
        assert res.returncode == 0, res.stderr
        assert "selected adapter checkpoint (step 70):" in res.stdout
        assert "checkpoint-80" not in res.stdout

    res_arm_a = subprocess.run(
        ["bash", str(fake_repro)],
        capture_output=True,
        text=True,
        env={**env, "ARM": "A"},
    )
    assert res_arm_a.returncode == 0, res_arm_a.stderr
    assert "arm A adapter checkpoint (step 80):" in res_arm_a.stdout
    assert "checkpoint-70" not in res_arm_a.stdout

    assert not (repo / "data").exists()
    assert not list(repo.rglob("__pycache__"))
    records = [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3
    assert records[0]["out_dir"] != records[1]["out_dir"]
    assert records[0]["dataset"] != records[1]["dataset"]
    for rec in records:
        assert Path(rec["out_dir"]).is_relative_to(scratch_base)
        assert Path(rec["dataset"]).is_relative_to(scratch_base)

    existing_out = Path(records[0]["out_dir"])
    res_dup = subprocess.run(
        ["bash", str(fake_repro)],
        capture_output=True,
        text=True,
        env={**env, "OUT_DIR": str(existing_out)},
    )
    assert res_dup.returncode != 0
    assert "OUT_DIR already exists" in res_dup.stderr

    empty_out = tmp_path / "empty_existing_out"
    empty_out.mkdir()
    res_empty_out = subprocess.run(
        ["bash", str(fake_repro)],
        capture_output=True,
        text=True,
        env={**env, "OUT_DIR": str(empty_out)},
    )
    assert res_empty_out.returncode != 0
    assert "OUT_DIR already exists" in res_empty_out.stderr

    existing_data = Path(records[0]["dataset"]).parent
    res_dup_data = subprocess.run(
        ["bash", str(fake_repro)],
        capture_output=True,
        text=True,
        env={**env, "DATA_DIR": str(existing_data)},
    )
    assert res_dup_data.returncode != 0
    assert "DATA_DIR already exists" in res_dup_data.stderr


def test_build_json_value_mask_subword_spans() -> None:
    class _DecodeTok:
        def __init__(self, pieces: dict[int, str]) -> None:
            self._pieces = pieces

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            if not skip_special_tokens:
                return "".join(self._pieces.get(i, "<sp>") for i in ids)
            return "".join(self._pieces.get(i, "") for i in ids)

    assistant_text = '{"action":{"label":"escalate","confidence":0.75},"dup":{"label":"false","confidence":0.8}}'
    chunks = [
        "{",
        '"action":{"label":"',
        "escal",
        'ate",',
        '"confidence":',
        "0.",
        "75",
        '},"dup":{"label":"',
        "false",
        '","confidence":',
        "0.8",
        "}}",
    ]
    assert "".join(chunks) == assistant_text
    prompt_ids = [10, 200001, 200004]
    completion_ids = list(range(100, 100 + len(chunks)))
    eos_id = 999
    input_ids = prompt_ids + completion_ids + [eos_id]
    tok = _DecodeTok(dict(zip(completion_ids, chunks, strict=True)))

    mask = train_option_kl.build_json_value_mask(input_ids, len(prompt_ids), assistant_text, tok)
    marked_chunks = [
        c for c, m in zip(chunks, mask[len(prompt_ids) : len(prompt_ids) + len(chunks)], strict=True) if m
    ]
    assert marked_chunks == ["escal", 'ate",', "0.", "75", "false", "0.8"]
    assert all(not m for m in mask[: len(prompt_ids)])
    assert mask[-1] is False


def test_value_weighted_json_ce_collator_and_gradients() -> None:
    vocab_size = 120
    option_pairs = [[32 + i, 100 + i] for i in range(8)]

    def fake_base_collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [0] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append([-100] * max(len(f["input_ids"]) - 4, 0) + f["input_ids"][-4:] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    collator = train_option_kl.OptionKLDataCollator(fake_base_collator)
    features = [
        {
            "input_ids": [1, 2, 33, 4],
            "attention_mask": [1, 1, 1, 1],
            "length": 4,
            "kl_mask": True,
            "answer_pos": 2,
            "n_options": 2,
            "gold_probs": [0.25, 0.75] + [0.0] * 6,
            "option_token_ids": option_pairs,
            "value_mask": [False, False, False, False],
        },
        {
            "input_ids": [1, 2, 10, 11, 12, 13],
            "attention_mask": [1, 1, 1, 1, 1, 1],
            "length": 6,
            "kl_mask": False,
            "answer_pos": 2,
            "n_options": 0,
            "gold_probs": [0.0] * 8,
            "option_token_ids": option_pairs,
            "value_mask": [False, False, True, False, True, False],
        },
    ]
    batch = collator(features)
    assert batch["value_mask"].shape == (2, 6)
    assert batch["value_mask"].dtype == torch.bool
    assert batch["value_mask"][0].tolist() == [False] * 6
    assert batch["value_mask"][1].tolist() == [False, False, True, False, True, False]

    seen_keys: set[str] = set()
    logits_param = torch.nn.Parameter(torch.randn(2, 6, vocab_size, dtype=torch.float32))

    class _MockModel:
        training = True

        def __call__(self, **kwargs):
            seen_keys.update(kwargs.keys())
            return type("Out", (), {"logits": logits_param})()

    trainer = object.__new__(train_option_kl.OptionKLSFTTrainer)
    trainer.model = _MockModel()
    trainer.json_loss_weight = 2.5
    trainer.json_value_weight = 4.0
    trainer.json_syntax_weight = 0.25

    loss = trainer.compute_loss(trainer.model, {**batch, "_prediction_loss_only": True})
    assert seen_keys == {"input_ids", "attention_mask", "use_cache"}

    with torch.no_grad():
        kl_term = train_option_kl.compute_option_kl_loss(
            logits_param[:1],
            batch["answer_pos"][:1],
            batch["n_options"][:1],
            batch["gold_probs"][:1],
            batch["option_token_ids"][:1],
        )
        s_logits = logits_param[1, :-1, :].float()
        s_labels = batch["labels"][1, 1:]
        tok_ce = F.cross_entropy(s_logits, s_labels, reduction="none")
        tok_w = torch.where(batch["value_mask"][1, 1:], 4.0, 0.25)
        active = s_labels != -100
        manual_jc = ((tok_ce * tok_w) * active).sum() / (tok_w * active).sum()
        expected = 0.5 * (kl_term + 2.5 * manual_jc)
    assert abs(float(loss.item()) - float(expected.item())) < 1e-5

    loss.backward()
    # Gradient wrt CE on value tokens (pos 2->label idx 2, pos 4->label idx 4) should reflect 16x weight vs syntax (pos 3, 5).
    with torch.no_grad():
        unweighted = F.cross_entropy(
            logits_param[1, 1:5, :].detach().float(), batch["labels"][1, 2:6], reduction="none"
        )
        assert torch.all(torch.isfinite(logits_param.grad)) and unweighted.numel() == 4
        # At label=s_labels, d(tok_ce)/d(logit[s_labels]) == (p_correct - 1) and grad sums proportional to tok_w / sum(tok_w).
        probs = torch.softmax(logits_param[1, 1:5, :].detach().float(), dim=-1)
        g_val = float(logits_param.grad[1, 1, int(batch["labels"][1, 2])].item())
        g_syn = float(logits_param.grad[1, 2, int(batch["labels"][1, 3])].item())
        exp_val = (0.5 * 2.5 * 4.0 / (4.0 + 0.25 + 4.0 + 0.25)) * (float(probs[0, int(batch["labels"][1, 2])]) - 1.0)
        exp_syn = (0.5 * 2.5 * 0.25 / (4.0 + 0.25 + 4.0 + 0.25)) * (float(probs[1, int(batch["labels"][1, 3])]) - 1.0)
        assert abs(g_val - exp_val) < 1e-5
        assert abs(g_syn - exp_syn) < 1e-5


def test_submission_run_command_propagates_failure(tmp_path: Path) -> None:
    sub = yaml.safe_load(_SUBMISSION_PATH.read_text(encoding="utf-8"))
    run_cmd = str(sub["run"]["command"])

    base_only = tmp_path / "base_only"
    base_only.mkdir()
    res_base = subprocess.run(["bash", "-c", run_cmd], cwd=base_only, capture_output=True, text=True)
    assert res_base.returncode == 0
    assert "base_commit db5cca3f has no ft-inkling recipe" in res_base.stdout

    failing_branch = tmp_path / "failing_branch"
    (failing_branch / "scripts/ft_inkling_sys1").mkdir(parents=True)
    (failing_branch / "scripts/ft_inkling_sys1/reproduce.sh").write_text(
        "#!/usr/bin/env bash\nexit 7\n", encoding="utf-8"
    )
    res_fail = subprocess.run(["bash", "-c", run_cmd], cwd=failing_branch, capture_output=True, text=True)
    assert res_fail.returncode == 7
    assert "base_commit db5cca3f has no ft-inkling recipe" not in res_fail.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
