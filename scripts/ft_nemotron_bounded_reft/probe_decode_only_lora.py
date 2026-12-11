#!/usr/bin/env python3
"""Zero-training causal probe: evaluate an existing PEFT LoRA checkpoint in DECODE-ONLY mode (0.0 prompt drift).

Mounts a cache-agnostic layer-0 forward pre-hook on a loaded `PeftModel` that:
  - disables all LoRA adapters on prefill (`seq_len > 1` or first forward for a cache), guaranteeing
    bit-identical `0.0` prefill logits vs untouched base;
  - enables LoRA adapters ONLY on cached decode steps (`seq_len == 1` with matching active cache).

Verifies both `off_bit_identical` and `prefill_untouched` before scoring `realdb` (Spider/BIRD) or `v2` (`v2_dev`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import weakref
from pathlib import Path
from typing import Any

import torch

from scripts.ft_nemotron_bounded_reft import bounded_reft_nemotron as brick_nemotron
from scripts.ft_nemotron_bounded_reft.eval_nemotron_bounded_reft import _import_v2_eval_module
from scripts.ft_nemotron_bounded_reft.train_nemotron_bounded_reft import DEFAULT_MODEL, DEFAULT_REVISION, write_json
from scripts.ft_nemotron_sql.eval_nemotron_sql import ModelSource
from scripts.ft_nemotron_sql_v3 import eval_v3_realdb

ATTN_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
MAMBA_SUFFIXES = ("in_proj", "out_proj")
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


def _matches_module_filter(name: str, module_filter: str, min_layer: int) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    if min_layer > 0:
        m = _LAYER_IDX_RE.search(name)
        if m is None or int(m.group(1)) < min_layer:
            return False
    if module_filter == "all":
        return True
    if module_filter == "attn_only":
        return leaf in ATTN_SUFFIXES
    if module_filter == "mamba_only":
        return leaf in MAMBA_SUFFIXES
    raise ValueError(f"Unknown module_filter: {module_filter!r}")


class DecodeOnlyLoRAGate:
    """Toggle selected PEFT LoRA layers OFF during prefill and ON during cached decode (O(1) cached state)."""

    def __init__(
        self,
        peft_model: torch.nn.Module,
        *,
        module_filter: str = "all",
        min_layer: int = 0,
        decode_only: bool = True,
    ) -> None:
        self.model = peft_model
        self.module_filter = module_filter
        self.min_layer = int(min_layer)
        self.decode_only = bool(decode_only)
        self.active = False
        self._enabled: bool | None = None
        self._prefill_seen = False
        self._active_cache_ref: weakref.ref[Any] | None = None
        self._active_cache_fallback_id: int | None = None
        self._handle: Any = None
        self._active_tuner_layers: list[Any] = []
        self._disabled_tuner_layers: list[Any] = []

    def reset(self) -> None:
        self._prefill_seen = False
        self._active_cache_ref = None
        self._active_cache_fallback_id = None
        self._enabled = None

    def _record_cache(self, cache: Any) -> None:
        if cache is None:
            self._active_cache_ref = None
            self._active_cache_fallback_id = None
            return
        try:
            self._active_cache_ref = weakref.ref(cache)
            self._active_cache_fallback_id = None
        except TypeError:
            self._active_cache_ref = None
            self._active_cache_fallback_id = id(cache)

    def _is_same_cache(self, cache: Any) -> bool:
        if cache is None:
            return False
        if self._active_cache_ref is not None:
            return self._active_cache_ref() is cache
        return self._active_cache_fallback_id is not None and id(cache) == self._active_cache_fallback_id

    def _set_lora_enabled(self, enabled: bool) -> None:
        if self._enabled is enabled:
            return
        for mod in self._active_tuner_layers:
            mod.enable_adapters(enabled)
        self._enabled = enabled

    def disable_all(self) -> None:
        for mod in self._active_tuner_layers:
            mod.enable_adapters(False)
        for mod in self._disabled_tuner_layers:
            mod.enable_adapters(False)
        self._enabled = False

    def hook(self, _layer: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not self.active:
            return None
        if not self.decode_only:
            self._set_lora_enabled(True)
            return None
        hidden = brick_nemotron._extract_hidden(args, kwargs)
        seq_len = int(hidden.shape[1])
        use_cache = kwargs.get("use_cache")
        cache = brick_nemotron._extract_cache(args, kwargs)

        if use_cache is False or seq_len > 1:
            self._set_lora_enabled(False)
            if use_cache is not False:
                self._prefill_seen = True
                self._record_cache(cache)
            return None

        if cache is not None:
            if isinstance(cache, tuple):
                is_decode = len(cache) > 0 and self._prefill_seen
            else:
                is_decode = self._is_same_cache(cache) and self._prefill_seen
                if not is_decode:
                    self._prefill_seen = True
                    self._record_cache(cache)
            self._set_lora_enabled(is_decode)
            return None

        is_decode = self._prefill_seen
        if not is_decode:
            self._prefill_seen = True
        self._set_lora_enabled(is_decode)
        return None

    def attach(self) -> dict[str, int]:
        self._active_tuner_layers = []
        self._disabled_tuner_layers = []
        for name, mod in self.model.named_modules():
            if hasattr(mod, "enable_adapters") and hasattr(mod, "adapter_layer_names"):
                if _matches_module_filter(name, self.module_filter, self.min_layer):
                    self._active_tuner_layers.append(mod)
                else:
                    mod.enable_adapters(False)
                    self._disabled_tuner_layers.append(mod)
        if not self._active_tuner_layers:
            raise RuntimeError(
                f"No PEFT tuner layers matched module_filter={self.module_filter!r}, min_layer={self.min_layer}"
            )
        base = getattr(self.model, "base_model", self.model)
        inner = getattr(base, "model", base)
        layers = brick_nemotron.get_decoder_layers(inner)
        self._handle = layers[0].register_forward_pre_hook(self.hook, with_kwargs=True)
        return {
            "active_tuner_layers": len(self._active_tuner_layers),
            "disabled_tuner_layers": len(self._disabled_tuner_layers),
            "total_tuner_layers": len(self._active_tuner_layers) + len(self._disabled_tuner_layers),
        }

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@torch.inference_mode()
def verify_decode_only_lora(model: torch.nn.Module, tokenizer: Any, gate: DecodeOnlyLoRAGate) -> dict[str, Any]:
    """Verify OFF == base, decode-only prefill == base (`0.0` diff when `decode_only=True`), and decode adapts."""
    model.eval()
    device = next(model.parameters()).device
    sample_ids = tokenizer.encode("SELECT id FROM items;", add_special_tokens=False)
    if len(sample_ids) < 4:
        sample_ids = [1, 2, 3, 4, 5, 6]
    probe_ids = torch.tensor([sample_ids[:8]], device=device, dtype=torch.long)
    next_id = probe_ids[:, -1:]
    params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if ("cache" in params and "past_key_values" not in params) else "past_key_values"

    # 1. Pure disabled baseline
    gate.active = False
    gate.disable_all()
    base_prefill_out = model(input_ids=probe_ids, use_cache=True)
    base_prefill_logits = base_prefill_out.logits.clone()
    base_cache = getattr(base_prefill_out, "past_key_values", None) or getattr(base_prefill_out, "cache", None)
    base_decode_logits = model(input_ids=next_id, use_cache=True, **{cache_kw: base_cache}).logits.clone()
    del base_prefill_out, base_cache

    # 2. Gated LoRA
    gate.reset()
    gate.active = True
    do_prefill_out = model(input_ids=probe_ids, use_cache=True)
    do_prefill_logits = do_prefill_out.logits.clone()
    prefill_diff = float((do_prefill_logits.float() - base_prefill_logits.float()).abs().max().item())
    prefill_untouched = bool(torch.equal(do_prefill_logits, base_prefill_logits))
    if gate.decode_only and not prefill_untouched:
        raise RuntimeError(f"Decode-only LoRA prefill invariance failed: diff={prefill_diff}")
    do_cache = getattr(do_prefill_out, "past_key_values", None) or getattr(do_prefill_out, "cache", None)
    do_decode_logits = model(input_ids=next_id, use_cache=True, **{cache_kw: do_cache}).logits.clone()
    decode_diff = float((do_decode_logits.float() - base_decode_logits.float()).abs().max().item())
    if decode_diff <= 0.0:
        raise RuntimeError("Gated LoRA produced 0.0 decode diff (adapters did not activate)")
    del do_prefill_out, do_cache

    gate.reset()
    sanity = {
        "decode_only": gate.decode_only,
        "module_filter": gate.module_filter,
        "min_layer": gate.min_layer,
        "active_tuner_layers": len(gate._active_tuner_layers),
        "disabled_tuner_layers": len(gate._disabled_tuner_layers),
        "prefill_untouched": prefill_untouched,
        "prefill_max_abs_diff": prefill_diff,
        "decode_max_abs_diff": decode_diff,
        "probe_tokens": int(probe_ids.shape[1]),
    }
    print(json.dumps({"event": "decode_only_lora_sanity", **sanity}, sort_keys=True), flush=True)
    return sanity


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True, help="Existing PEFT LoRA checkpoint directory.")
    ap.add_argument("--mode", choices=("realdb", "v2"), default="realdb")
    ap.add_argument("--module-filter", choices=("all", "attn_only", "mamba_only"), default="all")
    ap.add_argument("--min-layer", type=int, default=0, help="Only activate LoRA at decoder layers >= this index.")
    ap.add_argument(
        "--full-pass", action="store_true", help="Keep selected LoRA layers ON during prefill too (layer ablation)."
    )
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--v2-repo", type=Path, default=None)
    ap.add_argument("--base-model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--out-receipt", type=Path, required=True)
    ap.add_argument("--out-rollouts", type=Path, default=None)
    args = ap.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    captured: dict[str, Any] = {}
    decode_only = not bool(args.full_pass)

    if args.mode == "realdb":
        orig_loader = eval_v3_realdb.load_model_and_tokenizer
        source = ModelSource(base_model=args.base_model, adapter=str(args.adapter))

        def _wrapped(src: Any, rev: str, *la: Any, **lk: Any):
            model, tok, rbase, is_ad = orig_loader(src, rev, *la, **lk)
            gate = DecodeOnlyLoRAGate(
                model,
                module_filter=args.module_filter,
                min_layer=args.min_layer,
                decode_only=decode_only,
            )
            gate.attach()
            captured["sanity"] = verify_decode_only_lora(model, tok, gate)
            captured["gate"] = gate
            return model, tok, rbase, is_ad

        eval_v3_realdb.load_model_and_tokenizer = _wrapped
        try:
            eval_v3_realdb.evaluate_realdb_split(
                tasks_path=args.tasks,
                source=source,
                revision=args.revision,
                arm="trained",
                seeds=seeds,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                batch_size=args.batch_size,
                enable_thinking=False,
                out_receipt=args.out_receipt,
                out_rollouts=args.out_rollouts,
            )
        finally:
            eval_v3_realdb.load_model_and_tokenizer = orig_loader
            if "gate" in captured:
                captured["gate"].detach()
    else:
        with _import_v2_eval_module(args.v2_repo) as v2_eval:
            orig_loader = v2_eval.load_model_and_tokenizer
            source = v2_eval.ModelSource(base_model=args.base_model, adapter=str(args.adapter))

            def _wrapped_v2(src: Any, rev: str, *la: Any, **lk: Any):
                model, tok, rbase, is_ad = orig_loader(src, rev, *la, **lk)
                gate = DecodeOnlyLoRAGate(
                    model,
                    module_filter=args.module_filter,
                    min_layer=args.min_layer,
                    decode_only=decode_only,
                )
                gate.attach()
                captured["sanity"] = verify_decode_only_lora(model, tok, gate)
                captured["gate"] = gate
                return model, tok, rbase, is_ad

            v2_eval.load_model_and_tokenizer = _wrapped_v2
            try:
                v2_eval.evaluate_split(
                    tasks_path=args.tasks,
                    source=source,
                    revision=args.revision,
                    arm="trained",
                    seeds=seeds,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    batch_size=args.batch_size,
                    out_receipt=args.out_receipt,
                    out_rollouts=args.out_rollouts,
                )
            finally:
                v2_eval.load_model_and_tokenizer = orig_loader
                if "gate" in captured:
                    captured["gate"].detach()

    rec = json.loads(args.out_receipt.read_text(encoding="utf-8"))
    rec["decode_only_lora_probe"] = True
    rec["decode_only_lora_sanity"] = captured["sanity"]
    write_json(args.out_receipt, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "items"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
