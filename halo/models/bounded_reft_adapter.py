"""Completion-only norm-bounded low-rank BRICKS residual adapters for Nemotron-H.

Attaches reversible decode-only NB-LRI interventions onto selected decoder layers with
exact step-0/OFF bit-identity, zero prompt drift, and SHA-256 fp32 safetensors persistence.
"""

from __future__ import annotations

import hashlib
import json
import math
import weakref
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

CHECKPOINT_FORMAT = "nemotron-brick-v1"
DEFAULT_LAYERS: tuple[int, ...] = (26, 31, 36, 42, 47)
DEFAULT_RANK = 96
DEFAULT_SCALE_MODE = "unit"
DEFAULT_SCALE_ALPHA = 0.15
SCALE_MODES: tuple[str, ...] = ("unit", "rms_bounded", "l2_bounded", "l2_learned", "linear_unbounded", "linear_scaled")
MAX_SCALE_ALPHA = 2.0


def jn(z: torch.Tensor) -> torch.Tensor:
    """Unit-direction L2 normalization in fp32 (`z / sqrt(||z||_2^2 + 1e-6)`)."""
    return z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of `path`."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_scale_args(scale_mode: str, scale_alpha: float) -> float:
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"Unsupported scale_mode {scale_mode!r}; expected one of {SCALE_MODES}")
    alpha = float(scale_alpha)
    if not math.isfinite(alpha) or not (0.0 < alpha <= MAX_SCALE_ALPHA):
        raise ValueError(f"scale_alpha must be finite and in (0, {MAX_SCALE_ALPHA}], got {scale_alpha!r}")
    return alpha


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve decoder layers on Nemotron-H, HuggingFace CausalLMs, composites, and tiny test fixtures."""
    candidates = (
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "backbone", "layers"),
        ("model", "layers"),
        ("backbone", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "backbone", "layers"),
        ("layers",),
    )
    for chain in candidates:
        obj: Any = model
        for attr in chain:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    raise AttributeError(
        f"Could not locate decoder layers on {type(model).__name__} "
        "(expected model.model.layers, model.backbone.layers, or model.layers)"
    )


def get_hidden_size(model: nn.Module) -> int:
    """Resolve `hidden_size` from a CausalLM config, composite config, or minimal mock."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
            return int(cfg.hidden_size)
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and getattr(text_cfg, "hidden_size", None) is not None:
            return int(text_cfg.hidden_size)
    if hasattr(model, "hidden_size"):
        return int(model.hidden_size)
    raise AttributeError(f"Could not resolve hidden_size on {type(model).__name__}")


def _extract_hidden(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    if args:
        return args[0]
    return kwargs["hidden_states"]


def _extract_cache(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    for key in ("cache", "past_key_values", "cache_params"):
        if key in kwargs and kwargs[key] is not None:
            return kwargs[key]
    if len(args) > 1:
        cand = args[1]
        if cand is not None and not isinstance(cand, (torch.Tensor, bool, int, float)):
            return cand
    return None


class Brick(nn.Module):
    """Low-rank fp32 residual-stream adapter with bounded `jn` unit-direction or RMS-bounded update."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        *,
        scale_mode: str = DEFAULT_SCALE_MODE,
        scale_alpha: float = DEFAULT_SCALE_ALPHA,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or rank <= 0:
            raise ValueError(f"hidden_size and rank must be positive, got {hidden_size}, {rank}")
        alpha = _validate_scale_args(scale_mode, scale_alpha)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.scale_mode = scale_mode
        self.scale_alpha = alpha
        self.A = nn.Parameter(torch.empty(self.rank, self.hidden_size, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(self.hidden_size, self.rank, device=device, dtype=torch.float32))
        nn.init.normal_(self.A, mean=0.0, std=0.01)
        if self.scale_mode == "l2_learned":
            # Learnable bounded per-layer amplitude in (0, scale_alpha), initialized at 0.5 * scale_alpha
            self.log_alpha = nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32))
        else:
            self.register_parameter("log_alpha", None)

    def effective_alpha(self) -> float:
        if self.scale_mode == "l2_learned" and self.log_alpha is not None:
            return float((self.scale_alpha * torch.sigmoid(self.log_alpha)).item())
        return float(self.scale_alpha)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply bounded residual correction in fp32 and cast back to `hidden.dtype`."""
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            x = hidden.float()
            delta = (x @ self.A.T) @ self.B.T
            if self.scale_mode == "linear_unbounded":
                # Matched Decode-Only DiReFT control (`h' = h + BAh`, no norm/angular bound).
                return (x + delta).to(hidden.dtype)
            if self.scale_mode == "linear_scaled":
                # Unbounded linear DiReFT scaled to match l2_learned's initial 0.5 * scale_alpha step size.
                return (x + (0.5 * self.scale_alpha) * delta).to(hidden.dtype)
            unit_corr = jn(x + delta) - jn(x)
            if self.scale_mode == "unit":
                correction = unit_corr
            elif self.scale_mode == "l2_bounded":
                l2_norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-6).detach()
                correction = (self.scale_alpha * l2_norm) * unit_corr
            elif self.scale_mode == "l2_learned":
                assert self.log_alpha is not None
                eff_alpha = self.scale_alpha * torch.sigmoid(self.log_alpha)
                l2_norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-6).detach()
                correction = (eff_alpha * l2_norm) * unit_corr
            else:
                rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6).detach()
                correction = (self.scale_alpha * rms) * unit_corr
            return (x + correction).to(hidden.dtype)


class _Mount(nn.Module):
    def __init__(
        self,
        layers: tuple[int, ...],
        rank: int,
        scale_mode: str,
        scale_alpha: float,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.rank = rank
        self.scale_mode = scale_mode
        self.scale_alpha = scale_alpha
        self.bricks = nn.ModuleDict()
        self.handles: list[Any] = []
        self.completion_mask: torch.Tensor | None = None
        self.decode_only: bool = False
        self.allow_cacheless: bool = False
        self._prefill_seen: bool = False
        self._step_is_decode: bool = False
        self._active_cache_ref: weakref.ref[Any] | None = None
        # Optional frozen PEFT LoRA layers synchronized with BRICKS completion_mask / decode_only state
        self._lora_tuner_layers: list[Any] = []
        self._lora_prior_disabled: list[bool] = []
        self._lora_enabled: bool | None = None
        self._completion_prompt_len: int | None = None

    def set_lora_enabled(self, enabled: bool) -> None:
        if not self._lora_tuner_layers or self._lora_enabled is enabled:
            return
        for mod in self._lora_tuner_layers:
            mod.enable_adapters(enabled)
            # Keep frozen LoRA dropout deterministic (eval mode) even during BRICKS training
            drop = getattr(mod, "lora_dropout", None)
            if isinstance(drop, nn.Module):
                drop.eval()
        self._lora_enabled = enabled

    def mask_lora_b_output(self, _mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        if self.decode_only or not self._lora_enabled:
            return output
        # Only mask 3D+ `[batch, seq, ...]` tensors; 2D `(B*S, D)` MoE projections have no batch/seq axis here.
        if output.ndim < 3:
            return output
        plen = self._completion_prompt_len
        if plen is not None:
            seq_len = int(output.shape[1])
            m = (torch.arange(seq_len, device=output.device) >= plen).view(1, seq_len, *([1] * (output.ndim - 2)))
            return torch.where(m, output, output.new_zeros(()))
        mask = self.completion_mask
        if mask is None:
            return output
        if tuple(output.shape[:2]) == tuple(mask.shape):
            m = mask if mask.device == output.device else mask.to(output.device)
            while m.ndim < output.ndim:
                m = m.unsqueeze(-1)
            return torch.where(m, output, output.new_zeros(()))
        return output

    def reset_decode_state(self) -> None:
        self._prefill_seen = False
        self._step_is_decode = False
        self._active_cache_ref = None
        self._lora_enabled = None

    def _record_cache(self, cache: Any) -> None:
        if cache is None:
            self._active_cache_ref = None
            return
        try:
            self._active_cache_ref = weakref.ref(cache)
        except TypeError:
            # Never fall back to raw `id(cache)` (Python can reuse addresses across consecutive generate calls).
            self._active_cache_ref = None

    def _is_same_cache(self, cache: Any) -> bool:
        if cache is None or self._active_cache_ref is None:
            return False
        return self._active_cache_ref() is cache

    def track_layer0(self, _layer: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        """Classify each forward pass at layer 0 as prefill (unadapted) or cached decode (adapted).

        Works across all Nemotron-H hybrid layers (Mamba, MoE, Attention) and cache-less mock blocks
        without ever invoking `cache.get_seq_length(layer_idx)`. Uses `cache_position` when provided
        and weak references (never raw `id()`) to avoid retaining KV caches or address-reuse aliasing.
        """
        if not self.decode_only:
            self._step_is_decode = False
            return None

        hidden = _extract_hidden(args, kwargs)
        seq_len = int(hidden.shape[1])
        use_cache = kwargs.get("use_cache")
        cache = _extract_cache(args, kwargs)
        cache_pos = kwargs.get("cache_position")

        # Explicitly uncached forward calls (e.g. teacher-forced eval or sanity probe) never adapt in decode_only mode.
        if use_cache is False:
            self._step_is_decode = False
            self.set_lora_enabled(False)
            return None

        # Multi-token inputs are always prefill passes (never adapted).
        if seq_len > 1:
            self._step_is_decode = False
            self._prefill_seen = True
            self._record_cache(cache)
            self.set_lora_enabled(False)
            return None

        # When HF supplies `cache_position`, position 0 is unconditionally a prefill (even on reused/reset caches!).
        if isinstance(cache_pos, torch.Tensor) and cache_pos.numel() > 0:
            first_pos = int(cache_pos.reshape(-1)[0].item())
            if first_pos == 0:
                self._step_is_decode = False
                self._prefill_seen = True
                self._record_cache(cache)
                self.set_lora_enabled(False)
                return None
            if cache is not None or use_cache is True:
                self._step_is_decode = True
                self._prefill_seen = True
                self.set_lora_enabled(True)
                return None

        # Single-token input (`seq_len == 1`): distinguish 1-token prefill from cached decode step >= 1.
        if cache is not None:
            if isinstance(cache, tuple):
                is_decode = len(cache) > 0 and self._prefill_seen
                self._step_is_decode = is_decode
                if not is_decode:
                    self._prefill_seen = True
                self.set_lora_enabled(is_decode)
                return None
            if self._is_same_cache(cache) and self._prefill_seen:
                self._step_is_decode = True
            else:
                self._step_is_decode = False
                self._prefill_seen = True
                self._record_cache(cache)
            self.set_lora_enabled(self._step_is_decode)
            return None

        # Cache-less / internal-state hybrid block: only adapt when `use_cache is True` or explicitly opted in
        # via `allow_cacheless=True`, so uncached HF calls that omit `use_cache` from layer-0 kwargs never adapt.
        if (use_cache is True or self.allow_cacheless) and self._prefill_seen:
            self._step_is_decode = True
        else:
            self._step_is_decode = False
            if use_cache is True or self.allow_cacheless:
                self._prefill_seen = True
        self.set_lora_enabled(self._step_is_decode)
        return None

    def before_layer(
        self,
        index: int,
        _layer: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        mask = self.completion_mask
        plen = self._completion_prompt_len
        if mask is None and plen is None and not self.decode_only:
            return None

        hidden = _extract_hidden(args, kwargs)
        if plen is not None and not self.decode_only:
            # Build contiguous suffix mask directly from scalar prompt length so non-reentrant checkpoint
            # recomputation stays invariant across dual gold+buggy forwards of differing sequence lengths.
            layer_mask = (
                (torch.arange(hidden.shape[1], device=hidden.device) >= plen).unsqueeze(0).expand(hidden.shape[0], -1)
            )
            adapted = self.bricks[str(index)](hidden)
            hidden = torch.where(layer_mask.unsqueeze(-1), adapted, hidden)
        elif mask is not None:
            if mask.shape != hidden.shape[:2]:
                raise ValueError(
                    f"Completion mask shape {tuple(mask.shape)} must match layer input batch/seq "
                    f"{tuple(hidden.shape[:2])}"
                )
            layer_mask = mask if mask.device == hidden.device else mask.to(hidden.device)
            adapted = self.bricks[str(index)](hidden)
            hidden = torch.where(layer_mask.unsqueeze(-1), adapted, hidden)
        else:
            if not self._step_is_decode or hidden.shape[1] != 1:
                return None
            hidden = self.bricks[str(index)](hidden)

        if args:
            return (hidden, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden}


def get_mount(model: nn.Module) -> _Mount:
    """Return the attached `_Mount` module or raise if no Brick is mounted."""
    mount = getattr(model, "_brick_mount", None)
    if not isinstance(mount, _Mount):
        raise ValueError("Model does not have an attached BRICKS mount")
    return mount


def attach(
    model: nn.Module,
    layers: Iterable[int] = DEFAULT_LAYERS,
    rank: int = DEFAULT_RANK,
    *,
    scale_mode: str = DEFAULT_SCALE_MODE,
    scale_alpha: float = DEFAULT_SCALE_ALPHA,
) -> list[nn.Parameter]:
    """Mount fp32 BRICKS adapters at `layers` inputs and return the trainable parameters."""
    layer_tuple = tuple(int(i) for i in layers)
    decoder_layers = get_decoder_layers(model)
    n_layers = len(decoder_layers)
    if not layer_tuple or len(set(layer_tuple)) != len(layer_tuple):
        raise ValueError("Supply distinct zero-based decoder layer indices")
    if rank <= 0 or any(index < 0 or index >= n_layers for index in layer_tuple):
        raise ValueError(f"Rank must be positive and layer indices must be in [0, {n_layers - 1}]")
    if hasattr(model, "_brick_mount"):
        raise ValueError("Detach the existing brick before attaching another one")

    alpha = _validate_scale_args(scale_mode, scale_alpha)
    hidden_size = get_hidden_size(model)
    mount = _Mount(layer_tuple, int(rank), scale_mode, alpha)

    for index in layer_tuple:
        layer = decoder_layers[index]
        first_param = next(layer.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        mount.bricks[str(index)] = Brick(
            hidden_size,
            int(rank),
            scale_mode=scale_mode,
            scale_alpha=alpha,
            device=device,
        )

    model.add_module("_brick_mount", mount)
    # Detect optional frozen PEFT LoRA layers so completion_mask / decode_only / disabled sync automatically.
    for mod in model.modules():
        if hasattr(mod, "enable_adapters") and hasattr(mod, "adapter_layer_names"):
            mount._lora_tuner_layers.append(mod)
            mount._lora_prior_disabled.append(bool(getattr(mod, "disable_adapters", False)))
            lora_b = getattr(mod, "lora_B", None)
            if isinstance(lora_b, nn.ModuleDict):
                for sub in lora_b.values():
                    mount.handles.append(sub.register_forward_hook(mount.mask_lora_b_output))
    # Register layer-0 prefill/decode tracker FIRST so it always executes before any layer-0 brick hook.
    mount.handles.append(decoder_layers[0].register_forward_pre_hook(mount.track_layer0, with_kwargs=True))
    for index in layer_tuple:
        handle = decoder_layers[index].register_forward_pre_hook(
            partial(mount.before_layer, index),
            with_kwargs=True,
        )
        mount.handles.append(handle)
    # Start cleanly disabled so any synchronized frozen LoRA matches BRICKS disabled state until activated.
    set_disabled(model)
    return list(mount.parameters())


def detach(model: nn.Module) -> None:
    """Remove all BRICKS hooks and module state, restoring the exact original model."""
    mount = getattr(model, "_brick_mount", None)
    if mount is not None:
        for handle in mount.handles:
            handle.remove()
        mount.handles.clear()
        for mod, was_disabled in zip(mount._lora_tuner_layers, mount._lora_prior_disabled, strict=False):
            mod.enable_adapters(not was_disabled)
        delattr(model, "_brick_mount")


def reset_decode_state(model: nn.Module) -> None:
    """Reset the layer-0 prefill/decode tracker between independent generations."""
    get_mount(model).reset_decode_state()


def set_disabled(model: nn.Module) -> None:
    """Disable BRICKS (and any synchronized frozen LoRA) completely for bit-identical base pass-through."""
    mount = get_mount(model)
    mount.completion_mask = None
    mount._completion_prompt_len = None
    mount.decode_only = False
    mount.allow_cacheless = False
    mount.reset_decode_state()
    mount.set_lora_enabled(False)


def set_completion_mask(model: nn.Module, mask: torch.Tensor | None) -> None:
    """Activate BRICKS (and synchronized frozen LoRA) strictly on `mask == True` positions; `None` disables."""
    mount = get_mount(model)
    if mask is None:
        set_disabled(model)
        return
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("Expected a bool completion mask of shape [batch, sequence]")
    mount.completion_mask = mask
    # Detect contiguous suffix completion mask (`positions >= prompt_len`) so LoRA hooks stay
    # invariant under non-reentrant gradient checkpoint recomputation even across dual gold+buggy forwards.
    plen: int | None = None
    if mask.shape[0] == 1:
        row = mask[0]
        first_true = int(torch.argmax(row.to(torch.int64)).item()) if bool(row.any().item()) else int(row.numel())
        expected = torch.arange(row.numel(), device=mask.device) >= first_true
        if bool(torch.equal(row, expected)):
            plen = first_true
    mount._completion_prompt_len = plen
    mount.decode_only = False
    mount.reset_decode_state()
    mount.set_lora_enabled(True)


def set_decode_only(model: nn.Module, *, allow_cacheless: bool = False) -> None:
    """Activate BRICKS (and synchronized frozen LoRA) exclusively on cached decode steps (`seq_len == 1` after prefill)."""
    mount = get_mount(model)
    mount.completion_mask = None
    mount._completion_prompt_len = None
    mount.decode_only = True
    mount.allow_cacheless = bool(allow_cacheless)
    mount.reset_decode_state()
    mount.set_lora_enabled(False)


def state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return the mounted BRICKS state dict."""
    return get_mount(model).bricks.state_dict()


def load_state_dict(model: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Load fp32 BRICKS weights strictly, rejecting non-fp32 tensors."""
    non_fp32 = {k: str(v.dtype) for k, v in weights.items() if v.dtype != torch.float32}
    if non_fp32:
        raise ValueError(f"Brick checkpoint tensors must be float32, found: {non_fp32}")
    mount = get_mount(model)
    mount.bricks.load_state_dict(weights, strict=True)


def _stringify_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not metadata:
        return out
    for key, value in metadata.items():
        if isinstance(value, str):
            out[str(key)] = value
        else:
            out[str(key)] = json.dumps(value, sort_keys=True)
    return out


def save_brick(
    model: nn.Module,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Persist mounted fp32 BRICKS weights to safetensors + `.sha256` sidecar atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mount = get_mount(model)
    raw_weights = state_dict(model)
    non_fp32 = {k: str(v.dtype) for k, v in raw_weights.items() if v.dtype != torch.float32}
    if non_fp32:
        raise ValueError(f"Refusing to save non-float32 brick tensors: {non_fp32}")

    cpu_weights = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in raw_weights.items()}
    meta = _stringify_metadata(metadata)
    meta.update(
        {
            "format": CHECKPOINT_FORMAT,
            "layers": json.dumps(list(mount.layers)),
            "rank": str(mount.rank),
            "hidden_size": str(get_hidden_size(model)),
            "scale_mode": mount.scale_mode,
            "scale_alpha": repr(mount.scale_alpha),
        }
    )

    pending = out_path.with_suffix(out_path.suffix + ".partial")
    save_file(cpu_weights, str(pending), metadata=meta)
    pending.replace(out_path)
    sha = file_sha256(out_path)
    sha_path = Path(f"{out_path}.sha256")
    sha_path.write_text(f"{sha}  {out_path.name}\n", encoding="ascii")
    return out_path, sha


def load_brick(
    model: nn.Module,
    path: Path | str,
    *,
    verify_sha256: bool = True,
    expected_sha256: str | None = None,
    attach_if_needed: bool = True,
    freeze: bool = True,
) -> dict[str, Any]:
    """Load an fp32 BRICKS safetensors file with SHA-256 and strict fp32 verification."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Brick checkpoint not found: {ckpt_path}")

    actual_sha = file_sha256(ckpt_path)
    if expected_sha256 is not None:
        if actual_sha != expected_sha256.strip().lower():
            raise ValueError(f"SHA-256 mismatch for {ckpt_path}: actual={actual_sha} expected={expected_sha256}")
    elif verify_sha256:
        sha_path = Path(f"{ckpt_path}.sha256")
        if not sha_path.is_file():
            raise FileNotFoundError(
                f"SHA-256 sidecar missing for {ckpt_path}: expected {sha_path} "
                "(pass verify_sha256=False or expected_sha256=... to override)"
            )
        sidecar_line = sha_path.read_text(encoding="ascii").strip()
        sidecar_sha = sidecar_line.split()[0].lower() if sidecar_line else ""
        if actual_sha != sidecar_sha:
            raise ValueError(f"SHA-256 sidecar mismatch for {ckpt_path}: actual={actual_sha} sidecar={sidecar_sha}")

    with safe_open(str(ckpt_path), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        fmt = meta.get("format")
        if fmt != CHECKPOINT_FORMAT:
            raise ValueError(f"Incompatible brick format {fmt!r} at {ckpt_path}; expected {CHECKPOINT_FORMAT!r}")
        layers = tuple(int(i) for i in json.loads(meta["layers"]))
        rank = int(meta["rank"])
        scale_mode = meta.get("scale_mode", DEFAULT_SCALE_MODE)
        scale_alpha = float(meta.get("scale_alpha", DEFAULT_SCALE_ALPHA))
        if "hidden_size" in meta:
            ckpt_hidden = int(meta["hidden_size"])
            model_hidden = get_hidden_size(model)
            if ckpt_hidden != model_hidden:
                raise ValueError(f"Brick hidden_size {ckpt_hidden} != model hidden_size {model_hidden}")
        tensor_keys = fh.keys()
        weights = {key: fh.get_tensor(key) for key in tensor_keys}

    non_fp32 = {k: str(v.dtype) for k, v in weights.items() if v.dtype != torch.float32}
    if non_fp32:
        raise ValueError(f"Brick checkpoint tensors must be float32, found: {non_fp32}")

    if not hasattr(model, "_brick_mount"):
        if not attach_if_needed:
            raise ValueError("Model has no attached BRICKS mount and attach_if_needed=False")
        params = attach(model, layers=layers, rank=rank, scale_mode=scale_mode, scale_alpha=scale_alpha)
    else:
        mount = get_mount(model)
        if (mount.layers, mount.rank, mount.scale_mode) != (layers, rank, scale_mode) or not math.isclose(
            mount.scale_alpha, scale_alpha, rel_tol=1e-7, abs_tol=1e-9
        ):
            raise ValueError(
                f"Attached mount ({mount.layers}, r={mount.rank}, {mount.scale_mode}, alpha={mount.scale_alpha}) "
                f"does not match checkpoint ({layers}, r={rank}, {scale_mode}, alpha={scale_alpha})"
            )
        params = list(mount.parameters())

    load_state_dict(model, weights)
    if freeze:
        for param in params:
            param.requires_grad_(False)

    return {
        "path": str(ckpt_path),
        "sha256": actual_sha,
        "format": CHECKPOINT_FORMAT,
        "layers": list(layers),
        "rank": rank,
        "scale_mode": scale_mode,
        "scale_alpha": scale_alpha,
        "trainable_parameters": sum(p.numel() for p in params),
        "metadata": meta,
    }
