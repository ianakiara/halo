"""Compress a Nemotron BRICKS checkpoint with a thin-QR SVD on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from halo.models.bounded_reft_adapter import (
    CHECKPOINT_FORMAT,
    DEFAULT_SCALE_ALPHA,
    DEFAULT_SCALE_MODE,
    MAX_SCALE_ALPHA,
    SCALE_MODES,
    file_sha256,
)


def _verify_input_sha256(path: Path) -> None:
    sidecar = Path(f"{path}.sha256")
    fields = sidecar.read_text(encoding="ascii").split()
    if not fields or fields[0].lower() != file_sha256(path):
        raise ValueError(f"SHA-256 sidecar mismatch for {path}")


def _truncate_factors(a: torch.Tensor, b: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    # B @ A = Q_b @ (R_b @ R_a.T) @ Q_a.T, with orthonormal outer factors.
    q_b, r_b = torch.linalg.qr(b.double(), mode="reduced")
    q_a, r_a = torch.linalg.qr(a.T.double(), mode="reduced")
    u, singular_values, vh = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
    roots = singular_values[:rank].sqrt()
    b_k = ((q_b @ u[:, :rank]) * roots).float().contiguous()
    a_k = (roots[:, None] * (vh[:rank] @ q_a.T)).float().contiguous()
    squared = singular_values.square()
    total = squared.sum().item()
    retained = squared[:rank].sum().item() / total if total else 1.0
    return a_k, b_k, retained


def compress_brick(in_brick: Path, rank: int, out_brick: Path, *, verify_sha256: bool = False) -> Path:
    """Write the rank-truncated checkpoint and return the path to its JSON summary."""
    if verify_sha256:
        _verify_input_sha256(in_brick)
    with safe_open(str(in_brick), framework="pt", device="cpu") as source:
        metadata = dict(source.metadata() or {})
        if metadata.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Expected {CHECKPOINT_FORMAT} metadata in {in_brick}")
        tensor_keys = source.keys()
        weights = {key: source.get_tensor(key) for key in tensor_keys}

    layers = json.loads(metadata["layers"])
    if (
        not isinstance(layers, list)
        or not layers
        or any(type(layer) is not int or layer < 0 for layer in layers)
        or len(layers) != len(set(layers))
    ):
        raise ValueError("Checkpoint layers must be a nonempty list of distinct nonnegative integers")
    source_rank = int(metadata["rank"])
    scale_mode = metadata.get("scale_mode", DEFAULT_SCALE_MODE)
    scale_alpha = float(metadata.get("scale_alpha", DEFAULT_SCALE_ALPHA))
    if scale_mode not in SCALE_MODES or not 0 < scale_alpha <= MAX_SCALE_ALPHA:
        raise ValueError(f"Invalid checkpoint scale mode {scale_mode!r} or scale alpha {scale_alpha}")
    parameters = ("A", "B", "log_alpha") if scale_mode == "l2_learned" else ("A", "B")
    expected_keys = {f"{layer}.{name}" for layer in layers for name in parameters}
    if weights.keys() != expected_keys:
        difference = sorted(weights.keys() ^ expected_keys)
        raise ValueError(f"Checkpoint tensor keys do not match its layers and scale mode: {difference}")
    for key, tensor in weights.items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item():
            raise ValueError(f"Tensor {key} must contain finite float32 values")

    first_b = weights[f"{layers[0]}.B"]
    hidden_size = int(metadata["hidden_size"]) if "hidden_size" in metadata else first_b.size(0)
    if not 1 <= rank <= min(source_rank, hidden_size):
        raise ValueError(f"Target rank must be in [1, {min(source_rank, hidden_size)}], got {rank}")

    retained_energy: dict[int, float] = {}
    for layer in layers:
        a_key, b_key = f"{layer}.A", f"{layer}.B"
        a, b = weights[a_key], weights[b_key]
        if a.shape != (source_rank, hidden_size) or b.shape != (hidden_size, source_rank):
            raise ValueError(f"Layer {layer} has incompatible A/B shapes for rank {source_rank}, width {hidden_size}")
        if scale_mode == "l2_learned" and weights[f"{layer}.log_alpha"].shape != (1,):
            raise ValueError(f"Layer {layer} log_alpha must have shape (1,)")
        a_k, b_k, retained_energy[layer] = _truncate_factors(a, b, rank)
        if not (torch.isfinite(a_k).all() & torch.isfinite(b_k).all()).item():
            raise ValueError(f"Compressed factors for layer {layer} overflow float32")
        weights[a_key], weights[b_key] = a_k, b_k

    metadata["rank"] = str(rank)
    out_brick.parent.mkdir(parents=True, exist_ok=True)
    sha_path = Path(f"{out_brick}.sha256")
    summary_path = Path(f"{out_brick}.json")
    with TemporaryDirectory(prefix=".brick-compress-", dir=out_brick.parent) as directory:
        staged = Path(directory)
        checkpoint = staged / out_brick.name
        sha_sidecar = staged / sha_path.name
        summary = staged / summary_path.name
        save_file(weights, str(checkpoint), metadata=metadata)
        digest = file_sha256(checkpoint)
        sha_sidecar.write_text(f"{digest}  {out_brick.name}\n", encoding="ascii")
        report = {
            "format": CHECKPOINT_FORMAT,
            "input_rank": source_rank,
            "output_rank": rank,
            "sha256": digest,
            "retained_energy_fraction": retained_energy,
        }
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Publish the checkpoint last so a new path is loadable as soon as it appears.
        summary.replace(summary_path)
        sha_sidecar.replace(sha_path)
        checkpoint.replace(out_brick)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Writes .sha256 and .json sidecars. A zero update has retained energy fraction 1.",
    )
    parser.add_argument("--in-brick", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--out-brick", type=Path, required=True)
    parser.add_argument("--verify-sha256", action="store_true", help="Verify the input against its .sha256 sidecar.")
    args = parser.parse_args()
    summary_path = compress_brick(args.in_brick, args.rank, args.out_brick, verify_sha256=args.verify_sha256)
    print(summary_path)


if __name__ == "__main__":
    main()
