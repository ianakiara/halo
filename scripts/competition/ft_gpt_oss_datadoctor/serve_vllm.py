"""The eval's vLLM launch line: the base model and the DataDoctor adapter on one server.

Run it in the vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, vLLM 0.32.0) or a venv with vllm==0.32.0;
`--print` prints the `vllm serve` line without starting it. The eval then generates through VLLM_SERVER_URL.

The adapter is served as `datadoctor-<first 12 hex of its adapter digest>` (SHA-256 over the SHA-256s of its config and
weights), and the eval's trained arm asks for the name its own MODEL hashes to, so the eval cannot score a different
adapter than the one it was given.
"""

from __future__ import annotations

import argparse
import os
import shlex
from pathlib import Path

from scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_REVISION,
    PROMPT_MAX_TOKENS,
    adapter_digest,
    local_adapter_digest,
    served_adapter_name,
)
from scripts.competition.ft_gpt_oss_datadoctor.fetch_hf_artifacts import (
    ADAPTER_CONFIG_FILENAME,
    ADAPTER_WEIGHTS_FILENAME,
    EXPECTED_ADAPTER_WEIGHTS_SHA256,
    fetch_adapter,
)
from scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval import DEFAULT_VLLM_LORA_NAME

# The recipe's lora_r (configs/ft_gpt_oss_datadoctor/ft_gpt_oss_20b_datadoctor_1gpu.yaml).
ADAPTER_LORA_RANK = 16
# Where a Hub id adapter is fetched (and SHA-checked) before serving; kept apart from the eval's own fetch dir.
DEFAULT_SERVED_ADAPTER_DIR = "artifacts/datadoctor_gptoss/served_adapter"


def resolve_adapter(adapter: str, *, expected_sha256: str | None, fetch_dir: Path) -> tuple[Path, str]:
    """Return (local adapter dir, adapter digest over its config and weights). A Hub id is fetched to `fetch_dir` and its
    weights checked against `expected_sha256` or, by default, the published pin; a local dir's weights are checked only
    when `expected_sha256` is given."""
    if Path(adapter).exists():
        _, weights_sha, digest = local_adapter_digest(Path(adapter))
        if expected_sha256 and weights_sha != expected_sha256:
            raise ValueError(
                f"{Path(adapter) / ADAPTER_WEIGHTS_FILENAME} has SHA-256 {weights_sha}, expected {expected_sha256}"
            )
        return Path(adapter), digest
    shas = fetch_adapter(
        repo_id=adapter, out_dir=fetch_dir, expected_weights_sha256=expected_sha256 or EXPECTED_ADAPTER_WEIGHTS_SHA256
    )
    return fetch_dir, adapter_digest(shas[ADAPTER_CONFIG_FILENAME], shas[ADAPTER_WEIGHTS_FILENAME])


def build_serve_command(
    adapter: str, lora_name: str, *, host: str, port: int, max_new_tokens: int, extra: list[str]
) -> list[str]:
    """Return the `vllm serve` argv: greedy-ready base model at its pinned revision plus the adapter as `lora_name`."""
    return [
        "vllm",
        "serve",
        DEFAULT_BASE_MODEL,
        "--revision",
        DEFAULT_BASE_REVISION,
        "--tokenizer-revision",
        DEFAULT_BASE_REVISION,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(PROMPT_MAX_TOKENS + max_new_tokens),
        "--enable-lora",
        "--max-lora-rank",
        str(ADAPTER_LORA_RANK),
        "--max-loras",
        "1",
        "--lora-modules",
        f"{lora_name}={adapter}",
        # The model's generation_config must not set sampling defaults under the eval's explicit greedy requests.
        "--generation-config",
        "vllm",
        # Pinned, not auto-selected, so every GPU type runs the same expert kernels. It is also what the judges' image
        # picks for gpt-oss-20b bf16, where its source patch demotes the FlashInfer CUTLASS MoE backend.
        "--moe-backend",
        "triton",
        "--seed",
        "0",
        "--host",
        host,
        "--port",
        str(port),
        *extra,
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--adapter",
        default=os.environ.get("ADAPTER") or None,
        help="Adapter directory or its Hub id (default: env ADAPTER); the eval's MODEL must be the same adapter.",
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument(
        "--expected-adapter-sha256",
        default=None,
        help="Weights SHA-256 to require (default: none for a local dir, the published pin for a Hub id).",
    )
    ap.add_argument(
        "--adapter-dir", type=Path, default=Path(DEFAULT_SERVED_ADAPTER_DIR), help="Fetch dir for a Hub id."
    )
    ap.add_argument("--print", action="store_true", help="Print the launch line and exit.")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="Further `vllm serve` flags, after --.")
    args = ap.parse_args(argv)
    if not args.adapter:
        ap.error("--adapter (or env ADAPTER) is required: the adapter directory or its Hub id")
    adapter_dir, digest = resolve_adapter(
        args.adapter, expected_sha256=args.expected_adapter_sha256, fetch_dir=args.adapter_dir
    )
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    cmd = build_serve_command(
        str(adapter_dir),
        served_adapter_name(DEFAULT_VLLM_LORA_NAME, digest),
        host=args.host,
        port=args.port,
        max_new_tokens=args.max_new_tokens,
        extra=extra,
    )
    print(shlex.join(cmd), flush=True)
    if not args.print:
        os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
