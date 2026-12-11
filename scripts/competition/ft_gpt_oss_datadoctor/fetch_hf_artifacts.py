"""Download and SHA-verify pinned HuggingFace artifacts (SFT corpus or LoRA adapter) for clean judge reruns.

Why this exists:
- Training expects `artifacts/datadoctor_gptoss/sft_train.jsonl` (sha256 `5172e60a...`) and `sft_val.jsonl`
  (sha256 `e8fa10d6...`).
- Frozen `eval_rewardbench_genrm.py` loads a PEFT adapter when `--model` points to a local directory
  containing `adapter_config.json`, so a published HuggingFace adapter repo must be fetched locally first.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import tempfile
from pathlib import Path

CORPUS_FILES: dict[str, str] = {
    "sft_train.jsonl": "5172e60aa632d4fbafa3830c67cb9b52736546fb00f8d886b7bcb10765b408b5",
    "sft_val.jsonl": "e8fa10d6140d7461dfd110e177dbc84903676c807c1c5a45d3d7820d19183031",
}
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
EXPECTED_ADAPTER_WEIGHTS_SHA256 = "360f459d8ab23896367694b7329ca6f92e1cb64e823c6146e9c181662318ee97"
# The hh-rlhf rows are MIT: their copyright and permission notice travels with every copy of the corpus, so
# the corpus fetch ships the notice from this checkout beside the JSONLs (not from the HF dataset repo).
NOTICE_FILENAME = "THIRD_PARTY_NOTICES.md"
NOTICE_SOURCE = Path(__file__).resolve().parents[3] / "configs" / "ft_gpt_oss_datadoctor" / NOTICE_FILENAME


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_if_different(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)


def _fetch_one(
    *,
    filename: str,
    repo_type: str,
    repo_id: str | None,
    revision: str | None,
    from_dir: Path | None,
    out_dir: Path,
) -> Path:
    dst = out_dir / filename
    if from_dir is not None:
        src = from_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing required file in --from-dir: {src}")
        _copy_if_different(src, dst)
        return dst

    if not repo_id or not repo_id.strip():
        env_name = "DATASET_REPO" if repo_type == "dataset" else "ADAPTER_REPO"
        raise ValueError(f"Pass --repo-id or set {env_name} to download {filename} from HuggingFace.")

    hf_hub = importlib.import_module("huggingface_hub")
    cached = Path(
        hf_hub.hf_hub_download(
            repo_id=repo_id.strip(),
            filename=filename,
            repo_type=repo_type,
            revision=revision or None,
        )
    )
    _copy_if_different(cached, dst)
    return dst


def fetch_corpus(
    *,
    repo_id: str | None,
    out_dir: Path,
    revision: str | None = None,
    from_dir: Path | None = None,
    expected_shas: dict[str, str] | None = None,
    verify_sha: bool = True,
) -> dict[str, str]:
    pins = CORPUS_FILES if expected_shas is None else expected_shas
    if not NOTICE_SOURCE.is_file():
        raise FileNotFoundError(f"Missing licence notice for the corpus: {NOTICE_SOURCE}")
    # Fetch and hash every JSONL in a private staging folder on out_dir's filesystem (each non-empty pin is checked
    # unless verify_sha is off), then move the notice and the JSONLs into place; this fetch publishes the notice
    # before any JSONL. A failure before the moves (download, missing file, bad pin) leaves the published files
    # untouched; a rename error or an interruption during the moves can leave a partial set that a successful
    # retry replaces. A failed first fetch can leave an empty out_dir. Trust boundary: out_dir belongs to whoever
    # runs the fetch; this guards against failed downloads and bad pins, not against links or other writers
    # placed in out_dir.
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".fetch_staging-", dir=out_dir))
    digests: dict[str, str] = {}
    try:
        for filename, expected in pins.items():
            staged = _fetch_one(
                filename=filename,
                repo_type="dataset",
                repo_id=repo_id,
                revision=revision,
                from_dir=from_dir,
                out_dir=stage,
            )
            got = sha256_file(staged)
            if verify_sha and expected and got != expected:
                raise ValueError(f"{filename} SHA-256 mismatch: expected {expected}, got {got}")
            digests[filename] = got
        shutil.copyfile(NOTICE_SOURCE, stage / NOTICE_FILENAME)
        for filename in (NOTICE_FILENAME, *pins):
            os.replace(stage / filename, out_dir / filename)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return digests


def fetch_adapter(
    *,
    repo_id: str | None,
    out_dir: Path,
    revision: str | None = None,
    from_dir: Path | None = None,
    expected_weights_sha256: str | None = EXPECTED_ADAPTER_WEIGHTS_SHA256,
) -> dict[str, str]:
    cfg_dst = _fetch_one(
        filename=ADAPTER_CONFIG_FILENAME,
        repo_type="model",
        repo_id=repo_id,
        revision=revision,
        from_dir=from_dir,
        out_dir=out_dir,
    )
    try:
        cfg_obj = json.loads(cfg_dst.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        cfg_dst.unlink(missing_ok=True)
        raise ValueError(f"Invalid {ADAPTER_CONFIG_FILENAME}: {exc}") from exc
    if not isinstance(cfg_obj, dict) or not cfg_obj.get("base_model_name_or_path"):
        cfg_dst.unlink(missing_ok=True)
        raise ValueError(f"{ADAPTER_CONFIG_FILENAME} missing base_model_name_or_path")

    weights_dst = _fetch_one(
        filename=ADAPTER_WEIGHTS_FILENAME,
        repo_type="model",
        repo_id=repo_id,
        revision=revision,
        from_dir=from_dir,
        out_dir=out_dir,
    )
    weights_sha = sha256_file(weights_dst)
    if expected_weights_sha256 and weights_sha != expected_weights_sha256:
        weights_dst.unlink(missing_ok=True)
        raise ValueError(
            f"{ADAPTER_WEIGHTS_FILENAME} SHA-256 mismatch: expected {expected_weights_sha256}, got {weights_sha}"
        )
    return {
        ADAPTER_CONFIG_FILENAME: sha256_file(cfg_dst),
        ADAPTER_WEIGHTS_FILENAME: weights_sha,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fetch and SHA-verify pinned HF corpus or LoRA adapter artifacts.")
    sub = ap.add_subparsers(dest="kind", required=True)

    p_corpus = sub.add_parser(
        "corpus", help="Download sft_train.jsonl and sft_val.jsonl into artifacts/datadoctor_gptoss."
    )
    p_corpus.add_argument("--repo-id", default=os.environ.get("DATASET_REPO", ""))
    p_corpus.add_argument("--revision", default=os.environ.get("DATASET_REVISION", "") or None)
    p_corpus.add_argument("--out-dir", type=Path, default=Path("artifacts/datadoctor_gptoss"))
    p_corpus.add_argument("--from-dir", type=Path, default=None)
    p_corpus.add_argument("--skip-sha-check", action="store_true")

    p_adapter = sub.add_parser("adapter", help="Download LoRA adapter locally for eval_rewardbench_genrm.py.")
    p_adapter.add_argument("--repo-id", default=os.environ.get("ADAPTER_REPO", ""))
    p_adapter.add_argument("--revision", default=os.environ.get("ADAPTER_REVISION", "") or None)
    p_adapter.add_argument("--out-dir", type=Path, default=Path("artifacts/datadoctor_gptoss/adapter"))
    p_adapter.add_argument("--from-dir", type=Path, default=None)
    p_adapter.add_argument("--expected-weights-sha256", default=EXPECTED_ADAPTER_WEIGHTS_SHA256)

    args = ap.parse_args(argv)
    if args.kind == "corpus":
        files = fetch_corpus(
            repo_id=args.repo_id,
            out_dir=args.out_dir,
            revision=args.revision,
            from_dir=args.from_dir,
            verify_sha=not args.skip_sha_check,
        )
    else:
        files = fetch_adapter(
            repo_id=args.repo_id,
            out_dir=args.out_dir,
            revision=args.revision,
            from_dir=args.from_dir,
            expected_weights_sha256=args.expected_weights_sha256 or None,
        )

    print(json.dumps({"kind": args.kind, "out_dir": str(args.out_dir), "files": files}, indent=2))


if __name__ == "__main__":
    main()
