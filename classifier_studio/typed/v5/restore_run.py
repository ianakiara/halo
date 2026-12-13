"""Restore a trusted, finished Studio GPU job into this Mac's local Qwen library.

Use Studio's Python environment. Pass the run folder, never the kit or its scripts:
    python restore_run.py /path/to/kit/runs/<id>
    python restore_run.py /path/to/kit/runs/word-projects/<id>

Receipts check integrity, not who produced the run. Only use a trusted GPU host.
The five private job files include your training conversations.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

import project_train

HERE = Path(__file__).resolve().parent
ROOT = HERE / "work" / "project-runs"
JOB = re.compile(r"[0-9a-f]{32}")
WORD = "word-projects"
# Published last, so a reader cannot discover a partially installed job.
METADATA = ("project.json", "receipt.json", "status.json")
FILES = tuple("adapter/" + name for name in project_train.ADAPTER) + METADATA
INVALID = (ValueError, OSError, TypeError, KeyError, ImportError, RecursionError)


def _plain(path: Path) -> Path:
    """Reject links before the trainers canonicalize their roots."""
    path = path.expanduser().absolute()
    if any(p.is_symlink() for p in (*reversed(path.parents), path)):
        raise ValueError(
            "Choose real Studio directories and files, without symbolic links."
        )
    return path.resolve()


def _service(root: Path, word: bool):
    if not word:
        return project_train.ProjectTraining(root)
    if not (HERE / "word_project.py").is_file():
        raise ValueError("This version of Studio does not support word adapters.")
    from word_project import WordProjectTraining

    return WordProjectTraining(root)


def _verified(service, job: str, word: bool, fingerprint: str | None = None):
    folder = service.root / job
    state = service.status(job)
    if state["status"] != "finished":
        raise ValueError("Choose a finished Studio run.")
    if fingerprint is not None and state["fingerprint"] != fingerprint:
        return None
    # Both resolve methods recompute the receipt and read only safetensors
    # metadata (keys and shapes), never model tensors or code from the kit.
    adapter, labels, actual = service.resolve(job)
    if (
        adapter != folder / "adapter"
        or actual != state["fingerprint"]
        or labels != state["labels"]
    ):
        raise ValueError("The run changed during verification.")
    origin = "Local" if "training.log" in os.listdir(folder) else "Restored"
    kind = "word run" if word else "run"
    return dict(
        id=("word-" if word else "") + job,
        recipe="words" if word else "classifier",
        title=f"{origin} {kind} · {state['n']} chats · {job[:6]}",
        labels=labels,
        fingerprint=actual,
    )


def matched(root: Path, fingerprint: str) -> list[dict]:
    """List verified local and restored adapters for exactly this ordered training set."""
    if not isinstance(fingerprint, str) or not re.fullmatch(
        r"[a-f0-9]{64}", fingerprint
    ):
        return []
    models = []
    for word in (False, True):
        try:
            base = _plain(Path(root))
            directory = _plain(base / WORD) if word else base
            if not directory.is_dir():
                continue
            service = _service(base, word)
            jobs = sorted(name for name in os.listdir(directory) if JOB.fullmatch(name))
        except INVALID:
            continue
        for job in jobs:
            try:
                model = _verified(service, job, word, fingerprint)
            except INVALID:
                continue  # One broken or unfinished job should not hide unrelated runs.
            if model:
                models.append(model)
    return models


def _copy(source: Path, destination: Path):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(source, flags), "rb") as src:
        if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
            raise ValueError("A required run file is not a regular file.")
        with os.fdopen(
            os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)


def _install(staged: Path, target: Path) -> None:
    # Hard links are create-only and stay inside the destination filesystem.
    # They point to the private staged copies, never to files on the GPU kit.
    with ExitStack() as rollback:
        for folder in (target, target / "adapter"):
            folder.mkdir(mode=0o700)
            rollback.callback(folder.rmdir)
        for name in FILES:
            os.link(staged / name, target / name, follow_symlinks=False)
            rollback.callback((target / name).unlink)
        rollback.pop_all()


def _same_metadata(left: Path, right: Path) -> bool:
    # The two verified receipts bind both adapter files by SHA-256.
    return all(
        (left / name).read_bytes() == (right / name).read_bytes() for name in METADATA
    )


def restore(source: Path, root: Path | None = None) -> dict:
    """Copy only the five portable files after validating the source and staged copy."""
    folder = _plain(Path(source))
    word = folder.parent.name == WORD
    runs = folder.parent.parent if word else folder.parent
    job = folder.name
    if runs.name != "runs" or not JOB.fullmatch(job):
        raise ValueError(
            "Choose runs/<id> or runs/word-projects/<id> from the GPU kit."
        )
    original = _verified(_service(runs, word), job, word)
    base = _plain(ROOT if root is None else Path(root))
    directory = _plain(base / WORD) if word else base
    target = _plain(directory / job)
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if word:
        directory.mkdir(mode=0o700, exist_ok=True)
    local = _service(base, word)
    if target.exists():
        current = _verified(local, job, word)
        if _same_metadata(folder, target):
            return current
        raise ValueError(
            "A different run already uses that ID. Nothing was overwritten."
        )

    with tempfile.TemporaryDirectory(prefix=".restore-", dir=directory) as tmp:
        staging = _service(Path(tmp), word)
        staged = staging.root / job
        (staged / "adapter").mkdir(parents=True, mode=0o700)
        for name in FILES:
            _copy(folder / name, staged / name)
        copied = _verified(staging, job, word)
        if copied["fingerprint"] != original["fingerprint"] or not _same_metadata(
            folder, staged
        ):
            raise ValueError("Source files changed during restore. Please retry.")
        _install(staged, target)
    return copied


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Restore a trusted, finished Studio run on this Mac."
    )
    parser.add_argument(
        "run", type=Path, help="GPU kit runs/<id> or runs/word-projects/<id> directory"
    )
    args = parser.parse_args(argv)
    try:
        model = restore(args.run)
    except INVALID as exc:
        parser.error(str(exc))
    # Preserve the original CLI export. The Studio API also receives the recipe.
    print(json.dumps({k: model[k] for k in ("id", "title", "labels", "fingerprint")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
