"""Resolve output paths and refuse checkout destinations."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_output_path(path: Path, *, setting: str, checkout: Path = REPO_ROOT, scan_tree: bool = False) -> Path:
    """Return the resolved path, or exit if it or a scanned symlink points into the checkout."""

    def checked_resolve(candidate: Path) -> Path:
        resolved = candidate.resolve()
        if resolved.is_relative_to(checkout):
            raise SystemExit(
                f"Set {setting} to a path outside the checkout ({str(candidate)!r} resolves to {str(resolved)!r})."
            )
        return resolved

    try:
        resolved = checked_resolve(path)
        if scan_tree and resolved.is_dir():
            # Scan each real directory once, including shared log directories and links back to a parent.
            pending = [resolved]
            visited: set[Path] = set()
            while pending:
                directory = pending.pop()
                if directory in visited:
                    continue
                visited.add(directory)
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            target = checked_resolve(Path(entry.path))
                            if target.is_dir():
                                pending.append(target)
                        elif entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"Cannot check {setting} path {str(path)!r} ({str(error)!r}).") from error
    return resolved
