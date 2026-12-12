"""Resolve output paths and refuse checkout destinations."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _raise_walk_error(error: OSError) -> None:
    raise error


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
            # With follow_symlinks=False, Path.walk lists directory symlinks with the files.
            for directory, _, filenames in resolved.walk(on_error=_raise_walk_error, follow_symlinks=False):
                for filename in filenames:
                    candidate = directory / filename
                    if candidate.is_symlink():
                        checked_resolve(candidate)
    except (OSError, RuntimeError) as error:
        raise SystemExit(f"Cannot check {setting} path {str(path)!r} ({str(error)!r}).") from error
    return resolved
