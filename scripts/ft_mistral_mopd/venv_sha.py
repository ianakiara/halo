"""The one venv hash every ft receipt stamps (QL 2026-12-05, the director's G2 ruling of 03:39Z). Stdlib only.

    python venv_sha.py               -> prints  replica:<base-os>+venv_sha256:<64 hex>
    python venv_sha.py --json        -> also the package count and this file's sha256
    or in-process: venv_sha.label()  (best: the eval's own interpreter and sys.path, PYTHONPATH included)

Run it with the eval's interpreter and environment, not -I, so the packages it sees are the ones the eval imports.
DIGEST_FORMAT is the one pattern comparators accept: a real image (<image ref>@sha256:<64 hex>) or this replica label;
anything else (empty, free text, a short hash) fails. The hash shows the arms ran the same packages; pair it with the
env check's 0-package-diff line against the image for "same as the image".

The hash covers every installed distribution of the running interpreter, as "name==version" lines with the name
normalised (PEP 503: lower case, runs of -_. as one -), sorted and joined by "\n". Two pods with the same packages
give the same value whatever their paths, install order or tool. <base-os> is ID-VERSION_ID from /etc/os-release
(e.g. ubuntu-24.04). Copy this file byte for byte; a receipt also stamps this file's sha256, so a changed copy shows.
"""

import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

DIGEST_FORMAT = re.compile(
    r"\A([a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}|replica:[a-z0-9.-]+\+venv_sha256:[0-9a-f]{64})\Z"
)


def packages() -> list[str]:
    seen = set()
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            seen.add(f"{re.sub(r'[-_.]+', '-', name).lower()}=={dist.version}")
    return sorted(seen)


def base_os() -> str:
    fields = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            fields[key] = value.strip().strip('"')
    except OSError:
        return "unknown"
    return f"{fields.get('ID', 'unknown')}-{fields.get('VERSION_ID', 'unknown')}"


def label(lines: list[str] | None = None) -> str:
    lines = packages() if lines is None else lines
    return f"replica:{base_os()}+venv_sha256:{hashlib.sha256(chr(10).join(lines).encode()).hexdigest()}"


def main() -> None:
    lines = packages()
    label_ = label(lines)
    if "--json" in sys.argv[1:]:
        own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        print(json.dumps({"image_digest": label_, "packages": len(lines), "venv_sha_script_sha256": own}))
    else:
        print(label_)


if __name__ == "__main__":
    main()
