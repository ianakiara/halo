"""Add the optional, version-matched examples to a local Studio build."""
import argparse
import hashlib
import io
from pathlib import Path
import zipfile

EXPECTED = "7548130602d24a2115c406a3942033ec5cb334779e09162b2cb1939988618d73"
FILES = ("inbox/sample.json", "traceExample.json", "reviewExample.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    data = args.archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        parser.error("This example pack does not match this version of Studio.")
    root = Path(__file__).resolve().parent / "web" / "src"
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        examples = {root / name: bundle.read(name) for name in FILES}
    for path, body in examples.items():
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            parser.error(f"Refusing to follow a link at {path}")
        if path.exists() and path.read_bytes() != body:
            parser.error(f"Please move your custom file before installing examples at {path}")
    for path, body in examples.items():
        if not path.exists():
            with path.open("xb") as out:
                out.write(body)
    print("Examples verified. Rebuild the web app and open ?study=case.")


if __name__ == "__main__":
    main()
