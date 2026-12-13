"""Reconstruct the locked support draw from one public train Parquet file."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

from common import ROOT, LABELS, configure, encode, fetch, inputs, require, seconds, sha
from prompt import messages


def source():
    raw = (ROOT / "source.json").read_bytes()
    require(sha(raw) == "b29d1699ab073669a361c97a1813a64fcb8c4b4aec8e990cdabd18bd7ee13e8f",
            "Changed source IDs or checksums")
    return json.loads(raw)


def render(record):
    turns = json.loads(record["state"])["thread"]
    probs = json.loads(record["gold"])["category"]["probabilities"]
    label = max(probs, key=probs.get)
    require(label in LABELS and list(probs.values()).count(probs[label]) == 1, "Ambiguous category")
    roles = {"customer": "Customer", "agent": "Support"}
    require(turns[0]["role"] == "customer", "Unexpected opening")
    text = "\n".join(roles[t["role"]] + ": " + t["text"].strip() for t in turns)
    return {"text": text, "label": label}


def read_source(path, ref):
    raw = path.read_bytes()
    require(sha(raw) == ref["source_sha256"], "Expected the pinned public all/train Parquet")
    import pyarrow as pa
    from pyarrow.parquet import ParquetFile
    columns = ["id", "split", "workflow", "state", "gold"]
    cases = ParquetFile(pa.BufferReader(raw)).read(columns=columns).to_pylist()
    require(len(cases) == 1200 and all(case["split"] == "train" for case in cases), "Wrong split")
    rows = {r["id"]: render(r) for r in cases if r["workflow"] == ref["workflow"]}
    require(len(rows) == 300, "Unexpected support source")
    return rows


def opening(row):
    return " ".join(re.findall("[a-z0-9]+", row["text"].splitlines()[0].lower()))


def draw(rows, ref):
    from numpy.random import Generator, PCG64
    dev = [r["id"] for r in ref["development"]]
    require(len(dev) == 60 and dev == [k for k in rows if k in set(dev)], "Development IDs or order changed")
    excluded = {opening(rows[k]) for k in dev}
    pools = {label: [] for label in LABELS}
    for k, row in rows.items():
        if k not in dev:
            require(opening(row) not in excluded, "Development opening also in training pool")
            pools[row["label"]].append(k)
    rng = Generator(PCG64(ref["draw_seed"]))
    train = [group[i] for group in pools.values() for i in rng.permutation(len(group))[:4]]
    check_ids(train, dev)
    return train, dev


def check_ids(train, dev):
    require(len(train) == 20 and len(dev) == 60 and len(set(train + dev)) == 80,
            "Repeated or missing source IDs")


def build(online=False, parquet=None):
    ref = source()
    path = parquet or fetch(ref["dataset"], ref["revision"], ref["filename"], online, kind="dataset")
    rows = read_source(path, ref)
    train, dev = draw(rows, ref)
    packs = {}
    for split, keys in (("train", train), ("development", dev)):
        refs = [{"id": k, "row_sha256": sha(encode(rows[k]))} for k in keys]
        require(refs == ref[split], f"Changed {split} selection or transformation")
        packs[split] = [rows[k] for k in keys]
    require(Counter(r["label"] for r in packs["train"]) == {k: 4 for k in LABELS}, "Unbalanced draw")
    require(len({" ".join(rows[k]["text"].lower().split()) for k in train + dev}) == 80, "Repeated text")
    packs["sft"] = [{"messages": messages(r["text"], LABELS, r["label"])} for r in packs["train"]]
    for key, items in packs.items():
        require(sha(lines(items)) == ref["sha256"][key + ".jsonl"], f"Changed {key} file")
    return packs


def lines(rows):
    return b"".join(encode(row) + b"\n" for row in rows)


def export(packs, output):
    output.mkdir(parents=True, exist_ok=False)
    for key, rows in packs.items():
        (output / (key + ".jsonl")).write_bytes(lines(rows))
    (output / "provenance.json").write_bytes((ROOT / "source.json").read_bytes())


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    configure(args.online)
    packs = build(args.online, args.parquet)
    export(packs, args.out)
    print(json.dumps(dict(files=source()["sha256"], seconds=seconds(start))))


if __name__ == "__main__":
    main()
