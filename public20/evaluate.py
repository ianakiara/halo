"""Score one checkpoint, seed and JSONL input. The seed controls batch order."""
import argparse
import json
import os
from pathlib import Path
import random
import time

from common import (BASE, LABELS, REV, adapter_path, configure, digest, inputs,
                    model_snapshot, offline, require, seconds, sha)
from extract import build, lines
from prompt import messages
from words_model import WordModel, verify_words


def validate(rows):
    require(rows, "Expected at least one labeled conversation")
    for index, row in enumerate(rows, 1):
        require(isinstance(row, dict) and isinstance(row.get("text"), str)
                and row.get("label") in LABELS, f"Invalid text or label on row {index}")
        messages(row["text"], LABELS)
    return rows


def dataset(args):
    if args.data is not None:
        require(args.parquet is None, "Choose either --data or --parquet")
        raw = args.data.read_bytes()
        return validate([json.loads(line) for line in raw.splitlines()]), sha(raw), "provided"
    rows = build(args.online, args.parquet)["development"]
    return validate(rows), sha(lines(rows)), "development"


def score(model, rows, seed):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    predictions = [None] * len(rows)
    for offset in range(0, len(order), 6):
        ids = order[offset:offset + 6]
        ranks = model.classify([rows[i]["text"] for i in ids])
        require(len(ranks) == len(ids), "Prediction count differs")
        for idx, rank in zip(ids, ranks):
            require(rank and rank[0] in LABELS, "Unexpected prediction")
            predictions[idx] = rank[0]
    correct = sum(y == row["label"] for y, row in zip(predictions, rows))
    return {"seed": seed, "n": len(rows), "correct": correct, "accuracy": correct / len(rows),
            "predictions": predictions}


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--model", required=True, help="base, a LoRA directory, or an owner/repository ID")
    parser.add_argument("--revision", help="Required for a Hub adapter, 40 lowercase hexadecimal characters")
    parser.add_argument("--adapter-sha256", help="Optionally require this exact adapter weights hash")
    parser.add_argument("--seed", type=int, default=17, help="Any integer for shuffling evaluation order")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU uses one thread")
    parser.add_argument("--snapshot", type=Path, help="Local directory of pinned Qwen files instead of HF cache")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, help="Labeled JSONL instead of the pinned public development set")
    data.add_argument("--text", help="Predict the topic of one unlabeled conversation")
    parser.add_argument("--output", type=Path, help="Also save the result as a new file")
    args = parser.parse_args()
    configure(args.online)
    if args.device == "cpu":
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
            os.environ[key] = "1"
    if args.text is None:
        rows, data_hash, split = dataset(args)
    else:
        require(args.parquet is None, "Choose either --text or --parquet")
        messages(args.text, LABELS)
        data_hash, split = sha(args.text.encode()), "single"
    adapter = adapter_path(args.model, args.revision, args.online)
    fingerprint = {}
    if adapter is not None:
        verify_words(adapter)
        fingerprint["adapterSHA256"] = digest(adapter / "adapter_model.safetensors")
        fingerprint["adapterConfigSHA256"] = digest(adapter / "adapter_config.json")
    if args.adapter_sha256 is not None:
        require(fingerprint.get("adapterSHA256") == args.adapter_sha256, "Wrong adapter weights")
    snapshot = model_snapshot(args.online, folder=args.snapshot)
    offline()
    import torch
    if args.device == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        device = "cpu"
    else:
        require(torch.cuda.device_count() == 1, "Expose one CUDA GPU")
        device = torch.cuda.get_device_name()
    model = WordModel(adapter, device=args.device, source=str(snapshot))
    prepared = seconds(start)
    scoring = time.monotonic()
    if args.text is None:
        result = score(model, rows, args.seed)
    else:
        ranking = model.classify([args.text])[0]
        result = {"prediction": ranking[0], "ranking": ranking}
    result.update(base=BASE, baseRevision=REV, model=args.model, adapterRevision=args.revision,
                  dataSHA256=data_hash, split=split, device=device,
                  preparationSeconds=prepared, scoringSeconds=seconds(scoring),
                  totalSeconds=seconds(start), **fingerprint)
    payload = json.dumps(result, sort_keys=True)
    if args.output:
        with args.output.open("x") as stream:
            print(payload, file=stream)
    print(payload)


if __name__ == "__main__":
    main()
