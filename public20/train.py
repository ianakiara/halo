"""Reproduce one 20-example fit with the stock Halo SFT entry point on one CUDA GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import (BASE, HALO, LABELS, REV, ROOT, configure, digest, encode, inputs,
                    model_snapshot, offline, require, seconds, sha)
from extract import build, source
from prompt import prefix, targets
from words_model import verify_words

STOCK_PYTHON = "7fc3bd46c0f6bc85b88fa94cc4170206c7d8939d84f31386d901f6192b4dbe17"
CONFIG = "c9cc94f788488fda4e264c31d6f522588d8bcb749c0d0f8bebde8ca70d6a7831"
MESSAGES = "5ad8dee287fc0a3aa6785110e8ad57f32b51327b178055a8a7eae056a5fd8836"


def check_stock(stock):
    # Hash the same files in a Git checkout, a submitted branch or an extracted archive.
    paths = sorted(p.relative_to(stock).as_posix()
                   for root in ("halo", "scripts/training") for p in (stock / root).rglob("*.py"))
    h = hashlib.sha256()
    for name in paths:
        h.update(name.encode() + b"\0" + hashlib.sha256((stock / name).read_bytes()).digest())
    require(h.hexdigest() == STOCK_PYTHON, f"Use stock Halo {HALO} for halo/ and scripts/training/")
    require(digest(ROOT / "prompt.py") == "c47dbb449cadbbf03d010d841d21950244cc479721b0a0193f9e238ee81012a3",
            "Changed prompt")


def stage(out, rows, tokenizer):
    import yaml
    from datasets import Dataset, DatasetDict, load_from_disk
    from trl import SFTConfig
    from halo.configs.sft import SFTScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.entrypoints.run_setup import _validate_output_dir

    cfg = yaml.safe_load((ROOT / "recipe.yaml").read_text())
    cfg.update(dataset=str(out / "data"), output_dir=str(out / "model"))
    fixed = {k: v for k, v in cfg.items() if k not in ("dataset", "output_dir")}
    require(sha(encode(fixed)) == CONFIG, "Changed recipe")
    require(len(rows) == 20 and sha(encode(rows)) == MESSAGES, "Changed training messages")
    tokens = targets(tokenizer, LABELS)
    for sample in rows:
        chat = sample["messages"]
        pre = prefix(tokenizer, chat[1]["content"], LABELS)
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        full = tokenizer.encode(text, add_special_tokens=False)
        require(len(pre) < len(full) <= 1024 and full[:len(pre)] == pre
                and full[len(pre)] == tokens[LABELS.index(chat[2]["content"])]
                and text.count(cfg["assistant_message_template"]) == 1, "Unexpected target boundary")
    ds = DatasetDict(train=Dataset.from_list(rows))
    ds.save_to_disk(cfg["dataset"], num_shards={"train": 1})
    loaded = load_from_disk(cfg["dataset"])
    require(set(loaded) == {"train"} and list(loaded["train"]) == rows, "Changed stored dataset")
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    args, train, model, _ = parser.parse_dict(cfg)
    _validate_output_dir(train.output_dir)
    require(model.model_name_or_path == BASE and model.model_revision == REV and model.use_peft
            and train.max_steps == train.save_steps == 40 and train.seed == train.data_seed == 17
            and train.per_device_train_batch_size == 4 and train.gradient_accumulation_steps == 1
            and train.max_length == 1024 and train.eval_strategy.value == "no" and not train.do_eval
            and not train.packing and not args.test_size and args.train_on_completions_only
            and args.conversation_field == "messages", "Unexpected Halo parser settings")
    config = out / "sft.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    require(yaml.safe_load(config.read_text()) == cfg, "Changed staged recipe")
    return config, tokens


def save(out, name, result):
    with (out / name).open("x") as file:
        print(json.dumps(result, sort_keys=True, indent=2), file=file)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--out", type=Path, required=True, help="New run directory on a writable volume")
    parser.add_argument("--stock", type=Path, default=Path.cwd(), help="Halo root, default current directory")
    parser.add_argument("--prepare-only", action="store_true", help="Verify data, tokenizer, parser and dry launch")
    args = parser.parse_args()
    configure(args.online)
    stock, out = args.stock.resolve(), args.out.resolve()
    check_stock(stock)
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(HALO_ROOT=str(stock), PYTHONPATH=str(stock), HALO_DATA_ROOT=str(out / "halo-data"),
                      HF_DATASETS_CACHE=str(out / "cache"))
    sys.path.insert(0, str(stock))
    if not args.prepare_only:
        import torch
        require(torch.cuda.device_count() == 1, "Expose one CUDA GPU")
    packs = build(args.online, args.parquet)
    data_elapsed = seconds(start)
    before = time.monotonic()
    model_snapshot(args.online, tokenizer_only=args.prepare_only)
    input_elapsed = seconds(before)
    offline()
    import torch
    import peft
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, revision=REV, local_files_only=True,
                                                            trust_remote_code=False)
    recipe, tokens = stage(out, packs["sft"], tokenizer)
    command = [sys.executable, "-B", "-m", "halo.cli", "launch", "sft", str(recipe),
               "--root", str(stock), "--nproc", "1"]
    subprocess.run(command + ["--dry_run"], cwd=stock, check=True)
    result = dict(halo=HALO, haloPythonSHA256=STOCK_PYTHON, model=BASE, modelRevision=REV,
                  versions=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                                peft=peft.__version__), source=source()["sha256"], seed=17,
                  train=20, labelTokens=tokens, messageSHA256=MESSAGES, configExcludingPathsSHA256=CONFIG,
                  dataSeconds=data_elapsed, snapshotSeconds=input_elapsed, preparationSeconds=seconds(start),
                  bootstrap="online" if args.online else "cached", training="NOT RUN")
    save(out, "preflight.json", result)
    if args.prepare_only:
        print(json.dumps(result, sort_keys=True))
        return
    train_start = time.monotonic()
    with (out / "training.log").open("xb") as log:
        process = subprocess.run(command, cwd=stock, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Halo exited {process.returncode}. See {out / 'training.log'}")
    elapsed = seconds(train_start)
    adapter = out / "model/checkpoint-40"
    require(json.loads((adapter / "trainer_state.json").read_text())["global_step"] == 40, "Wrong step")
    verify_words(adapter)
    result.update(training="finished", trainingSeconds=elapsed, device=torch.cuda.get_device_name(),
                  adapterSHA256=digest(adapter / "adapter_model.safetensors"),
                  adapterConfigSHA256=digest(adapter / "adapter_config.json"), totalSeconds=seconds(start))
    save(out, "result.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
