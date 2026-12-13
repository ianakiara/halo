# Reproduce the support topic adapter

Work from the root of the Halo submission branch with these files under `public20/`. A separate copy of the scripts also works with `--stock /path/to/halo` on the training command. The stock [Halo commit](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) uses the 1.3.0 image. A clean archive works. The trainer checks the contents of the 608 Python files in `halo/` and `scripts/training/` without needing Git history.

Use the image's Python and one visible CUDA GPU for a fit. The original job used an RTX 6000 PRO, Torch 2.11.0+cu130, Transformers 5.24.1 and PEFT 0.22.0. Choose a writable scratch directory outside the checkout for `RUNS`. Give each command that creates files a new output path.

## Rebuild and fit

```sh
export RUNS=/absolute/path/to/fresh/run
python -B public20/train.py --online --out "$RUNS/public20"
```

This command anonymously fetches pinned public files, reconstructs the data, checks token boundaries, saves the 20 training rows as a single Hugging Face Dataset shard and invokes Halo's stock `launch sft` command. Only the dataset and output paths change in the [recipe](recipe.yaml). The seed is 17. Training ends at step 40 and writes the adapter to `$RUNS/public20/model/checkpoint-40`. No model selection uses development labels.

`preflight.json` records the preparation checks. A successful fit writes `result.json` with hashes, device, package versions and durations in seconds. Its total includes preparation and training. For an external wall time measure the entire command on the declared hardware with an empty, writable HF cache. Evaluation runs separately. The original multi-model job's time cannot stand in for this command.

Use `--cached` in place of `--online` for a strictly local HF cache. Set `HF_HOME` before the command if the cache lives elsewhere. Pass `--parquet PATH` to supply the pinned train file directly. No training command uses credentials or pushes an artifact.

## Score one model

```sh
python -B public20/evaluate.py --online --model base --seed 17
python -B public20/evaluate.py --online --model "$RUNS/public20/model/checkpoint-40" --seed 17
```

For a public adapter replace the local model path with `--model owner/repository --revision FULL_COMMIT`. This requires a 40-character lowercase Hub commit. To verify exact weights add `--adapter-sha256 HASH`. Use `--output FILE` to save a JSON result as well as print it. Repeat separately with seeds 29 and 43. The seed shuffles batches of six, predictions return in input order, and each run scores one fitted model. Reordering deterministic evaluation gives no estimate of variation across training seeds.

By default the script reconstructs the 60 synthetic development cases. `--data FILE` scores a different nonempty labeled JSONL set in its place. Each row has a nonempty string `text` and one `label` from `account`, `billing`, `delivery`, `refund`, `technical`. The model ranks those five next-token logits in FP32 using SDPA, with the same chat prompt for base and adapter. A prompt over 1,024 tokens or containing reserved chat delimiters raises an error. The result includes the number correct, denominator and accuracy.

For a one-thread CPU check use the following command with a local adapter and a directory containing the seven exact Qwen files listed in [common.py](common.py). Omit `--snapshot` to use the HF cache. Remove `--text` for labeled evaluation. Single-message mode reports the predicted topic and ranking.

```sh
python -B public20/evaluate.py --cached --device cpu --snapshot "$QWEN_DIR" \
  --model "$ADAPTER" --text "Customer: When will my parcel arrive?"
```

## Audit the data and run the checks

```sh
python -B public20/test_replay.py
python -B public20/extract.py --online --out "$RUNS/dataset"
python -B public20/train.py --cached --prepare-only --out "$RUNS/check"
```

The unit tests need only Python. Extraction needs NumPy, PyArrow and the Hub client. The final command needs the Halo environment and a populated cache of the source and tokenizer files. Use `--online` for that command on a fresh machine. It checks the training parser and runs the Halo CLI in dry mode. It does not fetch the model weights or fit an adapter.

[LocalLLaMA Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fa01e869d676b3098f6d1546f3c6594fa1230ea2), Apache-2.0, provides synthetic customer-service conversations. The extractor reads only the public `all/train` Parquet. It keeps speaker-marked turns, omits account metadata and converts teacher probabilities to their unique highest-probability category. The 60 previously studied cases are fixed by ID. Among the remaining rows in source order, NumPy PCG64 seed 0 selects four examples per topic. The [source record](source.json) pins the ordered IDs, row digests and source file hash. These cases support a development comparison only.

The exported `train.jsonl` and `sft.jsonl` contain two representations of the same 20 examples. Keep `development.jsonl` separate. `provenance.json` copies the complete source record. Each file digest covers compact UTF-8 JSON with sorted keys and a trailing LF per row. The [Qwen revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and the source revision are fixed independently of any adapter revision.
