"""Stream scorer: base Gemma 4 E2B (+ optional PEFT LoRA adapter) -> one margin per look.

margin = logit(" true") - logit(" false") of the token after the prefill {"fall_happened":, read on the chat prompt of
gemma_input.build_messages (frames as ordered images with their times). Batched, bf16, no sampling.
Reads windows_<cfg>_<split>.jsonl (SCHEMA.md), writes margins_<arm>_<cfg>_<split>.jsonl + a .receipt.json next to it.

  python3 score_stream.py check --model-id google/gemma-4-E2B --revision 433813a6... --prompt p0 --budget 70
  python3 score_stream.py score --windows W/windows_W2_F4_dense_dev.jsonl --frames-root W --out-dir OUT --arm bare_p0_b70 \
      --model-id google/gemma-4-E2B --revision 433813a6... --prompt p0 --budget 70 [--adapter ADAPTER_DIR] --batch-size 16

The scoring loop (score_file) takes any object with .margins(rows) -> [(margin, top_is_answer)], so it runs on CPU in
tests with a fake model; HFScorer is the GPU implementation (torch/transformers/peft imported only there).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import gemma_input as gi

WINDOW_KEYS = ("id", "split", "clip_id", "t0", "t1", "frame_times", "frames", "label")
SPLITS = ("train", "screen", "dev", "sealed")
NAME_RE = re.compile(r"^windows_(?P<cfg>.+)_(?P<split>train|screen|dev|sealed)\.jsonl$")
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_sha(adapter_dir: str | None) -> str | None:
    """One sha over the adapter's files (name + content), None without an adapter."""
    if not adapter_dir:
        return None
    root = Path(adapter_dir)
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in (".safetensors", ".json", ".bin"))
    if not any(p.name.startswith("adapter_model") for p in files):
        raise FileNotFoundError(f"no adapter_model.* in {root}")
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode() + b"\0" + sha256_file(p).encode() + b"\0")
    return h.hexdigest()


def read_windows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in WINDOW_KEYS if k not in row]
        if missing:
            raise ValueError(f"{path.name}:{n} lacks {missing}")
        if len(row["frames"]) != len(row["frame_times"]) or not row["frames"]:
            raise ValueError(f"{path.name}:{n} frames/frame_times mismatch")
        if row["split"] not in SPLITS:
            raise ValueError(f"{path.name}:{n} bad split {row['split']!r}")
        rows.append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name}: duplicate look ids")
    return rows


def output_name(windows_path: Path, arm: str) -> str:
    m = NAME_RE.match(windows_path.name)
    if not m:
        raise ValueError(f"{windows_path.name} is not windows_<cfg>_<split>.jsonl")
    return f"margins_{arm}_{m['cfg']}_{m['split']}.jsonl"


def chunks(rows: list[Any], size: int) -> Iterator[list[Any]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


class Scorer(Protocol):
    def margins(self, rows: list[dict[str, Any]]) -> list[tuple[float, bool]]: ...


def score_file(
    scorer: Scorer,
    windows_path: Path,
    out_dir: Path,
    arm: str,
    batch_size: int,
    max_looks: int | None = None,
    overwrite: bool = False,
    allow_sealed: bool = False,
    t0_grid: float | None = None,
) -> dict[str, Any]:
    """Score one windows file in batches; returns the file part of the receipt."""
    rows = read_windows(windows_path)
    if rows and rows[0]["split"] == "sealed" and not allow_sealed:
        raise SystemExit("sealed windows: only the final frozen pass may read them (--allow-sealed)")
    if t0_grid:  # a coarser stream: keep the looks whose start is on this grid (dense 0.25 s file -> 0.5 s)
        rows = [r for r in rows if abs(r["t0"] / t0_grid - round(r["t0"] / t0_grid)) < 1e-6]
    if max_looks is not None:
        rows = rows[:max_looks]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / output_name(windows_path, arm)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists (use --overwrite)")
    part = out.with_suffix(".jsonl.part")
    t0 = time.perf_counter()
    n_top = 0
    with part.open("w", encoding="utf-8") as f:
        for batch in chunks(rows, batch_size):
            for row, (margin, top) in zip(batch, scorer.margins(batch), strict=True):
                if not math.isfinite(margin):
                    raise ValueError(f"non-finite margin for {row['id']}")
                n_top += bool(top)
                rec = {"id": row["id"], "clip_id": row["clip_id"], "t1": row["t1"], "margin": round(float(margin), 6),
                       "label": row["label"], "top_is_answer": bool(top)}  # fmt: skip
                if "down_now" in row:  # stage-2 label of the window (A4), carried for the stage-2 AUROC
                    rec["down_now"] = row["down_now"]
                f.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(part, out)
    return {
        "windows": windows_path.name,
        "windows_sha256": sha256_file(windows_path),
        "split": rows[0]["split"] if rows else None,
        "looks": len(rows),
        "margins": out.name,
        "margins_sha256": sha256_file(out),
        "answer_on_top_rate": round(n_top / max(1, len(rows)), 6),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "s_per_look": round((time.perf_counter() - t0) / max(1, len(rows)), 4),
    }


class FrameCache:
    """Small LRU of decoded frames: dense windows share most frames."""

    def __init__(self, root: Path, size: int = 512):
        self.root, self.size, self.items = root, size, OrderedDict()

    def get(self, rel: str):
        from PIL import Image  # noqa: PLC0415

        if rel in self.items:
            self.items.move_to_end(rel)
            return self.items[rel]
        with Image.open(self.root / rel) as im:
            img = im.convert("RGB")
        self.items[rel] = img
        if len(self.items) > self.size:
            self.items.popitem(last=False)
        return img


def answer_margins_fp32(torch, hidden, weight, t: int, f: int, cap: float | None):
    """margin = logit(t) - logit(f) in fp32 from the last hidden state (B, S, H, as fed to lm_head) and the lm_head weight (V, H).
    Gemma 4's own path is bf16: lm_head and the final softcap (logits / cap -> tanh -> * cap, cap 30 for E2B) round every logit to
    a bf16 value, whose step is 0.125 for |logit| in 16..32, so margins sat on a 0.125 grid (8 distinct values on the H100 R1
    screen). Only the two answer rows are multiplied, in fp32, and the softcap is applied in fp32."""
    h = hidden[:, -1, :].float()
    w = weight[[t, f], :].float()
    z = h @ w.T
    if cap is not None:
        z = torch.tanh(z / cap) * cap
    return z[:, 0] - z[:, 1]


class HFScorer:
    """GPU scorer. Same message builder as training rows; processor budget set from --budget and checked."""

    def __init__(self, model_id, revision, adapter, prompt_id, budget, time_format, frames_root, device="cuda",
                 merge=False, pose_dir=None, logit_precision="fp32"):  # fmt: skip
        if logit_precision not in ("fp32", "bf16"):
            raise ValueError("logit_precision must be fp32 or bf16")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch  # noqa: PLC0415
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.torch, self.device = torch, device
        self.prompt_id, self.budget, self.time_format = prompt_id, budget, time_format
        self.pose_dir = pose_dir  # S-text arm: pose lines per frame from A3's cache; None = off
        self.logit_precision = logit_precision
        self.cache = FrameCache(Path(frames_root))
        kw = {} if os.path.isdir(model_id) else {"revision": revision}
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False, **kw)
        self.processor.image_processor.max_soft_tokens = budget
        self.processor.tokenizer.padding_side = "left"
        # Gemma 4 E2B's audio tower takes eager attention alone, and transformers refuses a single "sdpa" label for every
        # sub-model; as Halo f9a4e63d (#411) does for training: text + vision on sdpa, the audio tower unpinned (eager).
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False, **kw)
        attn = "sdpa"
        if getattr(cfg, "audio_config", None) is not None:
            attn = {
                "": "sdpa",
                **{
                    n: None if n == "audio_config" else "sdpa"
                    for n in cfg.sub_configs
                    if getattr(cfg, n, None) is not None
                },
            }
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation=attn, trust_remote_code=False, **kw
        )
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, adapter)
            if merge:
                model = model.merge_and_unload()
        self.model = model.to(device).eval()
        self.softcap = self.model.config.get_text_config().final_logit_softcapping
        self.ids = gi.answer_token_ids(self.processor.tokenizer, gi.prefill(prompt_id))
        self.stats = {"input_len_max": 0, "soft_tokens_per_frame": None}

    def set_prompt(self, prompt_id: str) -> None:
        """Switch the prompt (and with it the answer key, prefill and answer token ids)."""
        self.prompt_id = prompt_id
        self.ids = gi.answer_token_ids(self.processor.tokenizer, gi.prefill(prompt_id))
        self.stats = {"input_len_max": 0, "soft_tokens_per_frame": None}

    def render(self, row: dict[str, Any], images: list[Any]) -> str:
        msgs = gi.build_messages(
            row, self.prompt_id, images, self.time_format, pose_lines=gi.pose_lines_from_dir(row, self.pose_dir)
        )
        text = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        return text + gi.prefill(self.prompt_id)

    def prepare(self, rows: list[dict[str, Any]]):
        imgs = [[self.cache.get(p) for p in r["frames"]] for r in rows]
        texts = [self.render(r, im) for r, im in zip(rows, imgs, strict=True)]
        enc = self.processor(text=texts, images=imgs, return_tensors="pt", padding=True, add_special_tokens=False)
        if not bool(enc["attention_mask"][:, -1].all()):
            raise RuntimeError("batch is not left-padded: the last position must be a real token")
        out = {}
        for k, v in enc.items():
            if hasattr(v, "to"):
                v = v.to(self.device)
                if v.is_floating_point():
                    v = v.to(self.torch.bfloat16)
            out[k] = v
        self.stats["input_len_max"] = max(self.stats["input_len_max"], int(enc["input_ids"].shape[1]))
        if self.stats["soft_tokens_per_frame"] is None:
            n_img = int((enc["input_ids"][0] == self.processor.image_token_id).sum())
            self.stats["soft_tokens_per_frame"] = n_img / len(rows[0]["frames"])
            if self.stats["soft_tokens_per_frame"] > self.budget:
                raise RuntimeError(f"{self.stats['soft_tokens_per_frame']} image tokens per frame exceed the budget "
                                   f"{self.budget}: the processor did not take max_soft_tokens")  # fmt: skip
            self.stats["first_prompt"] = collapse_image_tokens(texts[0], self.processor.image_token)
        return out

    def run(self, enc) -> list[tuple[float, bool]]:
        torch = self.torch
        t, f = self.ids["true"], self.ids["false"]
        head = self.model.get_output_embeddings()
        seen: dict[str, Any] = {}
        hook = head.register_forward_hook(lambda _m, inp, _out: seen.__setitem__("h", inp[0].detach()))
        try:
            with torch.inference_mode():
                try:
                    logits = self.model(**enc, logits_to_keep=1).logits
                except TypeError:
                    logits = self.model(**enc).logits
                last = logits[:, -1, :].float()
                if self.logit_precision == "fp32":
                    if "h" not in seen:
                        raise RuntimeError("lm_head hook did not fire: cannot read the last hidden state")
                    margin = answer_margins_fp32(torch, seen["h"], head.weight, t, f, self.softcap).cpu().tolist()
                else:
                    margin = (last[:, t] - last[:, f]).cpu().tolist()
        finally:
            hook.remove()
        top = last.argmax(dim=-1).cpu().tolist()  # bf16 argmax over the vocabulary: only the answer-on-top diagnostic
        return [(m, int(a) in (t, f)) for m, a in zip(margin, top, strict=True)]

    def margins(self, rows: list[dict[str, Any]]) -> list[tuple[float, bool]]:
        return self.run(self.prepare(rows))


class PipelinedScorer:
    """Wraps HFScorer for score_file: score_file asks batch by batch, this prepares the next batch meanwhile."""

    def __init__(self, inner: HFScorer, batches_hint: list[list[dict[str, Any]]]):
        self.inner, self.queue, self.ex = inner, list(batches_hint), ThreadPoolExecutor(max_workers=1)
        self.pending = self.ex.submit(inner.prepare, self.queue[0]) if self.queue else None
        self.i = 0

    def margins(self, rows: list[dict[str, Any]]) -> list[tuple[float, bool]]:
        if self.pending is None or rows != self.queue[self.i]:
            return self.inner.margins(rows)
        enc = self.pending.result()
        self.i += 1
        self.pending = self.ex.submit(self.inner.prepare, self.queue[self.i]) if self.i < len(self.queue) else None
        return self.inner.run(enc)


def expand_prompts(value: str, arm: str) -> list[tuple[str, str]]:
    """[(prompt id, arm name)] for --prompt: one id, a comma list, or `prescreen` (p0,p1,acc1..acc4). With several
    prompts the arm name takes `{prompt}` or gets `_<prompt>` appended, so every prompt writes its own margins file."""
    ids = list(gi.PRESCREEN) if value == "prescreen" else [v for v in value.split(",") if v]
    bad = [i for i in ids if i not in gi.PROMPTS]
    if bad or not ids:
        raise ValueError(f"unknown prompt ids {bad or value!r}; have {sorted(gi.PROMPTS)} or 'prescreen'")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ids")
    if "{prompt}" in arm:
        return [(i, arm.replace("{prompt}", i)) for i in ids]
    return [(i, arm if len(ids) == 1 else f"{arm}_{i}") for i in ids]


def collapse_image_tokens(text: str, token: str) -> str:
    return re.sub(f"(?:{re.escape(token)})+", lambda m: f"{token}x{m.group(0).count(token)}", text)


def synthetic_look(frames: int = 4, window_s: float = 2.0) -> dict[str, Any]:
    step = window_s / frames
    return {"id": "synthetic", "clip_id": "synthetic", "split": "dev", "t0": 10.0, "t1": 10.0 + window_s,
            "frame_times": [10.0 + step * (i + 0.5) for i in range(frames)], "frames": [f"f{i}" for i in range(frames)],
            "label": "not_fall"}  # fmt: skip


def check(scorer: HFScorer, look: dict[str, Any], images: list[Any]) -> dict[str, Any]:
    """Pod-side checks before any scoring: answer tokens, layout vs the native video text, train/eval prefix."""
    proc, ids = scorer.processor, scorer.ids
    text = scorer.render(look, images)
    enc = proc(text=[text], images=[images], return_tensors="pt", padding=True, add_special_tokens=False)
    decoded = proc.tokenizer.decode(enc["input_ids"][0], skip_special_tokens=False)
    n_img = int((enc["input_ids"][0] == proc.image_token_id).sum())
    per_frame = n_img // len(images)
    rel = [float(t) - float(look["t0"]) for t in look["frame_times"]]
    pose_lines = gi.pose_lines_from_dir(look, scorer.pose_dir)
    if scorer.time_format == "mmss_rel":
        if pose_lines is None:
            ref = gi.native_video_reference_text(rel, per_frame, proc.boi_token, proc.eoi_token, proc.image_token)
        else:  # S-text: every frame's native segment is followed by its pose line
            ref = " ".join(
                gi.native_video_reference_text([r], per_frame, proc.boi_token, proc.eoi_token, proc.image_token)
                + " "
                + line
                for r, line in zip(rel, pose_lines, strict=False)
            )
        layout_ok = ref in decoded
    else:
        ref, layout_ok = None, None
    # train == eval: the prompt of a training row (answer appended) must start with the scoring prompt + prefill
    train_text = proc.apply_chat_template(
        gi.build_messages(look, scorer.prompt_id, images, scorer.time_format, pose_lines=gi.pose_lines_from_dir(look, scorer.pose_dir), assistant=gi.completion(gi.STAGE_LABELS[gi.stage(scorer.prompt_id)][0], scorer.prompt_id)),
        tokenize=False, enable_thinking=False,
    )  # fmt: skip
    span = gi.train_span(
        proc.tokenizer, train_text, gi.train_marker(scorer.prompt_id), ids["true"], gi.prefill(scorer.prompt_id)
    )
    prefix_ok = train_text.startswith(text) or train_text.replace("\n", "").startswith(text.replace("\n", ""))
    return {
        "answer_tokens": {k: v for k, v in ids.items() if k != "prefill_ids"},
        "prompt_id": scorer.prompt_id,
        "pose_text": None if pose_lines is None else pose_lines,
        "contract": gi.prompt_contract(scorer.prompt_id),
        "train_marker": gi.train_marker(scorer.prompt_id),
        "train_span": {**span, "tail_tokens": proc.tokenizer.convert_ids_to_tokens(span["tail_ids"])},
        "single_token": ids["single_token"],
        "image_tokens_per_frame": per_frame,
        "expected_tokens_per_frame_for_first_image": gi.expected_soft_tokens(
            images[0].height, images[0].width, scorer.budget
        ),  # fmt: skip
        "budget_ok": per_frame == gi.expected_soft_tokens(images[0].height, images[0].width, scorer.budget),
        "input_len": int(enc["input_ids"].shape[1]),
        "layout_matches_native_video_text": layout_ok,
        "native_reference_text": ref,
        "train_prompt_starts_with_scoring_prompt": prefix_ok,
        "scoring_prompt": collapse_image_tokens(text, proc.image_token),
        "training_text": collapse_image_tokens(train_text, proc.image_token),
    }


def versions() -> dict[str, str]:
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    out = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import peft  # noqa: PLC0415

        out["peft"] = peft.__version__
    except ImportError:
        out["peft"] = "none"
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "check"):
        p = sub.add_parser(name)
        p.add_argument("--model-id", default="google/gemma-4-E2B")
        p.add_argument("--revision", default="433813a669639fd7eaa83155828e9000ed357d53")
        p.add_argument("--adapter", default=None, help="PEFT adapter dir (LoRA)")
        p.add_argument("--merge", action="store_true", help="merge the adapter before scoring (default: unmerged)")
        if name == "check":
            p.add_argument("--prompt", default="p0", choices=sorted(gi.PROMPTS) + ["all"])
        else:
            p.add_argument(
                "--prompt",
                default="p0",
                help="id, comma list (p0,p1,acc1) or prescreen: one model load, one margins file per prompt",
            )
        p.add_argument("--budget", type=int, default=70, choices=gi.SUPPORTED_BUDGETS)
        p.add_argument("--time-format", default="mmss_rel", choices=gi.TIME_FORMATS)
        p.add_argument("--frames-root", type=Path, default=None)
        p.add_argument("--device", default="cuda")
        p.add_argument(
            "--logit-precision",
            choices=("fp32", "bf16"),
            default="fp32",
            help="fp32 (default): answer-token logits and softcap in fp32 (bf16 margins sit on a 0.125 grid); bf16 = the old path",
        )
        p.add_argument(
            "--pose-dir",
            default=None,
            help="S-text arm: A3's pose cache dir (pose_cache_v2); adds one pose line per frame (default off)",
        )
    s = sub.choices["score"]
    s.add_argument("--windows", type=Path, nargs="+", required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument(
        "--t0-grid",
        type=float,
        default=None,
        help="keep looks whose start is a multiple of this (0.5 on a 0.25 s file)",
    )
    s.add_argument("--max-looks", type=int, default=None, help="smoke: only the first N looks of each file")
    s.add_argument("--parity", type=int, default=0, help="re-score N looks at batch size 1; report max |diff|")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--allow-sealed", action="store_true")
    c = sub.choices["check"]
    c.add_argument("--windows", type=Path, default=None, help="use the first look of this file (else synthetic gray)")
    c.add_argument("--frames", type=int, default=4)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    from PIL import Image  # noqa: PLC0415

    if args.cmd == "check":
        if args.windows:
            look = read_windows(args.windows)[0]
            cache = FrameCache(args.frames_root)
            images = [cache.get(p) for p in look["frames"]]
        else:
            look = synthetic_look(args.frames)
            images = [Image.new("RGB", (1280, 720), (90 + 10 * i, 90, 90)) for i in range(args.frames)]
        first = sorted(gi.PROMPTS)[0] if args.prompt == "all" else args.prompt
        scorer = HFScorer(args.model_id, args.revision, args.adapter, first, args.budget, args.time_format,
                          args.frames_root or ".", args.device, args.merge, args.pose_dir, args.logit_precision)  # fmt: skip
        results = {}
        for pid in sorted(gi.PROMPTS) if args.prompt == "all" else [args.prompt]:
            scorer.set_prompt(pid)
            results[pid] = check(scorer, look, images)
        print(json.dumps(results[args.prompt] if args.prompt != "all" else results, indent=1))
        return 0
    if args.frames_root is None:
        raise SystemExit("--frames-root is required for score")
    prompts = expand_prompts(args.prompt, args.arm)
    scorer = HFScorer(args.model_id, args.revision, args.adapter, prompts[0][0], args.budget, args.time_format,
                      args.frames_root, args.device, args.merge, args.pose_dir, args.logit_precision)  # fmt: skip
    for pid, arm in prompts:
        scorer.set_prompt(pid)
        for wp in args.windows:
            rows = read_windows(wp)
            if args.t0_grid:
                rows = [r for r in rows if abs(r["t0"] / args.t0_grid - round(r["t0"] / args.t0_grid)) < 1e-6]
            if args.max_looks is not None:
                rows = rows[: args.max_looks]
            piped = PipelinedScorer(scorer, list(chunks(rows, args.batch_size)))
            info = score_file(piped, wp, args.out_dir, arm, args.batch_size, args.max_looks, args.overwrite,
                              args.allow_sealed, args.t0_grid)  # fmt: skip
            if args.parity:
                probe = random.Random(0).sample(rows, min(args.parity, len(rows)))
                got = {r["id"]: json.loads(line)["margin"] for r, line in zip(
                    rows, (args.out_dir / info["margins"]).read_text(encoding="utf-8").splitlines(), strict=True)}  # fmt: skip
                info["parity_max_abs_diff_bs1"] = round(max(
                    abs(scorer.margins([r])[0][0] - got[r["id"]]) for r in probe), 6)  # fmt: skip
            receipt = {
                "schema": SCHEMA_VERSION, "arm": arm, "model_id": args.model_id, "model_revision": args.revision,
                "adapter": args.adapter, "adapter_sha256": adapter_sha(args.adapter), "merged": bool(args.merge),
                "prompt_id": pid, "prompt_spec_sha256": hashlib.sha256(json.dumps(
                    gi.PROMPTS[pid], sort_keys=True).encode()).hexdigest(),
                "prefill": gi.prefill(pid), "answer_key": gi.answer_key(pid), "budget_soft_tokens": args.budget,
                "time_format": args.time_format, "pose_dir": args.pose_dir, "logit_precision": args.logit_precision,
                "softcap": scorer.softcap,
                "pose_text_sha256": sha256_file(Path(__file__).with_name("pose_text.py")) if args.pose_dir else None,
                "answer_tokens": {k: v for k, v in scorer.ids.items() if k != "prefill_ids"},
                "t0_grid": args.t0_grid, "dtype": "bfloat16", "attn": "sdpa", "batch_size": args.batch_size,
                "padding_side": "left", "versions": versions(), "stats": scorer.stats,
                "scorer_sha256": sha256_file(Path(__file__)), "gemma_input_sha256": sha256_file(Path(gi.__file__)),
                "file": info,
            }  # fmt: skip
            (args.out_dir / (info["margins"] + ".receipt.json")).write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(
                json.dumps({k: info[k] for k in ("margins", "looks", "s_per_look", "answer_on_top_rate")}), flush=True
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
