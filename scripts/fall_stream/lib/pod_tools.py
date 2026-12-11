"""Smoke and training helpers (run with Halo importable: `PYTHONPATH=<repo root> python pod_tools.py <cmd> ...`).

  probe OUT_JSON                       versions; exit 3 unless transformers knows gemma4 (config + model class)
  tmpl-dir SNAPSHOT OUT TMPL           local E2B dir: snapshot files symlinked + a chat_template.jinja (the base repo ships
                                       none); A1's `gemma_input.py budget-dir` then makes the per-budget dirs from it
  sft-rows CODE DATA OUT PROMPT TIMEFMT SUMS WIN...  HF dataset (item_id, messages as JSON text, images) from
                                       gemma_input.training_row() (train == eval by construction); frames checked against
                                       SUMS (a sha256sum file relative to DATA; "-" = the rows' frame_sha256); prints digest
  stride-filter IN OUT STRIDE          dense windows kept every STRIDE s (t0 on the 0.25 s grid at multiples of STRIDE)
  yaml TEMPLATE OUT KEY=VALUE...       Halo SFT yaml from the template with @KEY@ placeholders filled (all must be)
  marker CODE PROMPT OUT               gi.train_marker(PROMPT) as a JSON string (a valid YAML double-quoted scalar) to OUT; since
                                       A1 Update 6 the stock turn opener '<|turn>model\n' (stock Halo's probe refuses more)
  span-check CODE REPO MODEL_DIR DATASET WIN ROOT PROMPT TIMEFMT EOS OUT  what stock Halo trains (CPU, no weights): its
                                       own VLMDataCollator (processor via load_processing_class, model + generation config,
                                       the yaml's eos_token EOS) on the first fall and not-fall rows of DATASET (the sft
                                       rows). Gate: labels == the marker + the scorer's in-context prefill tokens + the
                                       answer + EOS, exactly (11 for p0: Halo's padded-span policy trains the marker and
                                       stops at the terminator, the newline after it untrained); marker once; answer in
                                       span; A1's span_matches_prefill. Count logged
  answer-loss CODE MODEL_DIR WIN ROOT PROMPT TIMEFMT OUT MAX_ROWS RUN_DIR EOS  per-token CE on those trained tokens of up
                                       to MAX_ROWS training rows (fall / not-fall alternated), base model and every
                                       checkpoint in RUN_DIR: answer token apart from the span mean (GPU, eval mode)
  lora-gate LORA_JSON TARGETS          with the Vigil regex: only language-model down_proj modules carry LoRA
  halo-budget REPO MODEL_DIR DATASET OUT  image soft tokens per frame through Halo's own processor load + row render
  train-check RUN_DIR STEPS OUT_JSON   final checkpoint at max_steps, every logged loss/grad_norm finite, s/step
  lora-targets ADAPTER_DIR OUT_JSON    LoRA modules per tower (vision / audio / language) from the saved adapter
  split-windows WIN N OUTDIR           SCORE_PAR: WIN split into <= N contiguous line ranges of
                                       near-equal size (rows kept in file order; the scorer keeps no state across looks, so a
                                       clip may span two shards; by clip capped 4 processes at ~1.75x: one screen clip holds
                                       57% of the looks) at OUTDIR/in<k>/<WIN's name>
  merge-margins WIN T0GRID SHARDDIR ARM OUTDIR  the shards' margins merged in the single-process order (WIN's rows on the
                                       T0GRID, as score_stream filters them). Gate: exactly WIN's look keys, each once, same
                                       count; writes OUTDIR/margins_<ARM>_<cfg>_<split>.jsonl + a receipt naming the shards
  par-check MERGED SINGLE TOL OUT      |margin(merged) - margin(single-process re-score)| <= TOL on the re-scored looks
Env POSE_DIR (S-text arm, default off): A3's pose cache dir, passed to gemma_input.training_row by sft-rows, span-check
and answer-loss, as score_stream's --pose-dir does for scoring.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import io
import json
import math
import os
import re
import sys
from pathlib import Path

from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.vlm_rows import build_vlm_history, build_vlm_row_processor
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import render_vlm_text
from halo.model_loading.tokenizer_setup import load_processing_class

POSE_DIR = os.environ.get("POSE_DIR") or None  # S-text arm; None = off (rows byte-identical to the pose-less builder)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(out: str) -> int:
    vers = {}
    for pkg in (
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "trl",
        "huggingface_hub",
        "safetensors",
        "tokenizers",
        "pillow",
        "numpy",
    ):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    rec = {"python": sys.version.split()[0], "versions": vers}
    try:
        import torch  # noqa: PLC0415

        rec["cuda"] = torch.version.cuda
        rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        rec["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if rec["gpu"] else None
    except Exception as e:  # noqa: BLE001
        rec["torch_error"] = repr(e)
    try:
        from transformers import CONFIG_MAPPING, Gemma4ForConditionalGeneration, Gemma4Processor  # noqa: F401, PLC0415

        rec["gemma4_config"] = "gemma4" in CONFIG_MAPPING
        rec["gemma4"] = rec["gemma4_config"]
    except Exception as e:  # noqa: BLE001
        rec["gemma4"] = False
        rec["gemma4_error"] = repr(e)[:400]
    Path(out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["gemma4"] else 3


def tmpl_dir(snapshot: str, out: str, tmpl: str) -> int:
    snap, dst = Path(snapshot), Path(out)
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    dst.mkdir(parents=True)
    for f in sorted(snap.iterdir()):
        os.symlink(f.resolve(), dst / f.name)
    (dst / "chat_template.jinja").write_bytes(Path(tmpl).read_bytes())
    rec = {"snapshot": str(snap), "template": tmpl, "files_sha256": {p.name: sha(p) for p in sorted(dst.iterdir())}}
    (dst / "TMPL_DIR_RECEIPT.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"tmpl dir {dst}: {len(rec['files_sha256'])} files, template {sha(Path(tmpl))[:8]}")
    return 0


def sft_rows(code: str, data: str, out: str, prompt: str, time_format: str, sums: str, *windows: str) -> int:
    sys.path.insert(0, code)
    import gemma_input as gi  # noqa: PLC0415
    from datasets import Dataset, Sequence  # noqa: PLC0415
    from datasets import Image as HfImage  # noqa: PLC0415

    root, rows = Path(data), []
    known = {}
    if sums != "-":
        for line in Path(sums).read_text().splitlines():
            h, rel = line.split(maxsplit=1)
            known[rel.strip()] = h
    for w in windows:
        for line in Path(w).read_text().splitlines():
            if not line.strip():
                continue
            look = json.loads(line)
            if look["split"] != "train":
                raise SystemExit(f"{look['id']}: split {look['split']} in a training file")
            wants = look["frame_sha256"] if sums == "-" else [known.get(rel) for rel in look["frames"]]
            for rel, want in zip(look["frames"], wants, strict=True):
                if want is None or sha(root / rel) != want:
                    raise SystemExit(f"{look['id']}: {rel} sha256 differs or is not in the sums")
            tr = gi.training_row(look, prompt, root, time_format, pose_dir=POSE_DIR)
            rows.append({"item_id": tr["id"], "messages": json.dumps(tr["messages"]), "images": tr["images"]})
    if Path(out).exists():
        raise SystemExit(f"{out} exists")
    Dataset.from_list(rows).cast_column("images", Sequence(HfImage())).save_to_disk(out)
    h = hashlib.sha256()
    for r in rows:
        rec = {"item_id": r["item_id"], "messages": r["messages"], "images": [sha(Path(p)) for p in r["images"]]}
        h.update((json.dumps(rec, sort_keys=True) + "\n").encode())
    print(f"sft_digest {h.hexdigest()} rows {len(rows)} prompt {prompt} frames {sum(len(r['images']) for r in rows)}")
    return 0


def halo_budget(repo: str, model_dir: str, dataset: str, out: str) -> int:
    """Halo's own processor load (load_processing_class) and row render (build_vlm_history + render_vlm_text) on the
    first F4 and F8 rows; image soft tokens per frame = what Halo trains on at this budget."""
    sys.path.insert(0, repo)
    from datasets import load_from_disk  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    proc = load_processing_class(model_dir)
    ds = load_from_disk(dataset)
    rec = {"model_dir": model_dir, "processor_max_soft_tokens": proc.image_processor.max_soft_tokens, "rows": {}}
    seen = set()
    for r in ds:
        n = len(r["images"])
        if n in seen:
            continue
        seen.add(n)
        history, _ = build_vlm_history(r["messages"], r["images"], model_supports_system_role=True)
        text = render_vlm_text(proc, history)
        imgs = [
            Image.open(io.BytesIO(i["bytes"])) if isinstance(i, dict) and i.get("bytes") else i for i in r["images"]
        ]
        imgs = [i.convert("RGB") for i in imgs]
        enc = proc(text=[text], images=[imgs], return_tensors="pt", add_special_tokens=False)
        k = int((enc["input_ids"][0] == proc.image_token_id).sum())
        rec["rows"][r["item_id"]] = {
            "frames": n,
            "image_tokens": k,
            "per_frame": k / n,
            "seq_len": int(enc["input_ids"].shape[1]),
        }
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0


def stride_filter(src: str, dst: str, stride: str) -> int:
    step = round(float(stride) / 0.25)
    rows = [json.loads(x) for x in Path(src).read_text().splitlines() if x.strip()]
    keep = [r for r in rows if abs(r["t0"] * 4 - round(r["t0"] * 4)) < 1e-6 and round(r["t0"] * 4) % step == 0]
    if any(r["split"] not in ("screen", "dev") for r in keep):
        raise SystemExit("stride-filter takes screen/dev windows only")
    Path(dst).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
    print(f"{Path(src).name}: {len(keep)} of {len(rows)} looks at {stride} s")
    return 0


def make_yaml(template: str, out: str, *kv: str) -> int:
    text = Path(template).read_text()
    for item in kv:
        k, v = item.split("=", 1)
        text = text.replace(f"@{k}@", v)
    if re.search(r"@[A-Z_]+@", text):
        raise SystemExit(f"unfilled placeholders in the yaml: {sorted(set(re.findall(r'@[A-Z_]+@', text)))}")
    Path(out).write_text(text)
    print(f"yaml {out}")
    return 0


def marker(code: str, prompt: str, out: str) -> int:
    sys.path.insert(0, code)
    import gemma_input as gi  # noqa: PLC0415

    Path(out).write_text(json.dumps(gi.train_marker(prompt)) + "\n", encoding="utf-8")
    return 0


def halo_trained(
    proc, gi, look: dict, prompt: str, time_format: str, root: str, answer_id: int, eos: str
) -> list[int]:
    """The tokens stock Halo f46dfdbb trains on one row: its padded-span policy starts the span AT the marker
    (include_marker) and ends it at the terminator inclusive, so: the marker, the scorer's prefill tokens in context
    (rendered prompt + generation opener + prefill, as score_stream.HFScorer.render builds it), the answer, the EOS."""
    tok, marker = proc.tokenizer, gi.train_marker(prompt)
    msgs = json.loads(json.dumps(gi.training_row(look, prompt, root, time_format, pose_dir=POSE_DIR)["prompt"]))
    text = proc.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
    ) + gi.prefill(prompt)
    ids, m = tok.encode(text, add_special_tokens=False), tok.encode(marker, add_special_tokens=False)
    last = max(i for i in range(len(ids) - len(m) + 1) if ids[i : i + len(m)] == m)
    return ids[last:] + [answer_id] + tok.encode(eos, add_special_tokens=False)


def span_check(
    code: str,
    repo: str,
    model_dir: str,
    dataset: str,
    win: str,
    root: str,
    prompt: str,
    time_format: str,
    eos: str,
    out: str,
) -> int:
    sys.path.insert(0, code)
    sys.path.insert(0, repo)
    import gemma_input as gi  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoConfig, GenerationConfig  # noqa: PLC0415

    proc = load_processing_class(model_dir)
    tok = proc.tokenizer
    cfg, gen = AutoConfig.from_pretrained(model_dir), GenerationConfig.from_pretrained(model_dir)
    tok.eos_token = eos  # what configure_run_tokenizer does with the yaml's eos_token (+ the model config's eos id)
    cfg.eos_token_id = tok.eos_token_id
    marker = gi.train_marker(prompt)
    rec = {"marker": marker, "eos_token": eos, "eos_ids": sorted(resolve_eos_token_ids(tok, cfg, gen)), "rows": {}}
    col = VLMDataCollator(
        proc,
        tok,
        8192,
        response_prompt_template=marker,
        train_on_completions_only=True,
        model_config=cfg,
        generation_config=gen,
    )
    ids = gi.answer_token_ids(tok, gi.prefill(prompt))
    looks = {x["id"]: x for x in (json.loads(y) for y in Path(win).read_text().splitlines() if y.strip())}
    prow = build_vlm_row_processor(
        conversation_field="messages", system_prompt=None, model_supports_system_role=True, images_field="images"
    )
    ok = True
    for want in ("fall", "not_fall"):
        r = next(r for r in load_from_disk(dataset) if r["item_id"] in looks and looks[r["item_id"]]["label"] == want)
        look = looks[r["item_id"]]
        ans = ids["true"] if want == "fall" else ids["false"]
        ex = prow({"messages": r["messages"], "images": r["images"]})
        ex["images"] = [
            Image.open(io.BytesIO(x["bytes"]))
            if isinstance(x, dict) and x.get("bytes")
            else Image.open(x["path"])
            if isinstance(x, dict)
            else x
            for x in (ex.get("images") or [])
        ]
        batch = col([ex])
        trained = [
            t
            for t, lab in zip(batch["input_ids"][0].tolist(), batch["labels"][0].tolist(), strict=False)
            if lab != -100
        ]
        exp = halo_trained(proc, gi, look, prompt, time_format, root, ans, eos)
        text = tok.decode(batch["input_ids"][0].tolist())
        span = gi.train_span(tok, text, marker, ans, gi.prefill(prompt))
        span.pop("tail_ids", None)
        span.update(
            {
                "halo_trained_count": len(trained),
                "halo_trained_tokens": tok.convert_ids_to_tokens(trained),
                "expected_tokens": tok.convert_ids_to_tokens(exp),
                "halo_trained_equals_expected": trained == exp,
            }
        )
        rec["rows"][look["id"]] = span
        ok &= (
            trained == exp
            and span.get("occurrences") == 1
            and bool(span.get("answer_in_span"))
            and bool(span.get("span_matches_prefill"))
        )
    rec["halo_trained_count"] = sorted({r["halo_trained_count"] for r in rec["rows"].values()})
    rec["ok"] = ok
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(
        json.dumps(
            {
                "ok": ok,
                "halo_trained_count": rec["halo_trained_count"],
                "eos_ids": rec["eos_ids"],
                "tokens": next(iter(rec["rows"].values()))["halo_trained_tokens"],
            }
        )
    )
    return 0 if ok else 6


def answer_loss(
    code: str,
    model_dir: str,
    win: str,
    root: str,
    prompt: str,
    time_format: str,
    out: str,
    max_rows: str,
    run_dir: str,
    eos: str,
) -> int:
    """Per-token CE on the tokens stock Halo trains (halo_trained: marker + prefill + answer + EOS; the newline closing
    the row is untrained) with the base model and each checkpoint's adapter: the span mean (what Halo's mean loss
    averages, here in eval mode without dropout), the answer token apart, the constant marker + prefill tokens, the EOS.
    Rows: fall / not-fall alternated, up to MAX_ROWS."""
    sys.path.insert(0, code)
    import gemma_input as gi  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    proc = AutoProcessor.from_pretrained(model_dir)
    tok = proc.tokenizer
    ids = gi.answer_token_ids(tok, gi.prefill(prompt))
    looks = [json.loads(x) for x in Path(win).read_text().splitlines() if x.strip()]
    falls = [x for x in looks if x["label"] == "fall"]
    nots = [x for x in looks if x["label"] != "fall"]
    rows = [x for pair in zip(falls, nots, strict=False) for x in pair][: int(max_rows)]
    cfg = AutoConfig.from_pretrained(model_dir)
    attn = "sdpa"  # E2B's audio tower takes eager alone: the same per-tower labels as the scorer and Halo f9a4e63d
    if getattr(cfg, "audio_config", None) is not None:
        attn = {
            "": "sdpa",
            **{
                n: None if n == "audio_config" else "sdpa"
                for n in cfg.sub_configs
                if getattr(cfg, n, None) is not None
            },
        }
    model = (
        AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation=attn)
        .to("cuda")
        .eval()
    )
    ckpts = sorted(Path(run_dir).glob("checkpoint-*"), key=lambda q: int(q.name.split("-")[1]))
    if ckpts:
        model = PeftModel.from_pretrained(model, str(ckpts[0]), adapter_name=ckpts[0].name)
        for c in ckpts[1:]:
            model.load_adapter(str(c), adapter_name=c.name)
        model.eval()
    n_end = len(tok.encode(eos, add_special_tokens=False))
    tail_nl = tok.encode("\n", add_special_tokens=False)
    enc_rows = []
    for look in rows:
        ans = ids["true"] if look["label"] == "fall" else ids["false"]
        tr = gi.training_row(look, prompt, root, time_format, pose_dir=POSE_DIR)
        text = proc.apply_chat_template(json.loads(json.dumps(tr["messages"])), tokenize=False, enable_thinking=False)
        exp = halo_trained(proc, gi, look, prompt, time_format, root, ans, eos)
        imgs = []
        for f in tr["images"]:
            with Image.open(f) as im:
                imgs.append(im.convert("RGB"))
        enc = proc(text=[text], images=[imgs], return_tensors="pt", add_special_tokens=False)
        got = enc["input_ids"][0, -len(exp) - len(tail_nl) :].tolist()
        if got != exp + tail_nl:
            raise SystemExit(
                f"row {look['id']}: processed tail {got} != Halo's trained tokens + newline {exp + tail_nl}"
            )
        enc_rows.append((enc, len(exp), len(exp) - 1 - n_end))  # the answer sits right before the EOS

    def measure() -> dict:
        tot = {"span": [], "answer": [], "prefix": [], "end": []}
        with torch.inference_mode():
            for enc, n, a in enc_rows:
                x = {
                    k: (v.to("cuda").to(torch.bfloat16) if v.is_floating_point() else v.to("cuda"))
                    for k, v in enc.items()
                    if hasattr(v, "to")
                }
                k = len(tail_nl)  # trained tokens sit at [L-k-n, L-k); token p is predicted by the logits at p-1
                try:
                    logits = model(**x, logits_to_keep=n + k + 1).logits[0, :n].float()
                except TypeError:
                    logits = model(**x).logits[0, -n - k - 1 : -k - 1].float()
                ce = torch.nn.functional.cross_entropy(
                    logits, x["input_ids"][0, -n - k : -k], reduction="none"
                ).tolist()
                tot["span"] += ce
                tot["answer"].append(ce[a])
                tot["prefix"] += ce[:a]
                tot["end"] += ce[a + 1 :]
        return {f"{k}_ce": round(sum(v) / len(v), 5) for k, v in tot.items()}

    rec = {"rows": len(enc_rows), "span_len": sorted({n for _, n, _ in enc_rows}), "prompt": prompt, "results": {}}
    if ckpts:
        with model.disable_adapter():
            rec["results"]["base"] = measure()
    else:
        rec["results"]["base"] = measure()
    for c in ckpts:
        model.set_adapter(c.name)
        st = json.loads((c / "trainer_state.json").read_text())
        logged = [e["loss"] for e in st["log_history"] if "loss" in e]
        rec["results"][c.name] = {
            **measure(),
            "step": st["global_step"],
            "halo_logged_loss_last": logged[-1] if logged else None,
        }
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    for k, v in rec["results"].items():
        print(f"answer-loss {k}: " + " ".join(f"{a}={b}" for a, b in v.items()))
    return 0


def lora_gate(lora_json: str, targets: str) -> int:
    rec = json.loads(Path(lora_json).read_text())
    if targets == "all-linear":
        print("lora gate: all-linear (no down_proj-only rule)")
        return 0
    ok = rec["leaf_names"] == ["down_proj"] and set(rec["per_tower"]) == {"language"}
    print(
        f"lora gate: {rec['lora_modules']} modules {rec['per_tower']} leaves {rec['leaf_names']} -> {'OK' if ok else 'FAIL'}"
    )
    return 0 if ok else 7


def train_check(run_dir: str, steps: str, out: str) -> int:
    ckpts = sorted(Path(run_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not ckpts:
        raise SystemExit("no checkpoint")
    ck = ckpts[-1]
    st = json.loads((ck / "trainer_state.json").read_text())
    logs = st["log_history"]
    losses = [e["loss"] for e in logs if "loss" in e]
    gnorms = [e["grad_norm"] for e in logs if "grad_norm" in e]
    end = next((e for e in logs if "train_runtime" in e), {})
    rec = {
        "checkpoint": str(ck),
        "global_step": st["global_step"],
        "max_steps": st["max_steps"],
        "losses": losses,
        "grad_norms": gnorms,
        "train_runtime_s": end.get("train_runtime"),
        "s_per_step_incl_first": (end["train_runtime"] / st["global_step"]) if end.get("train_runtime") else None,
        "adapter_sha256": sha(ck / "adapter_model.safetensors"),
        "adapter_config_sha256": sha(ck / "adapter_config.json"),
    }
    ok = (
        st["global_step"] == st["max_steps"]
        and (steps == "auto" or st["global_step"] == int(steps))
        and len(losses) >= 1
        and all(math.isfinite(x) for x in losses + gnorms)
    )
    rec["ok"] = ok
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("global_step", "losses", "s_per_step_incl_first", "ok")}))
    return 0 if ok else 4


def lora_targets(adapter: str, out: str) -> int:
    from safetensors import safe_open  # noqa: PLC0415

    keys = list(safe_open(str(Path(adapter) / "adapter_model.safetensors"), "pt").keys())
    mods = sorted({k.split(".lora_")[0] for k in keys if ".lora_A" in k})
    towers: dict[str, int] = {}
    for m in mods:
        t = "vision" if "vision" in m else "audio" if "audio" in m else "language" if "language" in m else "other"
        towers[t] = towers.get(t, 0) + 1
    leaf = sorted({m.rsplit(".", 1)[-1] for m in mods})
    rec = {"lora_modules": len(mods), "per_tower": towers, "leaf_names": leaf, "first": mods[:5]}
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("lora_modules", "per_tower", "leaf_names")}))
    return 0


def _grid_rows(win: str, t0_grid: str) -> list[dict]:
    rows = [json.loads(x) for x in Path(win).read_text().splitlines() if x.strip()]
    g = float(t0_grid) if t0_grid not in ("", "0", "none") else None
    return [r for r in rows if abs(r["t0"] / g - round(r["t0"] / g)) < 1e-6] if g else rows


def split_windows(win: str, n: str, outdir: str) -> int:
    lines = [x for x in Path(win).read_text().splitlines() if x.strip()]
    k = max(1, min(int(n), len(lines)))
    bounds = [round(q * len(lines) / k) for q in range(k + 1)]
    sizes = []
    for j in range(k):
        d = Path(outdir) / f"in{j}"
        d.mkdir(parents=True, exist_ok=False)
        part = lines[bounds[j] : bounds[j + 1]]
        (d / Path(win).name).write_text("".join(x + "\n" for x in part))
        sizes.append(len(part))
    print(json.dumps({"shards": k, "looks": sizes, "split": "contiguous line ranges"}))
    return 0


def merge_margins(win: str, t0_grid: str, sharddir: str, arm: str, outdir: str) -> int:
    want = [r["id"] for r in _grid_rows(win, t0_grid)]
    shards = sorted(Path(sharddir).glob("out*"), key=lambda q: int(q.name[3:]))
    got: dict[str, str] = {}
    dup, infos = [], []
    name, n_lines = None, 0
    for sd in shards:
        ms = sorted(sd.glob("margins_*.jsonl"))
        if len(ms) != 1:
            raise SystemExit(f"{sd}: {len(ms)} margins files")
        name = ms[0].name
        for line in ms[0].read_text().splitlines():
            if line.strip():
                n_lines += 1
                lid = json.loads(line)["id"]
                if lid in got:
                    dup.append(lid)
                got[lid] = line
        infos.append(json.loads(Path(str(ms[0]) + ".receipt.json").read_text()))
    ok = not dup and set(got) == set(want) and n_lines == len(want) == len(got)
    gate = {
        "ok": ok,
        "looks_windows": len(want),
        "looks_merged": n_lines,
        "duplicates": len(dup),
        "missing": len(set(want) - set(got)),
        "extra": len(set(got) - set(want)),
        "shards": len(shards),
    }
    if not ok:
        print(json.dumps(gate))
        return 7
    out = Path(outdir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("".join(got[i] + "\n" for i in want))
    rec = dict(infos[0])
    files = [r["file"] for r in infos]
    wall = max(f["wall_seconds"] for f in files)
    n_top = sum(json.loads(got[i])["top_is_answer"] for i in want)
    rec["file"] = {
        "windows": Path(win).name,
        "windows_sha256": sha(Path(win)),
        "split": files[0]["split"],
        "looks": len(want),
        "margins": name,
        "margins_sha256": sha(out),
        "answer_on_top_rate": round(n_top / max(1, len(want)), 6),
        "wall_seconds": wall,
        "s_per_look": round(wall / max(1, len(want)), 4),
    }
    rec["score_par"] = {"shards": files, "gate": gate}
    if isinstance(rec.get("stats"), dict) and all(isinstance(r.get("stats"), dict) for r in infos):
        rec["stats"] = {
            k: (max(r["stats"].get(k, v) for r in infos) if isinstance(v, (int, float)) and k.endswith("_max") else v)
            for k, v in rec["stats"].items()
        }
    Path(str(out) + ".receipt.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "margins": name,
                "looks": len(want),
                "s_per_look": rec["file"]["s_per_look"],
                "answer_on_top_rate": rec["file"]["answer_on_top_rate"],
                "score_par": len(shards),
            }
        )
    )
    return 0


def par_check(merged: str, single: str, tol: str, out: str) -> int:
    m = {json.loads(x)["id"]: json.loads(x)["margin"] for x in Path(merged).read_text().splitlines() if x.strip()}
    s = {json.loads(x)["id"]: json.loads(x)["margin"] for x in Path(single).read_text().splitlines() if x.strip()}
    diffs = {i: abs(m[i] - v) for i, v in s.items() if i in m}
    rec = {
        "looks": len(s),
        "matched": len(diffs),
        "max_abs_diff": round(max(diffs.values(), default=float("inf")), 6),
        "tol": float(tol),
    }
    rec["ok"] = bool(s) and len(diffs) == len(s) and rec["max_abs_diff"] <= float(tol)
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0 if rec["ok"] else 8


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    fn = {
        "probe": probe,
        "tmpl-dir": tmpl_dir,
        "sft-rows": sft_rows,
        "halo-budget": halo_budget,
        "train-check": train_check,
        "lora-targets": lora_targets,
        "stride-filter": stride_filter,
        "yaml": make_yaml,
        "marker": marker,
        "span-check": span_check,
        "lora-gate": lora_gate,
        "answer-loss": answer_loss,
        "split-windows": split_windows,
        "merge-margins": merge_margins,
        "par-check": par_check,
    }[cmd]
    sys.exit(fn(*rest))
