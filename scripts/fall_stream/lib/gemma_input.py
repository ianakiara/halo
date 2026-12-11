"""Gemma 4 stream input: one look = its frames as ordered images with their times in the text.

One function builds the chat messages for a look. The scorer (score_stream.py) renders them for the model and Halo
training rows are the SAME messages plus the assistant answer, so train == eval by construction. Stdlib only.

Why this layout (transformers 5.27.0, google/gemma-4-E2B processor source, kept under code/_ref/):
  * Native video input expands one <|video|> placeholder into, per frame,
        "<mm:ss> <boi><|video|> x n_soft_tokens <eoi>"  joined by " "
    (models/gemma4/processing_gemma4.py:203-220; mm:ss = floor(seconds), so a 0.5 s hop repeats labels).
  * An image part expands to "<boi><|image|> x n <eoi>" (processing_gemma4.py:199-201). Same vision tower, same
    boi/eoi, same soft-token count per frame (get_image_features / get_video_features, modeling_gemma4.py:2245 / 2551).
  So an image list with a time label before each image (label + " " + image, frames joined by " ") reproduces the
  native video text; only the placeholder id (<|image|> for <|video|>) differs. Halo cannot feed raw video
  (halo/data/conversation.py:15-17) but fills {"type":"image"} placeholders by order from an images column
  (halo/data/pipeline/vlm_rows.py:60-73).
  * Token budget per frame = image processor max_soft_tokens in {70,140,280,560,1120}
    (image_processing_gemma4.py:29,147; native video default 70, video_processing_gemma4.py:168). Halo's
    min_pixels/max_pixels refuse Gemma4's processor (halo/data/vlm_render.py:113-124), so training sets the budget
    through the model dir's processor_config.json: `python3 gemma_input.py budget-dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

SUPPORTED_BUDGETS = (70, 140, 280, 560, 1120)
PATCH_SIZE = 16
POOLING_KERNEL = 3
DEFAULT_KEY = "fall_happened"

P0_TEXT = (
    "You are checking a home-safety camera clip. Answer with JSON only, no other text:\n"
    '{"fall_happened": true or false, "person_on_floor_at_end": true or false, "what_happened": "<at most 12 words>"}\n'
    "fall_happened is true only if the person loses balance and falls during the clip. "
    "Lying down or sitting down on purpose is not a fall."
)

# Prompt variants as data. `lead` precedes the frames, `question` follows them, `system` (optional) is a system turn,
# `key` is the JSON key the answer is read from (prefill = {"<key>":, the margin is read on the next token).
# {W} / {window_s} are filled from the look (t1 - t0). The answer key follows the prompt id: one source of truth for
# the scoring prefill and the training answer. p0 is Vigil's P0 verbatim (3-key schema): fine for bare scoring; the
# training target is the 1-key answer. acc1/acc2: exact wording of D/FRAMING.md (home accidents). Labels: every
# windows label "fall" is an accident (the data covers falls only), "not_fall" is not.
PROMPTS: dict[str, dict[str, str | None]] = {
    "p0": {"key": DEFAULT_KEY, "system": None, "lead": "", "question": P0_TEXT},
    "p1": {
        "key": DEFAULT_KEY,
        "system": None,
        "lead": "Live home-safety camera, the last {window_s} seconds, frames in time order with their times:\n",
        "question": (
            '\nAnswer with JSON only, no other text:\n{"fall_happened": true or false}\n'
            "fall_happened is true only if the person loses balance and falls during these seconds. "
            "Lying down or sitting down on purpose is not a fall."
        ),
    },
    "p2": {
        "key": DEFAULT_KEY,
        "system": None,
        "lead": "",
        "question": '\nIs the person falling in this video? Answer with JSON only: {"fall_happened": true or false}',
    },
    "p3": {
        "key": DEFAULT_KEY,
        "system": (
            "You are a home-safety camera monitor. You see the last {window_s} seconds of a live camera as frames "
            "in time order with their times. Reply with JSON only: "
            '{"fall_happened": true or false}. fall_happened is true only if the person loses balance and falls '
            "during these seconds. Lying down or sitting down on purpose is not a fall."
        ),
        "lead": "",
        "question": "\nDid a fall happen?",
    },
    "acc1": {
        "key": "accident_happened",
        "system": None,
        "lead": "",
        "question": (
            "You are watching a home safety camera. The images are a {W}-second clip, in time order. "
            "Did a home accident happen in this clip: someone falling, slipping, tripping or collapsing to the floor, "
            "in a way that could hurt them? Sitting or lying down on purpose, bending, kneeling or exercising are not "
            "accidents. Answer in JSON."
        ),
    },
    "acc2": {
        "key": "accident_happened",
        "system": None,
        "lead": "",
        "question": (
            "Home safety camera, {W}-second clip, images in time order. "
            "Did someone just have an accident here (a fall, slip, trip or collapse) that may need help? "
            "Not accidents: sitting or lying down on purpose, bending, kneeling, exercise. Answer in JSON."
        ),
    },
    # owner 2026-12-10 "if more do good": two more English variants, same prefill and {W} fill.
    "acc3": {
        "key": "accident_happened",
        "system": None,
        "lead": "",
        "question": (
            "Home safety camera, {W}-second clip, images in time order. "
            "Has someone gone down to the floor unexpectedly (fallen, slipped, tripped or collapsed)? "
            "Sitting or lying down on purpose, bending, kneeling and exercise do not count. Answer in JSON."
        ),
    },
    "acc4": {
        "key": "accident_happened",
        "system": None,
        "lead": "",
        "question": (
            "You are watching a home safety camera. The camera watches an older adult who lives alone. "
            "The images are a {W}-second clip, in time order. "
            "Did a home accident happen in this clip: someone falling, slipping, tripping or collapsing to the floor, "
            "in a way that could hurt them? Sitting or lying down on purpose, bending, kneeling or exercising are not "
            "accidents. Answer in JSON."
        ),
    },
}
# Stage 2 (owner yes to the two-stage alert, LEDGER 8): "is someone down and not getting up", answered on the same
# look, trained in the SAME adapter as stage 1 (multi-task rows). Wording from D/FRAMING.md. Its label is the window's
# `down_now` (A4), not fall/not_fall.
PROMPTS["floor1"] = {
    "key": "still_down",
    "stage": "2",
    "system": None,
    "lead": "",
    "question": "Home safety camera, {W}-second clip, images in time order. Is someone on the floor and not getting up?",
}
STAGE1_PROMPTS = {k: v for k, v in PROMPTS.items() if v.get("stage") != "2"}
STAGE2_PROMPTS = {k: v for k, v in PROMPTS.items() if v.get("stage") == "2"}
STAGE_LABELS = {1: ("fall", "not_fall"), 2: ("down", "not_down")}

# The stage-1 prompts of the bare pre-screen (SWEEP.md R0); p2/p3 stay defined but are not screened.
PRESCREEN = ("p0", "p1", "acc1", "acc2", "acc3", "acc4")
TIME_FORMATS = ("mmss_rel", "sec_rel", "none")


def _fmt_window(look: dict[str, Any]) -> str:
    return f"{float(look['t1']) - float(look['t0']):g}"


def _fill(text: str, window_s: str) -> str:
    return text.replace("{window_s}", window_s).replace("{W}", window_s)


def frame_label(t: float, t_ref: float, time_format: str) -> str:
    """Time label of one frame. mmss_rel = Gemma's native label (processing_gemma4.py:216) on the look cut as its own clip,
    i.e. relative to the look start. sec_rel keeps the sub-second part. Absolute clip time is not offered: the model
    could learn where in a clip falls happen."""
    rel = max(0.0, float(t) - float(t_ref))
    if time_format == "mmss_rel":
        return f"{int(rel // 60):02d}:{int(rel % 60):02d}"
    if time_format == "sec_rel":
        return f"{rel:.2f}s"
    if time_format == "none":
        return ""
    raise ValueError(f"time_format must be one of {TIME_FORMATS}, got {time_format!r}")


def build_messages(
    look: dict[str, Any],
    prompt_id: str = "p0",
    images: list[Any] | None = None,
    time_format: str = "mmss_rel",
    assistant: str | None = None,
    pose_lines: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Chat messages for one look (a windows_*.jsonl row: needs t0, t1, frame_times).
    pose_lines (default None = off, output byte-identical): the S-text arm, one English pose line per frame (pose_text.py),
    placed right after that frame's image; the question and the answer contract do not change.

    images: PIL images / paths to put in the image parts, or None for source-less {"type":"image"} placeholders (the
    Halo images-column form). assistant: the answer for a training row, None for scoring."""
    if prompt_id not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt_id!r}; have {sorted(PROMPTS)}")
    spec = PROMPTS[prompt_id]
    times = [float(t) for t in look["frame_times"]]
    if not times:
        raise ValueError("a look needs at least one frame")
    if images is not None and len(images) != len(times):
        raise ValueError(f"{len(images)} images for {len(times)} frame times")
    if pose_lines is not None and len(pose_lines) != len(times):
        raise ValueError(f"{len(pose_lines)} pose lines for {len(times)} frame times")
    window_s = _fmt_window(look)
    parts: list[dict[str, Any]] = []
    lead = _fill(spec["lead"] or "", window_s)
    for i, t in enumerate(times):
        label = frame_label(t, float(look["t0"]), time_format)
        text = ("" if i == 0 else " ") + (label + " " if label else "")
        if i == 0 and lead:
            text = lead + text
        if text:
            parts.append({"type": "text", "text": text})
        part: dict[str, Any] = {"type": "image"}
        if images is not None:
            part["image"] = images[i]
        parts.append(part)
        if pose_lines is not None:
            # the last line ends with a newline so the unchanged question starts on its own line
            parts.append({"type": "text", "text": " " + pose_lines[i] + ("\n" if i == len(times) - 1 else "")})
    parts.append({"type": "text", "text": _fill(spec["question"] or "", window_s)})
    messages: list[dict[str, Any]] = []
    if spec["system"]:
        messages.append({"role": "system", "content": _fill(spec["system"], window_s)})
    messages.append({"role": "user", "content": parts})
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def answer_key(prompt_id: str = "p0") -> str:
    """The JSON key the prompt asks for (the single source for the scoring prefill and the training answer)."""
    if prompt_id not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt_id!r}; have {sorted(PROMPTS)}")
    return str(PROMPTS[prompt_id]["key"])


def prefill(prompt_id: str = "p0") -> str:
    """Text appended after the generation prompt; the margin is read for the next token."""
    return '{"' + answer_key(prompt_id) + '":'


def stage(prompt_id: str) -> int:
    return 2 if PROMPTS[prompt_id].get("stage") == "2" else 1


def look_label(look: dict[str, Any], prompt_id: str) -> str | None:
    """The look's label for this prompt's question: fall/not_fall (stage 1) or down/not_down from `down_now` (stage 2;
    None when A4's label is unknown)."""
    answer_key(prompt_id)
    if stage(prompt_id) == 1:
        return look["label"]
    d = look.get("down_now")
    return None if d is None else ("down" if d else "not_down")


TURN_MARKER = "<|turn>model\n"  # the Gemma 4 model-turn opener the chat template renders (A2's smoke yaml)
COMPLETION_STYLES = ("answer", "json")


def completion(label: str, prompt_id: str = "p0", style: str = "answer") -> str:
    """The assistant message of a training row: the prompt's prefill + the answer word. style "answer" (Vigil's recipe: the
    loss is on the answer) ends right after the word; "json" closes the brace. Halo trains everything after
    train_marker() (the stock turn opener): the prefill, the answer word and the turn end."""
    allowed = STAGE_LABELS[stage(prompt_id)] if prompt_id in PROMPTS else STAGE_LABELS[1]
    if label not in allowed:
        raise ValueError(f"label must be one of {allowed} for prompt {prompt_id!r}, got {label!r}")
    if style not in COMPLETION_STYLES:
        raise ValueError(f"style must be one of {COMPLETION_STYLES}")
    return prefill(prompt_id) + (" true" if label == allowed[0] else " false") + ("}" if style == "json" else "")


def train_marker(prompt_ids: str | tuple[str, ...] | list[str] | None = None) -> str:
    """Halo `assistant_message_template`: always the stock model-turn opener. Stock Halo's VLM collator refuses any marker
    that is not in its fixed probe conversation (halo/data/turn_markers.py:104), so a marker that carries the prefill
    (`<|turn>model\n{"fall_happened":`) is rejected. The trained span is therefore the JSON prefix + the answer word + the
    turn end (about 9 tokens): a deviation from Vigil's single answer-token CE; the constant prefix tokens' loss collapses in a
    few steps and AdamW normalises the update, so the answer token still sets the step (D/LEARNINGS.md row 6). The argument is
    kept for callers; every prompt (stage 1, floor1, a two-question adapter) uses the same marker."""
    return TURN_MARKER


def train_span(
    tokenizer: Any, train_text: str, marker: str, answer_id: int, prefill_text: str | None = None
) -> dict[str, Any]:
    """What Halo's completion mask trains: the tokens after the last occurrence of the marker in the rendered training text.
    Reports marker_found, span_len, answer_in_span (the answer token is trained) and span_matches_prefill (the span starts with
    the scorer's prefill tokens and the answer token follows them: train == eval on the tokens the margin is read after)."""
    ids = list(tokenizer.encode(train_text, add_special_tokens=False))
    m = list(tokenizer.encode(marker, add_special_tokens=False))
    hits = [i for i in range(len(ids) - len(m) + 1) if ids[i : i + len(m)] == m] if m else []
    if not hits:
        return {"marker_found": False, "occurrences": 0, "span_len": 0, "tail_ids": [], "answer_in_span": False,
                "span_matches_prefill": False}  # fmt: skip
    tail = ids[hits[-1] + len(m) :]
    pre = list(tokenizer.encode(prefill_text, add_special_tokens=False)) if prefill_text else []
    return {"marker_found": True, "occurrences": len(hits), "span_len": len(tail), "tail_ids": tail,
            "answer_in_span": answer_id in tail,
            "span_matches_prefill": bool(pre) and tail[: len(pre)] == pre and len(tail) > len(pre) and tail[len(pre)] == answer_id}  # fmt: skip


def prompt_contract(prompt_id: str, label: str | None = None) -> dict[str, str]:
    """Key, scoring prefill and training answer of a prompt; the answer always starts with the prefill."""
    label = label or STAGE_LABELS[stage(prompt_id)][0]
    out = {
        "answer_key": answer_key(prompt_id),
        "prefill": prefill(prompt_id),
        "completion": completion(label, prompt_id),
    }
    if not out["completion"].startswith(out["prefill"]):
        raise AssertionError("training answer does not start with the scoring prefill")
    return out


def training_row(
    look: dict[str, Any],
    prompt_id: str,
    frames_root: str | Path,
    time_format: str = "mmss_rel",
    style: str = "answer",
    pose_dir: str | Path | None = None,
) -> dict[str, Any]:
    """A Halo VLM training row: conversation with image placeholders (paired by order) + the images column.
    pose_dir (default None = off, byte-identical): the S-text arm; A3's pose cache dir, one pose line per frame."""
    pose_lines = pose_lines_from_dir(look, pose_dir)
    label = look_label(look, prompt_id)
    if label is None:
        raise ValueError(f"look {look.get('id')} has no label for prompt {prompt_id!r}")
    root = Path(frames_root)
    answer = completion(label, prompt_id, style)
    return {
        "id": look["id"] if stage(prompt_id) == 1 else f"{look['id']}#s2",
        "prompt_id": prompt_id,
        "prompt": build_messages(look, prompt_id, None, time_format, pose_lines=pose_lines),
        "completion": [{"role": "assistant", "content": answer}],
        "messages": build_messages(look, prompt_id, None, time_format, assistant=answer, pose_lines=pose_lines),
        "images": [str(root / p) for p in look["frames"]],
    }


def multitask_rows(
    look: dict[str, Any],
    stage1_prompt: str,
    frames_root: str | Path,
    time_format: str = "mmss_rel",
    stage2_prompt: str = "floor1",
    style: str = "answer",
    pose_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """One adapter, two questions: the stage-1 row of a look and, where its down_now label is known, a stage-2 row on
    the same frames (same time format and budget as stage 1)."""
    if stage(stage1_prompt) != 1 or stage(stage2_prompt) != 2:
        raise ValueError("multitask_rows takes a stage-1 prompt and a stage-2 prompt")
    rows = [training_row(look, stage1_prompt, frames_root, time_format, style, pose_dir)]
    if look.get("down_now") is not None:
        rows.append(training_row(look, stage2_prompt, frames_root, time_format, style, pose_dir))
    return rows


def pose_lines_from_dir(look: dict[str, Any], pose_dir: str | Path | None) -> list[str] | None:
    """Pose lines of a windows row from A3's pose cache (pose_cache_v2), or None when pose_dir is None (S-text off)."""
    if pose_dir is None:
        return None
    import pose_text  # noqa: PLC0415

    return pose_text.look_pose_lines(look, pose_text.load_pose(str(pose_dir), look["clip_id"]))


def native_video_reference_text(rel_times: list[float], soft_tokens: int, boi: str, eoi: str, token: str) -> str:
    """The text Gemma4Processor.replace_video_token writes for a video (processing_gemma4.py:216-219), with the frame
    placeholder `token` (the processor uses <|video|>; an image list uses <|image|>)."""
    stamps = [f"{int(s // 60):02d}:{int(s % 60):02d}" for s in rel_times]
    return " ".join(f"{t} {boi}{token * soft_tokens}{eoi}" for t in stamps)


def expected_soft_tokens(height: int, width: int, budget: int) -> int:
    """Soft tokens per frame the Gemma 4 processor makes for an image of this size at this budget
    (get_aspect_ratio_preserving_size, processing_gemma4.py:32-83, then patches // pooling^2)."""
    if budget not in SUPPORTED_BUDGETS:
        raise ValueError(f"budget must be one of {SUPPORTED_BUDGETS}")
    max_patches = budget * POOLING_KERNEL**2
    target_px = max_patches * PATCH_SIZE**2
    factor = math.sqrt(target_px / (height * width))
    side = POOLING_KERNEL * PATCH_SIZE
    th = int(math.floor(factor * height / side)) * side
    tw = int(math.floor(factor * width / side)) * side
    if th == 0 or tw == 0:
        raise ValueError("image too thin for the budget")
    return (th // PATCH_SIZE) * (tw // PATCH_SIZE) // POOLING_KERNEL**2


def answer_token_ids(tokenizer: Any, prefill_text: str) -> dict[str, Any]:
    """Token ids of " true" / " false" as they follow the prefill. Encodes prefill+word and keeps what follows the
    prefill, so the id is the one the model really sees next. `single_token` False means the word is several tokens:
    the margin then uses each word's FIRST token (reported, not hidden). Raises if the prefill is not a token prefix
    or the first tokens collide."""
    base = list(tokenizer.encode(prefill_text, add_special_tokens=False))
    out: dict[str, Any] = {"prefill_ids": base}
    for word in ("true", "false"):
        full = list(tokenizer.encode(prefill_text + " " + word, add_special_tokens=False))
        if full[: len(base)] != base:
            raise ValueError(f"prefill is not a token prefix of prefill + ' {word}': {base} vs {full}")
        tail = full[len(base) :]
        if not tail:
            raise ValueError(f"' {word}' adds no token after the prefill")
        out[word] = tail[0]
        out[word + "_tail"] = tail
    if out["true"] == out["false"]:
        raise ValueError("first tokens of ' true' and ' false' are the same")
    out["single_token"] = len(out["true_tail"]) == 1 and len(out["false_tail"]) == 1
    return out


def make_budget_dir(src: Path, dst: Path, budget: int) -> dict[str, Any]:
    """A model dir whose processor_config.json says max_soft_tokens=budget: weights symlinked, small files copied. Halo
    training reads the budget from there. Sets every `max_soft_tokens` found, and image_processor's if none."""
    if budget not in SUPPORTED_BUDGETS:
        raise ValueError(f"budget must be one of {SUPPORTED_BUDGETS}")
    if dst.exists():
        raise FileExistsError(f"{dst} exists: budget dirs are built into a new directory")
    dst.mkdir(parents=True)
    for f in sorted(src.iterdir()):
        if f.name == "processor_config.json":
            continue
        if f.suffix in (".safetensors", ".bin", ".pt") or f.stat().st_size > 50_000_000:
            os.symlink(f.resolve(), dst / f.name)
        elif f.is_file():
            shutil.copy2(f, dst / f.name)
    cfg = json.loads((src / "processor_config.json").read_text(encoding="utf-8"))
    changed: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if k == "max_soft_tokens":
                    changed.append(f"{path}.{k}: {v} -> {budget}")
                    node[k] = budget
                else:
                    walk(v, f"{path}.{k}")

    walk(cfg, "")
    if not any("image" in c for c in changed):
        cfg.setdefault("image_processor", {})["max_soft_tokens"] = budget
        changed.append(f".image_processor.max_soft_tokens: (default) -> {budget}")
    (dst / "processor_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {"dst": str(dst), "budget": budget, "changed": changed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("budget-dir", help="copy a model dir with a new vision token budget in processor_config.json")
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--dst", type=Path, required=True)
    b.add_argument("--budget", type=int, required=True, choices=SUPPORTED_BUDGETS)
    s = sub.add_parser("show", help="print the messages of the first look of a windows file")
    s.add_argument("--windows", type=Path, required=True)
    s.add_argument("--prompt", default="p0", choices=sorted(PROMPTS))
    s.add_argument("--time-format", default="mmss_rel", choices=TIME_FORMATS)
    s.add_argument("--pose-dir", type=Path, default=None, help="S-text arm: A3's pose cache dir (default off)")
    args = ap.parse_args()
    if args.cmd == "budget-dir":
        print(json.dumps(make_budget_dir(args.src, args.dst, args.budget), indent=1))
    else:
        look = json.loads(args.windows.read_text(encoding="utf-8").splitlines()[0])
        print(
            json.dumps(
                build_messages(
                    look, args.prompt, None, args.time_format, pose_lines=pose_lines_from_dir(look, args.pose_dir)
                ),
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
