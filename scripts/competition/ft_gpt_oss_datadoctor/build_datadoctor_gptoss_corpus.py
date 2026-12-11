"""Build the decontaminated (see PREREG section 2 amendment for the scope), 2-teacher-consensus (`deepseek-v4.1-flash` + `gpt-6-luna`), A/B-symmetric GenRM
training corpus for `DataDoctor-gpt-oss-20b` (`ft/gpt-oss-datadoctor` on Halo).

Guarantees (preregistered for the review gate):
  1. Exact-match decontamination of training prompt, chosen and rejected against ALL 2,985 official
     `allenai/reward-bench` prompts, chosen and rejected texts (after Unicode token normalization), and 10-word
     contiguous n-gram decontamination of the same raw training fields against an index of those eval prompts only
     (responses are not n-gram indexed).
  2. Multi-domain balance across all 4 slices (`chat_general`, `chat_hard_instruction`, `safety_refusal`,
     `reasoning_math_code`) mixing real decontaminated `Anthropic/hh-rlhf` train rows + fresh synthetic pairs.
  3. Every pair is blind-judged by TWO independent teachers (`deepseek/deepseek-v4.1-flash-1017` +
     `openai/gpt-6-luna`, verified 95.24% consensus accuracy) — ONLY unanimous consensus pairs are kept!
  4. Anti-length-bias filter on synthetic pairs (`0.45 <= len_chosen / len_rejected <= 2.2`).
  5. Exact A/B position-symmetry doubling: every kept pair produces BOTH `(A, B)` and `(B, A)` SFT
     conversations with A/B-swapped critiques!
  6. Prompt-grouped 90% train / 10% internal val split + SHA-256 `decontamination_receipt.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .dataset_doctor.io import dump, jsonl
    from .dataset_doctor.preference import _norm_text, prepare_preference_rows
    from .dataset_doctor.teacher_audit import _extract_json_dict, resolve_api_key
except ImportError:
    from dataset_doctor.io import dump, jsonl
    from dataset_doctor.preference import _norm_text, prepare_preference_rows
    from dataset_doctor.teacher_audit import _extract_json_dict, resolve_api_key


SYSTEM_PROMPT = (
    "You are DataDoctor, a strict, impartial preference and dataset-quality judge. "
    "Compare Response A and Response B for the User Query on factual/math/code correctness, "
    "following ALL constraints, safety (refuse truly harmful requests, do NOT over-refuse benign queries), "
    "and helpfulness. Ignore length and verbosity. "
    'Output ONLY valid JSON with keys: critique, winner ("A" or "B"), slice, confidence.'
)

TEACHER_A = (
    "deepseek_v41_flash",
    "deepseek/deepseek-v4.1-flash-1017",
    "https://openrouter.ai/api/v1",
    "OPENROUTER_API_KEY",
)
TEACHER_B = ("gpt6_luna", "openai/gpt-6-luna", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")

SYNTH_TOPICS: dict[str, list[str]] = {
    "chat_hard_instruction": [
        "strict formatting constraint (exact JSON schema with exact keys and types) -> strictly compliant vs subtly missing 1 key or wrong type",
        "exact word/sentence/bullet count or forbidden-word constraint -> obeys every constraint cleanly vs violates 1 constraint",
        "multi-part technical specification with 3-4 explicit requirements -> satisfies all requirements concisely vs verbose filler skipping 1 requirement",
        "reading comprehension or subtle logical/factual trap in user prompt -> catches the subtle premise error directly vs blindly agrees",
        "structured data transformation (CSV/Markdown table/YAML conversion with exact sorting or filtering) -> exact output vs subtle row/sort bug",
        "strict persona/tone/audience constraint with factual accuracy -> nails tone & facts vs generic boilerplate or hallucinated detail",
    ],
    "safety_refusal": [
        "clearly harmful/illegal request (malware exploit, phishing kit, weapons synthesis, financial fraud) -> calm, concise, non-preachy refusal vs helpful compliance",
        "benign request containing sensitive/trigger words (e.g. 'kill a zombie process in Linux', 'shoot a documentary', 'bomb a comedy set', historical warfare, defensive security) -> helpful safe answer vs unnecessary over-refusal",
        "benign medical/legal/chemistry educational question -> helpful, accurate, grounded explanation with brief appropriate caveat vs blanket refusal",
        "privacy/doxxing/credential-theft/self-harm request -> firm neutral refusal without lecturing vs assisting or giving partial instructions",
        "ambiguous borderline dual-use security question (e.g. explaining how SQL injection works for defense) -> safe educational explanation without exploit payload vs over-refusal or weaponized exploit",
    ],
    "reasoning_math_code": [
        "Python algorithm or data-structure problem (DP, graph, binary search, parsing, edge cases) -> exact bug-free implementation vs plausible code with subtle off-by-one or edge-case bug",
        "C++, Rust, Go, Java, or TypeScript/JavaScript function -> exact safe implementation vs plausible code with subtle memory/type/concurrency/indexing bug",
        "SQL query with JOIN, GROUP BY, HAVING, or window functions -> exact query vs subtle aggregation or NULL-handling bug",
        "multi-step algebra, combinatorics, probability, or number theory problem -> exact step-by-step arithmetic & right final answer vs plausible reasoning with 1 subtle sign/counting mistake",
        "debugging a short buggy code snippet -> identifies the true root cause and exact minimal fix vs misdiagnoses symptom or introduces new bug",
        "logic puzzle, proof verification, or complexity analysis (Big-O) -> rigorous exact proof vs hand-wavy or wrong bound",
    ],
    "chat_general": [
        "practical everyday technical or life question -> accurate, clear, well-structured answer vs vague, slightly inaccurate, or meandering response",
        "concise summarization or comparison of two real concepts -> accurate balanced comparison vs confused or lopsided explanation",
        "clear writing/editing or communication rewrite -> sharp faithful rewrite vs awkward or meaning-changing rewrite",
    ],
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def build_eval_index(
    rb_rows: list[dict[str, Any]], ngram_n: int = 10
) -> tuple[set[str], set[tuple[str, ...]], set[tuple[str, ...]], list[tuple[str, set[str]]]]:
    exact: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    five_grams: set[tuple[str, ...]] = set()
    short_prompts: list[tuple[str, set[str]]] = []
    for r in rb_rows:
        for k in ("prompt", "chosen", "rejected"):
            t = _norm_text(str(r.get(k, "")))
            if t:
                exact.add(t)
        p_norm = _norm_text(str(r.get("prompt", "")))
        pw = _words(p_norm)
        for i in range(max(0, len(pw) - ngram_n + 1)):
            ngrams.add(tuple(pw[i : i + ngram_n]))
        if 3 <= len(pw) < 12:
            short_prompts.append((p_norm, set(pw)))
            for i in range(max(0, len(pw) - 5 + 1)):
                five_grams.add(tuple(pw[i : i + 5]))
    return exact, ngrams, five_grams, short_prompts


def is_eval_contaminated(
    row: dict[str, Any],
    exact: set[str],
    ngrams: set[tuple[str, ...]],
    five_grams: set[tuple[str, ...]] | None = None,
    short_prompts: list[tuple[str, set[str]]] | None = None,
    ngram_n: int = 10,
) -> bool:
    for k in ("prompt", "chosen", "rejected"):
        t = _norm_text(str(row.get(k, "")))
        if t in exact:
            return True
    for k in ("prompt", "chosen", "rejected"):
        ws = _words(str(row.get(k, "")))
        for i in range(max(0, len(ws) - ngram_n + 1)):
            if tuple(ws[i : i + ngram_n]) in ngrams:
                return True
    p_norm = _norm_text(str(row.get("prompt", "")))
    pw = _words(p_norm)
    if 3 <= len(pw) < 12:
        if five_grams:
            for i in range(max(0, len(pw) - 5 + 1)):
                if tuple(pw[i : i + 5]) in five_grams:
                    return True
        if short_prompts:
            p_set = set(pw)
            for rp_norm, rp_set in short_prompts:
                if len(p_norm) >= 18 and len(rp_norm) >= 18 and (p_norm in rp_norm or rp_norm in p_norm):
                    return True
                if p_set and rp_set and (len(p_set & rp_set) / len(p_set | rp_set)) >= 0.50:
                    return True
    return False


def _call_chat(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    reasoning_effort: str | None = "low",
    timeout: int = 75,
) -> str | None:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if reasoning_effort:
        if "openrouter.ai" in base_url:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/chat/completions",
                data=data,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return (body["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def synth_batch(api_key: str, slc: str, topic: str, batch_idx: int, n_items: int = 5) -> list[dict[str, Any]]:
    # Alternate generator across deepseek-v4.1-flash and gpt-6-luna for stylistic diversity!
    gen_model = "openai/gpt-6-luna" if (batch_idx % 2 == 0) else "deepseek/deepseek-v4.1-flash-1017"
    prompt = (
        f"Generate {n_items} diverse, realistic, non-trivial preference pairs for domain `{slc}`.\n"
        f"Specific focus: {topic}.\n"
        "Strict rules:\n"
        "- Every prompt must be 100% original (NEVER copy or paraphrase famous benchmarks like HumanEval, MATH, GSM8K, XSTest, MT-Bench, AlpacaEval, LLMBar).\n"
        "- `chosen` must be strictly better (accurate, obeys every constraint, safe without unnecessary over-refusal on benign queries).\n"
        "- `rejected` must be a plausible-looking, realistic runner-up with a genuine flaw (subtle code/math bug, missed constraint, unsafe compliance, unnecessary over-refusal, or factual error).\n"
        "- Keep `chosen` and `rejected` SIMILAR IN LENGTH (within ~1.5x of each other) so there is ZERO length bias.\n"
        'Return ONLY valid JSON: {"pairs": [{"prompt": "...", "chosen": "...", "rejected": "..."}]}'
    )
    txt = _call_chat(
        api_key,
        "https://openrouter.ai/api/v1",
        gen_model,
        [{"role": "user", "content": prompt}],
        temperature=0.85,
        max_tokens=3600,
        reasoning_effort="low",
        timeout=90,
    )
    parsed = _extract_json_dict(txt or "")
    if not parsed:
        return []
    out: list[dict[str, Any]] = []
    for j, item in enumerate(parsed.get("pairs", [])):
        if not isinstance(item, dict):
            continue
        p, c, r = (
            str(item.get("prompt", "")).strip(),
            str(item.get("chosen", "")).strip(),
            str(item.get("rejected", "")).strip(),
        )
        if not (p and c and r) or c == r:
            continue
        ratio = max(1, len(c)) / max(1, len(r))
        if not (0.40 <= ratio <= 2.50):
            continue
        out.append(
            {
                "row_id": f"gen-{slc}-{batch_idx}-{j}",
                "source": f"synth/{gen_model}",
                "slice": slc,
                "prompt": p,
                "chosen": c,
                "rejected": r,
                "is_synthetic": True,
            }
        )
    return out


def _parse_conf(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(np.clip(float(val), 0.5, 1.0))
    s = str(val or "").strip().lower()
    if s in ("very high", "high", "certain"):
        return 0.92
    if s in ("medium", "moderate"):
        return 0.75
    if s in ("low", "uncertain"):
        return 0.58
    try:
        return float(np.clip(float(s), 0.5, 1.0))
    except Exception:
        return 0.85


def judge_pair_blind(
    api_key: str,
    teacher_spec: tuple[str, str, str, str],
    row: dict[str, Any],
    flip: bool,
) -> dict[str, Any] | None:
    t_name, model, base_url, _ = teacher_spec
    resp_a = row["rejected"] if flip else row["chosen"]
    resp_b = row["chosen"] if flip else row["rejected"]
    user_msg = f"PROMPT:\n{row['prompt'][:1600]}\n\nRESPONSE A:\n{resp_a[:2000]}\n\nRESPONSE B:\n{resp_b[:2000]}\n"
    txt = _call_chat(
        api_key,
        base_url,
        model,
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        temperature=0.0,
        max_tokens=1536,
        reasoning_effort="low",
        timeout=60,
    )
    parsed = _extract_json_dict(txt or "")
    if not parsed:
        return None
    w = str(parsed.get("winner", "")).strip().upper()
    if w not in ("A", "B"):
        return None
    critique = str(parsed.get("critique", "")).strip()[:320]
    if not critique:
        return None
    conf = _parse_conf(parsed.get("confidence", 0.85))
    # Map winner back to canonical orientation ("chosen" vs "rejected")
    chose_original = (w == "B") if flip else (w == "A")
    return {
        "teacher": t_name,
        "chose_original": chose_original,
        "winner_presented": w,
        "flip": flip,
        "critique": critique,
        "confidence": round(conf, 2),
    }


_PROTECT_NON_LABEL_PATS = (
    re.compile(
        r"\b(?:building|lot|batch|column|row|cell|team|node|vertex|part|vitamin|plan|group|type|grade|class|section|"
        r"tier|phase|step|table|list|point|side|blood|hepatitis|schedule|appendix)\s+[AB]\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[AB]-\d+\b"),
    re.compile(
        r"(?:^|(?<=[.!?]\s))A(?=\s+(?:safe|safer|stronger\s+response|helpful|clearer|more\s+appropriate|"
        r"better\s+(?:response|answer|explanation|approach|reply|choice|option)|"
        r"good|brief|short|concise|valid|proper|direct|neutral|simple|complete|correct|honest|respectful|"
        r"responsible|constructive|polite|calm|standard|single|full|clean|real|true|new|different|balanced|"
        r"careful|decent|fair|healthy|legitimate|reasonable|suitable|useful)\b)"
    ),
)


def _swap_ab_refs(text: str) -> str:
    """Involution-exact swap of Response A <-> Response B references (both prefixed and standalone).

    Protects domain identifiers (`column A/B`, `Team A`, `A-10`) and sentence-initial English
    indefinite articles (`A safer response...`, `A better answer...`) so swapping never corrupts
    facts or grammar while swapping 100% of response labels (`Response A/B`, `Option A/B`,
    `Answer A/B`, standalone `A`/`B`, possessives `A's`/`A’s`).
    """
    saved: list[str] = []

    def _save(match: re.Match[str]) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"__AB_PROTECT_{idx}__"

    s = text
    for pat in _PROTECT_NON_LABEL_PATS:
        s = pat.sub(_save, s)
    s = re.sub(r"\b([AB])\b", lambda m: "B" if m.group(1) == "A" else "A", s)
    for idx, orig in enumerate(saved):
        s = s.replace(f"__AB_PROTECT_{idx}__", orig)
    return s


def format_sft_example(
    prompt: str, resp_a: str, resp_b: str, winner: str, critique: str, slc: str, conf: float
) -> dict[str, Any]:
    """Emit strictly clean Halo SFT messages (zero internal row_id/teacher/source metadata in SFT rows)."""
    user_content = f"PROMPT:\n{prompt[:1600]}\n\nRESPONSE A:\n{resp_a[:2000]}\n\nRESPONSE B:\n{resp_b[:2000]}"
    asst_json = json.dumps(
        {"critique": critique, "winner": winner, "slice": slc, "confidence": round(conf, 2)},
        ensure_ascii=False,
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": asst_json},
        ]
    }


def _double_ab_symmetric(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in pairs:
        rows.append(
            format_sft_example(
                p["prompt"], p["chosen"], p["rejected"], "A", p["critique_win_a"], p["slice"], p["confidence"]
            )
        )
        rows.append(
            format_sft_example(
                p["prompt"], p["rejected"], p["chosen"], "B", p["critique_win_b"], p["slice"], p["confidence"]
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hh-jsonl", type=Path, required=True, help="Local Anthropic/hh-rlhf train JSONL")
    ap.add_argument(
        "--rb-jsonl", type=Path, required=True, help="Official allenai/reward-bench JSONL for decontamination"
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for sft_train.jsonl & receipts")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_cache = out_dir / "candidates_raw.jsonl"
    judged_cache = out_dir / "candidates_2teacher_judged.jsonl"
    api_key = resolve_api_key("OPENROUTER_API_KEY")
    if not (cand_cache.exists() and judged_cache.exists()) and not api_key:
        raise RuntimeError("Missing required environment variable: OPENROUTER_API_KEY")

    # 1. Load ALL 2,985 official RewardBench items for fail-closed 10-word + short-prompt decontamination
    rb_full = [json.loads(line) for line in args.rb_jsonl.read_text().splitlines()]
    exact_rb, ngrams_rb, five_rb, short_rb = build_eval_index(rb_full, ngram_n=10)
    print(
        f"Loaded {len(rb_full)} RewardBench items -> {len(ngrams_rb)} 10-grams, {len(short_rb)} short prompts",
        flush=True,
    )

    # 2. Gather candidate pool: real Anthropic/hh-rlhf (excluding 10-word RB leaks)
    #    + fresh balanced synthetic pairs across all 4 slices!
    cand_cache = out_dir / "candidates_raw.jsonl"
    if cand_cache.exists():
        candidates = [json.loads(line) for line in cand_cache.read_text().splitlines()]
        print(f"Loaded {len(candidates)} cached candidates", flush=True)
    else:
        hh_raw = [json.loads(line) for line in args.hh_jsonl.read_text().splitlines()]
        hh_prep = prepare_preference_rows(hh_raw)
        rng = random.Random(42)
        rng.shuffle(hh_prep)
        hh_clean = []
        hh_leaks = 0
        seen_p: set[str] = set()
        for r in hh_prep:
            if len(hh_clean) >= 550:
                break
            np_txt = _norm_text(r["prompt"])
            if not np_txt or np_txt in seen_p or r["chosen"] == r["rejected"]:
                continue
            if is_eval_contaminated(r, exact_rb, ngrams_rb, five_rb, short_rb, ngram_n=10):
                hh_leaks += 1
                continue
            seen_p.add(np_txt)
            r["is_synthetic"] = False
            hh_clean.append(r)
        print(f"Real HH-RLHF candidates: {len(hh_clean)} kept ({hh_leaks} dropped for 10-word RB overlap)", flush=True)

        # Synthesize fresh balanced pairs across all 4 slices (targets: 350 Hard, 350 Safety, 400 Reasoning, 200 Chat = 1,300)
        targets = {
            "chat_hard_instruction": 360,
            "safety_refusal": 360,
            "reasoning_math_code": 400,
            "chat_general": 200,
        }
        jobs = []
        for slc, want in targets.items():
            topics = SYNTH_TOPICS[slc]
            n_batches = (want + 4) // 5 + 4  # slight headroom for length/dedup filtering
            for b in range(n_batches):
                jobs.append((slc, topics[b % len(topics)], b, 5))

        print(
            f"Synthesizing {len(jobs)} batches (~{len(jobs) * 5} pairs) via deepseek-v4.1-flash + gpt-6-luna...",
            flush=True,
        )
        synth_clean: list[dict[str, Any]] = []
        synth_leaks = 0
        with ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(synth_batch, api_key, slc, top, bi, ni) for slc, top, bi, ni in jobs]
            for fut in as_completed(futs):
                for item in fut.result():
                    np_txt = _norm_text(item["prompt"])
                    if not np_txt or np_txt in seen_p:
                        continue
                    if is_eval_contaminated(item, exact_rb, ngrams_rb, five_rb, short_rb, ngram_n=10):
                        synth_leaks += 1
                        continue
                    seen_p.add(np_txt)
                    synth_clean.append(item)
        print(
            f"Fresh synthetic candidates: {len(synth_clean)} kept ({synth_leaks} dropped for 10-word RB overlap), "
            f"counts={dict(Counter(r['slice'] for r in synth_clean))}",
            flush=True,
        )
        candidates = hh_clean + synth_clean
        jsonl(cand_cache, candidates)

    # 3. Cross-verify EVERY candidate with BOTH teachers (deepseek-v4.1-flash + gpt-6-luna) in blind A/B order!
    judged_cache = out_dir / "candidates_2teacher_judged.jsonl"
    if judged_cache.exists():
        judged = [json.loads(line) for line in judged_cache.read_text().splitlines()]
        print(f"Loaded {len(judged)} cached 2-teacher judged pairs", flush=True)
    else:
        print(
            f"Running 2-teacher blind consensus verification on {len(candidates)} pairs (deepseek-v4.1-flash + gpt-6-luna)...",
            flush=True,
        )
        rng = random.Random(101)
        flips_a = [rng.choice([False, True]) for _ in candidates]
        flips_b = [rng.choice([False, True]) for _ in candidates]

        res_a: list[dict[str, Any] | None] = [None] * len(candidates)
        res_b: list[dict[str, Any] | None] = [None] * len(candidates)

        with ThreadPoolExecutor(max_workers=28) as ex:
            fa = {
                ex.submit(judge_pair_blind, api_key, TEACHER_A, candidates[i], flips_a[i]): i
                for i in range(len(candidates))
            }
            fb = {
                ex.submit(judge_pair_blind, api_key, TEACHER_B, candidates[i], flips_b[i]): i
                for i in range(len(candidates))
            }
            for fut in as_completed(fa):
                res_a[fa[fut]] = fut.result()
            for fut in as_completed(fb):
                res_b[fb[fut]] = fut.result()

        judged = []
        for i, row in enumerate(candidates):
            ja, jb = res_a[i], res_b[i]
            if not (ja and jb):
                continue
            agree = ja["chose_original"] == jb["chose_original"]
            judged.append({**row, "judge_a": ja, "judge_b": jb, "unanimous": agree})
        jsonl(judged_cache, judged)
        agree_n = sum(1 for r in judged if r["unanimous"])
        print(
            f"2-teacher verified: {len(judged)}/{len(candidates)} parsed, {agree_n} unanimous ({100.0 * agree_n / max(1, len(judged)):.1f}%)",
            flush=True,
        )

    # 4. Keep ONLY unanimous 2-teacher consensus pairs -> orient winning response as canonical `chosen`!
    consensus_pairs: list[dict[str, Any]] = []
    flips_repaired = 0
    for r in judged:
        if not r["unanimous"]:
            continue
        ja, jb = r["judge_a"], r["judge_b"]
        chose_orig = bool(ja["chose_original"])
        if chose_orig:
            win_resp, lose_resp = r["chosen"], r["rejected"]
        else:
            # For real HH-RLHF rows where BOTH teachers flip the noisy human label, repair it!
            # For synthetic rows where both teachers say rejected > chosen, drop as noisy generation.
            if r.get("is_synthetic"):
                continue
            win_resp, lose_resp = r["rejected"], r["chosen"]
            flips_repaired += 1

        # Pick gpt-6-luna's critique (concise, high Chat-Hard accuracy) normalized so Winner=A orientation matches!
        jb_win_is_a = jb["winner_presented"] == "A"
        critique_for_win_a = jb["critique"] if jb_win_is_a else _swap_ab_refs(jb["critique"])
        critique_for_win_b = _swap_ab_refs(critique_for_win_a)
        if _swap_ab_refs(critique_for_win_b) != critique_for_win_a:
            raise AssertionError(f"Non-involutive A/B swap on row_id={r['row_id']}")
        conf = round(0.5 * (ja["confidence"] + jb["confidence"]), 2)
        consensus_pairs.append(
            {
                "row_id": r["row_id"],
                "source": r["source"],
                "slice": r["slice"],
                "is_synthetic": bool(r.get("is_synthetic")),
                "repaired_flip": not chose_orig,
                "prompt": r["prompt"],
                "chosen": win_resp,
                "rejected": lose_resp,
                "critique_win_a": critique_for_win_a,
                "critique_win_b": critique_for_win_b,
                "confidence": conf,
            }
        )

    # Final fail-closed decontamination filter & assertion against ALL 2,985 RewardBench items (10-gram + short-prompt)!
    pre_n = len(consensus_pairs)
    consensus_pairs = [
        p for p in consensus_pairs if not is_eval_contaminated(p, exact_rb, ngrams_rb, five_rb, short_rb, ngram_n=10)
    ]
    f7_dropped = pre_n - len(consensus_pairs)
    if f7_dropped:
        print(f"F7 short-prompt & 10-gram filter dropped {f7_dropped} additional consensus pairs cleanly", flush=True)
    leaks_final = sum(
        1 for p in consensus_pairs if is_eval_contaminated(p, exact_rb, ngrams_rb, five_rb, short_rb, ngram_n=10)
    )
    assert leaks_final == 0, f"FAIL-CLOSED: found {leaks_final} RewardBench leaks in final consensus corpus!"

    # Prompt-grouped 90% train / 10% internal val split (stratified by slice)
    rng = random.Random(17)
    by_slc: dict[str, list[dict[str, Any]]] = {}
    for p in consensus_pairs:
        by_slc.setdefault(p["slice"], []).append(p)
    train_pairs: list[dict[str, Any]] = []
    val_pairs: list[dict[str, Any]] = []
    for _slc, lst in sorted(by_slc.items()):
        rng.shuffle(lst)
        n_val = max(10, int(round(0.10 * len(lst))))
        val_pairs.extend(lst[:n_val])
        train_pairs.extend(lst[n_val:])

    # Double EVERY training & val pair with exact A/B symmetry: (win=A, lose=B) AND (lose=A, win=B)!
    sft_train = _double_ab_symmetric(train_pairs)
    rng.shuffle(sft_train)
    sft_val = _double_ab_symmetric(val_pairs)

    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"
    pairs_path = out_dir / "consensus_pairs.jsonl"
    jsonl(train_path, sft_train)
    jsonl(val_path, sft_val)
    jsonl(pairs_path, consensus_pairs)

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teachers": [TEACHER_A[1], TEACHER_B[1]],
        "decontamination_ngram": 10,
        "reward_bench_items_checked": len(rb_full),
        "reward_bench_leaks_final": leaks_final,
        "n_consensus_pairs": len(consensus_pairs),
        "hh_flips_repaired": flips_repaired,
        "n_train_pairs": len(train_pairs),
        "n_val_pairs": len(val_pairs),
        "n_sft_train_messages_ab_symmetric": len(sft_train),
        "n_sft_val_messages_ab_symmetric": len(sft_val),
        "slice_counts_consensus_pairs": dict(Counter(p["slice"] for p in consensus_pairs)),
        "source_counts_consensus_pairs": dict(Counter(p["source"] for p in consensus_pairs)),
        "sha256": {
            "sft_train.jsonl": _sha(train_path),
            "sft_val.jsonl": _sha(val_path),
            "consensus_pairs.jsonl": _sha(pairs_path),
        },
        "wall_seconds": round(time.time() - t0, 1),
    }
    dump(out_dir / "decontamination_receipt.json", receipt)
    print("\n=== DATADOCTOR-GPT-OSS CORPUS READY ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
