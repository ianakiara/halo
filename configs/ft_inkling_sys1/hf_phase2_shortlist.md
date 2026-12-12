# Phase 2 HuggingFace Generalization Shortlist

Candidate permissive-license HF datasets covering all four System-1 decision primitives (`noul`, `choice`, `score`, `rank`) for Phase 2 generalization only if Phase 1 validates on `LocalLLaMA/typed-decisions`. Strictly `Apache-2.0` / `MIT` / `CC-BY-4.0` (zero `CC-BY-NC` or share-alike licenses).

| Primitive | HF Dataset | License | Splits & Rows | Mapping to Typed-Decision Schema |
|---|---|---|---|---|
| `noul` (yes/no) | [`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) | `CC-BY-4.0` | `train` 30,007 / `validation` 1,445 / `test` 1,964 | Binary `safe` vs `unsafe` (`prompt_label`, `response_label`) -> `noul` (`false`/`true`) |
| `choice` (multi-class) | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) | `CC-BY-4.0` | `train` 10,003 / `test` 3,080 | 77 banking intents (`text`, `label`); sample K=4..8 options per case with criteria descriptions |
| `score` (1-5 rubric) | [`prometheus-eval/Feedback-Collection`](https://huggingface.co/datasets/prometheus-eval/Feedback-Collection) | `CC-BY-4.0` | `train` 99,952 | Explicit 1–5 rubric (`orig_criteria`, `orig_score1..5_description`, `orig_score`); `nvidia/HelpSteer2` (`CC-BY-4.0`, 20,324/1,038) is a human 0–4 fallback |
| `rank` (pairwise pref) | [`Anthropic/hh-rlhf`](https://huggingface.co/datasets/Anthropic/hh-rlhf) | `MIT` | `train` 160,800 / `test` 8,552 | Binary A/B choice between `chosen` vs `rejected` (position-randomized) |

## Phase 2 Guardrails
- Hold out `train`/`test` cleanly; run the same 8-gram Jaccard >= 0.8 decontamination gate against `LocalLLaMA/typed-decisions` `test`.
- Keep Phase 1 MVP strictly on `LocalLLaMA/typed-decisions` `train_fit` until Gate 0 + Arm A/B dev selection finish.
- If OpenRouter panel labels are used in Phase 2, disclose synthetic voting and set `partner_tracks: ['openrouter']` in `submission.yaml`.
