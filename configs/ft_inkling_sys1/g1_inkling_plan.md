# General Capability Non-Regression Plan (G1) — `ft-inkling`

- **Benchmark pack:** Halo's immutable `general_regression_500.jsonl` (`500` items = `300` stratified `cais/mmlu @ c30699e8` MIT + `200` `deepmind/aqua_rat @ 33301c6a` Apache-2.0).
- **Pinned hashes:**
  - File SHA-256: `33fbbd655c6566a672537a535e2b30a9439f861002557df6b0d8b5cc3e143aa6`
  - Ordered IDs SHA-256: `caf646a7f5d84be83c667854740fc90114cfff4432e445050708ceb8a147c937`

## Adaptations for `thinkingmachines/Inkling-2-Mini`

1. **Model class (`AutoModelForImageTextToText`):**
   - `Inkling-2-Mini` declares `model_type: "inkling2_loop"` (`Inkling2LoopForConditionalGeneration`), so the evaluator must route `inkling2` and `inkling2_loop` to `AutoModelForImageTextToText` (explicitly `--model-class image_text_to_text`).
2. **Pad token & multi-EOS stop tokens:**
   - The release tokenizer defines neither `pad_token` nor `eos_token`. Always set `pad_token = "<|endoftext|>"` (vocab fallback) and `padding_side = "left"`.
   - Build `stop_token_ids` as the ordered union of `model.generation_config.eos_token_id` (int or list, e.g. `200006` `<|content_model_end_sampling|>` on the release) and `tokenizer.eos_token_id`. Do NOT add `<|end_message|>` when running with `--reasoning-effort low`, because `<|end_message|>` closes the thinking segment before `<|content_text|>` opens. Fail closed if `stop_token_ids` is empty.
   - Slice each generated sequence at the first index in `stop_token_ids` before counting `n_gen` or checking `at_cap`, preventing trailing pad tokens or multi-EOS ambiguity from inflating cap hits.
3. **System-1 / thinking channel extraction:**
   - Render prompts consistently with `apply_chat_template(..., reasoning_effort=...)` (`--reasoning-effort low` by default for G1 reasoning check, configurable to `none`, held identical across `bare` and `trained`).
   - Decode kept tokens with `skip_special_tokens=False` and extract the final `<|message_model|><|content_text|>` (or `<|content_text|>`) segment via `extract_inkling_text_channel`, dropping any `<|content_thinking|>` trace. If `<|content_thinking|>` appears without `<|content_text|>`, return `""` so unfinished reasoning never scores as a lenient guess.
4. **Attention & convolution path enforcement (`detect_conv_path()`):**
   - Run with `--attn-implementation eager` on both `bare` and `trained`.
   - Run closure-based `detect_conv_path()` inspecting `transformers.models.inkling2_loop.modeling_inkling2_loop` (`causal_conv1d_fn`, `causal_conv1d_update` -> `"native_causal_conv1d"` | `"torch_fallback"` | `"unknown"`).
   - Fail closed if `detect_conv_path()` returns `"unknown"`. Stamp `conv_path` in every receipt and refuse `--compare` if `bare.conv_path != trained.conv_path` or either is `"unknown"`.

## Pass Criteria & G1 Cap Ladder

1. **Primary check (`max_new_tokens = 1024`, `temperature = 0.0`, `seeds = 101`, `batch_size = 32`):**
   - `--compare` requires identical `tasks_sha256`, `tasks_ids_sha256`, `seeds`, `max_new_tokens`, `temperature`, `top_p`, `top_k`, `batch_size`, `attn_implementation`, `conv_path`, `stop_token_ids`, `pad_token_id`, `reasoning_effort`, `chat_template_sha256`, `generation_config_sha256`, `eval_script_sha256`, and `env_stamp.venv_label`.
   - **Pass (`NON_REGRESSION_PASS`):** `trained >= bare - 2.0 pp` (`--max-drop 0.02`) on strict AND lenient accuracy (both full-500 and uncapped-both rows) AND `at_cap_rate <= 0.01` on both arms.
2. **G1 cap ladder (only if `at_cap_rate > 0.01` at 1,024 tokens):**
   - Construct exact in-order subset `R` of all items capped in either arm at 1,024 tokens.
   - Rerun `R` on both `bare` and `trained` at `K = 8192` (ladder `4096 -> 8192 -> 16384`) under identical pod, venv, template, `attn_implementation`, and `conv_path`.
   - Decide on merged 500 items: `bare` capped at `K <= 5/500`, and `(trained - bare) / 500 >= -1/50` (`-2.0 pp`) on both strict and lenient accuracy. Always report both raw 1,024 and merged G1 results.
