# Third-party notices: FastJudge-gpt-oss-20b preference corpus

`sft_train.jsonl` and `sft_val.jsonl` combine the sources listed below.

| Source | Share of the 1,236 consensus pairs | Terms |
|---|---|---|
| `Anthropic/hh-rlhf` prompts and response pairs (145 preferences reversed by model agreement, upstream revision unrecorded) | 452 | MIT, notice below |
| Targeted pairs generated with `openai/gpt-6-luna` via OpenRouter | 556 | not specified here (1) |
| Targeted pairs generated with `deepseek/deepseek-v4.1-flash-1017` via OpenRouter | 228 | not specified here (1) |
| Critique text in every row (the assistant turn), written by `openai/gpt-6-luna` via OpenRouter | all pairs | not specified here (1) |
| Pair labels (unanimous vote) and confidence (mean of both) from both models above | all pairs | not specified here (1) |
| Curation code `scripts/competition/ft_gpt_oss_datadoctor/` (separate from Halo) | - | Apache-2.0 |
The same two models generated the 784 synthetic pairs and voted on each one. The votes represent model preferences. The corpus retains 2,472 votes across all sources. Total request count and cost are unknown.

(1) This release does not state reuse terms for model-generated text. The owner kept this corpus and accepted
the provider-terms risk on 2026-12-08 (PREREG_FT_GPT_OSS_DATADOCTOR.md section 4, provider-terms decision).

## Anthropic/hh-rlhf (MIT)

Source: https://huggingface.co/datasets/Anthropic/hh-rlhf (card: `license: mit`); licence text from
https://github.com/anthropics/hh-rlhf/blob/master/LICENSE, reproduced verbatim:

```text
MIT License

Copyright (c) 2022 Anthropic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
