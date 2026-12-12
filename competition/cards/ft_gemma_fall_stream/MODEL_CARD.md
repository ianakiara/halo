---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-E2B
base_model_relation: adapter
library_name: peft
tags:
  - halo
  - white-circle-halo-competition
  - lora
  - fall-detection
  - video
---

# Fall alerts from video

This LoRA adapter was made for the White Circle Halo Competition.
It is intended for fall alerts from video. Its alerts do not provide medical advice.

- Adapter repository `@OWNER_HF_ADAPTER_REPO@`
- Training dataset `@OWNER_HF_TRAIN_DATASET@`
- Evaluation dataset `@OWNER_HF_EVAL_DATASET@`
- Competition writeup `@OWNER_WRITEUP_URL@`

## Model and training

The base model revision is `433813a669639fd7eaa83155828e9000ed357d53`.
Every 0.25 seconds, the model scores a 2-second look with 4 video frames and pose text.
It asks whether the person falls in the clip. A frozen rule turns the difference between the answer-token logits into alerts.

Halo supervised fine-tuning applied LoRA rank 8 and alpha 16 to the language model's `mlp.down_proj` layers.
The training used 2 epochs, a learning rate of 2.0e-4, and seed 42.
Training and evaluation used the same pinned video decoder. The training script rebuilds frames and pose from the pinned source videos.

## Sealed evaluation

The sealed set contains 83 clips, with 38 fall clips and 45 no-fall clips.
Each model used its own alert rule, tuned on development clips and frozen before the sealed evaluation.
Evaluation used the supplied fall spans. An alert during a fall span, including any configured lead allowance, or up to 2 seconds after it counts as a catch.
Any alert on a no-fall clip counts as a false alarm.

| Metric | Base model | Adapter |
| --- | ---: | ---: |
| Clip F1 | 0.4601 | 0.6666 |
| Clip F1 interval (95%) | [0.335, 0.5751] | [0.5412, 0.7826] |
| Look AUROC | 0.4437 | 0.8271 |
| Fall clips caught | 24.5 | 29.0 |
| No-fall clips with a false alarm | 44.0 | 20.0 |
| False alarms per monitored hour | 134.7776 | 80.6147 |
| Median time to alert (seconds) | 2.125 | 1.044 |
| Clip F1, adapter labeled training seed 43 | 0.4601 | 0.6823 |
| Clip F1, adapter labeled training seed 44 | 0.4601 | 0.6521 |

The base model and shipped adapter were each evaluated 3 times with matching metrics and intervals. Eval scoring uses no token sampling.
Fall catches can be fractional because the scorer averages over phases of the alert-rule stride.
The adapters labeled training seed 43 and 44 each have one evaluation report; their training receipts are not shipped, and only the report file names carry their seeds.

## Reproduction

Run `bash scripts/fall_stream/train.sh` from the entry checkout to train the adapter.
For `bash scripts/fall_stream/eval.sh`, set `EVAL_DATA` to the sealed bundle with its labels and videos.
Set `ADAPTER` to the adapter directory. Leave it empty to evaluate the base model.

## Limitations

The alert covers falls only. Inactivity and medical distress are outside its scope.
It is a margin classifier over a fixed answer key, not a chat model.
The high false-alarm count comes from staged activity clips. False alarms on long everyday video were not measured.
The lower-false-alarm settings tested on development and screen clips caught no falls.
The shipped adapter comes from a single training run. The rules were tuned on 14 development clips, and the sealed clip F1 intervals overlap.
