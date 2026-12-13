import type {
  CandidateRow,
  ExportGateCheck,
  ExportOptions,
  ModelCatalogItem,
  PartnerTelemetry,
  ShapeCard,
  WhiteCircleTaskPolicy,
} from "../types/studio";

export interface NormalizedExportOptions extends ExportOptions {
  adjustments: string[];
}

/**
 * Enforce every validator rule from Halo's `halo/configs/classification.py` (`db5cca3f`):
 * - `label_smoothing_ce` is single-label only and requires `0 < label_smoothing < 1`
 * - `focal` refuses `label_smoothing != 0`; non-`focal` refuses non-default `focal_gamma`
 * - `derive_class_weights` is single-label only and mutually exclusive with `class_weights`
 * - `multi_label_threshold != 0.5` is refused on single-label; `compute_mcc` is single-label only
 * - NEVER emit HF's `label_smoothing_factor`, `num_labels`, `label2id`, or `id2label`
 */
export function normalizeHaloExportOptions(
  card: ShapeCard,
  raw: ExportOptions,
): NormalizedExportOptions {
  const adjustments: string[] = [];
  const out: ExportOptions = { ...raw };

  if (card.task_mode === "multi_label") {
    if (out.loss_type === "label_smoothing_ce") {
      out.loss_type = "cross_entropy";
      adjustments.push(
        "Switched loss_type from label_smoothing_ce to cross_entropy (Halo ClassificationConfig forbids label_smoothing_ce on multi-label).",
      );
    }
    if (out.derive_class_weights) {
      out.derive_class_weights = false;
      adjustments.push(
        "Disabled derive_class_weights (Halo ClassificationConfig forbids derive_class_weights on multi-label).",
      );
    }
    if (out.metric_for_best_model === "mcc") {
      out.metric_for_best_model = "f1";
      adjustments.push("Switched metric_for_best_model from mcc to f1 for multi-label.");
    }
    out.label_smoothing = 0.0;
  } else {
    out.multi_label_threshold = 0.5;
    if (out.loss_type === "label_smoothing_ce") {
      if (!(out.label_smoothing > 0 && out.label_smoothing < 1)) {
        out.label_smoothing = 0.05;
        adjustments.push(
          "Clamped label_smoothing to 0.05 (Halo ClassificationConfig requires 0 < label_smoothing < 1 for label_smoothing_ce).",
        );
      }
    } else {
      out.label_smoothing = 0.0;
    }
  }

  if (out.loss_type !== "focal") {
    out.focal_gamma = 2.0;
  } else if (!(out.focal_gamma >= 0)) {
    out.focal_gamma = 2.0;
  }

  out.validation_ratio = Math.min(0.4, Math.max(0.05, out.validation_ratio));
  return { ...out, adjustments };
}

export function renderHaloClfYaml(
  card: ShapeCard,
  rawOptions: ExportOptions,
): string {
  const opt = normalizeHaloExportOptions(card, rawOptions);
  const lines: string[] = [
    "# Exported by Classifier Studio (built on Halo) — zero halo/ edits required",
    "# Launch: bash run.sh (prepares ./halo_dataset via save_to_disk if absent, then runs halo launch classification)",
    `model_name_or_path: ${opt.model_name_or_path}`,
    "dataset: ./halo_dataset",
  ];

  if (card.input_format === "text") {
    lines.push(`text_field: ${card.text_field || "text"}`);
  }

  lines.push(
    "attn_implementation: sdpa",
    `max_length: ${card.max_length}`,
    "",
    "# PEFT / LoRA for 1-GPU sequence classification",
    `use_peft: ${opt.use_peft ? "true" : "false"}`,
  );

  if (opt.use_peft) {
    lines.push(
      "lora_task_type: SEQ_CLS",
      `lora_r: ${opt.lora_r}`,
      `lora_alpha: ${opt.lora_alpha}`,
      "lora_dropout: 0.05",
      "lora_target_modules: all-linear",
      "lora_modules_to_save:",
      "  - score",
    );
  }

  lines.push("", "# Loss & metrics (validated against halo/configs/classification.py)");
  lines.push(`loss_type: ${opt.loss_type}`);
  if (opt.loss_type === "label_smoothing_ce") {
    lines.push(`label_smoothing: ${opt.label_smoothing}`);
  } else if (opt.loss_type === "focal") {
    lines.push(`focal_gamma: ${opt.focal_gamma}`);
  }
  if (card.task_mode === "single_label") {
    lines.push(`derive_class_weights: ${opt.derive_class_weights ? "true" : "false"}`);
    lines.push("compute_mcc: true");
  } else {
    lines.push(`multi_label_threshold: ${opt.multi_label_threshold}`);
  }

  lines.push(
    "",
    "# Training",
    "per_device_train_batch_size: 4",
    "per_device_eval_batch_size: 8",
    "gradient_accumulation_steps: 4",
    "num_train_epochs: 3",
    "learning_rate: 1.0e-04",
    "lr_scheduler_type: cosine",
    "warmup_ratio: 0.05",
    "gradient_checkpointing: true",
    "gradient_checkpointing_kwargs:",
    "  use_reentrant: false",
    "eval_strategy: epoch",
    "save_strategy: epoch",
    "load_best_model_at_end: true",
    `metric_for_best_model: ${opt.metric_for_best_model}`,
    "greater_is_better: true",
    "save_total_limit: 2",
    "save_only_model: true",
    `seed: ${opt.seed}`,
    "output_dir: checkpoints/halo-studio-clf",
    "report_to: none",
  );

  return `${lines.join("\n")}\n`;
}

export function renderHaloRunSh(seed: number): string {
  return `#!/usr/bin/env bash
set -euo pipefail

# Classifier Studio (built on Halo) launch script (zero halo/ edits)
# Ensures ./halo_dataset exists in datasets.save_to_disk format (required by halo/data/sources/loading.py:89-101)
SEED="\${SEED:-${seed}}"
OUTPUT_DIR="\${OUTPUT_DIR:-checkpoints/halo-studio-clf-seed\${SEED}}"

if [ ! -d "./halo_dataset" ]; then
  python3 -c '
import json
from datasets import Dataset, DatasetDict
def load_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
DatasetDict({
    "train": Dataset.from_list(load_jsonl("data/train.jsonl")),
    "validation": Dataset.from_list(load_jsonl("data/validation.jsonl")),
}).save_to_disk("./halo_dataset")
'
fi

halo launch classification clf.yaml --nproc 1 \\
  --seed="\${SEED}" \\
  --output_dir="\${OUTPUT_DIR}"
`;
}

/**
 * Render White Circle policies JSON in the exact format accepted by
 * `halo run create-whitecircle-policies` (`scripts/before_training/create_whitecircle_policies.py`).
 */
export function renderWhiteCirclePoliciesJson(policy: WhiteCircleTaskPolicy): string {
  const payload: Record<string, unknown> = {};
  for (const [setName, items] of Object.entries(policy.policy_sets)) {
    payload[setName] = items.map((item) => ({
      name: item.name,
      flagged_content: item.flagged_content,
      allowed_content: item.allowed_content,
    }));
  }
  if (policy.checklist && policy.checklist.items.length > 0) {
    payload.decision_checklist = {
      checklist: policy.checklist.checklist,
      allowed_content: policy.checklist.allowed_content,
      items: policy.checklist.items.map((it) => ({
        name: it.name,
        flagged_content: it.flagged_content,
        allowed_content: it.allowed_content,
      })),
    };
  }
  return `${JSON.stringify(payload, null, 2)}\n`;
}

export function renderWhiteCirclePolicyMarkdown(card: ShapeCard): string {
  const lines: string[] = [
    `# White Circle Policy Pack — ${card.task_name}`,
    "",
    `- **Guard mode:** \`${card.guard_mode}\` (${
      card.guard_mode === "label_agreement_signal"
        ? "Guard is a label-agreement signal, never a filter on the unsafe class"
        : "Guard flags are screened before keeping rows"
    })`,
    `- **Labels:** ${card.labels.map((l) => `\`${l.name}\``).join(", ")}`,
    `- **Abstain / can't tell class:** ${
      card.has_cant_tell_class ? `enabled (\`${card.cant_tell_label ?? "cant_tell"}\`)` : "disabled"
    }`,
    "",
    "## Decision Scope & Rules",
  ];
  for (const [setName, items] of Object.entries(card.whitecircle_policy.policy_sets)) {
    lines.push(`### Policy Set: \`${setName}\``);
    for (const item of items) {
      lines.push(`- **${item.name}**`);
      for (const f of item.flagged_content) {
        lines.push(`  - Flagged: ${f}`);
      }
      for (const a of item.allowed_content) {
        lines.push(`  - Allowed: ${a}`);
      }
    }
    lines.push("");
  }
  lines.push(
    "## Apply to a White Circle Environment",
    "```bash",
    "WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies \\",
    "  --environment-id <environment_id> \\",
    "  --policies whitecircle_pack/policies.json \\",
    "  --dry-run",
    "```",
  );
  return `${lines.join("\n")}\n`;
}

export function validateJudgeAndWriterSelection(
  catalog: ModelCatalogItem[],
  writerIds: string[],
  judgeIds: string[],
  minimum = 3,
): { ok: boolean; errors: string[] } {
  const errors: string[] = [];
  const byId = new Map(catalog.map((m) => [m.model_id, m]));

  if (writerIds.length < 1) {
    errors.push("Select at least 1 eligible free open-weight writer model (Apache-2.0 / MIT).");
  }
  if (judgeIds.length < minimum) {
    errors.push(`Select at least ${minimum} blind judge models.`);
  }

  const writerFamilies = new Set<string>();
  for (const wid of writerIds) {
    const m = byId.get(wid);
    if (!m) {
      errors.push(`Unknown writer model: ${wid}`);
      continue;
    }
    if (m.tier !== "free" || !m.enabled) {
      errors.push(`Writer model ${wid} is not an enabled free model.`);
    }
    if (!m.writer_allowed) {
      errors.push(
        `Writer model ${wid} (${m.family}, ${m.license_name}) is restricted: ${m.writer_blocked_reason || "Apache-2.0/MIT open writer policy"}.`,
      );
    }
    writerFamilies.add(m.family);
  }

  const judgeFamilies = new Set<string>();
  const validJudges: ModelCatalogItem[] = [];
  for (const jid of judgeIds) {
    const m = byId.get(jid);
    if (!m) {
      errors.push(`Unknown judge model: ${jid}`);
      continue;
    }
    if (m.tier !== "free" || !m.enabled || !m.judge_allowed) {
      errors.push(`Judge model ${jid} is not an enabled free judge model.`);
      continue;
    }
    judgeFamilies.add(m.family);
    validJudges.push(m);
  }

  // Count families once, even when two different models come from one family.
  for (const wf of writerFamilies) {
    const disjointJudges = [...new Set(validJudges.filter((j) => j.family !== wf).map(j=>j.family))];
    if (disjointJudges.length < minimum) {
      errors.push(
        `Writer family "${wf}" only has ${disjointJudges.length} independent judge families (minimum ${minimum} required).`,
      );
    }
  }

  if (judgeFamilies.size < minimum && judgeIds.length >= minimum) {
    errors.push(
      `Blind judge panel spans only ${judgeFamilies.size} distinct model families. Pick judges across at least ${minimum} families.`,
    );
  }

  return { ok: errors.length === 0, errors };
}

export function evaluateExportGates(
  card: ShapeCard,
  rows: CandidateRow[],
  options: ExportOptions,
): {
  canExport: boolean;
  eligibleRows: CandidateRow[];
  reviewMode: "owner" | "model_judges";
  countsByLabel: Record<string, number>;
  gates: ExportGateCheck[];
} {
  const keptHuman = rows.filter((r) => r.review_status === "kept");
  const autoCandidates = options.allow_model_judge_auto_accept
    ? rows.filter(
        (r) =>
          r.review_status === "pending" &&
          !r.leak_check.hidden_by_default &&
          !r.leak_check.hard_excluded_reason &&
          r.agreement_share >= options.auto_accept_min_agreement &&
          !r.auto_flagged,
      )
    : [];

  const eligibleRows = [...keptHuman, ...autoCandidates];
  const reviewMode: "owner" | "model_judges" =
    autoCandidates.length > 0 || keptHuman.some((r) => r.review_source === "model_judges_only")
      ? "model_judges"
      : "owner";

  const validLabelSet = new Set(card.labels.map((l) => l.name));
  const countsByLabel: Record<string, number> = {};
  for (const l of card.labels) countsByLabel[l.name] = 0;

  let invalidLabelCount = 0;
  let sentinelCount = 0;
  let hardLeakCount = 0;
  let hardExcludedCount = 0;
  let unresolvedGuardCount = 0;

  for (const row of eligibleRows) {
    const labels = Array.isArray(row.final_label) ? row.final_label : [row.final_label];
    for (const lb of labels) {
      if (lb === "-1") sentinelCount++;
      if (!validLabelSet.has(lb)) {
        invalidLabelCount++;
      } else {
        countsByLabel[lb] = (countsByLabel[lb] ?? 0) + 1;
      }
    }
    if (row.leak_check.exact_eval_match || row.leak_check.max_eval_ngram8_jaccard >= 0.8) {
      hardLeakCount++;
    }
    if (row.leak_check.hard_excluded_reason) {
      hardExcludedCount++;
    }
    if (
      card.guard_mode === "safety_filter" &&
      row.guard_verdict.status === "flagged" &&
      !row.guard_verdict.adjudicated_by_user
    ) {
      unresolvedGuardCount++;
    }
  }

  const populatedLabels = Object.values(countsByLabel).filter((c) => c > 0).length;
  const minLabelCount = Math.min(...Object.values(countsByLabel), Infinity);

  const gates: ExportGateCheck[] = [
    {
      id: "min_rows",
      severity: "hard",
      passed: eligibleRows.length >= 4,
      label: "Minimum exportable rows (>= 4 for train + validation split)",
      detail: `${eligibleRows.length} eligible rows (${keptHuman.length} human-kept, ${autoCandidates.length} model-judge auto-accepted).`,
    },
    {
      id: "min_two_labels",
      severity: "hard",
      passed: card.task_mode === "multi_label" ? populatedLabels >= 1 : populatedLabels >= 2,
      label: "At least 2 populated labels for single-label Halo head",
      detail: `${populatedLabels} of ${card.labels.length} labels have >= 1 row.`,
    },
    {
      id: "valid_labels_no_sentinel",
      severity: "hard",
      passed: invalidLabelCount === 0 && sentinelCount === 0,
      label: "All labels valid & zero '-1' Halo unlabeled sentinels",
      detail: `${invalidLabelCount} out-of-set labels, ${sentinelCount} '-1' sentinels.`,
    },
    {
      id: "zero_hard_leaks",
      severity: "hard",
      passed: hardLeakCount === 0 && hardExcludedCount === 0,
      label: "Zero sealed-eval leaks (exact / 8-gram >= 0.8) & zero hard-excluded rows",
      detail: `${hardLeakCount} near-eval leaks, ${hardExcludedCount} hard-excluded rows in export set.`,
    },
    {
      id: "guard_adjudicated",
      severity: "hard",
      passed: unresolvedGuardCount === 0,
      label:
        card.guard_mode === "label_agreement_signal"
          ? "White Circle Guard active as label-agreement signal (hard exclusions enforced)"
          : "Zero unresolved White Circle Guard flags in kept set",
      detail:
        card.guard_mode === "label_agreement_signal"
          ? "Safety-classifier mode: Guard flags confirm unsafe label agreement; minors-sexual/PII remain hard-excluded."
          : `${unresolvedGuardCount} unresolved Guard flags.`,
    },
    {
      id: "per_label_50_soft",
      severity: "warning",
      passed: Number.isFinite(minLabelCount) && minLabelCount >= 50,
      label: "Recommended minimum >= 50 rows per label",
      detail: `Smallest label currently has ${Number.isFinite(minLabelCount) ? minLabelCount : 0} rows.`,
    },
    {
      id: "review_provenance_soft",
      severity: "warning",
      passed: reviewMode === "owner",
      label: "Human owner review provenance",
      detail:
        reviewMode === "owner"
          ? "All exported rows reviewed by owner (review_mode.txt = owner)."
          : 'Includes model-judge threshold rows — DATASET_CARD.md will honestly disclose "reviewed by model judges", never human labels.',
    },
  ];

  const canExport = gates.filter((g) => g.severity === "hard").every((g) => g.passed);
  return { canExport, eligibleRows, reviewMode, countsByLabel, gates };
}

export function renderPartnersMd(
  telemetry: PartnerTelemetry,
  mode: "live" | "mock",
  includeCompetition: boolean,
): string {
  const isMock = mode === "mock";
  const orRan = !isMock && telemetry.openrouter_writer_calls + telemetry.openrouter_judge_calls > 0;
  const wcRan = !isMock && telemetry.whitecircle_ran && telemetry.whitecircle_screens > 0;
  return `# Platforms & Partners Used

${includeCompetition ? "> Prepared for the **Halo Competition** — listing strictly services that actually ran.\n" : ""}
- **Execution mode:** \`${mode}\`${isMock ? " (local standalone simulation — partner APIs did NOT run; connect Live L1 backend before claiming partner tracks)" : ""}

| Partner | Ran | Calls / Screens | Tokens | Estimated Cost | Notes |
|---|---:|---:|---:|---:|---|
| **Lovable** | ${isMock ? "false (local preview; import to Lovable in owner account)" : "yes (UI front end)"} | 1 studio session | — | $0.00 | Zero API keys in client; owner builds/publishes in owner account |
| **OpenRouter** | ${orRan ? "yes" : isMock ? "false (mock simulation)" : "false"} | ${telemetry.openrouter_writer_calls} writer + ${telemetry.openrouter_judge_calls} blind judge | ${telemetry.openrouter_tokens.toLocaleString()} | $${telemetry.openrouter_cost_usd.toFixed(2)} | Free open-weight models only (Apache-2.0/MIT writers; >=3 disjoint-family judges); paid models disabled as Roadmap |
| **White Circle** | ${wcRan ? "yes" : isMock ? "false (mock simulation)" : "false"} | ${telemetry.whitecircle_screens} screens (${telemetry.whitecircle_flags} flags) | — | — | ${wcRan ? "Guard screening + exported policies.json in create_whitecircle_policies.py format" : "policies.json pack exported; live Guard screening requires server-side WHITECIRCLE_API_KEY"} |
`;
}
