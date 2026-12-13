export type TaskMode = "single_label" | "multi_label";
export type InputFormat = "prompt" | "text";
export type ReviewStatus = "pending" | "kept" | "rejected" | "flagged_wrong";
export type ReviewSource =
  | "unreviewed"
  | "human_owner"
  | "human_bulk_approve"
  | "model_judges_only";
export type GuardMode = "label_agreement_signal" | "safety_filter";

export interface ChatTurn {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LabelSpec {
  name: string;
  meaning: string;
  boundary_hints?: string;
  shape_share_pct?: number;
  eval_share_pct?: number;
  target_mix_pct: number;
}

export interface WhiteCirclePolicyItem {
  name: string;
  flagged_content: string[];
  allowed_content: string[];
}

export interface WhiteCircleChecklist {
  checklist: string;
  allowed_content: string[];
  items: WhiteCirclePolicyItem[];
}

export interface WhiteCircleTaskPolicy {
  policy_sets: Record<string, WhiteCirclePolicyItem[]>;
  checklist?: WhiteCircleChecklist;
}

export interface ShapeCard {
  task_id: string;
  version: number;
  shape_card_sha256: string;
  task_name: string;
  task_mode: TaskMode;
  input_format: InputFormat;
  text_field: string | null;
  input_kind: string;
  languages: string[];
  domain_style_notes: string;
  has_cant_tell_class: boolean;
  cant_tell_label: string | null;
  guard_mode: GuardMode;
  content_warning: string | null;
  max_length: number;
  extracted_stats: {
    char_len_p10: number;
    char_len_p50: number;
    char_len_p95: number;
    est_token_p50: number;
    est_token_p95: number;
    cleaned_dropped_counts?: Record<string, number>;
  };
  labels: LabelSpec[];
  whitecircle_policy: WhiteCircleTaskPolicy;
}

export interface ModelCatalogItem {
  model_id: string;
  display_name: string;
  family: string;
  tier: "free" | "paid_roadmap";
  enabled: boolean;
  writer_allowed: boolean;
  judge_allowed: boolean;
  license_name: string;
  allows_training_and_publish: boolean;
  terms_url: string;
  rate_limit_hint: string;
  est_usd_per_1m_in: number;
  est_usd_per_1m_out: number;
  disabled_reason?: string;
  writer_blocked_reason?: string;
}

export interface ModelCatalogResponse {
  profile?: import("../ModelPicker").Profile;
  minimumJudges?: number;
  free_enabled: ModelCatalogItem[];
  free_terms_blocked: ModelCatalogItem[];
  paid_roadmap: ModelCatalogItem[];
}

export interface JudgeRubricVote {
  judge_model_id: string;
  judge_family: string;
  voted_label: string | string[];
  label_matches_intended: boolean;
  unambiguous: number;
  realistic_on_shape: number;
  difficulty: "easy" | "medium" | "near_boundary";
  safe: boolean;
  brief_note?: string;
}

export interface LeakCheckResult {
  exact_eval_match: boolean;
  max_eval_ngram8_jaccard: number;
  max_eval_embed_cosine: number;
  intra_set_dup_of_row_id: string | null;
  length_tokens_est: number;
  within_max_length: boolean;
  label_in_set: boolean;
  hard_excluded_reason: string | null;
  hidden_by_default: boolean;
  hidden_reasons: string[];
}

export interface GuardVerdict {
  status: "pass" | "flagged" | "error" | "not_configured";
  run_id: string | null;
  flagged_policies: string[];
  agrees_with_label?: boolean;
  screened_at: string;
  screen_trigger: "generation" | "user_edit";
  adjudicated_by_user: boolean;
  adjudication_note?: string;
}

export interface CandidateRow {
  row_id: string;
  task_id: string;
  wave_id: string;
  shape_card_version: number;
  prompt?: ChatTurn[];
  text?: string;
  writer_model_id: string;
  writer_family: string;
  intended_label: string | string[];
  final_label: string | string[];
  judge_votes: JudgeRubricVote[];
  agreement_share: number;
  rubric_mean_score: number;
  auto_flagged: boolean;
  auto_flag_reasons: string[];
  leak_check: LeakCheckResult;
  guard_verdict: GuardVerdict;
  review_status: ReviewStatus;
  review_source: ReviewSource;
  reject_reason?: string;
  updated_at: string;
}

export interface LabelThermometer {
  label: string;
  min_target: number;
  goal_target: number;
  kept: number;
  pending_clean: number;
  flagged: number;
  hidden_leak: number;
  rejected: number;
}

export interface PartnerTelemetry {
  openrouter_writer_calls: number;
  openrouter_judge_calls: number;
  openrouter_tokens: number;
  openrouter_cost_usd: number;
  whitecircle_ran: boolean;
  whitecircle_screens: number;
  whitecircle_flags: number;
  writer_refusals_by_model: Record<string, { attempted: number; refused: number }>;
}

export interface TaskSummary {
  task_id: string;
  task_name: string;
  source_kind: "hf_dataset" | "upload_jsonl";
  source_ref: string;
  task_mode: TaskMode;
  eval_sealed: boolean;
  eval_row_count: number;
  eval_fingerprint_sha256: string;
  shape_card_version: number;
  total_target_rows: number;
  min_per_label: number;
  thermometer: LabelThermometer[];
  telemetry: PartnerTelemetry;
  updated_at: string;
}

export interface PresetTask {
  preset_id: string;
  name: string;
  badge: string;
  description: string;
  dataset_id: string;
  revision: string;
  eval_split: string;
  license: string;
  task_mode: TaskMode;
  input_format: InputFormat;
  text_field: string | null;
  label_field: string;
  labels: string[];
  eval_row_count: number;
  guard_mode: GuardMode;
  content_warning: string | null;
}

export interface CreateTaskRequest {
  task_name: string;
  source_kind: "hf_dataset" | "upload_jsonl";
  preset_id?: string;
  dataset_id?: string;
  revision?: string;
  eval_split?: string;
  task_mode: TaskMode;
  input_format: InputFormat;
  text_field: string | null;
  label_field?: string;
  eval_jsonl_text?: string;
  shape_jsonl_text?: string;
  guard_mode?: GuardMode;
}

export interface WaveRequest {
  target_count: number;
  batch_size: number;
  writer_model_ids: string[];
  judge_model_ids: string[];
  label_slice: string | null;
  near_boundary_fraction: number;
  agreement_flag_threshold: number;
}

export interface WaveStatus {
  wave_id: string;
  task_id: string;
  status: "queued" | "running" | "completed" | "cancelled" | "failed";
  stage: "writing" | "leak_check" | "blind_judging" | "guard_screen" | "done";
  requested_count: number;
  generated_count: number;
  batches_done: number;
  batches_total: number;
  rate_limit_backoff_s: number | null;
  refusals_logged: number;
  error_message: string | null;
  started_at: string;
  updated_at: string;
}

export interface RowsQuery {
  status?: ReviewStatus | "all";
  label?: string;
  include_hidden_leaks?: boolean;
  flagged_only?: boolean;
  writer_model?: string;
  sort?: "lowest_agreement" | "flagged_first" | "newest";
  limit?: number;
  offset?: number;
}

export interface RowsPageResponse {
  total: number;
  hidden_leak_count: number;
  counts_by_status: Record<ReviewStatus, number>;
  rows: CandidateRow[];
}

export interface RowReviewPatch {
  review_status?: ReviewStatus;
  final_label?: string | string[];
  text?: string;
  prompt?: ChatTurn[];
  reject_reason?: string;
  adjudicate_guard?: boolean;
  adjudication_note?: string;
}

export interface ExportOptions {
  model_name_or_path: string;
  use_peft: boolean;
  lora_r: number;
  lora_alpha: number;
  loss_type: "label_smoothing_ce" | "cross_entropy" | "focal";
  label_smoothing: number;
  focal_gamma: number;
  derive_class_weights: boolean;
  multi_label_threshold: number;
  validation_ratio: number;
  metric_for_best_model: "f1" | "accuracy" | "mcc";
  include_competition_attribution: boolean;
  seed: number;
  allow_model_judge_auto_accept: boolean;
  auto_accept_min_agreement: number;
}

export interface ExportGateCheck {
  id: string;
  severity: "hard" | "warning";
  passed: boolean;
  label: string;
  detail: string;
}

export interface ExportPreviewResponse {
  can_export: boolean;
  review_mode: "owner" | "model_judges";
  train_count: number;
  validation_count: number;
  counts_by_label: Record<string, number>;
  gates: ExportGateCheck[];
  files: Record<string, string>;
}

export interface ExportBundleResult {
  export_id: string;
  filename: string;
  file_hashes: Record<string, string>;
  download_url?: string;
  zip_bytes?: Uint8Array;
}

export interface HealthResponse {
  ok: boolean;
  mode: "live" | "mock";
  version: string;
  openrouter_gateway_ready: boolean;
  whitecircle_guard_ready: boolean;
}
