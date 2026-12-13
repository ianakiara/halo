export const COPY_FOR_AGENTS_TEMPLATE = `# Halo Classification Dataset Upload Template

Produce two UTF-8 JSONL files: \`eval.jsonl\` (held private/sealed; used ONLY to extract task shape and leak fingerprints) and optionally \`train.jsonl\`.

## Exact Row Format (Halo ClassificationTrainer)
Use EITHER \`prompt\` (chat messages list) OR \`text\` (plain string, wrapped as one user turn), plus \`label\`:

- Single-label (\`label\` is a non-empty string; >= 2 distinct labels required; NEVER use "-1" or -1):
  {"prompt": [{"role": "user", "content": "Customer asks to cancel invoice #4821 after duplicate charge."}], "label": "billing_refund"}
  {"text": "User reports a 502 error when exporting CSV reports.", "label": "bug_report"}

- Multi-label (\`label\` is a list of strings; omit unlabeled items rather than using "-1"):
  {"text": "A witty sci-fi thriller set on Mars.", "label": ["sci-fi", "thriller"]}

## Strict Rules
1. Use consistent canonical label strings (lowercase snake_case recommended; Halo sorts strings deterministically to derive label2id).
2. Keep <= 10 labels for v1 decision tasks.
3. No personal data (PII), secrets, or real customer credentials.
4. Keep \`eval.jsonl\` strictly separate from any generation prompt; never leak eval rows into \`train.jsonl\`.
5. Keep each example within your target \`max_length\` (default 1024-2048 tokens; Halo truncates longer documents at tokenization).
6. For safety classification tasks, rows must be user requests only (never harmful answers or operational detail); hard-exclude sexual content involving minors and real-person PII.
`;

export const WHITECIRCLE_SYNC_CMD =
  'WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies \\\n  --environment-id <your_environment_id> \\\n  --policies whitecircle_pack/policies.json \\\n  --dry-run';
