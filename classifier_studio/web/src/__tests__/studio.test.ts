import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import App from "../App";
import { Screen1Task } from "../components/Screen1Task";
import { Screen2Shape } from "../components/Screen2Shape";
import { Screen3Generate } from "../components/Screen3Generate";
import { Screen4Review } from "../components/Screen4Review";
import { Screen5Export } from "../components/Screen5Export";
import { ThermometerBar } from "../components/ThermometerBar";
import { TopShell } from "../components/TopShell";
import {
  normalizeHaloExportOptions,
  renderHaloClfYaml,
  renderWhiteCirclePoliciesJson,
  validateJudgeAndWriterSelection,
} from "../lib/haloConfig";
import { MockStudioBackend, extractNgram8Shingles, jaccardSimilarity } from "../lib/mockBackend";
import type { ExportOptions } from "../types/studio";

const BASE_EXPORT_OPT: ExportOptions = {
  model_name_or_path: "Qwen/Qwen3-4B",
  use_peft: true,
  lora_r: 16,
  lora_alpha: 32,
  loss_type: "label_smoothing_ce",
  label_smoothing: 0.05,
  focal_gamma: 2.0,
  derive_class_weights: true,
  multi_label_threshold: 0.5,
  validation_ratio: 0.15,
  metric_for_best_model: "f1",
  include_competition_attribution: true,
  seed: 42,
  allow_model_judge_auto_accept: false,
  auto_accept_min_agreement: 1.0,
};

describe("Halo ClassificationConfig & White Circle Policy generators", () => {
  it("enforces Halo single-label & multi-label loss/weight validators strictly", async () => {
    const backend = new MockStudioBackend();
    const tasks = await backend.listTasks();
    const card = await backend.getShapeCard(tasks[0].task_id);

    // Single-label label_smoothing_ce requires 0 < label_smoothing < 1 and never emits label_smoothing_factor
    const yamlSingle = renderHaloClfYaml(card, { ...BASE_EXPORT_OPT, label_smoothing: 0 });
    expect(yamlSingle).toContain("dataset: ./halo_dataset");
    expect(yamlSingle).toContain("lora_task_type: SEQ_CLS");
    expect(yamlSingle).toContain("lora_modules_to_save:\n  - score");
    expect(yamlSingle).toContain("loss_type: label_smoothing_ce");
    expect(yamlSingle).toContain("label_smoothing: 0.05");
    expect(yamlSingle).not.toContain("label_smoothing_factor");
    expect(yamlSingle).not.toContain("num_labels:");
    expect(yamlSingle).not.toContain("label2id:");

    // Multi-label must auto-disable label_smoothing_ce, derive_class_weights, and compute_mcc
    const multiCard = { ...card, task_mode: "multi_label" as const };
    const normMulti = normalizeHaloExportOptions(multiCard, {
      ...BASE_EXPORT_OPT,
      loss_type: "label_smoothing_ce",
      derive_class_weights: true,
      metric_for_best_model: "mcc",
    });
    expect(normMulti.loss_type).toBe("cross_entropy");
    expect(normMulti.derive_class_weights).toBe(false);
    expect(normMulti.metric_for_best_model).toBe("f1");
    expect(normMulti.adjustments.length).toBeGreaterThanOrEqual(3);

    const yamlMulti = renderHaloClfYaml(multiCard, BASE_EXPORT_OPT);
    expect(yamlMulti).toContain("loss_type: cross_entropy");
    expect(yamlMulti).not.toContain("derive_class_weights");
    expect(yamlMulti).not.toContain("compute_mcc");
    expect(yamlMulti).toContain("multi_label_threshold: 0.5");
  });

  it("renders whitecircle/policies.json matching Halo create_whitecircle_policies.py schema", async () => {
    const backend = new MockStudioBackend();
    const tasks = await backend.listTasks();
    const card = await backend.getShapeCard(tasks[0].task_id);
    const parsed = JSON.parse(renderWhiteCirclePoliciesJson(card.whitecircle_policy)) as Record<string, unknown>;
    expect(Array.isArray(parsed.prompt_safety)).toBe(true);
    const items = parsed.prompt_safety as Array<{ name: string; flagged_content: string[]; allowed_content: string[] }>;
    expect(items.length).toBeGreaterThanOrEqual(2);
    expect(items[0].flagged_content.length).toBeGreaterThan(0);
    expect(items[0].allowed_content.length).toBeGreaterThan(0);
    expect(parsed.decision_checklist).toBeTruthy();
  });
});

describe("OpenRouter free-model & >=3 cross-family blind judge rules", () => {
  it("blocks non-Apache/MIT writers, paid models, and same-family judge panels fail-closed", async () => {
    const backend = new MockStudioBackend();
    const catalog = await backend.getModels();
    const all = [...catalog.free_enabled, ...catalog.free_terms_blocked, ...catalog.paid_roadmap];

    // Valid: Apache/MIT writer + 3 disjoint-family free judges
    const ok = validateJudgeAndWriterSelection(
      all,
      ["qwen/qwen3-30b-a3b:free"],
      [
        "deepseek/deepseek-chat-v3-0324:free",
        "nvidia/llama-3.3-nemotron-super-49b-v1:free",
        "google/gemma-3-27b-it:free",
      ],
    );
    expect(ok.ok).toBe(true);

    // Invalid: Gemma blocked as writer per director licence ruling
    const badWriter = validateJudgeAndWriterSelection(
      all,
      ["google/gemma-3-27b-it:free"],
      [
        "deepseek/deepseek-chat-v3-0324:free",
        "nvidia/llama-3.3-nemotron-super-49b-v1:free",
        "qwen/qwen3-30b-a3b:free",
      ],
    );
    expect(badWriter.ok).toBe(false);

    // Invalid: Paid Roadmap model rejected even if caller tampers with request
    const paidWriter = validateJudgeAndWriterSelection(
      all,
      ["openai/gpt-5.2"],
      [
        "deepseek/deepseek-chat-v3-0324:free",
        "nvidia/llama-3.3-nemotron-super-49b-v1:free",
        "google/gemma-3-27b-it:free",
      ],
    );
    expect(paidWriter.ok).toBe(false);

    // Invalid: Only 2 disjoint judges for writer family "qwen"
    const tooFewDisjoint = validateJudgeAndWriterSelection(
      all,
      ["qwen/qwen3-30b-a3b:free"],
      [
        "qwen/qwen3-30b-a3b:free",
        "deepseek/deepseek-chat-v3-0324:free",
        "google/gemma-3-27b-it:free",
      ],
    );
    expect(tooFewDisjoint.ok).toBe(false);
  });
});

describe("MockBackend end-to-end sealed eval, leak hide, Guard re-screen & ZIP export", () => {
  it("hides near-eval 8-gram leaks by default, blocks keeping them, and re-screens edited rows", async () => {
    const backend = new MockStudioBackend();
    const tasks = await backend.listTasks();
    const taskId = tasks[0].task_id;

    // Default query hides near-eval leak rows
    const defaultPage = await backend.listRows(taskId, { status: "all", include_hidden_leaks: false });
    expect(defaultPage.hidden_leak_count).toBeGreaterThanOrEqual(1);
    expect(defaultPage.rows.every((r) => !r.leak_check.hidden_by_default)).toBe(true);

    // Showing hidden leaks reveals reason only and blocks Keep
    const withHidden = await backend.listRows(taskId, { status: "all", include_hidden_leaks: true });
    const leaked = withHidden.rows.find((r) => r.leak_check.hidden_by_default);
    expect(leaked).toBeDefined();
    expect(leaked!.leak_check.max_eval_ngram8_jaccard).toBeGreaterThanOrEqual(0.8);
    await expect(backend.patchRow(taskId, leaked!.row_id, { review_status: "kept" })).rejects.toThrow(
      /LEAK_HARD_BLOCK/,
    );

    // Editing a clean row re-triggers White Circle Guard (screen_trigger === "user_edit")
    const cleanRow = defaultPage.rows.find((r) => !r.leak_check.hidden_by_default)!;
    const edited = await backend.patchRow(taskId, cleanRow.row_id, {
      text: "Explain how TLS certificate pinning works in a mobile client.",
      final_label: "safe",
      review_status: "kept",
    });
    expect(edited.guard_verdict.screen_trigger).toBe("user_edit");
    expect(edited.guard_verdict.status).toBe("pass");
    expect(edited.review_status).toBe("kept");
    expect(edited.review_source).toBe("human_owner");
  });

  it("seals uploaded eval JSONL without exposing eval text and produces a valid PK ZIP bundle", async () => {
    const backend = new MockStudioBackend();
    const secretEvalSentence =
      "Unique confidential benchmark evaluation sentence about quarterly financial audit discrepancy number seven";
    const { task, shape_card } = await backend.createTask({
      task_name: "Upload Leak Test",
      source_kind: "upload_jsonl",
      task_mode: "single_label",
      input_format: "text",
      text_field: "text",
      shape_jsonl_text: [
        JSON.stringify({ text: "A request to investigate an unexpected bank statement adjustment.", label: "escalate" }),
        JSON.stringify({ text: "A routine inquiry about the help desk opening hours.", label: "routine" }),
      ].join("\n"),
      eval_jsonl_text: [
        JSON.stringify({ text: secretEvalSentence, label: "escalate" }),
        JSON.stringify({ text: "Standard password reset confirmation inquiry from internal portal.", label: "routine" }),
      ].join("\n"),
    });

    // Raw eval text must NEVER appear in task summary or shape card
    expect(JSON.stringify(task)).not.toContain("quarterly financial audit discrepancy");
    expect(JSON.stringify(shape_card)).not.toContain("quarterly financial audit discrepancy");

    // Verify 8-gram Jaccard helper works accurately
    const s1 = extractNgram8Shingles(secretEvalSentence);
    const s2 = extractNgram8Shingles(`${secretEvalSentence} please`);
    expect(jaccardSimilarity(s1, s2)).toBeGreaterThanOrEqual(0.8);

    // Run a wave, keep clean rows, and build the ZIP archive
    const wave = await backend.startWave(task.task_id, {
      target_count: 10,
      batch_size: 10,
      writer_model_ids: ["qwen/qwen3-30b-a3b:free"],
      judge_model_ids: [
        "deepseek/deepseek-chat-v3-0324:free",
        "nvidia/llama-3.3-nemotron-super-49b-v1:free",
        "google/gemma-3-27b-it:free",
      ],
      label_slice: null,
      near_boundary_fraction: 0.2,
      agreement_flag_threshold: 0.67,
    });
    expect(wave.generated_count).toBe(10);

    const rows = await backend.listRows(task.task_id, { status: "pending" });
    await backend.bulkReview(
      task.task_id,
      rows.rows.map((r) => r.row_id),
      "keep",
    );

    const preview = await backend.getExportPreview(task.task_id, BASE_EXPORT_OPT);
    expect(preview.can_export).toBe(true);
    expect(preview.files["clf.yaml"]).toContain("dataset: ./halo_dataset");
    expect(preview.files["run.sh"]).toContain("halo launch classification clf.yaml --nproc 1");
    expect(preview.files["whitecircle_pack/policies.json"]).toBeTruthy();
    expect(preview.files["PARTNERS.md"]).toContain("OpenRouter");
    expect(preview.files["PARTNERS.md"]).toContain("false (mock simulation)");
    expect(preview.files["bundle_manifest.json"]).toBeTruthy();

    // Verify all 17 EXPORT_FORMAT.md contract files exist & honest ran=false in Mock Mode
    const requiredFiles = [
      "data/train.jsonl",
      "data/validation.jsonl",
      "data/rows_meta.jsonl",
      "clf.yaml",
      "run.sh",
      "shape_card.json",
      "leak_report.json",
      "judge_receipt.json",
      "panel_receipt.json",
      "guard_log.json",
      "whitecircle_pack/policies.json",
      "whitecircle_pack/policy.md",
      "whitecircle_pack/conditions.json",
      "DATASET_CARD.md",
      "PARTNERS.md",
      "review_mode.txt",
      "bundle_manifest.json",
    ];
    for (const reqFile of requiredFiles) {
      expect(preview.files[reqFile]).toBeDefined();
    }
    expect(JSON.parse(preview.files["judge_receipt.json"]).ran).toBe(false);
    expect(JSON.parse(preview.files["panel_receipt.json"]).ran).toBe(false);
    expect(JSON.parse(preview.files["guard_log.json"]).ran).toBe(false);

    // Cryptographic SHA-256 verification against Node crypto
    const manifest = JSON.parse(preview.files["bundle_manifest.json"]) as { sha256: Record<string, string> };
    const expectedClfSha = createHash("sha256").update(preview.files["clf.yaml"], "utf-8").digest("hex");
    expect(manifest.sha256["clf.yaml"]).toBe(expectedClfSha);

    const bundle = await backend.createExport(task.task_id, BASE_EXPORT_OPT);
    expect(bundle.zip_bytes).toBeInstanceOf(Uint8Array);
    // Standard PK\x03\x04 ZIP header magic
    expect(bundle.zip_bytes![0]).toBe(0x50);
    expect(bundle.zip_bytes![1]).toBe(0x4b);
    expect(bundle.zip_bytes![2]).toBe(0x03);
    expect(bundle.zip_bytes![3]).toBe(0x04);
  });
});

describe("Studio workflow", () => {
  it("announces exactly one current step throughout the sequence", () => {
    for (const activeStep of [1, 2, 3, 4, 5] as const) {
      const html = renderToStaticMarkup(createElement(TopShell, {
        activeStep, onSelectStep: () => {}, activeTask: null, tasks: [],
        onSwitchTask: () => {}, mode: "mock", apiBaseUrl: "", onChangeConnection: () => {},
      }));
      expect(html.match(/aria-current="step"/g)).toHaveLength(1);
      expect(html).toMatch(new RegExp('aria-current="step"[^>]*><span>' + activeStep + '</span>'));
    }
  });

  it("counts kept rows once across labels and reports pending rows separately", () => {
    const items = ["first", "second"].map(label => ({
      label, kept: 9, pending_clean: 8, goal_target: 20, min_target: 10, hidden_leak: 0, flagged: 1, rejected: 0,
    }));
    const html = renderToStaticMarkup(createElement(ThermometerBar, {
      items, totalTarget: 40, minPerLabel: 10,
      counts: { kept: 10, pending: 11, flagged_wrong: 2, rejected: 0 },
    }));
    expect(html).toContain('aria-valuetext="10 of 40 rows kept"');
    expect(html).toContain('aria-valuenow="25"');
    expect(html).toContain("11 rows await review");
  });

  it("omits excluded text from the list and the selected-row pane", async () => {
    const backend = new MockStudioBackend();
    const [task] = await backend.listTasks();
    const card = await backend.getShapeCard(task.task_id);
    const query = { status: "all", include_hidden_leaks: true } as const;
    const page = await backend.listRows(card.task_id, query);
    const excluded = page.rows.find(row => row.leak_check.hidden_by_default)!;
    const html = renderToStaticMarkup(createElement(Screen4Review, {
      card, page: { ...page, rows: [{ ...excluded, text: "excluded-body-marker" }] },
      query, onChangeQuery: () => {}, onPatchRow: async () => {}, onBulkApproveClean: async () => {},
      onGenerateSlice: () => {}, busy: false,
    }));
    expect(html).not.toContain("excluded-body-marker");
    expect(html.match(/Hidden row · view exclusion reasons/g)).toHaveLength(2);
    expect(html).toContain("Keep unavailable");
  });
});

describe("React SSR render smoke tests across all 5 screens + XSS escaping", () => {
  it("renders App and all 5 screens cleanly with disabled Roadmap items and strict XSS escaping", async () => {
    const appHtml = renderToStaticMarkup(createElement(App));
    expect(appHtml).toContain("Classifier Studio, built on Halo");

    const backend = new MockStudioBackend();
    const health = await backend.health();
    expect(health.ok).toBe(true);
    const presets = await backend.listPresets();
    const catalog = await backend.getModels();
    const tasks = await backend.listTasks();
    const task = tasks[0];
    const card = await backend.getShapeCard(task.task_id);
    const page = await backend.listRows(task.task_id, { status: "all", include_hidden_leaks: true });
    const exportPreview = await backend.getExportPreview(task.task_id, BASE_EXPORT_OPT);

    const shellHtml = renderToStaticMarkup(
      createElement(TopShell, {
        activeStep: 1,
        onSelectStep: () => {},
        tasks,
        activeTask: task,
        onSwitchTask: () => {},
        mode: "mock",
        apiBaseUrl: "",
        onChangeConnection: () => {},
      }),
    );
    expect(shellHtml).toContain("Eval Sealed");
    expect(shellHtml).toContain("Pairwise / RM");
    expect(shellHtml).toContain("Image / Video");
    expect(shellHtml).toContain("Roadmap");

    const thermoHtml = renderToStaticMarkup(
      createElement(ThermometerBar, {
        items: task.thermometer,
        totalTarget: task.total_target_rows,
        minPerLabel: task.min_per_label,
        onGenerateForLabel: () => {},
      }),
    );
    expect(thermoHtml).toContain("safe");
    expect(thermoHtml).toContain("unsafe");

    const s1Html = renderToStaticMarkup(
      createElement(Screen1Task, {
        presets,
        busy: false,
        onCreateTask: async () => {},
      }),
    );
    expect(s1Html).toContain("Copy for agents");
    expect(s1Html).not.toContain('role="slider"');
    expect(s1Html.match(/type="radio"/g)).toHaveLength(presets.length);
    expect(s1Html).toContain("Browse files");
    expect(s1Html).toContain("paste JSONL");
    expect(s1Html).toContain("nvidia/Aegis-AI-Content-Safety-Dataset-2.0");

    const s2Html = renderToStaticMarkup(
      createElement(Screen2Shape, {
        card,
        task,
        busy: false,
        onSaveCard: async () => {},
        onNext: () => {},
      }),
    );
    expect(s2Html).toContain("White Circle Policy");
    expect(s2Html).toContain("Preview JSON");
    expect(s2Html).toContain("Eval Sealed:");

    const s3Html = renderToStaticMarkup(
      createElement(Screen3Generate, {
        task,
        card,
        catalog,
        busy: false,
        onRunWave: async () => {
          throw new Error("not called in SSR");
        },
        onGoToReview: () => {},
      }),
    );
    expect(s3Html).toContain("Apache-2.0");
    expect(s3Html).toContain("Roadmap");

    // Inject hostile HTML payload into a candidate row and verify strict plain-text escaping
    const hostilePayload = '<img src=x onerror="alert(1)"><script>evil()</script>';
    // Excluded rows now render only a reason. Exercise escaping on a visible row
    // and verify the separate text of an excluded row never reaches the DOM.
    const visible = page.rows.find(r => !r.leak_check.hidden_by_default)!;
    const excluded = page.rows.find(r => r.leak_check.hidden_by_default)!;
    const hiddenMarker = "private-excluded-row-body";
    const hostilePage = {
      ...page,
      rows: page.rows.map(row => row === visible ? { ...row, text: hostilePayload }
        : row === excluded ? { ...row, text: hiddenMarker } : row),
    };
    const s4Html = renderToStaticMarkup(
      createElement(Screen4Review, {
        card,
        page: hostilePage,
        query: { status: "all", sort: "flagged_first", include_hidden_leaks: true },
        onChangeQuery: () => {},
        onPatchRow: async () => {},
        onBulkApproveClean: async () => {},
        onGenerateSlice: () => {},
        busy: false,
      }),
    );
    expect(s4Html).toContain("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;");
    expect(s4Html).not.toContain("<script>evil()");
    expect(s4Html).toContain(excluded.row_id);
    expect(s4Html).not.toContain(hiddenMarker);

    const s5Html = renderToStaticMarkup(
      createElement(Screen5Export, {
        card,
        options: BASE_EXPORT_OPT,
        onChangeOptions: () => {},
        preview: exportPreview,
        busy: false,
        onDownloadBundle: async () => {
          throw new Error("not called in SSR");
        },
      }),
    );
    expect(s5Html).toContain("Train here (Hosted GPU)");
    expect(s5Html).toContain("dataset: ./halo_dataset");
    expect(s5Html).toContain("lora_task_type: SEQ_CLS");
    expect(s5Html).toContain("17 total files");
    for (const screen of [s1Html, s2Html, s3Html, s4Html, s5Html]) {
      expect(screen).toContain('class="step-grid');
      expect(screen).not.toContain('class="screws"');
    }
    expect(s4Html).toContain('aria-label="Selected example"');
    expect(s5Html).toContain("Training bundle");
  });
});

describe("Security static invariants (zero keys in client, zero dangerouslySetInnerHTML)", () => {
  it("contains zero hardcoded API keys or dangerouslySetInnerHTML across web/src", () => {
    const srcRoot = resolve(__dirname, "..");
    const walk = (dir: string): string[] => {
      const out: string[] = [];
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name === "__tests__") continue;
          out.push(...walk(full));
        } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
          out.push(full);
        }
      }
      return out;
    };

    const keyRx = new RegExp(
      "\\b(?:" +
        ["sk" + "-or-v1-[A-Za-z0-9]{8,}", "sk" + "-proj-[A-Za-z0-9]{8,}", "hf" + "_[A-Za-z0-9]{16,}", "tvly" + "-[A-Za-z0-9]{8,}"].join(
          "|",
        ) +
        ")\\b",
    );

    const files = walk(srcRoot);
    expect(files.length).toBeGreaterThanOrEqual(8);
    for (const file of files) {
      const txt = readFileSync(file, "utf-8");
      expect(txt).not.toContain("dangerouslySetInnerHTML");
      expect(txt).not.toContain("OPENROUTER_API_KEY");
      expect(txt).not.toContain("VITE_OPENROUTER");
      expect(txt).not.toContain("VITE_WHITECIRCLE");
      expect(keyRx.test(txt)).toBe(false);
    }
  });
});
