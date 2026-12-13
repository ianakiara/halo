import { createElement, isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, it, vi } from "vitest";
import App from "../App";
import { format } from "../components/Controls";
import { Screen1Task } from "../components/Screen1Task";
import { Screen2Shape } from "../components/Screen2Shape";
import { Screen3Generate } from "../components/Screen3Generate";
import { Screen4Review } from "../components/Screen4Review";
import { TopShell } from "../components/TopShell";
import { LiveHttpStudioClient } from "../lib/api";
import { MockStudioBackend } from "../lib/mockBackend";
import type { CreateTaskRequest, WaveRequest, WaveStatus } from "../types/studio";

type Hooks = Pick<typeof import("react"), "useState" | "useEffect" | "useCallback" | "useRef">;
const renderHooks = vi.hoisted(() => ({ current: null as Hooks | null }));
vi.mock("react", async importOriginal => {
  const react = await importOriginal<typeof import("react")>();
  return {
    ...react,
    useState: ((...args: [unknown]) => (renderHooks.current ?? react).useState(...args)) as Hooks["useState"],
    useEffect: ((...args: Parameters<Hooks["useEffect"]>) => (renderHooks.current ?? react).useEffect(...args)),
    useCallback: ((...args: Parameters<Hooks["useCallback"]>) => (renderHooks.current ?? react).useCallback(...args)),
    useRef: ((initial: unknown) => (renderHooks.current ?? react).useRef(initial)) as Hooks["useRef"],
  };
});

// Run App's state and effects without a DOM or a test renderer dependency.
// Child components still use React's server renderer for markup assertions.
function mountView(view: () => ReactNode) {
  let cursor = 0;
  const state = new Map<number, unknown>();
  const callbacks = new Map<number, { deps: readonly unknown[]; value: unknown }>();
  const effects = new Map<number, { deps?: readonly unknown[]; cleanup?: () => void }>();
  const pending: (() => void)[] = [];
  const sameDeps = (a?: readonly unknown[], b?: readonly unknown[]) =>
    !!a && !!b && a.length === b.length && a.every((value, i) => Object.is(value, b[i]));
  const hooks: Hooks = {
    useState: ((initial: unknown) => {
      const slot = cursor++;
      if (!state.has(slot)) state.set(slot, typeof initial === "function" ? initial() : initial);
      return [state.get(slot), (value: unknown) => {
        state.set(slot, typeof value === "function" ? value(state.get(slot)) : value);
      }];
    }) as Hooks["useState"],
    useRef: ((initial: unknown) => {
      const slot = cursor++;
      if (!state.has(slot)) state.set(slot, { current: initial });
      return state.get(slot);
    }) as Hooks["useRef"],
    useCallback(value, deps) {
      const slot = cursor++;
      const previous = callbacks.get(slot);
      if (previous && sameDeps(previous.deps, deps)) return previous.value as typeof value;
      callbacks.set(slot, { deps, value });
      return value;
    },
    useEffect(effect, deps) {
      const slot = cursor++;
      const previous = effects.get(slot);
      if (previous && sameDeps(previous.deps, deps)) return;
      pending.push(() => {
        previous?.cleanup?.();
        effects.set(slot, { deps, cleanup: effect() || undefined });
      });
    },
  };
  return {
    render() {
      cursor = 0;
      renderHooks.current = hooks;
      try {
        return view();
      } finally {
        renderHooks.current = null;
        pending.splice(0).forEach(effect => effect());
      }
    },
    unmount() {
      effects.forEach(effect => effect.cleanup?.());
    },
  };
}

function findElement(node: ReactNode, matches: (el: ReactElement<{ children?: ReactNode }>) => boolean): ReactElement | undefined {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = findElement(child, matches);
      if (found) return found;
    }
  }
  if (!isValidElement<{ children?: ReactNode }>(node)) return;
  if (matches(node)) return node;
  return findElement(node.props.children, matches);
}

function findScreen<P>(node: ReactNode, component: (props: P) => ReactNode) {
  return findElement(node, el => el.type === component) as ReactElement<P> | undefined;
}

const origin = "http://127.0.0.1:8787";
const waveRequest: WaveRequest = {
  target_count: 20, batch_size: 10, writer_model_ids: ["fake-writer"],
  judge_model_ids: ["fake-judge-1", "fake-judge-2", "fake-judge-3"],
  label_slice: null, near_boundary_fraction: 0.25, agreement_flag_threshold: 0.67,
};

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

it("uses the same API URLs for a bare origin and an origin with /api/v1", async () => {
  const fetch = vi.fn(async (_url: string) => Response.json({ ok: true }));
  vi.stubGlobal("fetch", fetch);

  for (const base of [origin, origin + "///", origin + "/api/v1", origin + "/api/v1///"]) {
    await new LiveHttpStudioClient(base).health();
  }

  expect(fetch.mock.calls.map(([url]) => url)).toEqual(Array(4).fill(origin + "/api/v1/health"));
});

it("sends separate shape and eval JSONL keys and rejects identical sources before fetch", async () => {
  const fetch = vi.fn(async (_url: string, _init: RequestInit) => Response.json({}, { status: 201 }));
  vi.stubGlobal("fetch", fetch);
  const req: CreateTaskRequest = {
    task_name: "Support inbox", source_kind: "upload_jsonl", task_mode: "single_label", input_format: "text", text_field: "text",
    label_field: "label", guard_mode: "safety_filter",
    shape_jsonl_text: '{"text":"Shape one","label":"billing"}\n{"text":"Shape two","label":"support"}',
    eval_jsonl_text: '{"text":"Eval one","label":"support"}\n{"text":"Eval two","label":"billing"}',
  };
  const client = new LiveHttpStudioClient(origin);
  const view = mountView(() => Screen1Task({ presets: [], busy: false, onCreateTask: async request => {
    await client.createTask(request);
  } }));
  for (const [label, name, data] of [
    ["Shape / train JSONL", "Support inbox.jsonl", req.shape_jsonl_text!],
    ["Sealed eval JSONL", "eval.jsonl", req.eval_jsonl_text!],
  ]) {
    const input = findElement(view.render(), el => el.type === "input" &&
      (el.props as { "aria-label"?: string })["aria-label"] === label)!;
    input.props.onChange({ target: { files: [{ name, size: data.length, text: async () => data }], value: name } });
    await Promise.resolve();
  }
  const submit = findElement(view.render(), el => el.type === "button" &&
    (el.props as { className?: string }).className === "key primary")!;
  expect(submit.props.disabled).toBe(false);
  submit.props.onClick();

  const [, init] = fetch.mock.calls[0];
  expect(init.method).toBe("POST");
  expect(JSON.parse(String(init.body))).toEqual(req);
  await expect(client.createTask({ ...req, eval_jsonl_text: ' ' + req.shape_jsonl_text + '\n' }))
    .rejects.toThrow("sources must be separate");
  expect(fetch).toHaveBeenCalledTimes(1);
  view.unmount();
});

it("renders Shape using only the task summary's sealed eval count and fingerprint", async () => {
  const backend = new MockStudioBackend();
  const [task] = await backend.listTasks();
  const card = await backend.getShapeCard(task.task_id);
  expect(card.extracted_stats).not.toHaveProperty("eval_row_count");
  expect(card.extracted_stats).not.toHaveProperty("eval_fingerprint_sha256");
  const summary = { eval_row_count: 1234, eval_fingerprint_sha256: "live-summary-fingerprint" };
  const screen = renderToStaticMarkup(createElement(Screen2Shape, {
    task: summary, card, busy: false, onSaveCard: async () => {}, onNext: () => {},
  }));
  expect(screen).toContain("1,234 eval rows sealed");
  expect(screen).toContain(summary.eval_fingerprint_sha256);
  expect(format(undefined)).toBe("-");
});

async function fakeLiveApp() {
  const backend = new MockStudioBackend();
  const [task] = await backend.listTasks();
  const card = await backend.getShapeCard(task.task_id);
  const catalog = await backend.getModels();
  const page = await backend.listRows(task.task_id, { status: "pending" });
  const row = page.rows.find(r => !r.leak_check.hidden_by_default && !r.auto_flagged && r.agreement_share === 1 &&
    r.guard_verdict.status !== "flagged" && !r.leak_check.intra_set_dup_of_row_id)!;
  const preview = { files: {}, gates: [], can_export: false };
  const queued: WaveStatus = {
    wave_id: "accepted-wave", task_id: task.task_id, status: "queued", stage: "writing",
    requested_count: 20, generated_count: 0, batches_done: 0, batches_total: 2,
    rate_limit_backoff_s: null, refusals_logged: 0, error_message: null, started_at: "", updated_at: "",
  };
  let activePolls = 0;
  let waveStarted = false;
  let isTerminal = false;
  const fetch = vi.fn(async (url: string, init: RequestInit) => {
    const path = new URL(url).pathname.replace("/api/v1", "");
    const taskPath = "/tasks/" + task.task_id;
    if (path === "/presets") return Response.json([]);
    if (path === "/models") return Response.json(catalog);
    if (path === "/tasks") return Response.json([task]);
    if (path === taskPath) return Response.json(isTerminal ? { ...task, task_name: "Fresh task summary" } : task);
    if (path === taskPath + "/shape-card") return Response.json(card);
    if (path === taskPath + "/rows" && init.method !== "PATCH") return Response.json({ ...page, rows: [row] });
    if (path === taskPath + "/export-preview") {
      return !waveStarted ? Response.json(preview) : Response.json({
        error: { message: isTerminal ? "Preview unavailable" : "Wait for the active task wave" },
      }, { status: isTerminal ? 503 : 409 });
    }
    if (path === taskPath + "/waves" && init.method === "POST") {
      waveStarted = true;
      activePolls = 0;
      isTerminal = false;
      return Response.json(queued, { status: 202 });
    }
    if (path === taskPath + "/waves/" + queued.wave_id) {
      isTerminal = ++activePolls === 2;
      return Response.json({ ...queued, status: isTerminal ? "completed" : "running", stage: isTerminal ? "done" : "writing" });
    }
    throw new Error("Unexpected fake request: " + path);
  });
  vi.useFakeTimers();
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("window", { scrollTo: vi.fn(), setTimeout, clearTimeout });
  vi.stubEnv("VITE_API_BASE_URL", origin);
  vi.stubEnv("VITE_DEMO_MOCK_MODE", "false");
  const app = mountView(App);
  app.render();
  await vi.advanceTimersByTimeAsync(0);
  findScreen(app.render(), TopShell)!.props.onSelectStep(3);
  return { app, fetch, queued };
}

it("keeps the 202 wave ID, polls to completion and refreshes once while preserving a failed preview", async () => {
  const { app, fetch, queued } = await fakeLiveApp();
  const requests = (route: string) => fetch.mock.calls.filter(([url]) => new URL(url).pathname.endsWith(route));
  const generate = () => findScreen(app.render(), Screen3Generate)!.props;
  const preview = () => findScreen(app.render(), TopShell)!.props.onSelectStep(5);
  const review = () => findScreen(app.render(), TopShell)!.props.onSelectStep(4);

  expect(requests("/export-preview")).toHaveLength(1);
  await generate().onRunWave(waveRequest);
  expect(generate().lastWave).toEqual(queued);
  await vi.advanceTimersByTimeAsync(1999);
  expect(requests("/waves/" + queued.wave_id)).toHaveLength(0);
  await vi.advanceTimersByTimeAsync(1);
  expect(generate().lastWave).toMatchObject({ wave_id: queued.wave_id, status: "running" });
  preview();
  app.render();
  expect(requests("/export-preview")).toHaveLength(1);
  await vi.advanceTimersByTimeAsync(2000);
  const terminal = app.render();
  expect(findScreen(terminal, TopShell)!.props.activeTask?.task_name).toBe("Fresh task summary");
  expect(renderToStaticMarkup(terminal)).toContain("Preview unavailable");
  expect(renderToStaticMarkup(terminal)).toContain("Export checks");
  review();
  expect(findScreen(app.render(), Screen4Review)!.props.page.rows).toHaveLength(1);
  findScreen(app.render(), TopShell)!.props.onSelectStep(3);
  expect(generate().lastWave).toMatchObject({ wave_id: queued.wave_id, status: "completed" });

  await vi.advanceTimersByTimeAsync(4000);
  expect(requests("/waves/" + queued.wave_id)).toHaveLength(2);
  expect(requests("/export-preview")).toHaveLength(2);
  expect(requests("/shape-card")).toHaveLength(2);
  await generate().onRunWave(waveRequest);
  app.render();
  app.unmount();
  await vi.advanceTimersByTimeAsync(4000);
  expect(requests("/waves/" + queued.wave_id)).toHaveLength(2);
});

it("includes legacy flag_wrong in the Flagged count, list and PATCH response", async () => {
  const backend = new MockStudioBackend();
  const [task] = await backend.listTasks();
  const [row] = (await backend.listRows(task.task_id, { status: "all" })).rows;
  const rows = [
    { ...row, row_id: "canonical", review_status: "flagged_wrong" },
    { ...row, row_id: "pending", review_status: "pending" },
    { ...row, row_id: "legacy", review_status: "flag_wrong" },
  ];
  const fetch = vi.fn(async (url: string, init: RequestInit) => {
    if (init.method === "PATCH") return Response.json(rows[2]);
    const params = new URL(url).searchParams;
    const status = params.get("status");
    const matching = status ? rows.filter(r => r.review_status === status) : rows;
    const offset = Number(params.get("offset") ?? 0);
    return Response.json({
      total: matching.length, counts_by_status: { pending: 1, kept: 0, rejected: 0, flagged_wrong: 1 },
      hidden_leak_count: 0, rows: matching.slice(offset, offset + 1),
    });
  });
  vi.stubGlobal("fetch", fetch);
  const client = new LiveHttpStudioClient(origin);
  expect((await client.listRows(task.task_id, { status: "pending" })).counts_by_status.flagged_wrong).toBe(2);
  const flagged = await client.listRows(task.task_id, { status: "flagged_wrong", limit: 1, offset: 1 });
  expect(flagged.total).toBe(2);
  expect(flagged.counts_by_status.flagged_wrong).toBe(2);
  expect(flagged.rows).toMatchObject([{ row_id: "legacy", review_status: "flagged_wrong" }]);
  await expect(client.patchRow(task.task_id, "legacy", { review_status: "flagged_wrong" }))
    .resolves.toMatchObject({ review_status: "flagged_wrong" });
});

it("shows the wave-running state and disables review writes without sending PATCH or bulk requests", async () => {
  const { app, fetch } = await fakeLiveApp();
  const navigate = (step: 3 | 4) => findScreen(app.render(), TopShell)!.props.onSelectStep(step);
  navigate(4);
  const idle = findScreen(app.render(), Screen4Review)!;
  expect(renderToStaticMarkup(idle)).toMatch(/<button class="quiet bulk">/);
  navigate(3);
  await findScreen(app.render(), Screen3Generate)!.props.onRunWave(waveRequest);
  navigate(4);
  const review = findScreen(app.render(), Screen4Review)!;
  const html = renderToStaticMarkup(review);
  expect(html).toContain("Wave running.");
  expect(html).toMatch(/<button class="quiet bulk" disabled="">/);
  for (const key of ["K", "R", "F", "E"]) {
    expect(html).toMatch(new RegExp('<button[^>]+disabled=""[^>]*>(?:(?!</button>).)*<kbd>' + key + '</kbd></button>'));
  }
  const before = fetch.mock.calls.length;
  await review.props.onPatchRow("row", { review_status: "flagged_wrong" });
  await review.props.onBulkApproveClean(["row"]);
  expect(fetch.mock.calls).toHaveLength(before);
  app.unmount();
});
