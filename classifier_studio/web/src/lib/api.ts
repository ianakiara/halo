import type {
  CandidateRow,
  CreateTaskRequest,
  ExportBundleResult,
  ExportOptions,
  ExportPreviewResponse,
  HealthResponse,
  ModelCatalogResponse,
  PresetTask,
  ReviewStatus,
  RowReviewPatch,
  RowsPageResponse,
  RowsQuery,
  ShapeCard,
  TaskSummary,
  WaveRequest,
  WaveStatus,
} from "../types/studio";
import { MockStudioBackend } from "./mockBackend";
import { checkUploadSources } from "./upload";

type LiveRow = Omit<CandidateRow, "review_status"> & { review_status: ReviewStatus | "flag_wrong" };
type LiveRowsPage = Omit<RowsPageResponse, "rows" | "counts_by_status"> & {
  rows: LiveRow[];
  counts_by_status: Record<Exclude<ReviewStatus, "flagged_wrong">, number> &
    Partial<Record<"flagged_wrong" | "flag_wrong", number>>;
};

function normalizeRow({ review_status, ...row }: LiveRow): CandidateRow {
  return { ...row, review_status: review_status === "flag_wrong" ? "flagged_wrong" : review_status };
}

export interface StudioClient {
  readonly mode: "live" | "mock";
  health(): Promise<HealthResponse>;
  listPresets(): Promise<PresetTask[]>;
  getModels(): Promise<ModelCatalogResponse>;
  listTasks(): Promise<TaskSummary[]>;
  createTask(req: CreateTaskRequest): Promise<{ task: TaskSummary; shape_card: ShapeCard }>;
  getTask(taskId: string): Promise<TaskSummary>;
  getShapeCard(taskId: string): Promise<ShapeCard>;
  updateShapeCard(taskId: string, card: ShapeCard): Promise<{ task: TaskSummary; shape_card: ShapeCard }>;
  startWave(taskId: string, req: WaveRequest): Promise<WaveStatus>;
  getWave(taskId: string, waveId: string, signal?: AbortSignal): Promise<WaveStatus>;
  cancelWave(taskId: string, waveId: string): Promise<WaveStatus>;
  listRows(taskId: string, query: RowsQuery): Promise<RowsPageResponse>;
  patchRow(taskId: string, rowId: string, patch: RowReviewPatch): Promise<CandidateRow>;
  bulkReview(
    taskId: string,
    rowIds: string[],
    action: "keep" | "reject",
    rejectReason?: string,
  ): Promise<{ updated: number; skipped: number }>;
  getExportPreview(taskId: string, options: ExportOptions): Promise<ExportPreviewResponse>;
  createExport(taskId: string, options: ExportOptions): Promise<ExportBundleResult>;
}

export class StudioApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly retryAfterS: number | null;

  constructor(message: string, code = "API_ERROR", status = 500, retryAfterS: number | null = null) {
    super(message);
    this.name = "StudioApiError";
    this.code = code;
    this.status = status;
    this.retryAfterS = retryAfterS;
  }
}

/**
 * Live L1 HTTP client matching LOVABLE_SPEC.md Section 5 (`/api/v1/*`).
 * Security invariant: sends zero third-party API keys; talks strictly to `baseUrl`.
 */
export class LiveHttpStudioClient implements StudioClient {
  readonly mode = "live" as const;
  private readonly baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, "").replace(/\/api\/v1$/, "");
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${this.baseUrl}/api/v1${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });
    if (!res.ok) {
      let code = `HTTP_${res.status}`;
      let msg = `Request failed (${res.status})`;
      let retryAfterS: number | null = null;
      try {
        const body = await res.json();
        if (body?.error?.code) code = String(body.error.code);
        if (body?.error?.message) msg = String(body.error.message);
        if (typeof body?.error?.retry_after_s === "number") retryAfterS = body.error.retry_after_s;
      } catch {
        // fallback to status text
      }
      throw new StudioApiError(msg, code, res.status, retryAfterS);
    }
    return (await res.json()) as T;
  }

  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("/health");
  }

  listPresets(): Promise<PresetTask[]> {
    return this.request<PresetTask[]>("/presets");
  }

  getModels(): Promise<ModelCatalogResponse> {
    return this.request<ModelCatalogResponse>("/models");
  }

  listTasks(): Promise<TaskSummary[]> {
    return this.request<TaskSummary[]>("/tasks");
  }

  async createTask(req: CreateTaskRequest): Promise<{ task: TaskSummary; shape_card: ShapeCard }> {
    if (req.source_kind === "upload_jsonl") checkUploadSources(req.shape_jsonl_text, req.eval_jsonl_text);
    return this.request("/tasks", { method: "POST", body: JSON.stringify(req) });
  }

  getTask(taskId: string): Promise<TaskSummary> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}`);
  }

  getShapeCard(taskId: string): Promise<ShapeCard> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/shape-card`);
  }

  updateShapeCard(taskId: string, card: ShapeCard): Promise<{ task: TaskSummary; shape_card: ShapeCard }> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/shape-card`, {
      method: "PUT",
      body: JSON.stringify(card),
    });
  }

  startWave(taskId: string, req: WaveRequest): Promise<WaveStatus> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/waves`, {
      method: "POST",
      headers: { "Idempotency-Key": `wave-${Date.now()}-${Math.random().toString(36).slice(2, 8)}` },
      body: JSON.stringify(req),
    });
  }

  getWave(taskId: string, waveId: string, signal?: AbortSignal): Promise<WaveStatus> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/waves/${encodeURIComponent(waveId)}`, { signal });
  }

  cancelWave(taskId: string, waveId: string): Promise<WaveStatus> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/waves/${encodeURIComponent(waveId)}/cancel`, {
      method: "POST",
    });
  }

  private fetchRows(taskId: string, query: RowsQuery): Promise<LiveRowsPage> {
    const qs = new URLSearchParams();
    if (query.status && query.status !== "all") qs.set("status", query.status);
    if (query.label) qs.set("label", query.label);
    if (query.include_hidden_leaks) qs.set("include_hidden_leaks", "true");
    if (query.flagged_only) qs.set("flagged_only", "true");
    if (query.writer_model) qs.set("writer_model", query.writer_model);
    if (query.sort) qs.set("sort", query.sort);
    if (query.limit) qs.set("limit", String(query.limit));
    if (query.offset) qs.set("offset", String(query.offset));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return this.request(`/tasks/${encodeURIComponent(taskId)}/rows${suffix}`);
  }

  async listRows(taskId: string, query: RowsQuery): Promise<RowsPageResponse> {
    const flagged = query.status === "flagged_wrong";
    // The live server excludes legacy flags before filtering by status or flagged_only.
    const rowQuery: RowsQuery = flagged
      ? { ...query, status: "all", flagged_only: false, limit: 500, offset: 0 }
      : query;
    const globalQuery = rowQuery.include_hidden_leaks && !rowQuery.label && !rowQuery.writer_model &&
      !rowQuery.flagged_only && (!rowQuery.status || rowQuery.status === "all");
    const pageRequest = this.fetchRows(taskId, rowQuery);
    const [page, global] = await Promise.all([
      pageRequest,
      globalQuery ? pageRequest : this.fetchRows(taskId, { include_hidden_leaks: true, limit: 1 }),
    ]);
    const { pending, kept, rejected, flagged_wrong = 0, flag_wrong = 0 } = global.counts_by_status;
    // Legacy flags can be absent from the count object but are included in the unfiltered total.
    const counts_by_status = { pending, kept, rejected,
      flagged_wrong: flagged_wrong + Math.max(flag_wrong, global.total - pending - kept - rejected - flagged_wrong) };
    let rows = page.rows.map(normalizeRow);
    if (!flagged) return { ...page, counts_by_status, rows };

    let offset = page.rows.length;
    while (offset && offset < page.total) {
      const next = await this.fetchRows(taskId, { ...rowQuery, offset });
      if (!next.rows.length) break;
      rows.push(...next.rows.map(normalizeRow));
      offset += next.rows.length;
    }
    rows = rows.filter(row => row.review_status === "flagged_wrong");
    const start = query.offset ?? 0;
    return { ...page, counts_by_status, total: rows.length, rows: rows.slice(start, start + (query.limit ?? 50)) };
  }

  async patchRow(taskId: string, rowId: string, patch: RowReviewPatch): Promise<CandidateRow> {
    const row = await this.request<LiveRow>(`/tasks/${encodeURIComponent(taskId)}/rows/${encodeURIComponent(rowId)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
    return normalizeRow(row);
  }

  bulkReview(
    taskId: string,
    rowIds: string[],
    action: "keep" | "reject",
    rejectReason?: string,
  ): Promise<{ updated: number; skipped: number }> {
    return this.request(`/tasks/${encodeURIComponent(taskId)}/rows/bulk-review`, {
      method: "POST",
      body: JSON.stringify({ row_ids: rowIds, action, reject_reason: rejectReason }),
    });
  }

  getExportPreview(taskId: string, options: ExportOptions): Promise<ExportPreviewResponse> {
    const qs = new URLSearchParams({ options: JSON.stringify(options) });
    return this.request(`/tasks/${encodeURIComponent(taskId)}/export-preview?${qs.toString()}`);
  }

  async createExport(taskId: string, options: ExportOptions): Promise<ExportBundleResult> {
    const res = await this.request<ExportBundleResult>(`/tasks/${encodeURIComponent(taskId)}/exports`, {
      method: "POST",
      body: JSON.stringify(options),
    });
    return {
      ...res,
      download_url:
        (res.download_url && new URL(res.download_url,this.baseUrl).toString()) ||
        `${this.baseUrl}/api/v1/tasks/${encodeURIComponent(taskId)}/exports/${encodeURIComponent(res.export_id)}/download`,
    };
  }
}

export function createStudioClient(config?: { apiBaseUrl?: string; forceMock?: boolean }): StudioClient {
  const envBase =
    typeof import.meta !== "undefined" && import.meta.env?.VITE_API_BASE_URL
      ? String(import.meta.env.VITE_API_BASE_URL).trim()
      : "";
  const envMock =
    typeof import.meta !== "undefined" && import.meta.env?.VITE_DEMO_MOCK_MODE !== undefined
      ? String(import.meta.env.VITE_DEMO_MOCK_MODE).toLowerCase() === "true"
      : true;

  const base = (config?.apiBaseUrl ?? envBase).trim();
  const useMock = config?.forceMock ?? (!base || envMock);
  if (useMock || !base) {
    return new MockStudioBackend();
  }
  return new LiveHttpStudioClient(base);
}
