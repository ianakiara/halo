import { useCallback, useEffect, useState } from "react";
import { message, Notice, Working } from "./components/Controls";
import { storedTarget } from "./ModelPicker";
import { Screen1Task } from "./components/Screen1Task";
import { Screen2Shape } from "./components/Screen2Shape";
import { Screen3Generate } from "./components/Screen3Generate";
import { Screen4Review } from "./components/Screen4Review";
import { Screen5Export } from "./components/Screen5Export";
import { TopShell, type StepId } from "./components/TopShell";
import { createStudioClient, type StudioClient } from "./lib/api";
import { watchWave } from "./lib/wave";
import type {
  CreateTaskRequest,
  ExportOptions,
  ExportPreviewResponse,
  ModelCatalogResponse,
  PresetTask,
  RowReviewPatch,
  RowsPageResponse,
  RowsQuery,
  ShapeCard,
  TaskSummary,
  WaveRequest,
  WaveStatus,
} from "./types/studio";

const DEFAULT_QUERY: RowsQuery = {
  status: "pending", include_hidden_leaks: false, sort: "flagged_first", limit: 50, offset: 0,
};

const EMPTY_ROWS: RowsPageResponse = {
  total: 0,
  hidden_leak_count: 0,
  counts_by_status: { pending: 0, kept: 0, rejected: 0, flagged_wrong: 0 },
  rows: [],
};

const DEFAULT_EXPORT_OPTIONS: ExportOptions = {
  model_name_or_path: "Qwen/Qwen3-0.6B",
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

export default function App() {
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(
    () => (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim() ?? "",
  );
  const [client, setClient] = useState<StudioClient>(() => createStudioClient());
  const [activeStep, setActiveStep] = useState<StepId>(1);
  const [editingCustom, setEditingCustom] = useState(false);
  useEffect(()=>{if(activeStep!==1)setEditingCustom(false)},[activeStep]);
  const [presets, setPresets] = useState<PresetTask[]>([]);
  const [catalog, setCatalog] = useState<ModelCatalogResponse>({
    free_enabled: [],
    free_terms_blocked: [],
    paid_roadmap: [],
  });
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [activeTask, setActiveTask] = useState<TaskSummary | null>(null);
  const [shapeCard, setShapeCard] = useState<ShapeCard | null>(null);
  const [rowsQuery, setRowsQuery] = useState<RowsQuery>(DEFAULT_QUERY);
  const [loading, setLoading] = useState(true);
  const [failure, setFailure] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [slice, setSlice] = useState("");
  const [rowsPage, setRowsPage] = useState(EMPTY_ROWS);
  const [refreshError, setRefreshError] = useState("");
  const [lastWave, setLastWave] = useState<WaveStatus | null>(null);
  const [waveRun, setWaveRun] = useState<{ initial: WaveStatus; query: RowsQuery; options: ExportOptions } | null>(null);
  const [exportOptions, setExportOptions] = useState<ExportOptions>(DEFAULT_EXPORT_OPTIONS);
  const [exportPreview, setExportPreview] = useState<ExportPreviewResponse | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [toast, setToast] = useState<string | null>(null);

  const waveRunning = waveRun !== null;

  const notify = useCallback((msg: string) => setToast(msg), []);
  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 3200);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const refreshTaskData = useCallback(
    async (c: StudioClient, taskId: string, q: RowsQuery, expOpt: ExportOptions, isCurrent: () => boolean = () => true) => {
      async function loadRows() {
        const page = await c.listRows(taskId, q);
        if (page.rows.length || !q.offset) return { page, query: q };
        const first = { ...q, offset: 0 };
        return { page: await c.listRows(taskId, first), query: first };
      }

      const [task, card, rows, preview, allTasks] = await Promise.allSettled([
        c.getTask(taskId),
        c.getShapeCard(taskId),
        loadRows(),
        c.getExportPreview(taskId, expOpt),
        c.listTasks(),
      ]);
      if (!isCurrent()) return;

      if (task.status === "fulfilled") setActiveTask(task.value);
      if (card.status === "fulfilled") setShapeCard(card.value);
      if (rows.status === "fulfilled") {
        setRowsPage(rows.value.page);
        setRowsQuery(rows.value.query);
      }
      if (preview.status === "fulfilled") setExportPreview(preview.value);
      if (allTasks.status === "fulfilled") setTasks(allTasks.value);
      const errors = [task, card, rows, preview, allTasks].flatMap((result, index) =>
        result.status === "rejected"
          ? [`${["Task", "Shape", "Rows", "Export preview", "Task list"][index]}: ${message(result.reason)}`] : []);
      setRefreshError(errors.join(". "));
    },
    [],
  );

  useEffect(() => {
    if (!waveRun) return;
    const { initial, query, options } = waveRun;
    return watchWave(client, initial, setLastWave, async signal => {
      await refreshTaskData(client, initial.task_id, query, options, () => !signal.aborted);
      if (!signal.aborted) setWaveRun(null);
    }, err => notify(`Wave status: ${message(err)}`));
  }, [client, waveRun, refreshTaskData, notify]);

  useEffect(() => {
    let cancelled = false;
    const boot = async () => {
      setLoading(true);
      setFailure("");
      try {
        const [p, m, tList] = await Promise.all([
          client.listPresets(),
          client.getModels(),
          client.listTasks(),
        ]);
        if (cancelled) return;
        setPresets(p);
        const initialOptions=m.profile?{...DEFAULT_EXPORT_OPTIONS,model_name_or_path:storedTarget(m.profile)}:DEFAULT_EXPORT_OPTIONS;
        setExportOptions(initialOptions);
        setCatalog(m);
        setTasks(tList);
        if (tList.length > 0) {
          setActiveTask(tList[0]);
          await refreshTaskData(client, tList[0].task_id, DEFAULT_QUERY, initialOptions, () => !cancelled);
        } else {
          setActiveTask(null);
          setShapeCard(null);
        }
      } catch (err) {
        if (!cancelled) {
          setFailure(message(err));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void boot();
    return () => {
      cancelled = true;
    };
  }, [client, attempt, refreshTaskData]);

  function openTask(task: TaskSummary | null) {
    setActiveTask(task);
    setLastWave(null);
    setRowsPage(EMPTY_ROWS);
    setRowsQuery(DEFAULT_QUERY);
    setRefreshError("");
    setShapeCard(null);
    setExportPreview(null);
  }

  const handleChangeConnection = (nextMode: "live" | "mock", nextUrl: string) => {
    if (waveRunning || busy) return;
    setLoading(true);
    setTasks([]);
    openTask(null);
    setExportOptions(DEFAULT_EXPORT_OPTIONS);
    selectStep(1);
    setApiBaseUrl(nextUrl);
    const nextClient = createStudioClient({
      apiBaseUrl: nextUrl,
      forceMock: nextMode === "mock",
    });
    setClient(nextClient);
  };

  function selectStep(step: StepId, label = "") {
    setSlice(label);
    setActiveStep(step);
    window.scrollTo(0, 0);
  }

  const handleSwitchTask = async (taskId: string) => {
    const task = tasks.find(t => t.task_id === taskId);
    if (!task || waveRunning || busy) return;
    if (taskId !== activeTask?.task_id) openTask(task);
    setBusy(true);
    try {
      await refreshTaskData(client, taskId, DEFAULT_QUERY, exportOptions);
      selectStep(activeStep === 1 ? 2 : activeStep);
    } catch (err) {
      notify(message(err));
    } finally {
      setBusy(false);
    }
  };

  const handleCreateTask = async (req: CreateTaskRequest) => {
    if (busy || waveRunning) return;
    setBusy(true);
    try {
      const { task, shape_card } = await client.createTask(req);
      openTask(task);
      setShapeCard(shape_card);
      await refreshTaskData(client, task.task_id, DEFAULT_QUERY, exportOptions);
      selectStep(2);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveCard = async (card: ShapeCard) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      await client.updateShapeCard(activeTask.task_id, card);
      await refreshTaskData(client, activeTask.task_id, rowsQuery, exportOptions);
      notify("Shape saved");
    } finally {
      setBusy(false);
    }
  };

  const handleRunWave = async (req: WaveRequest) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      const wave = await client.startWave(activeTask.task_id, req);
      setLastWave(wave);
      setWaveRun({ initial: wave, query: rowsQuery, options: exportOptions });
    } finally {
      setBusy(false);
    }
  };

  const handleChangeRowsQuery = async (nextQ: RowsQuery) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      const rows = await client.listRows(activeTask.task_id, nextQ);
      setRowsPage(rows);
      setRowsQuery(nextQ);
    } catch (err) {
      notify(message(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePatchRow = async (rowId: string, patch: RowReviewPatch) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      await client.patchRow(activeTask.task_id, rowId, patch);
      await refreshTaskData(client, activeTask.task_id, rowsQuery, exportOptions);
    } finally {
      setBusy(false);
    }
  };

  const handleBulkApproveClean = async (rowIds: string[]) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      const res = await client.bulkReview(activeTask.task_id, rowIds, "keep");
      await refreshTaskData(client, activeTask.task_id, rowsQuery, exportOptions);
      notify(`Approved ${res.updated} clean unanimous rows (${res.skipped} skipped).`);
    } finally {
      setBusy(false);
    }
  };

  const handleChangeExportOptions = async (nextOpt: ExportOptions) => {
    if (!activeTask || busy || waveRunning) return;
    setBusy(true);
    try {
      const prev = await client.getExportPreview(activeTask.task_id, nextOpt);
      setExportOptions(nextOpt);
      setExportPreview(prev);
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadBundle = async () => {
    if (!activeTask) throw new Error("No active task");
    if (busy || waveRunning) throw new Error("Wait for the active task wave.");
    setBusy(true);
    try {
      const res = await client.createExport(activeTask.task_id, exportOptions);
      return res;
    } finally {
      setBusy(false);
    }
  };

  const guided = client.mode==="live" && !presets.length && activeStep===1 && !editingCustom && !activeTask;
  return (
    <>
      <TopShell
        activeStep={activeStep}
        training={guided}
        onSelectStep={id=>{if(guided && id>1) location.assign("?study=quality#"+["task","shape","generate","review","train"][id-1]);else selectStep(id)}}
        busy={busy || loading}
        waveRunning={waveRunning}
        activeTask={activeTask}
        tasks={tasks}
        onSwitchTask={(id) => void handleSwitchTask(id)}
        mode={client.mode}
        apiBaseUrl={apiBaseUrl}
        onChangeConnection={handleChangeConnection}
      />

      {toast && <div className="toast" role="status">{toast}</div>}
      <main>
        {refreshError && <Notice>{refreshError}</Notice>}
        {loading ? (
          <div className="empty"><Working>Opening studio</Working></div>
        ) : failure ? (
          <div className="empty">
            <h2>Couldn’t open the studio</h2>
            <Notice>{failure}</Notice>
            <button className="key" onClick={() => setAttempt(n => n + 1)}>Try again</button>
          </div>
        ) : (
          <div className="screen" key={`${activeTask?.task_id}-${activeStep}`}>
            {activeStep === 1 && (
              <Screen1Task onCustom={setEditingCustom} live={client.mode==="live"} presets={presets} onCreateTask={handleCreateTask} busy={busy} />
            )}
            {activeStep === 2 && activeTask && shapeCard && (
              <Screen2Shape
                card={shapeCard}
                task={activeTask}
                onSaveCard={handleSaveCard}
                onNext={() => selectStep(3)}
                busy={busy}
                waveRunning={waveRunning}
              />
            )}
            {activeStep === 3 && activeTask && shapeCard && (
              <Screen3Generate
                task={activeTask}
                card={shapeCard}
                catalog={catalog}
                onRunWave={handleRunWave}
                lastWave={lastWave}
                waveRunning={waveRunning}
                initialLabel={slice}
                counts={rowsPage.counts_by_status}
                onGoToReview={() => selectStep(4)}
                busy={busy}
              />
            )}
            {activeStep === 4 && shapeCard && (
              <Screen4Review
                card={shapeCard}
                page={rowsPage}
                query={rowsQuery}
                onChangeQuery={(q) => void handleChangeRowsQuery(q)}
                onPatchRow={handlePatchRow}
                waveRunning={waveRunning}
                onBulkApproveClean={handleBulkApproveClean}
                onGenerateSlice={label => selectStep(3, label)}
                onExport={() => selectStep(5)}
                busy={busy}
              />
            )}
            {activeStep === 5 && shapeCard && (
              <Screen5Export
                targets={catalog.profile?.halo.map(item=>item.id)}
                card={shapeCard}
                options={exportOptions}
                onChangeOptions={handleChangeExportOptions}
                onReview={() => selectStep(4)}
                preview={exportPreview}
                onDownloadBundle={handleDownloadBundle}
                waveRunning={waveRunning}
                busy={busy}
              />
            )}
          </div>
        )}
      </main>
    </>
  );
}
