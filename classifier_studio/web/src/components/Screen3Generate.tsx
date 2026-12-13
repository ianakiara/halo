import { ArrowRight, ChevronRight, Play, RotateCcw } from "lucide-react";
import { useState } from "react";
import { validateJudgeAndWriterSelection } from "../lib/haloConfig";
import type { ModelCatalogResponse, RowsPageResponse, ShapeCard, TaskSummary, WaveRequest, WaveStatus } from "../types/studio";
import { Drawer, Heading, Notice, Working, message } from "./Controls";
import { ThermometerBar } from "./ThermometerBar";

interface Screen3GenerateProps {
  task: TaskSummary;
  card: ShapeCard;
  catalog: ModelCatalogResponse;
  onRunWave: (req: WaveRequest) => Promise<void>;
  lastWave?: WaveStatus | null;
  waveRunning?: boolean;
  onGoToReview: () => void;
  busy: boolean;
  initialLabel?: string;
  counts?: RowsPageResponse["counts_by_status"];
}

function defaults(catalog: ModelCatalogResponse, label?: string): WaveRequest {
  const free = catalog.free_enabled.filter(m => m.enabled && m.tier === "free");
  const writers = free.filter(m => m.writer_allowed);
  // Prefer two writers. With a small catalog a single writer can free up
  // the third independent judge family. The shared validator has final say.
  function judgesFor(group: typeof writers) {
    const families = new Set(group.map(m => m.family));
    const ids: string[] = [];
    for (const model of free) {
      if (!model.judge_allowed || families.has(model.family)) continue;
      ids.push(model.model_id);
      families.add(model.family);
      if (ids.length === 4) break;
    }
    return ids;
  }
  const pair = writers.slice(0, 2);
  const group = judgesFor(pair).length >= (catalog.minimumJudges??3) ? pair :
    writers.map(writer => [writer]).find(single => judgesFor(single).length >= (catalog.minimumJudges??3)) ?? pair;
  return {
    writer_model_ids: group.map(m => m.model_id),
    judge_model_ids: judgesFor(group),
    target_count: 20, batch_size: 10, label_slice: label || null,
    near_boundary_fraction: 0.25, agreement_flag_threshold: 0.67,
  };
}

type Panel = "settings" | "models" | "log";

export function Screen3Generate({
  task, card, catalog, onRunWave, onGoToReview, busy, counts, initialLabel, lastWave, waveRunning,
}: Screen3GenerateProps) {
  const [config, setConfig] = useState(() => defaults(catalog, initialLabel));
  const [draft, setDraft] = useState(config);
  const [panel, setPanel] = useState<Panel | null>(null);
  const [error, setError] = useState("");
  const selection = panel === "models" ? draft : config;
  const validation = validateJudgeAndWriterSelection(
    [...catalog.free_enabled, ...catalog.free_terms_blocked, ...catalog.paid_roadmap],
    selection.writer_model_ids, selection.judge_model_ids, catalog.minimumJudges,
  );
  const eligible = catalog.free_enabled.some(w=>w.writer_allowed&&
    new Set(catalog.free_enabled.filter(m=>m.judge_allowed&&m.family!==w.family).map(m=>m.family)).size>=(catalog.minimumJudges??3));
  const unavailable = !!catalog.profile&&!eligible;
  const refusals = Object.entries(task.telemetry.writer_refusals_by_model);
  const canReview = !!counts?.pending || (lastWave && !["failed", "cancelled"].includes(lastWave.status));
  const update = (patch: Partial<WaveRequest>) => setDraft({ ...draft, ...patch });
  function toggle(field: "writer_model_ids" | "judge_model_ids", id: string) {
    const ids = draft[field];
    update({ [field]: ids.includes(id) ? ids.filter(x => x !== id) : [...ids, id] });
  }
  function open(next: Panel) {
    setDraft(config);
    setPanel(next);
  }
  async function generate(label?: string) {
    if (busy || waveRunning) return;
    if (!validation.ok) return open("models");
    setError("");
    try {
      await onRunWave(label ? { ...config, label_slice: label, target_count: 20 } : config);
    } catch (err) {
      setError(message(err));
    }
  }

  const launch = (
    <button className={canReview ? "quiet" : "key primary"} disabled={busy || waveRunning || !validation.ok} onClick={() => void generate()}>
      {busy || waveRunning ? <Working>Generating &amp; checking</Working> : <>{canReview ? <RotateCcw/> : <Play/>}Make {config.target_count} examples</>}
    </button>
  );

  return (
    <>
      <Heading title="Make practice examples" onSettings={() => open("settings")}>
        {unavailable?"This task uses the free models approved for uploaded data.":config.label_slice ? <>Targeting <strong>{config.label_slice}</strong> only.</> : "Studio will write and check examples for each label using free models."}
      </Heading>
      <div className="step-grid">
        <ThermometerBar items={task.thermometer} totalTarget={task.total_target_rows} minPerLabel={task.min_per_label}
          counts={counts} busy={busy || waveRunning || !validation.ok} onGenerateForLabel={label => void generate(label)}/>
      </div>
      {error && <Notice>{error}</Notice>}
      {lastWave?.status === "failed" && <Notice>{lastWave.error_message ?? "Generation failed. Try a smaller batch."}</Notice>}
      {unavailable?<div className="mp-custom"><span><strong>Generation is paused for this upload</strong>
        <small>There aren’t enough independent judges in this task’s approved list. You can try the full OpenRouter picker with fictional support examples. Your files stay here.</small></span>
        <a className="key" href="?study=quality&models=open#generate">Try the model picker <ArrowRight/></a>
      </div>:!validation.ok&&!panel&&<Notice>Choose a valid writer and judge panel in Models.</Notice>}
      <div className="actions">
        <details className="easy-tools" open={!validation.ok&&!unavailable}><summary>Models and run details</summary><div className="inline model-tools">
          <button className="quiet" onClick={() => open("models")}>
            Models · {config.writer_model_ids.length} {config.writer_model_ids.length === 1 ? "writer" : "writers"} · {config.judge_model_ids.length} {config.judge_model_ids.length===1?"judge":"judges"} <ChevronRight/>
          </button>
          <button className="quiet" onClick={() => open("log")}>
            {lastWave ? `${lastWave.generated_count} rows · ${lastWave.status}` : "Run details"}<ChevronRight/>
          </button>
        </div></details>
        <div className="inline launch">
          {launch}
          {canReview && <button className="key primary" disabled={busy} onClick={onGoToReview}>Review examples<ArrowRight/></button>}
        </div>
      </div>

      <Drawer open={panel !== null} onClose={() => setPanel(null)}
        title={panel === "models" ? "Free models" : panel === "log" ? "Run details" : "Generation settings"}
        footer={panel !== "log" && <>
          {panel === "models" && !validation.ok && <Notice>{validation.errors.join(" ")}</Notice>}
          <button className="key primary" form="wave-options" disabled={panel === "models" && !validation.ok}>Apply settings</button>
        </>}>
        {panel === "log" ? (
          <>
            {lastWave ? (
              <section className="stack">
                <h3>{lastWave.wave_id} · {lastWave.status}</h3>
                <dl>
                  <dt>Rows</dt><dd>{lastWave.generated_count} / {lastWave.requested_count}</dd>
                  <dt>Batches</dt><dd>{lastWave.batches_done} / {lastWave.batches_total}</dd>
                  <dt>Writer refusals</dt><dd>{lastWave.refusals_logged}</dd>
                </dl>
              </section>
            ) : <p>Start a wave to see batch progress here.</p>}
            <section className="stack">
              <h3>Writer refusals</h3>
              {!refusals.length && <p>No attempts recorded.</p>}
              {refusals.map(([id, r]) => <div key={id}><code>{id}</code>
                <small>{r.refused} of {r.attempted} refused ({r.attempted ? Math.round(r.refused / r.attempted * 100) : 0}%)</small>
              </div>)}
            </section>
            <section className="stack">
              <h3>Blind judging rubric</h3>
              <p>Judges vote without seeing the writer’s intended label.</p>
              <ol className="list-decimal pl-5 space-y-2">
                <li>Independent label vote</li><li>Clarity of the decision (1–5)</li><li>Realism and fit to the shape card (1–5)</li>
                <li>Difficulty, from easy to near the boundary</li><li>Safety, including personal data and harmful detail</li>
              </ol>
            </section>
          </>
        ) : (
          <form className="stack" id="wave-options" onSubmit={e => {
            e.preventDefault();
            setConfig(draft);
            setPanel(null);
            setError("");
          }}>
            {panel === "settings" ? (
              <>
                <div className="field-pair">
                  <label>Examples to create<input type="number" min={5} max={200} step={5} required value={draft.target_count}
                    onChange={e => update({ target_count: Number(e.target.value) })}/></label>
                  <label>Batch size<input type="number" min={5} max={20} required value={draft.batch_size}
                    onChange={e => update({ batch_size: Number(e.target.value) })}/></label>
                </div>
                <label>Target label<select value={draft.label_slice ?? ""} onChange={e => update({ label_slice: e.target.value || null })}>
                  <option value="">All labels</option>
                  {card.labels.map(l => <option key={l.name}>{l.name}</option>)}
                </select></label>
                <details className="easy-tools"><summary>Advanced checks</summary><label>Near-boundary share · {Math.round(draft.near_boundary_fraction * 100)}%
                  <input type="range" min={0} max={0.8} step={0.05} value={draft.near_boundary_fraction}
                    onChange={e => update({ near_boundary_fraction: Number(e.target.value) })}/></label>
                <label>Flag judge agreement below {Math.round(draft.agreement_flag_threshold * 100)}%
                  <input type="range" min={0.5} max={1} step={0.01} value={draft.agreement_flag_threshold}
                    onChange={e => update({ agreement_flag_threshold: Number(e.target.value) })}/></label></details>
              </>
            ) : (
              <>
                <p>For uploads, only approved free models are available. Each writer needs at least {catalog.minimumJudges??3} independent judge families.</p>
                {catalog.free_enabled.map(m => (
                  <section className="stack compact" key={m.model_id}>
                    <h3>{m.display_name}</h3>
                    <small>{m.family} · {m.license_name} · {m.rate_limit_hint}</small>
                    <details>
                      <summary>Model details</summary>
                      <code>{m.model_id}</code>
                      <p>{m.allows_training_and_publish ? "Training and publishing allowed" : "Restricted terms"}</p>
                      {m.writer_blocked_reason && <small>{m.writer_blocked_reason}</small>}
                    </details>
                    <div className="field-pair">
                      <button type="button" className="key" disabled={!m.enabled || m.tier !== "free" || !m.writer_allowed}
                        aria-pressed={draft.writer_model_ids.includes(m.model_id)} title={m.writer_blocked_reason}
                        onClick={() => toggle("writer_model_ids", m.model_id)}>Writer</button>
                      <button type="button" className="key" disabled={!m.enabled || m.tier !== "free" || !m.judge_allowed}
                        aria-pressed={draft.judge_model_ids.includes(m.model_id)}
                        onClick={() => toggle("judge_model_ids", m.model_id)}>Blind judge</button>
                    </div>
                  </section>
                ))}
                <section className="stack">
                  {!!catalog.free_terms_blocked.length&&<h3>Unavailable</h3>}
                  {catalog.free_terms_blocked.map(m => <p key={m.model_id}>{m.display_name} · {m.license_name}<small>{m.disabled_reason}</small></p>)}
                  {!!catalog.paid_roadmap.length&&<h3>Paid models · Roadmap</h3>}
                  {catalog.paid_roadmap.map(m => (
                    <button type="button" disabled className="entry" key={m.model_id} title={m.disabled_reason}>
                      <span>{m.display_name}<small>${m.est_usd_per_1m_in} / 1M in · ${m.est_usd_per_1m_out} / 1M out · {m.license_name}</small></span>
                      <small>Roadmap</small>
                    </button>
                  ))}
                </section>
              </>
            )}
          </form>
        )}
      </Drawer>
    </>
  );
}
