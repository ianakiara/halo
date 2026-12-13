import { Check, ChevronDown, FolderOpen, LockKeyhole, Plus } from "lucide-react";
import { useState } from "react";
import type { TaskSummary } from "../types/studio";
import { Drawer, format, shortName } from "./Controls";

export type StepId = 1 | 2 | 3 | 4 | 5;

interface TopShellProps {
  activeStep: StepId;
  onSelectStep: (step: StepId) => void;
  activeTask: TaskSummary | null;
  tasks: TaskSummary[];
  onSwitchTask: (taskId: string) => void;
  mode: "live" | "mock";
  apiBaseUrl: string;
  onChangeConnection: (mode: "live" | "mock", baseUrl: string) => void;
  typed?: boolean;
  training?: boolean;
  busy?: boolean;
  waveRunning?: boolean;
}

const STEPS = ["Task", "Preview", "Generate", "Review", "Export"];

export function TopShell({
  activeStep, onSelectStep, activeTask, tasks, onSwitchTask, mode, apiBaseUrl, onChangeConnection, busy, typed=false, training=false, waveRunning,
}: TopShellProps) {
  const [panel, setPanel] = useState<"tasks" | "studio" | null>(null);
  const [url, setUrl] = useState("");
  const tel = activeTask?.telemetry;
  const close = () => setPanel(null);
  return (
    <header>
      <div className="masthead">
        <div className="between">
          <a className="brand" href="./" aria-label="Classifier Studio, built on Halo">
            <svg className="studio-logo" aria-hidden="true" viewBox="0 0 38 38" fill="none">
              <path d="M2 22.4 19 30l17-7.6v5.2L19 35 2 27.6Z" fill="#bc370d"/>
              <path d="m2 14 17 7.5L36 14v5.4L19 27 2 19.4Z" fill="#fa6223"/>
              <path d="m2 10.4 17-7.5 17 7.5L19 18Z" fill="#ff9950"/>
              <path d="m19 2.9 17 7.5L19 18Z" fill="#ff752b"/>
            </svg>
            <strong>Classifier Studio</strong> <span>Built on Halo</span>
          </a>
          {typed?<div className="mast-controls"><a href="./" className="quiet typed-back"><FolderOpen/> All tasks</a><span className="quiet connect"><i className="mode-dot"/> Customer service</span></div>:<div className="mast-controls">
            {tasks.length > 0 && (
              <button type="button" className="quiet tasks" disabled={busy || waveRunning} onClick={() => setPanel("tasks")}
                aria-haspopup="dialog" aria-label="My tasks">
                <FolderOpen/><span>{activeTask && activeStep !== 1 ? shortName(activeTask.task_name) : "My tasks"}</span><ChevronDown/>
              </button>
            )}
            <button type="button" className="quiet connect" disabled={busy || waveRunning} aria-haspopup="dialog"
              onClick={() => { setUrl(apiBaseUrl || "http://127.0.0.1:8787"); setPanel("studio"); }}>
              <i className="mode-dot" aria-hidden="true"/>{mode === "live" ? "Local API" : "Mock Mode"}<ChevronDown/>
            </button>
          </div>}
        </div>
      </div>
      <nav className="steps" aria-label="Studio workflow">
        {STEPS.map((name, index) => {
          const id = (index + 1) as StepId;
          return (
            <button key={name} type="button" data-route={id <= activeStep} aria-current={activeStep === id ? "step" : undefined}
              disabled={busy || (id === 1 && waveRunning) || (!typed && !training && id > 1 && !activeTask)} onClick={() => onSelectStep(id)}>
              <span>{id}</span>{training&&id===5?"Train":name}
            </button>
          );
        })}
      </nav>
      <Drawer title="My tasks" open={panel === "tasks"} onClose={close}>
        <div className="list">
          {tasks.map(t => (
            <button key={t.task_id} type="button" className="entry" onClick={() => { close(); onSwitchTask(t.task_id); }}>
              <span><strong>{t.task_name}</strong><small>{t.task_id} · {format(t.eval_row_count)} eval rows · v{t.shape_card_version}</small></span>
              {t.task_id === activeTask?.task_id && <Check aria-label="Active task"/>}
            </button>
          ))}
        </div>
        <button type="button" className="key" onClick={() => { close(); onSelectStep(1); }}><Plus/>New task</button>
      </Drawer>
      <Drawer title="Studio settings" open={panel === "studio"} onClose={close}>
        <section className="stack">
          <h3>Connection</h3>
          {mode === "mock" ? (
            <form className="stack" onSubmit={e => {
              e.preventDefault();
              onChangeConnection("live", url.trim());
              close();
            }}>
              <p>Mock Mode simulates generation, judging and Guard locally. Switching servers clears this in-memory session.</p>
              <label>L1 server URL<input type="url" required pattern="https?://.+" value={url} onChange={e => setUrl(e.target.value)}/></label>
              <button className="key primary">Connect to Live L1</button>
            </form>
          ) : (
            <>
              <code>{apiBaseUrl}</code>
              <button className="key" onClick={() => { onChangeConnection("mock", apiBaseUrl); close(); }}>Switch to Mock Mode</button>
            </>
          )}
        </section>
        {activeTask && tel && (
          <section className="stack">
            <h3>{shortName(activeTask.task_name)}</h3>
            {activeTask.eval_sealed && <p className="inline"><LockKeyhole/> Eval Sealed · {format(activeTask.eval_row_count)} rows</p>}
            <code>{activeTask.eval_fingerprint_sha256}</code>
            <h3>Usage {mode === "mock" && "· simulated"}</h3>
            <dl>
              <dt>OpenRouter writers / judges</dt><dd>{tel.openrouter_writer_calls} / {tel.openrouter_judge_calls}</dd>
              <dt>Tokens / cost</dt><dd>{format(tel.openrouter_tokens)} / ${tel.openrouter_cost_usd.toFixed(2)}</dd>
              <dt>White Circle screens / flags</dt><dd>{tel.whitecircle_screens} / {tel.whitecircle_flags}</dd>
            </dl>
          </section>
        )}
        <section className="stack">
          <h3>Text classifier</h3>
          <button className="entry" disabled>Pairwise / RM <small>Roadmap</small></button>
          <button className="entry" disabled>Image / Video <small>Roadmap</small></button>
        </section>
      </Drawer>
    </header>
  );
}
