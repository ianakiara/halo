import { ArrowLeft, ArrowRight, FileCheck2, FileText, LockKeyhole, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { CopyButton, Drawer, Heading, Notice, Working, format, message } from "./Controls";
import { Selector } from "./Selector";
import { StepArt } from "./StepArt";
import { FileArt } from "./TaskArt";
import { checkUpload, checkUploadSources, MAX_UPLOAD_BYTES } from "../lib/upload";
import { COPY_FOR_AGENTS_TEMPLATE } from "../lib/copyTemplate";
import type { CreateTaskRequest, GuardMode, InputFormat, PresetTask, TaskMode } from "../types/studio";

interface Screen1TaskProps {
  live?: boolean;
  onCustom?: (editing:boolean)=>void;
  presets: PresetTask[];
  onCreateTask: (req: CreateTaskRequest) => Promise<void>;
  busy: boolean;
}

const SAMPLE_UPLOAD_JSONL = `{"text": "Customer requests refund for duplicate charge on order #9012.", "label": "billing_refund"}
{"text": "Dashboard CSV export throws HTTP 500 whenever date filter spans two months.", "label": "bug_report"}
{"text": "Hi there, can you help me with my thing from last Tuesday?", "label": "cant_tell"}
{"text": "Double-billed on my pro subscription renewal; please credit the second invoice.", "label": "billing_refund"}
{"text": "Mobile app crashes immediately when uploading a PDF attachment.", "label": "bug_report"}
{"text": "Checking in on the request I mentioned earlier.", "label": "cant_tell"}`;

function defaults(p?: PresetTask, live=false): CreateTaskRequest {
  return {
    task_name: p?.name ?? "My classifier",
    source_kind: p ? "hf_dataset" : "upload_jsonl",
    preset_id: p?.preset_id,
    dataset_id: p?.dataset_id,
    revision: p?.revision,
    eval_split: p?.eval_split,
    task_mode: p?.task_mode ?? "single_label",
    input_format: p?.input_format ?? "text",
    text_field: p?.text_field ?? "text",
    label_field: p?.label_field ?? "label",
    guard_mode: live ? "label_agreement_signal" : p?.guard_mode ?? "safety_filter",
  };
}

const uploadSources = [
  { field: "shape_jsonl_text", label: "Training examples · JSONL" },
  { field: "eval_jsonl_text", label: "Test examples · JSONL" },
] as const;
type UploadField = typeof uploadSources[number]["field"];

export function Screen1Task({ presets, onCreateTask, busy, live=false, onCustom }: Screen1TaskProps) {
  const guided = live && !presets.length;
  const [custom, setCustom] = useState(false);
  const [index, setIndex] = useState(guided ? 1 : 0);
  const [tasks, setTasks] = useState<CreateTaskRequest[]>(() => {
    const sources = presets.map(p=>defaults(p,live));
    if (!sources.length) {
      sources.push({ ...defaults(undefined,live), source_kind: "hf_dataset", dataset_id: "", eval_split: "test" });
    }
    return [...sources, defaults(undefined,live)];
  });
  const [draft, setDraft] = useState(tasks[index]);
  const [panel, setPanel] = useState<"settings" | "template" | UploadField | null>(null);
  const [files, setFiles] = useState<Partial<Record<UploadField, { name: string; count: number }>>>({});
  const [reading, setReading] = useState<UploadField | null>(null);
  const [dragging, setDragging] = useState<UploadField | null>(null);
  const [error, setError] = useState("");
  const [fileError, setFileError] = useState("");
  const [pasted, setPasted] = useState("");
  const fileInputs = useRef<Partial<Record<UploadField, HTMLInputElement>>>({});

  const uploadIndex = tasks.length - 1;
  const uploadTask = tasks[uploadIndex];
  const preset = presets[index];
  const config = tasks[index];
  const upload = index === uploadIndex;
  const hasUpload = uploadSources.some(({ field }) => files[field]);
  const needsData = upload ? uploadSources.some(({ field }) => !files[field]) : !config.dataset_id?.trim();
  const pasteSource = uploadSources.find(({ field }) => field === panel);
  const choices = tasks.slice(0, uploadIndex).map((task, i) => ({
    name: task.task_name || presets[i]?.name || "Hugging Face dataset",
    preset: task.preset_id ? presets[i] : undefined,
    dataset: task.dataset_id,
  }));
  const blocked = busy || !!reading;

  function select(next: number) {
    setError("");
    setIndex(next);
  }

  function settings() {
    if (blocked) return;
    setDraft(config);
    setPanel("settings");
  }

  const update = (patch: Partial<CreateTaskRequest>) => setDraft(prev => ({ ...prev, ...patch }));

  function accept(field: UploadField, contents: string, filename = "") {
    const count = checkUpload(contents);
    const other = field === "shape_jsonl_text" ? "eval_jsonl_text" : "shape_jsonl_text";
    if (uploadTask[other]) checkUploadSources(contents, uploadTask[other]);
    const title = filename.replace(/\.[^.]+$/, "") || "Pasted dataset";
    const oldTitle = files[field]?.name.replace(/\.[^.]+$/, "") || "Pasted dataset";
    const rename = uploadTask.task_name === "My classifier" ||
      (field === "shape_jsonl_text" && uploadTask.task_name === oldTitle);
    const next = { ...uploadTask, task_name: rename ? title : uploadTask.task_name, [field]: contents };
    setTasks(tasks.map((task, i) => i === uploadIndex ? next : task));
    setFiles({ ...files, [field]: { name: filename, count } });
    setFileError("");
    setPasted("");
    select(uploadIndex);
    setPanel(null);
  }

  async function load(field: UploadField, selected: FileList) {
    if (blocked || !selected.length) return;
    setReading(field);
    setError("");
    try {
      if (selected.length !== 1) throw new Error("Choose one JSONL file at a time.");
      const chosen = selected[0];
      if (chosen.size > MAX_UPLOAD_BYTES) throw new Error("Choose a file of 25 MB or less.");
      accept(field, await chosen.text(), chosen.name);
    } catch (err) {
      setError(message(err));
    } finally {
      setReading(null);
    }
  }

  function removeUpload(field: UploadField) {
    const remaining = uploadSources.some(source => source.field !== field && files[source.field]);
    setFiles({ ...files, [field]: undefined });
    setTasks(tasks.map((task, i) => i !== uploadIndex ? task : remaining ? { ...task, [field]: undefined } : defaults(undefined,live)));
    if (upload && !remaining && !guided) select(0);
  }

  function paste(field: UploadField) {
    setFileError("");
    setPasted(files[field]?.name ? "" : uploadTask[field] ?? "");
    setPanel(field);
  }

  async function create() {
    if (needsData && !upload) return settings();
    setError("");
    try {
      if (upload) checkUploadSources(config.shape_jsonl_text, config.eval_jsonl_text);
      await onCreateTask({
        ...config,
        task_name: config.task_name.trim() || "New Decision Classifier",
        dataset_id: config.dataset_id?.trim(),
        revision: config.revision?.trim(),
        eval_split: !upload ? config.eval_split?.trim() || "test" : undefined,
        text_field: config.input_format === "text" ? config.text_field?.trim() || "text" : (live ? "prompt" : null),
        label_field: config.label_field?.trim() || "label",
      });
    } catch (err) {
      setError(message(err));
    }
  }

  if (guided && !custom) return (
    <div className="simple first-task">
      <Heading title="Choose a task">Start with a guided example or bring your own data.</Heading>
      <section className="easy-plan">
        <div className="easy-art"><StepArt kind="review"/></div>
        <div className="easy-body">
          <h2>Tag support chats</h2>
          <p>Try a message with Qwen3-0.6B trained on 20 chats, or build your own support classifier with Halo.</p>
          <div className="easy-line">
            <a className="key primary" href="?study=inbox&batch=starter#qwen">Try Qwen <ArrowRight/></a>
            <a className="quiet" href="?study=inbox" aria-label="Try the tagger in the browser">Browser tagger</a>
            <a className="quiet" href="?study=quality#shape">Guided setup</a>
          </div>
        </div>
      </section>
      <a className="bring-data trace-choice" href="?study=traces">
        <span className="trace-symbol"><svg viewBox="0 0 56 52" fill="none" aria-hidden="true">
          <path d="M7 9h34v35H7z" fill="#f2bc65" stroke="#865b39" transform="rotate(-9 24 26)"/>
          <rect x="13" y="7" width="34" height="38" rx="4" fill="#fffcf2" stroke="#866849"/>
          <path d="M20 15h19M20 21h14M20 27h10" stroke="#8b806e" strokeWidth="2" strokeLinecap="round"/>
          <path d="M30 37h9m0 0-4-4m4 4-4 4" stroke="#b3480d" strokeWidth="2"/>
          <circle cx="44" cy="36" r="9" fill="#16644f"/><path d="m40 36 3 3 5-6" stroke="white" strokeWidth="2"/>
        </svg></span>
        <span><strong>Import past decisions</strong><small>Bring 30 or more tasks, train Qwen and compare it with your current model.</small></span><ArrowRight/>
      </a>
      <button className="bring-data" disabled={blocked} onClick={()=>{setCustom(true);onCustom?.(true)}}>
        <FileArt/><span><strong>Use my own data</strong><small>Upload files or connect a Hugging Face dataset</small></span><ArrowRight/>
      </button>
      <a className="halo-intro" href="?study=case">See how Qwen went from 20 to 53 matches on 60 synthetic chats <ArrowRight/></a>
    </div>
  );

  return (
    <>
      <div className={guided?"task-start simple first-task":"task-start"}>
        {guided&&<button className="quiet first-back" disabled={blocked} onClick={()=>{setCustom(false);onCustom?.(false)}}><ArrowLeft/> All tasks</button>}
        <Heading title={guided?"Use my own data":"Choose a task"} onSettings={settings}>
          {guided?"Keep training examples separate from the examples you’ll use to check the model.":"Start with an example task or bring your own data."}
        </Heading>
        {guided&&<div className="first-sources" role="group" aria-label="Data source">
          <button aria-pressed={upload} disabled={blocked} onClick={()=>select(uploadIndex)}>Upload files</button>
          <button aria-pressed={!upload} disabled={blocked} onClick={()=>select(0)}>Hugging Face</button>
        </div>}
        <div className={guided?"first-input":"step-grid"}>
          {!guided&&<Selector live={live} choices={choices} index={index} select={select} disabled={blocked}/>}
          {guided&&!upload?<section className="first-hf">
            <h2>{config.dataset_id||"Hugging Face dataset"}</h2>
            <p>{config.dataset_id?"Training and test splits will be read from your selected revision.":"You’ll need the dataset name and its 40-character commit hash. Studio uses the train and test splits by default."}</p>
          </section>:<section className="own-data" aria-label="Your dataset">
            {!guided&&<h2 id="own-data-title">Your dataset</h2>}
            {hasUpload && !guided && (
              <label className="file-choice">
                <input name="task-source" type="radio" checked={upload} disabled={blocked} onChange={() => select(uploadIndex)} />
                <strong>{uploadTask.task_name}</strong>
                <small>{upload ? "Selected" : "Select dataset"}</small>
              </label>
            )}
            <div className="stack">
              {uploadSources.map(({ field, label }) => {
                const file = files[field];
                return (
                  <div key={field} className="file-drop" data-dragging={dragging === field} data-current={upload}
                    onDragOver={e => {
                      e.preventDefault();
                      if (!blocked && e.dataTransfer.types.includes("Files")) {
                        e.dataTransfer.dropEffect = "copy";
                        setDragging(field);
                      }
                    }}
                    onDragLeave={e => {
                      if (!(e.relatedTarget instanceof Node) || !e.currentTarget.contains(e.relatedTarget)) setDragging(null);
                    }}
                    onDrop={e => {
                      e.preventDefault();
                      setDragging(null);
                      void load(field, e.dataTransfer.files);
                    }}>
                    <input ref={node => { fileInputs.current[field] = node ?? undefined; }}
                      hidden type="file" aria-label={field==="shape_jsonl_text"?"Shape / train JSONL":"Sealed eval JSONL"} accept=".jsonl,.json,.txt"
                      disabled={blocked} onChange={e => {
                        if (e.target.files) void load(field, e.target.files);
                        e.target.value = "";
                      }}/>
                    <div className="file-prompt">
                      {file ? <FileCheck2 aria-hidden="true"/> : <FileArt/>}
                      <div className="file-instruction">
                        <strong>{label}</strong>
                        {reading === field ? <Working>Reading file</Working> :
                          <small>{file ? `${file.name || "Pasted data"} · ${format(file.count)} rows` :
                            dragging === field ? "Drop to select" : "Drop a file up to 25 MB"}</small>}
                      </div>
                      <div className="file-actions">
                        <button type="button" className="file-pick" disabled={blocked}
                          onClick={() => fileInputs.current[field]?.click()}>
                          <Upload aria-hidden="true"/> {file ? "Replace file" : "Browse files"}
                        </button>
                        <button type="button" className="paste-link" onClick={() => paste(field)} disabled={blocked}>
                          {file && !file.name ? "Edit pasted data" : "paste JSONL"}
                        </button>
                        {file && <button type="button" onClick={() => removeUpload(field)} disabled={blocked}>Remove</button>}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>}
        </div>
        {error && <Notice>{error}</Notice>}
        <div className="actions">
          <details className="easy-tools"><summary>Developer tools</summary><div className="inline template-actions">
            <button className="quiet" onClick={() => setPanel("template")}><FileText/>Halo template</button>
            <CopyButton text={COPY_FOR_AGENTS_TEMPLATE}>Copy for agents</CopyButton>
          </div></details>
          <button className="key primary" disabled={blocked || (upload && needsData)} onClick={() => void create()}>
            {busy ? <Working>Preparing task</Working> : <>{needsData && !upload ? guided?"Choose dataset":"Add data" : "Continue"}<ArrowRight/></>}
          </button>
        </div>
      </div>
      <Drawer title={pasteSource ? `Paste ${pasteSource.label}` : "Paste JSONL"} open={!!pasteSource} onClose={() => { setPasted(""); setPanel(null); }}
        footer={<button type="submit" className="key primary" form="paste-data">Use dataset</button>}>
        <form id="paste-data" className="stack" onSubmit={e => {
          e.preventDefault();
          if (!pasteSource) return;
          try { accept(pasteSource.field, pasted); } catch (err) { setFileError(message(err)); }
        }}>
          <label>One labeled example per line
            <textarea className="mono" rows={9} value={pasted} placeholder='{"text":"…","label":"…"}'
              onChange={e => { setPasted(e.target.value); setFileError(""); }}/>
          </label>
          {fileError && <Notice>{fileError}</Notice>}
          <div className="between">
            {pasteSource?.field === "shape_jsonl_text" && (
              <button type="button" className="quiet" disabled={!!pasted.trim()}
                onClick={() => { setPasted(SAMPLE_UPLOAD_JSONL); setFileError(""); }}>Use sample data</button>
            )}
            <CopyButton text={COPY_FOR_AGENTS_TEMPLATE}>Copy for agents</CopyButton>
          </div>
        </form>
      </Drawer>
      <Drawer title="Halo classification template" open={panel === "template"} onClose={() => setPanel(null)}
        footer={<CopyButton text={COPY_FOR_AGENTS_TEMPLATE}>Copy for agents</CopyButton>}>
        <pre>{COPY_FOR_AGENTS_TEMPLATE}</pre>
      </Drawer>
      <Drawer title="Task settings" open={panel === "settings"}
        onClose={() => { setDraft(config); setPanel(null); }} busy={!!reading}
        footer={<button className="key primary" disabled={!!reading} form="task-options">Done</button>}>
        <form id="task-options" className="stack" onSubmit={e => {
          e.preventDefault();
          setTasks(tasks.map((task, i) => i === index ? draft : task));
          setError("");
          setPanel(null);
        }}>
          {preset && draft.preset_id && (
            <div className="stack compact">
              <h3>{preset.name}</h3>
              <p>{preset.description}</p>
              <small>{preset.badge} · {preset.labels.join(", ")}</small>
            </div>
          )}
          <label>Task name<input required value={draft.task_name} onChange={e => update({ task_name: e.target.value })}/></label>
          {!upload && (
            <>
              <label>Hugging Face dataset ID<input required value={draft.dataset_id ?? ""}
                onChange={e => update({ preset_id: undefined, dataset_id: e.target.value })}/></label>
              <label>Pinned revision<input required={live} pattern={live?"[0-9a-fA-F]{40}":undefined} placeholder="40-character commit hash" value={draft.revision ?? ""} onChange={e => update({ revision: e.target.value })}/></label>
              <label>Test split<input value={draft.eval_split ?? ""} onChange={e => update({ eval_split: e.target.value })}/></label>
            </>
          )}
          <details className="easy-tools"><summary>Data format and fields</summary>
          <div className="field-pair">
            {!live&&<label>Classification<select value={draft.task_mode} onChange={e => update({ task_mode: e.target.value as TaskMode })}>
              <option value="single_label">Single label</option>{!live&&<option value="multi_label">Multi-label</option>}
            </select></label>}
            <label>Input format<select value={draft.input_format} onChange={e => update({ input_format: e.target.value as InputFormat })}>
              <option value="text">Plain text</option><option value="prompt">Chat turns</option>
            </select></label>
          </div>
          {!upload && <div className="field-pair">
            {draft.input_format === "text" && <label>Text field<input value={draft.text_field ?? "text"}
              onChange={e => update({ text_field: e.target.value })}/></label>}
            <label>Label field<input value={draft.label_field ?? "label"} onChange={e => update({ label_field: e.target.value })}/></label>
          </div>}
          {!live&&<label>White Circle Guard<select value={draft.guard_mode} onChange={e => update({ guard_mode: e.target.value as GuardMode })}>
            <option value="label_agreement_signal">Check label agreement</option>
            {!live&&<option value="safety_filter">Filter flagged content</option>}
          </select></label>}
          </details>
          <p className="inline"><LockKeyhole/>Studio sets your test examples aside before creating new ones.</p>
        </form>
      </Drawer>
    </>
  );
}
