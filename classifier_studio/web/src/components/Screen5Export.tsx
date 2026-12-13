import { ArrowLeft, ChevronRight, CircleAlert, CircleCheck, CircleX, Download, Files, ShieldCheck, Terminal } from "lucide-react";
import { useState } from "react";
import { WHITECIRCLE_SYNC_CMD } from "../lib/copyTemplate";
import { normalizeHaloExportOptions } from "../lib/haloConfig";
import type { ExportBundleResult, ExportOptions, ExportPreviewResponse, ShapeCard } from "../types/studio";
import { StepArt } from "./StepArt";
import { CopyButton, StepSection, Drawer, Heading, Notice, Working, format, message, shortName } from "./Controls";

interface Screen5ExportProps {
  targets?:string[];
  card: ShapeCard;
  options: ExportOptions;
  onChangeOptions: (opt: ExportOptions) => void | Promise<void>;
  preview: ExportPreviewResponse | null;
  onDownloadBundle: () => Promise<ExportBundleResult>;
  onReview?: () => void;
  busy: boolean;
  waveRunning?: boolean;
}

const runCommand = "halo launch classification clf.yaml --nproc 1";

export function Screen5Export({ targets, card, options, onChangeOptions, preview, onDownloadBundle, busy, waveRunning, onReview }: Screen5ExportProps) {
  const [panel, setPanel] = useState<"settings" | "files" | "checks" | "commands" | null>(null);
  const [file, setFile] = useState("clf.yaml");
  const [draft, setDraft] = useState(options);
  const [lastExport, setLastExport] = useState<ExportBundleResult | null>(null);
  const [error, setError] = useState("");
  const normalized = normalizeHaloExportOptions(card, draft);
  const update = (patch: Partial<ExportOptions>) => setDraft({ ...draft, ...patch });
  const close = () => { setPanel(null); setError(""); };

  async function apply() {
    if (busy || waveRunning) return;
    try {
      await onChangeOptions(draft);
      setLastExport(null);
      close();
    } catch (err) {
      setError(message(err));
    }
  }

  async function download() {
    if (busy || waveRunning) return;
    setError("");
    setLastExport(null);
    try {
      const res = await onDownloadBundle();
      if (res.zip_bytes) {
        const blob = new Blob([res.zip_bytes.slice()], { type: "application/zip" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = res.filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      } else if (res.download_url) {
        const a = document.createElement("a");
        a.href = res.download_url;
        a.download = res.filename || "classifier.zip";
        document.body.appendChild(a);
        a.click();
        a.remove();
      } else {
        throw new Error("No file was returned. Try exporting again.");
      }
      setLastExport(res);
    } catch (err) {
      setError(message(err));
    }
  }
  if (waveRunning) return <div className="empty"><p role="status">Wave running. Export resumes when the wave finishes.</p></div>;
  if (!preview) return <div className="empty"><Working>Preparing preview</Working></div>;

  const files = Object.keys(preview.files);
  const issues = preview.gates.filter(check => !check.passed);
  const blockers = issues.filter(check => check.severity === "hard");
  const single = card.task_mode === "single_label";
  const minRows = blockers.some(check => check.id === "min_rows");
  const minLabels = blockers.some(check => check.id === "min_two_labels");
  const guidance = minRows && minLabels && single
    ? "Keep at least four eligible rows across two or more labels to export."
    : minRows ? "Keep at least four eligible rows for the training and validation split."
    : minLabels && single ? "Include at least two labels in your kept rows."
    : blockers[0]?.label ?? "Review the required checks before downloading.";
  return (
    <>
      <Heading title="Download your examples" onSettings={() => { setDraft(options); setPanel("settings"); setError(""); }}>
        {preview.can_export ? "Your training package is ready. Test examples stay separate." :
          guidance}
      </Heading>
      <div className="step-grid">
        <StepSection title="Export details" className="export-links">
          <button className="info-line" onClick={() => setPanel("checks")}>
            <span className={"tile " + (blockers.length ? "amber" : "green")}>{blockers.length ? <CircleAlert/> : <ShieldCheck/>}</span>
            <span>Export checks<small>{blockers.length ? blockers.length + (blockers.length === 1 ? " required check failed" : " required checks failed") :
              issues.length ? "Required checks passed · " + issues.length + (issues.length === 1 ? " advisory" : " advisories") : "All checks passed"}</small></span><ChevronRight/>
          </button>
          <button className="info-line" onClick={() => setPanel("files")}>
            <span className="tile blue"><Files/></span>
            <span>Preview files<small>Data, configuration and White Circle policies</small></span><ChevronRight/>
          </button>
          <details className="easy-tools"><summary>For developers</summary><button className="info-line" onClick={() => setPanel("commands")}>
            <span className="tile green"><Terminal/></span>
            <span>Training commands<small>Run Halo and sync White Circle</small></span><ChevronRight/>
          </button></details>
        </StepSection>
        <StepSection title="Training bundle" className="summary-panel bundle">
          <div className="task-overview">
            <StepArt kind="export"/>
            <div>
              <h3>{shortName(card.task_name)}</h3>
              <small>{files.length} total files · ZIP archive</small>
            </div>
          </div>
          <dl>
            <dt>Training rows</dt><dd>{format(preview.train_count)}</dd>
            <dt>Validation rows</dt><dd>{format(preview.validation_count)}</dd>
            <dt>Reviewed by</dt><dd>{preview.review_mode === "owner" ? "Owner" : "Model judges"}</dd>
          </dl>
        </StepSection>
      </div>
      {error && !panel && <Notice>{error}</Notice>}
      <div className="actions">
        {lastExport ? <small role="status">{lastExport.filename} · {Object.keys(lastExport.file_hashes).length} SHA-256 hashes</small> :
          <button type="button" className="quiet" onClick={onReview}><ArrowLeft/>Back to review</button>}
        <button className="key primary" onClick={() => void download()} disabled={!preview.can_export || busy}>
          {busy && !panel ? <Working>Building bundle</Working> : <><Download/>Download ZIP</>}
        </button>
      </div>

      <Drawer title="Export checks" open={panel === "checks"} onClose={close}>
        {preview.gates.map(g => (
          <section key={g.id} className="stack compact">
            <div className="inline">{g.passed ? <CircleCheck aria-label="Passed"/> : g.severity === "hard" ?
              <CircleX className="attention" aria-label="Required"/> : <CircleAlert className="attention" aria-label="Advisory"/>}
              <strong>{g.label}</strong></div>
            <small>{g.detail}</small>
          </section>
        ))}
      </Drawer>
      <Drawer title="Bundle files" open={panel === "files"} onClose={close}
        footer={<CopyButton key={file} text={preview.files[file] ?? ""}>Copy file</CopyButton>}>
        <label>Preview file<select className="mono" value={file} onChange={e => setFile(e.target.value)}>
          {files.map(name => <option key={name}>{name}</option>)}
        </select></label>
        <pre>{preview.files[file] || "This file is empty."}</pre>
      </Drawer>
      <Drawer title="Training commands" open={panel === "commands"} onClose={close}>
        <p>Unzip the bundle on your Halo machine. Run <code>bash run.sh</code> to prepare the dataset and start training.</p>
        <section><pre>{runCommand}</pre><CopyButton text={runCommand}>Copy launch command</CopyButton></section>
        <section><pre>{WHITECIRCLE_SYNC_CMD}</pre><CopyButton text={WHITECIRCLE_SYNC_CMD}>Copy White Circle sync</CopyButton></section>
        <button type="button" disabled className="entry">Train here (Hosted GPU)<small>Roadmap</small></button>
      </Drawer>
      <Drawer title="Export settings" open={panel === "settings"} busy={busy} onClose={close}
        footer={<>
          {error && <Notice>{error}</Notice>}
          <button className="key primary" form="export-options" disabled={busy}>{busy ? <Working>Updating preview</Working> : "Apply settings"}</button>
        </>}>
        <form className="stack" id="export-options" onSubmit={e => { e.preventDefault(); void apply(); }}>
          <label>Base model<select value={draft.model_name_or_path} onChange={e => update({ model_name_or_path: e.target.value })}>
            {(targets??["Qwen/Qwen3-4B","Qwen/Qwen3-1.7B","Qwen/Qwen3-0.6B"]).map(id=><option key={id}>{id}</option>)}
          </select></label>
          <label>Loss type<select value={normalized.loss_type} onChange={e => update({ loss_type: e.target.value as ExportOptions["loss_type"] })}>
            {single && <option>label_smoothing_ce</option>}<option>cross_entropy</option><option>focal</option>
          </select></label>
          {normalized.loss_type === "label_smoothing_ce" &&
            <label>Label smoothing<input type="number" required min={0.01} max={0.3} step={0.01}
              value={draft.label_smoothing} onChange={e => update({ label_smoothing: Number(e.target.value) })}/></label>}
          {normalized.loss_type === "focal" &&
            <label>Focal gamma<input type="number" required min={0} max={5} step={0.5}
              value={draft.focal_gamma} onChange={e => update({ focal_gamma: Number(e.target.value) })}/></label>}
          <div className="field-pair">
            <label>Validation ratio<input type="number" required min={0.05} max={0.4} step={0.05}
              value={draft.validation_ratio} onChange={e => update({ validation_ratio: Number(e.target.value) })}/></label>
            <label>Best-model metric<select value={normalized.metric_for_best_model}
              onChange={e => update({ metric_for_best_model: e.target.value as ExportOptions["metric_for_best_model"] })}>
              <option>f1</option><option>accuracy</option>{single && <option>mcc</option>}
            </select></label>
          </div>
          {single && <label><input type="checkbox" checked={draft.derive_class_weights}
            onChange={e => update({ derive_class_weights: e.target.checked })}/>Balance class frequencies</label>}
          <label><input type="checkbox" checked={draft.include_competition_attribution}
            onChange={e => update({ include_competition_attribution: e.target.checked })}/>Credit the Halo Competition in the dataset and partner notes</label>
          <label><input type="checkbox" checked={draft.allow_model_judge_auto_accept}
            onChange={e => update({ allow_model_judge_auto_accept: e.target.checked })}/>Include clean unanimous rows without human review. The bundle credits model judges.</label>
          {normalized.adjustments.map(adj => <small key={adj}>{adj}</small>)}
        </form>
      </Drawer>
    </>
  );
}
