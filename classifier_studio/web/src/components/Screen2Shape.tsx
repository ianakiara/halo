import { ArrowRight, ChevronRight, LockKeyhole, Plus, ShieldCheck, Trash2, TriangleAlert } from "lucide-react";
import { LabelArt, StepArt, labelColor } from "./StepArt";
import { useState } from "react";
import { renderWhiteCirclePoliciesJson } from "../lib/haloConfig";
import type { LabelSpec, ShapeCard, TaskSummary, WhiteCirclePolicyItem } from "../types/studio";
import { StepSection, Drawer, Heading, Notice, Working, format, message, shortName } from "./Controls";

interface Screen2ShapeProps {
  card: ShapeCard;
  task: Pick<TaskSummary, "eval_row_count" | "eval_fingerprint_sha256">;
  onSaveCard: (card: ShapeCard) => Promise<void>;
  onNext: () => void;
  busy: boolean;
  waveRunning?: boolean;
}

type Panel = "settings" | "labels" | "policy" | "eval";
const percentage = (value:number) => Number(value.toFixed(2)) + "%";
function sourceShare(label:LabelSpec){
  if (typeof label.shape_share_pct === "number") return percentage(label.shape_share_pct)+" of the training examples";
  if (typeof label.eval_share_pct === "number") return percentage(label.eval_share_pct)+" of the test examples";
  return "";
}
const titles = { settings: "Preview settings", labels: "Labels & target mix", policy: "White Circle Policy", eval: "Sealed evaluation" };
const cleanLines = (lines: string[]) => lines.map(s => s.trim()).filter(Boolean);

export function Screen2Shape({ card, task, onSaveCard, onNext, busy, waveRunning }: Screen2ShapeProps) {
  const [panel, setPanel] = useState<Panel | null>(null);
  const [draft, setDraft] = useState(card);
  const [error, setError] = useState("");
  const stats = card.extracted_stats;
  const mix = draft.labels.reduce((sum, l) => sum + l.target_mix_pct, 0);
  const policies = draft.whitecircle_policy.policy_sets;
  const sets = Object.keys(policies);
  const open = (which: Panel) => {
    setDraft(card);
    setError("");
    setPanel(which);
  };
  const update = (patch: Partial<ShapeCard>) => setDraft({ ...draft, ...patch });
  const changeLabel = (idx: number, patch: Partial<LabelSpec>) =>
    update({ labels: draft.labels.map((l, i) => i === idx ? { ...l, ...patch } : l) });

  function changeRules(key: string, items: WhiteCirclePolicyItem[]) {
    update({ whitecircle_policy: { ...draft.whitecircle_policy, policy_sets: { ...policies, [key]: items } } });
  }

  async function save(proceed: boolean) {
    if (busy || waveRunning) return;
    setError("");
    if (!proceed && draft.labels.some(label=>label.target_mix_pct<=0)) {
      setError("Give each label a share above zero.");
      return;
    }
    if (!proceed && Math.abs(mix - 100) > 1e-6) {
      setError(`Target mix is ${mix}%. Adjust the labels to total 100%.`);
      return;
    }
    try {
      const next = structuredClone(proceed ? card : draft);
      next.languages = cleanLines(next.languages);
      for (const rules of Object.values(next.whitecircle_policy.policy_sets)) {
        for (const rule of rules) {
          rule.flagged_content = cleanLines(rule.flagged_content);
          rule.allowed_content = cleanLines(rule.allowed_content);
        }
      }
      await onSaveCard(next);
      setPanel(null);
      if (proceed) onNext();
    } catch (err) {
      setError(message(err));
    }
  }

  return (
    <>
      <Heading title="Preview your labels" onSettings={() => open("settings")}>
        Studio has set a starting mix. Change it only if you want more examples of a particular kind.
      </Heading>
      <div className="step-grid">
        <StepSection title="Examples to create" className="targets"
          action={<button className="quiet" onClick={() => open("labels")}>Edit labels <ChevronRight/></button>}>
          {card.labels.map((label, i) => (
            <button key={label.name} className="mix label-row" onClick={() => open("labels")}>
              <LabelArt index={i}/>
              <span className="label-body">
                <span className="between">
                  <strong>{label.name}</strong>
                  <strong className="share">{percentage(label.target_mix_pct)}</strong>
                </span>
                <span className="track" aria-hidden="true">
                  <i style={{ width: label.target_mix_pct + "%", backgroundColor: labelColor(i) }}/>
                </span>
                <small>{sourceShare(label)}</small>
              </span>
            </button>
          ))}
        </StepSection>
        <StepSection title="Task details" className="summary-panel">
          <div className="task-overview">
            <StepArt kind="shape"/>
            <div>
              <h3>{shortName(card.task_name)}</h3>
              <small>{card.labels.length} labels · {card.input_format === "text" ? "Messages" : "Conversations"}</small>
            </div>
          </div>
          <details className="easy-tools"><summary>Test data and safety rules</summary><button className="info-line" onClick={() => open("eval")}>
            <LockKeyhole/><span>{format(task.eval_row_count)} eval rows sealed</span><ChevronRight/>
          </button>
          <button className="info-line" onClick={() => open("policy")}>
            <ShieldCheck/><span>White Circle Policy draft</span><ChevronRight/>
          </button></details>
        </StepSection>
      </div>
      {error && !panel && <Notice>{error}</Notice>}
      <div className="actions">
        {card.content_warning ? (
          <details className="warning">
            <summary><span className="inline"><TriangleAlert/>Content warning</span></summary>
            <p>{card.content_warning}</p>
          </details>
        ) : <small>Test examples stay separate.</small>}
        <button className="key primary" disabled={busy || waveRunning} onClick={() => void save(true)}>
          {busy && !panel ? <Working>Saving</Working> : <>Continue<ArrowRight/></>}
        </button>
      </div>

      <Drawer title={titles[panel ?? "settings"]} open={!!panel} onClose={() => setPanel(null)} busy={busy}
        footer={panel && panel !== "eval" && <>
          {error && <Notice>{error}</Notice>}
          <button className="key primary" form="shape-form" disabled={busy || waveRunning}>{busy ? <Working>Saving</Working> : "Save card"}</button>
        </>}>
        <form className="stack" id="shape-form" onSubmit={e => { e.preventDefault(); void save(false); }}>
          <div className="stack" hidden={panel !== "eval"}>
              <h3>Eval Sealed: {format(task.eval_row_count)} examples</h3>
              <p>Test messages stay out of generation, judging and export.</p>
              <h3>{card.labels.some(l=>l.shape_share_pct!=null)?"Training example lengths":"Example lengths"}</h3>
              <dl>
                <dt>Median</dt><dd>{format(stats.char_len_p50)} chars · ~{format(stats.est_token_p50)} tokens</dd>
                <dt>95th percentile</dt><dd>{format(stats.char_len_p95)} chars · ~{format(stats.est_token_p95)} tokens</dd>
              </dl>
              <h3>Test data fingerprint</h3><code>{task.eval_fingerprint_sha256}</code>
              <h3>Shape card v{card.version}</h3><code>{card.shape_card_sha256}</code>
          </div>
          <div className="stack" hidden={panel !== "policy"}>
              <p>Guard mode · {card.guard_mode === "safety_filter" ? "Safety filter" : "Label agreement"}. Enter one rule per line.</p>
              <details><summary>Preview JSON</summary><pre>{renderWhiteCirclePoliciesJson(draft.whitecircle_policy)}</pre></details>
              {(sets.length ? sets : ["task_policy"]).map(key => {
                const rules = policies[key] ?? [];
                return (
                  <section key={key} className="stack">
                    <h3>{key}</h3>
                    {rules.map((rule, i) => {
                      const edit = (patch: Partial<WhiteCirclePolicyItem>) =>
                        changeRules(key, rules.map((r, idx) => idx === i ? { ...r, ...patch } : r));
                      return (
                        <section key={i} className="stack">
                          <label>Policy name<input value={rule.name} onChange={e => edit({ name: e.target.value })}/></label>
                          <label>Flag or escalate<textarea rows={3} value={rule.flagged_content.join("\n")}
                            onChange={e => edit({ flagged_content: e.target.value.split("\n") })}/></label>
                          <label>Allowed content<textarea rows={3} value={rule.allowed_content.join("\n")}
                            onChange={e => edit({ allowed_content: e.target.value.split("\n") })}/></label>
                          <button type="button" className="quiet" onClick={() => changeRules(key, rules.filter((_, j) => j !== i))}><Trash2/>Remove rule</button>
                        </section>
                      );
                    })}
                    <button type="button" className="key" onClick={() => changeRules(key, [...rules, {
                      name: "New decision guardrail", flagged_content: [], allowed_content: [],
                    }])}><Plus/>Add policy rule</button>
                  </section>
                );
              })}
          </div>
          {panel === "labels" && (
            <>
              <p>Set the share of generated rows for each label. Current total <strong>{percentage(mix)}</strong></p>
              {draft.labels.map((label, i) => (
                <section className="stack" key={label.name}>
                  <div className="between"><h3 className="mono">{label.name}</h3><small>{sourceShare(label)}</small></div>
                  <label>Target share (%)<input type="number" min={0} max={100} step="any" required
                    value={label.target_mix_pct} onChange={e => changeLabel(i, { target_mix_pct: Number(e.target.value) })}/></label>
                  <label>Definition<textarea rows={3} value={label.meaning} onChange={e => changeLabel(i, { meaning: e.target.value })}/></label>
                  <label>Boundary hints<textarea rows={2} value={label.boundary_hints ?? ""} onChange={e => changeLabel(i, { boundary_hints: e.target.value })}/></label>
                </section>
              ))}
            </>
          )}
          {panel === "settings" && (
            <>
              <p>Describe the shape of the data. Never paste real eval rows here.</p>
              <label>Task name<input value={draft.task_name} onChange={e => update({ task_name: e.target.value })}/></label>
              <label>Input kind<input value={draft.input_kind} onChange={e => update({ input_kind: e.target.value })}/></label>
              <label>Maximum length in tokens<input type="number" min={128} max={8192} step={128} required
                value={draft.max_length} onChange={e => update({ max_length: Number(e.target.value) })}/></label>
              <label>Languages, separated by commas<input value={draft.languages.join(",")}
                onChange={e => update({ languages: e.target.value.split(",") })}/></label>
              <label>Domain &amp; style notes<textarea rows={5} value={draft.domain_style_notes}
                onChange={e => update({ domain_style_notes: e.target.value })}/></label>
              <label><input type="checkbox" checked={draft.has_cant_tell_class}
                onChange={e => update({ has_cant_tell_class: e.target.checked, cant_tell_label: e.target.checked ? "cant_tell" : null })}/>
                Allow an abstain label</label>
              {draft.has_cant_tell_class && <label>Abstain label<input value={draft.cant_tell_label ?? ""}
                onChange={e => update({ cant_tell_label: e.target.value })}/></label>}
            </>
          )}
        </form>
      </Drawer>
    </>
  );
}
