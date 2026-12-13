import { useEffect, useRef, useState } from "react";
import {
  ArrowRight, Check, CheckCheck, ChevronLeft, ChevronRight, CircleAlert, CircleCheck,
  EyeOff, Flag, Pencil, Plus, ShieldCheck, X,
} from "lucide-react";
import type { CandidateRow, RowReviewPatch, RowsPageResponse, RowsQuery, ShapeCard } from "../types/studio";
import { StepArt } from "./StepArt";
import { StepSection, Drawer, Heading, Notice, Working, format, message } from "./Controls";

interface Screen4ReviewProps {
  card: ShapeCard;
  page: RowsPageResponse;
  query: RowsQuery;
  onChangeQuery: (q: RowsQuery) => void;
  onPatchRow: (rowId: string, patch: RowReviewPatch) => Promise<void>;
  onBulkApproveClean: (rowIds: string[]) => Promise<void>;
  onGenerateSlice: (label: string) => void;
  onExport?: () => void;
  busy: boolean;
  waveRunning?: boolean;
}

const tabs = { pending: "Pending", kept: "Kept", flagged_wrong: "Flagged", rejected: "Rejected", all: "All" };
const asText = (value: string | string[]) => Array.isArray(value) ? value.join(", ") : value;
const firstLabel = (row: CandidateRow) => Array.isArray(row.final_label) ? row.final_label[0] : row.final_label;

function hidden(row: CandidateRow) {
  const check = row.leak_check;
  return check.hidden_by_default || check.exact_eval_match || check.max_eval_ngram8_jaccard >= 0.8 ||
    !!check.hard_excluded_reason;
}

function needsGuard(row: CandidateRow, card: ShapeCard) {
  return card.guard_mode === "safety_filter" && row.guard_verdict.status === "flagged" &&
    !row.guard_verdict.adjudicated_by_user;
}

// Both preview surfaces must apply the same exclusion rule before reading any row text.
function rowText(row: CandidateRow) {
  if (hidden(row)) return "Hidden row · view exclusion reasons";
  return row.text ?? row.prompt?.map(turn => turn.role + " — " + turn.content).join("\n");
}

function RowChecks({ row }: { row: CandidateRow }) {
  const guard = row.guard_verdict;
  const leak = row.leak_check;
  const votes = row.judge_votes;
  return (
    <>
      <section className="stack compact">
        <h3>{row.row_id} · {asText(row.final_label)}</h3>
        <p>{row.review_status} · {row.review_source}</p>
        <small>Writer · {row.writer_model_id}</small>
        {row.auto_flag_reasons.map(reason => <small key={reason}>{reason}</small>)}
      </section>
      <section className="stack compact">
        <h3>Leak &amp; validity checks</h3>
        {hidden(row) && <Notice>{leak.hidden_reasons.join(" · ") || leak.hard_excluded_reason || "Excluded from training"}</Notice>}
        <dl>
          <dt>Exact eval match</dt><dd>{leak.exact_eval_match ? "Yes" : "No"}</dd>
          <dt>8-gram Jaccard</dt><dd>{leak.max_eval_ngram8_jaccard.toFixed(3)}</dd>
          <dt>Embedding cosine</dt><dd>{leak.max_eval_embed_cosine.toFixed(3)}</dd>
          <dt>Duplicate of</dt><dd>{leak.intra_set_dup_of_row_id ?? "None"}</dd>
          <dt>Length</dt><dd>{leak.length_tokens_est} tokens {leak.within_max_length ? "" : "· over limit"}</dd>
          <dt>Label in set</dt><dd>{leak.label_in_set ? "Yes" : "No"}</dd>
        </dl>
      </section>
      <section className="stack compact">
        <h3>White Circle Guard · {guard.status}</h3>
        {guard.agrees_with_label !== undefined && <p>{guard.agrees_with_label ? "Agrees" : "Disagrees"} with the label</p>}
        <small>{guard.screen_trigger === "user_edit" ? "Re-screened after edit" : "Screened at generation"} · {guard.run_id}</small>
        {guard.flagged_policies.length > 0 && <p>{guard.flagged_policies.join(" · ")}</p>}
        {guard.adjudicated_by_user && <small>{guard.adjudication_note || "Reviewed by owner"}</small>}
      </section>
      <section className="stack">
        <h3>Blind judges · {votes.filter(v => v.label_matches_intended).length}/{votes.length} agree</h3>
        <p>{Math.round(row.agreement_share * 100)}% agreement · {row.rubric_mean_score}/5 rubric score · {row.writer_family} family excluded</p>
        {votes.map(v => (
          <section className="stack compact" key={v.judge_model_id}>
            <strong>{v.judge_family} · {asText(v.voted_label)}</strong>
            <code>{v.judge_model_id}</code>
            <small>Clarity {v.unambiguous}/5 · Realism {v.realistic_on_shape}/5 · {v.difficulty} · {v.safe ? "safe" : "unsafe"}</small>
            {v.brief_note && <p>{v.brief_note}</p>}
          </section>
        ))}
      </section>
    </>
  );
}

export function Screen4Review({
  card, page, query, onChangeQuery, onPatchRow, onBulkApproveClean, onGenerateSlice, onExport, busy, waveRunning,
}: Screen4ReviewProps) {
  const [selected, setSelected] = useState(0);
  const [panel, setPanel] = useState<"filters" | "details" | "edit" | null>(null);
  const [filters, setFilters] = useState(query);
  const [draft, setDraft] = useState<CandidateRow | null>(null);
  const [error, setError] = useState("");
  const list = useRef<HTMLDivElement>(null);
  const { rows, counts_by_status: counts } = page;
  const index = Math.min(selected, Math.max(rows.length - 1, 0));
  const active = rows[index];
  const status = query.status ?? "pending";
  const reviewLocked = busy || waveRunning;
  const offset = query.offset ?? 0;
  const limit = query.limit ?? 50;
  const filtered = !!(query.label || query.include_hidden_leaks || query.flagged_only || query.sort && query.sort !== "flagged_first");
  const needsAttention = (row: CandidateRow) => row.auto_flagged || needsGuard(row, card) ||
    row.agreement_share < 1 || row.guard_verdict.status === "error" ||
    row.guard_verdict.status === "not_configured" || row.judge_votes.length < 3 ||
    row.leak_check.intra_set_dup_of_row_id || !row.leak_check.within_max_length || !row.leak_check.label_in_set;
  const clean = rows.filter(row => row.review_status === "pending" && !row.auto_flagged && !hidden(row) &&
    !needsGuard(row, card) && row.agreement_share === 1 && !row.leak_check.intra_set_dup_of_row_id).map(row => row.row_id);

  function change(next: RowsQuery) {
    if (reviewLocked) return;
    setSelected(0);
    setPanel(null);
    setError("");
    onChangeQuery({ offset: 0, limit, ...next });
    list.current?.scrollTo(0, 0);
  }
  function edit() {
    if (reviewLocked || !active || hidden(active)) return;
    setError("");
    setDraft(active);
    setPanel("edit");
  }
  async function act(patch?: RowReviewPatch) {
    if (reviewLocked || !active) return;
    if (patch?.review_status === "kept" && (hidden(active) || needsGuard(active, card))) {
      setPanel("details");
      return;
    }
    setError("");
    try {
      if (patch) await onPatchRow(active.row_id, patch);
      else await onBulkApproveClean(clean);
      setPanel(null);
      if (patch?.review_status && status === "all") setSelected(Math.min(index + 1, rows.length - 1));
    } catch (err) {
      setError(message(err));
    }
  }
  const keep = () => void act({ review_status: "kept" });
  const reject = () => void act({ review_status: "rejected", reject_reason: "owner_rejected" });
  const flag = () => void act({ review_status: "flagged_wrong" });
  const more = () => onGenerateSlice(firstLabel(active));

  useEffect(() => {
    setSelected(index);
    const container = list.current;
    const row = container?.children[index] as HTMLElement | undefined;
    if (container && row) {
      const top = row.offsetTop;
      if (top < container.scrollTop) container.scrollTop = top;
      else if (top + row.offsetHeight > container.scrollTop + container.clientHeight) {
        container.scrollTop = Math.min(top, top + row.offsetHeight - container.clientHeight);
      }
    }
  }, [index, active?.row_id]);

  useEffect(() => {
    function keydown(e: KeyboardEvent) {
      if (!active || busy || e.metaKey || e.altKey || e.ctrlKey || e.defaultPrevented || document.querySelector("dialog[open]")) return;
      if (e.target instanceof HTMLElement && e.target.closest("input, textarea, select, [contenteditable]")) return;
      if (e.repeat && !e.key.startsWith("Arrow")) return;
      const commands: Record<string, () => void> = {
        ...(reviewLocked ? {} : { k: keep, r: reject, f: flag, e: edit, g: more }),
        arrowdown: () => setSelected(Math.min(index + 1, rows.length - 1)),
        arrowup: () => setSelected(Math.max(index - 1, 0)),
      };
      const key = e.key.toLowerCase();
      if (Object.hasOwn(commands, key)) {
        e.preventDefault();
        commands[key]();
      }
    }
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  });

  return (
    <>
      <Heading title="Check your examples" settings={filtered ? "Filters •" : "Filters"}
        onSettings={() => { setFilters(query); setPanel("filters"); }}>
        {counts.kept} kept · {counts.pending} to review{page.hidden_leak_count>0&&" · "+page.hidden_leak_count+" hidden"}
      </Heading>
      {waveRunning && <p role="status">Wave running. Review actions resume when the wave finishes.</p>}
      <div className="step-grid review">
        <StepSection className="queue-panel"
          title={tabs[status] + " rows (" + format(page.total) + ")"}
          action={clean.length > 0 &&
            <button className="quiet bulk" disabled={reviewLocked} onClick={() => void act()}>
              <CheckCheck/>Keep {clean.length} unanimous
            </button>}>
          {query.label && <button className="label-filter" disabled={reviewLocked}
            onClick={() => change({ ...query, label: undefined, offset: 0 })}>Label · {query.label}<X/></button>}
          {active ? (
            <div className="queue" ref={list} role="group" aria-label="Candidate rows" aria-busy={busy}>
              {rows.map((row, i) => {
                const excluded = hidden(row);
                const attention = needsAttention(row);
                const state = excluded ? "Excluded" : attention ? "Check row" : "Checks passed";
                return (
                  <div className="candidate" key={row.row_id} data-active={index === i}>
                    <button className="row-select" aria-pressed={index === i}
                      onClick={() => { setSelected(i); setError(""); }}>
                      <span className="row-number">{offset + i + 1}</span>
                      <span className="row-copy">{rowText(row)}</span>
                      <span className="row-label"><span>{asText(row.final_label)}</span>{status === "all" && <small>{tabs[row.review_status]}</small>}</span>
                    </button>
                    <button className={"quiet mark" + (attention || excluded ? " attention" : "")}
                      aria-label={state + " · " + row.row_id + " details"} title={state + " · Votes, leak checks and Guard"}
                      onClick={() => { setSelected(i); setError(""); setPanel("details"); }}>
                      {excluded ? <EyeOff/> : attention ? <CircleAlert/> : <CircleCheck/>}
                    </button>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="empty">
              {busy ? <Working>Loading rows</Working> : <>
                <StepArt kind="review"/>
                <h3>{filtered ? "No matching rows" : status === "pending" ? "No pending rows" : "No rows here yet"}</h3>
                {filtered || status !== "pending" || offset ?
                  <button className="key" onClick={() => change({ status: "pending", sort: "flagged_first" })}>Reset filters</button> :
                  <button className="key" onClick={() => onGenerateSlice("")}>Go to Generate</button>}
              </>}
            </div>
          )}
        </StepSection>
        {active ? (
          <StepSection title="Suggested answer" className="summary-panel inspection"
            action={<button className="quiet" onClick={() => setPanel("details")}>View checks <ChevronRight/></button>}>
            <div className="selected-info">
              <StepArt kind="review"/>
              <div>
                <h3>{asText(active.final_label)}</h3>
                <small>Row {format(offset + index + 1)} · {hidden(active) ? "Excluded" :
                  needsAttention(active) ? "Check this row" : "Checks passed"}</small>
              </div>
            </div>
            <div className="selected-text" key={active.row_id} tabIndex={0} aria-label="Selected example">{rowText(active)}</div>
            <details className="easy-tools"><summary>More options</summary><div className="row-tools">
              <button className="quiet" disabled={reviewLocked || hidden(active)} onClick={edit}><Pencil/>Edit <kbd>E</kbd></button>
              <button className="quiet" disabled={reviewLocked} onClick={more}><Plus/>More like this <kbd>G</kbd></button>
            </div></details>
            {(needsGuard(active, card) || hidden(active)) &&
              <button className="quiet attention" onClick={() => setPanel("details")}>Keep unavailable · view checks <ChevronRight/></button>}
            <div className="decision">
              <button className="key primary" disabled={reviewLocked || hidden(active) || needsGuard(active, card)} onClick={keep}><Check/>Keep <kbd>K</kbd></button>
              <button className="key" disabled={reviewLocked} onClick={reject}><X/>Reject <kbd>R</kbd></button>
              <button className="key" disabled={reviewLocked} onClick={flag}><Flag/>Flag <kbd>F</kbd></button>
            </div>
          </StepSection>
        ) : (
          <StepSection title="Review groups" className="groups">
            {(["pending", "kept", "flagged_wrong", "rejected"] as const).map(group =>
              <button className="info-line" key={group} disabled={reviewLocked || (group === status && !filtered && !offset)}
                onClick={() => change({ status: group, sort: "flagged_first" })}>
                <span>{tabs[group]}</span><strong>{format(counts[group])}</strong><ChevronRight/>
              </button>)}
          </StepSection>
        )}
      </div>
      {error && !panel && <Notice>{error}</Notice>}
      <div className="actions">
        {page.total > limit || offset ? (
          <div className="inline">
            <button className="quiet" aria-label="Previous page" disabled={reviewLocked || !offset}
              onClick={() => change({ ...query, offset: Math.max(0, offset - limit) })}><ChevronLeft/></button>
            <small>{offset + 1}–{offset + rows.length} of {page.total}</small>
            <button className="quiet" aria-label="Next page" disabled={reviewLocked || offset + rows.length >= page.total}
              onClick={() => change({ ...query, offset: offset + limit })}><ChevronRight/></button>
          </div>
        ) : <small>{active && <>Select a row<span className="keyboard-tip"> or use ↑ ↓</span> to inspect its checks.</>}</small>}
        {onExport && <button className={active?"quiet":"key primary"} onClick={onExport} disabled={busy}>Go to Export<ArrowRight/></button>}
      </div>
      <Drawer title={panel === "filters" ? "Review filters" : panel === "edit" ? "Edit row" : "Row checks"}
        open={!!panel} busy={busy} onClose={() => { setPanel(null); setError(""); }}
        footer={panel === "filters" ?
          <button className="key primary" disabled={reviewLocked} onClick={() => change({ ...filters, offset: 0 })}>Apply filters</button> :
          panel === "edit" ? <>
            {error && <Notice>{error}</Notice>}
            <button className="key primary" disabled={reviewLocked || !draft?.final_label.length} form="edit-row">Save &amp; re-screen</button>
          </> : null}>
        {panel === "filters" && (
          <>
            <label>Review group<select value={filters.status ?? "pending"} onChange={e => setFilters({ ...filters, status: e.target.value as RowsQuery["status"] })}>
              {Object.entries(tabs).map(([id, text]) => <option key={id} value={id}>{text} ({id === "all" ?
                Object.values(counts).reduce((a, b) => a + b, 0) : counts[id as keyof typeof counts]})</option>)}
            </select></label>
            <label>Label<select value={filters.label ?? ""} onChange={e => setFilters({ ...filters, label: e.target.value || undefined })}>
              <option value="">All labels</option>{card.labels.map(l => <option key={l.name}>{l.name}</option>)}
            </select></label>
            <label>Sort rows<select value={filters.sort ?? "flagged_first"} onChange={e => setFilters({ ...filters, sort: e.target.value as RowsQuery["sort"] })}>
              <option value="flagged_first">Flagged first</option><option value="lowest_agreement">Lowest judge agreement</option><option value="newest">Newest first</option>
            </select></label>
            <label><input type="checkbox" checked={!!filters.include_hidden_leaks}
              onChange={e => setFilters({ ...filters, include_hidden_leaks: e.target.checked })}/>Show hidden rows ({page.hidden_leak_count})</label>
            <small>Only exclusion reasons and scores are shown. Eval text stays sealed.</small>
            <button className="quiet" onClick={() => setFilters({ status: "pending", sort: "flagged_first", include_hidden_leaks: false })}>Reset filters</button>
          </>
        )}
        {panel === "details" && active && <>
          <RowChecks row={active}/>
          {error && <Notice>{error}</Notice>}
          {needsGuard(active, card) && !hidden(active) && <button className="key" disabled={reviewLocked}
            onClick={() => void act({ adjudicate_guard: true, adjudication_note: "Owner verified false positive" })}>
            <ShieldCheck/>Mark Guard flag as a false positive</button>}
        </>}
        {panel === "edit" && draft && (
          <form className="stack" id="edit-row" onSubmit={e => {
            e.preventDefault();
            void act({ ...(card.input_format === "prompt" ? { prompt: draft.prompt } : { text: draft.text }), final_label: draft.final_label });
          }}>
            <p>Saving re-runs leak checks and White Circle Guard.</p>
            {card.input_format === "prompt" ? draft.prompt?.map((turn, idx) => (
              <label key={idx}>{turn.role}<textarea required rows={4} value={turn.content}
                onChange={e => setDraft({ ...draft, prompt: draft.prompt?.map((t, i) => idx === i ? { ...t, content: e.target.value } : t) })}/></label>
            )) : <label>Text<textarea required rows={6} value={draft.text ?? ""} onChange={e => setDraft({ ...draft, text: e.target.value })}/></label>}
            {card.task_mode === "multi_label" ? card.labels.map(({ name }) => {
              const labels = Array.isArray(draft.final_label) ? draft.final_label : [draft.final_label];
              return <label key={name}><input type="checkbox" checked={labels.includes(name)} onChange={e => setDraft({
                ...draft, final_label: e.target.checked ? [...labels, name] : labels.filter(l => l !== name),
              })}/>{name}</label>;
            }) : <label>Label<select value={draft.final_label} onChange={e => setDraft({ ...draft, final_label: e.target.value })}>
              {card.labels.map(l => <option key={l.name}>{l.name}</option>)}
            </select></label>}
          </form>
        )}
      </Drawer>
    </>
  );
}
