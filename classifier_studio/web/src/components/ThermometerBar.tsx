import { Plus } from "lucide-react";
import type { LabelThermometer, RowsPageResponse } from "../types/studio";
import { LabelArt, StepArt, labelColor } from "./StepArt";
import { format, StepSection } from "./Controls";

interface ThermometerBarProps {
  items: LabelThermometer[];
  totalTarget: number;
  minPerLabel: number;
  onGenerateForLabel?: (label: string) => void;
  busy?: boolean;
  counts?: RowsPageResponse["counts_by_status"];
}

function remainingRows(row: LabelThermometer) {
  const states = [
    [row.pending_clean, "pending"],
    [row.flagged, "flagged"],
    [row.hidden_leak, "hidden"],
    [row.rejected, "rejected"],
  ] as const;
  return states.filter(([count]) => count > 0).map(([count, name]) => format(count) + " " + name)
    .join(" · ") || (row.kept ? "All reviewed" : "No examples yet");
}

export function ThermometerBar({ items, totalTarget, minPerLabel, onGenerateForLabel, busy, counts }: ThermometerBarProps) {
  // Summary counts avoid counting a multi-label row once per label.
  const kept = counts?.kept ?? items.reduce((n, row) => n + row.kept, 0);
  const pending = counts?.pending ?? items.reduce((n, row) => n + row.pending_clean, 0);
  const progress = Math.min(100, 100 * kept / Math.max(1, totalTarget));
  return (
    <>
      <StepSection title="Label coverage" className="coverage" action={<small>Minimum {format(minPerLabel)} per label</small>}>
        {items.map((item, i) => {
          const target = Math.max(item.goal_target, 1);
          const keptWidth = Math.min(100, 100 * item.kept / target);
          const pendingWidth = Math.min(100 - keptWidth, 100 * item.pending_clean / target);
          return (
            <div key={item.label} className="label-row">
              <LabelArt index={i}/>
              <div className="label-body">
                <div className="between">
                  <strong>{item.label}</strong>
                  <span className="row-count">{format(item.kept)} / {format(item.goal_target)} kept</span>
                </div>
                <div className="track" aria-hidden="true">
                  <i style={{ width: keptWidth + "%", backgroundColor: labelColor(i) }}/>
                  <i className="pending-part" style={{ width: pendingWidth + "%", backgroundColor: labelColor(i) }}/>
                  {item.min_target > 0 && item.min_target < target &&
                    <b style={{ left: item.min_target / target * 100 + "%" }}/>}
                </div>
                <div className="between">
                  <small>{remainingRows(item)}</small>
                  {onGenerateForLabel && (
                    <button className="add-rows" disabled={busy} aria-label={"Generate 20 for " + item.label}
                      onClick={() => onGenerateForLabel(item.label)}><Plus/>20</button>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </StepSection>
      <StepSection title="Dataset progress" className="summary-panel generation">
        <StepArt kind="generate"/>
        <div className="generation-count">
          <h3>{format(kept)} <span>of {format(totalTarget)} rows kept</span></h3>
          <div className="track" role="progressbar" aria-label="Rows kept" aria-valuenow={Math.round(progress)}
            aria-valuetext={format(kept) + " of " + format(totalTarget) + " rows kept"}>
            <i style={{ width: progress + "%" }}/>
          </div>
          <small>{pending ? format(pending) + (pending === 1 ? " row awaits review" : " rows await review") :
            kept ? "No rows awaiting review" : "Generate a batch to start reviewing."}</small>
        </div>
      </StepSection>
    </>
  );
}
