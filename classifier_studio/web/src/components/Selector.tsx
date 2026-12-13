import type { PresetTask } from "../types/studio";
import { format, shortName } from "./Controls";
import { TaskArt } from "./TaskArt";

interface SelectorProps {
  choices: {name: string; preset?: PresetTask; dataset?: string}[];
  index: number;
  select: (i: number) => void;
  live?: boolean;
  disabled: boolean;
}

export function Selector({ choices, index, select, disabled, live=false }: SelectorProps) {
  return (
    <fieldset className="task-list" disabled={disabled}>
      <legend>Preset tasks</legend>
      <div className="task-lines">
        {live && <a href="?study=quality#task" className="task-line typed-link">
          <svg viewBox="0 0 62 62" className="td-symbol" aria-hidden="true">
           <path d="M6 15q0-4 5-4h31q5 0 5 5v21q0 4-5 4H21l-9 8v-8h-2q-4 0-4-5Z" fill="#f5be64" stroke="#ab5b18" transform="rotate(-8 25 30)"/>
           <path d="M16 19h21M16 25h13" stroke="#975317" strokeWidth="2.3" strokeLinecap="round" transform="rotate(-8 25 30)"/>
           <path d="M21 28q0-5 5-5h26q5 0 5 5v16q0 5-5 5h-3v7l-9-7H26q-5 0-5-5Z" fill="#697bd1" stroke="#35478e"/>
           <path d="m32 36 5 5 10-11" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" fill="none"/>
          </svg>
          <span className="task-type"><strong>Customer service</strong><small>Teach a model how to handle support requests</small></span>
          <span style={{marginLeft:"auto",color:"var(--accent)"}}>Start →</span>
        </a>}
        {choices.map(({ name, preset, dataset }, i) => (
          <label className="task-line" key={preset?.preset_id ?? i}>
            <input type="radio" name="task-source" checked={index === i} onChange={() => select(i)} />
            <TaskArt id={preset?.preset_id} />
            <span className="task-type">
              <strong>{shortName(name)}</strong>
              <small>{preset
                ? <>{preset.labels.length} labels <span>·</span> {format(preset.eval_row_count)} evaluation rows</>
                : dataset || "Choose a Hugging Face dataset in Settings"}</small>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

