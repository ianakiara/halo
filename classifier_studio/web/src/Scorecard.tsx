import {useState} from "react";
import {ArrowRight} from "lucide-react";
type Baseline="floor_strict"|"floor_lenient"|"ceiling";
type Score={value:number;seeds:number[]};
type Pair={change:number;lo:number;hi:number};
type Metric={series:Record<Baseline|"ours",Score>;diffs:Record<Baseline,Pair>};
export type Report={receipt:string;metrics:{accuracy:Metric;unsafe_f1:Metric}};
const percent=(n:number)=>(100*n).toFixed(2)+"%";
const points=(n:number)=>(n>0?"+":"")+(n*100).toFixed(2);
const names={floor_strict:"Plain Qwen",ours:"Studio examples",ceiling:"Human labels",floor_lenient:"Plain Qwen · lenient"};
export function Scorecard({report}:{report:Report}){
  const [measure,select]=useState<"accuracy"|"unsafe_f1">("accuracy");
  const [ref,compare]=useState<Baseline>("floor_strict");
  const result=report.metrics[measure];
  const base:Baseline=ref==="floor_lenient"?"floor_lenient":"floor_strict";
  const rows=([base,"ours","ceiling"] as const);
  const d=result.diffs[ref];
  return <section className="lineup study-results">
    <p className="folio">Aegis 2.0 <i>/</i> 1,344 test prompts</p>
    <h2>How did each model do?</h2>
    <div className="metric-picker" role="group" aria-label="Reported metric">{(["accuracy","unsafe_f1"] as const).map((m,i)=><button key={m} aria-pressed={measure===m} onClick={()=>select(m)}>{i?"Unsafe F1":"Accuracy"}</button>)}</div>
    <div className="benchmark-bars" aria-live="polite">
      {rows.map(k=><div key={k} className="score-bar" data-arm={k}><span>{names[k]}</span><span aria-hidden="true"><i style={{width:percent(result.series[k].value)}}/></span><strong>{percent(result.series[k].value)}</strong></div>)}
    </div>
    <div className="metric-reference">
      <label>Compare Studio with <select value={ref} onChange={e=>compare(e.target.value as Baseline)}>
        <option value="floor_strict">Plain Qwen</option><option value="floor_lenient">Plain Qwen · lenient scoring</option><option value="ceiling">Human labels</option></select></label>
      <div aria-live="polite"><strong>{points(d.change)} points</strong>
        <small>95% paired interval from {points(d.lo)} to {points(d.hi)} points</small>
        {d.lo<=0&&d.hi>=0&&<small>The interval includes zero. These runs don’t establish a difference.</small>}
      </div>
    </div>
    <details>
      <summary>Check the individual runs</summary>
      {rows.map(k=><p key={k}><strong>{names[k]} </strong>{result.series[k].seeds.map(percent).join(" · ")}</p>)}
      <p>Plain Qwen answered once. The trained rows show seeds 1, 2 and 3. The intervals resample prompts and describe these fixed runs. Strict scoring treats invalid answers as errors.</p>
      <p>Aggregate SHA-256 <code>{report.receipt}</code></p>
    </details>
    <a href="#method">Reproduce these results <ArrowRight/></a>
  </section>
}