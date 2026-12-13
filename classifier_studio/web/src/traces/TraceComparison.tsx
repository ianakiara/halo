import {useMemo} from "react"
import {LockKeyhole,RefreshCw} from "lucide-react"
import type {Project} from "../inbox/data"
import {compareTraces} from "./compare"
import type {TraceReport} from "./split"

function Score({name,count,n}:{name:string;count:number;n:number}){
  return <div><span>{name}</span><strong>{count} / {n}</strong><span>{Math.round(count/n*100)}% matched</span></div>
}

export function TraceComparison({project,report}:{project:Project;report:TraceReport}){
  const result=useMemo(()=>{
    try{return compareTraces(project,report)}
    catch(e){return e instanceof Error?e:Error("Could not compare these tasks.")}
  },[project,report])
  const another=<a href="?study=traces" className="quiet"><RefreshCw/>Import another file</a>
  if(result instanceof Error)return <section className="tr-compare"><p role="alert">{result.message}</p>{another}</section>
  const {scores,n,paired,previous,updated,initial,current,abstained,gained,lost}=result
  const agreement=report.mode==="agreement"
  return <section className="tr-compare" aria-label="Past decision comparison">
    <div className="tr-source">
      <div className="tr-local"><LockKeyhole/>{scores.length} held out · {result.training} used in training</div>{another}
    </div>
    <h2>{agreement?"Agreement with past decisions":report.synthetic?"Matches to provisional targets":previous===null?"Matches to your references":"Accuracy on the same tasks"}</h2>
    <p>{agreement?"The previous model supplied the labels. Agreement alone cannot show which decision is correct.":
      report.synthetic?"These targets describe the intended decisions on fictional requests. They have no independent human verification.":
      "Each prediction is checked against the independent reference supplied with the task."}</p>
    {project.history&&<details>
      <summary>Prior decisions for the {project.start.length} training tasks</summary>
      <p>These are the recorded predictions before any edits. A dash means the original file had no usable prediction.</p>
      <div className="tr-scroll"><table><thead><tr><th>Task ID</th><th>Prior prediction</th><th>Current tag</th></tr></thead>
        <tbody>{project.history.start.map((r,i)=><tr key={r.id}>
          <td>{r.id}</td><td>{r.previous??"—"}</td><td>{project.start[i].label}</td>
        </tr>)}</tbody>
      </table></div>
    </details>}
    <div className="tr-scores">
      {previous!==null&&<Score name="Previous model" count={previous} n={n}/>}
      {updated&&<Score name="Originals only" count={initial} n={n}/>}
      <Score name={updated?"Browser tagger now":"Browser tagger"} count={current} n={n}/>
    </div>
    <p>{previous!==null?<><b>{gained}</b> matched only by Studio · <b>{lost}</b> matched only by the previous model. </>:
      agreement?<>{n-current} decisions differ from the old model. </>:<>No paired prior predictions. </>}
      {abstained>0&&<>{abstained} left for review and counted as misses. </>}
      {paired>0&&paired<scores.length&&<>Scores exclude {scores.length-paired} tasks without a prior prediction. </>}
    </p>
    {(n<30||project.start.length+scores.length<50)&&<small>Small sample. One task changes this score by {(100/n).toFixed(1)} percentage points. Test on fresh requests before relying on it.</small>}
    <details>
      <summary>Review held-out decisions ({scores.length})</summary>
      <div className="tr-scroll" role="region" aria-label="Individual decisions" tabIndex={0}>
        <table><thead><tr><th>Task ID</th>{!agreement&&<th>{report.synthetic?"Target":"Reference"}</th>}
          <th>Previous</th>{updated&&<th>Originals only</th>}<th>Browser tagger</th></tr></thead>
          <tbody>{scores.map(s=><tr key={s.id}>
            <td>{s.id}</td>{!agreement&&<td>{s.label}</td>}<td>{s.previous??"Missing"}</td>
            {updated&&<td>{s.initial||"Needs review"}</td>}<td>{s.current||"Needs review"}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </details>
  </section>
}
