import {useEffect,useMemo,useRef,useState} from "react"
import {download,training,validate,type Project} from "./inbox/data"
import {labels} from "./inbox/fit"
import "./qwenBenchmark.css"

type Props={project:Project;model:string;fingerprint:string;previous?:(string|null)[];agreement?:boolean;synthetic?:boolean}
type Decision={row:number;target:string;prediction:string;previous:string|null}
const endpoint="http://127.0.0.1:8788/api/qwen/predict"

export function benchmarkCounts(rows:Decision[]){
  const paired=rows.filter(r=>r.previous!==null)
  return {
    n:rows.length,matches:rows.filter(r=>r.prediction===r.target).length,
    paired:paired.length,before:paired.filter(r=>r.previous===r.target).length,
    after:paired.filter(r=>r.prediction===r.target).length,
    changed:paired.filter(r=>r.previous!==r.prediction).length,
    fixed:paired.filter(r=>r.previous!==r.target&&r.prediction===r.target).length,
    regressed:paired.filter(r=>r.previous===r.target&&r.prediction!==r.target).length
  }
}

async function hash(value:unknown) {
  const bytes=new TextEncoder().encode(JSON.stringify(value))
  const sha=await crypto.subtle.digest("SHA-256",bytes)
  return Array.from(new Uint8Array(sha),n=>n.toString(16).padStart(2,"0")).join("")
}

function source({project,previous,agreement,synthetic}:Props){
  return {previous:previous??project.report?.check.map(r=>r.previous),
    agreement:agreement??project.report?.mode==="agreement",synthetic:!!(synthetic||project.report?.synthetic)}
}

// Only the top decision is scored. Never send references, prior decisions or trace IDs.
export async function benchmarkQwen(props:Props,signal:AbortSignal,step:(done:number)=>void){
  const {model,fingerprint}=props, {previous,agreement,synthetic}=source(props)
  const p=validate(props.project), tags=labels(p.start), {check}=p
  if(!check.length)throw Error("Add separate check conversations to run a benchmark.")
  if(p.report&&((p.report.mode==="agreement")!==agreement||p.report.check.some((r,i)=>previous?.[i]!==r.previous)))
    throw Error("The selected comparison does not match the imported trace report. Reopen the project.")
  if(previous&&(previous.length!==check.length||check.some((r,i)=>{
    const old=previous[i]
    return old!==null&&(typeof old!=="string"||!old.trim()||old.length>60||agreement&&old!==r.label)
  })))throw Error("Previous decisions do not line up with the check file. Reopen the project.")
  if(!model.trim()||!fingerprint||await hash(training(p).map(r=>[r.text,r.label]))!==fingerprint)
    throw Error("This adapter does not match the current training examples. Select a matching run.")
  const checkSHA256=await hash(check.map((r,i)=>[r.text,r.label,previous?.[i]??null]))
  const rows:Decision[]=[]
  let adapterSHA256=""
  for(const [i,{text,label}] of check.entries()){
    signal.throwIfAborted()
    const request=AbortSignal.any([signal,AbortSignal.timeout(45000)])
    let data
    try{
      const response=await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({model,text}),signal:request,credentials:"omit",redirect:"error",referrerPolicy:"no-referrer",cache:"no-store"})
      if(!response.ok)throw Error()
      data=await response.json()
    }catch{
      signal.throwIfAborted()
      throw Error("Local Qwen could not score row "+(i+1)+". Check the service and conversation length, then retry.")
    }
    signal.throwIfAborted()
    const ranking:unknown=data?.ranking
    if(data?.model!==model||data.fingerprint!==fingerprint||
       typeof data.adapterSHA256!=="string"||!/^[a-f0-9]{64}$/i.test(data.adapterSHA256)||
       adapterSHA256&&adapterSHA256!==data.adapterSHA256||
       !Array.isArray(ranking)||ranking.length!==tags.length||!tags.every(t=>ranking.includes(t)))
      throw Error("Model, weights or tags changed at row "+(i+1)+". Select the trained adapter again.")
    adapterSHA256=data.adapterSHA256
    rows.push({row:i+1,target:label,prediction:ranking[0],previous:agreement?null:previous?.[i]??null})
    step(rows.length)
  }
  return {format:"studio-qwen-check/v1",model,fingerprint,adapterSHA256,checkSHA256,
    metric:agreement?"agreement":"reference",synthetic:!!synthetic,completedAt:new Date().toISOString(),
    counts:benchmarkCounts(rows),byTag:tags.map(tag=>({tag,...benchmarkCounts(rows.filter(r=>r.target===tag))})),rows}
}

type Report=Awaited<ReturnType<typeof benchmarkQwen>>
type View={scope:string;done:number;running?:boolean;cancelled?:boolean;error?:string;report?:Report}

// The report contains row positions only. Show text in the local project without
// copying held-out requests to the download, training data or review queue.
function InspectDecisions({report,project}:{report:Report;project:Project}){
  const differences=report.rows.filter(r=>r.prediction!==r.target||r.previous!==null&&r.previous!==r.target)
  const [only,filter]=useState(!!differences.length),[index,move]=useState(0)
  const rows=only?differences:report.rows, r=rows[index]
  if(!r)return null
  const agreement=report.metric==="agreement"
  const target=agreement?"Previous model":report.synthetic?"Generated target":"Reference"
  const result=r.prediction===r.target
    ? r.previous!==null&&r.previous!==r.target?"Qwen alone matched":"Match"
    : r.previous===r.target?"Previous model alone matched":agreement?"Different decision":r.previous!==null?"Neither matched":"Different tag"
  return <details className="q-inspect">
    <summary>Inspect decisions · {differences.length} {differences.length===1?"difference":"differences"}</summary>
    <div className="q-bench-head">
      <strong>Check {r.row} of {report.rows.length}</strong>
      {!!differences.length&&differences.length!==report.rows.length&&<button className="quiet" type="button"
        onClick={()=>{move(0);filter(!only)}}>{only?"Show all checks":"Differences only"}</button>}
    </div>
    <div className="q-decision" aria-live="polite" aria-atomic="true">
      <blockquote>{project.check[r.row-1].text}</blockquote>
      <dl>
        <div><dt>{target}</dt><dd>{r.target}</dd></div>
        {r.previous!==null&&<div><dt>Previous model</dt><dd>{r.previous}</dd></div>}
        <div><dt>Qwen</dt><dd>{r.prediction}</dd></div>
      </dl>
      <small>{result}</small>
    </div>
    <div className="q-bench-head">
      <button className="quiet" type="button" disabled={!index} onClick={()=>move(index-1)}>← Previous</button>
      <small>{index+1} / {rows.length}</small>
      <button className="quiet" type="button" disabled={index+1===rows.length} onClick={()=>move(index+1)}>Next →</button>
    </div>
    <small>Read only. These checks stay out of training. The download leaves out request text.</small>
  </details>
}

export default function QwenBenchmark(props:Props){
  const {project,model,fingerprint}=props
  const {previous,agreement,synthetic}=useMemo(()=>source(props),[props])
  const scope=useMemo(()=>JSON.stringify([model,fingerprint,training(project),project.check,previous,agreement,synthetic]),
    [model,fingerprint,project,previous,agreement,synthetic])
  const [view,set]=useState<View>()
  const active=useRef<AbortController|null>(null)
  const state=view?.scope===scope?view:undefined
  const report=state?.report,c=report?.counts,n=project.check.length
  useEffect(()=>{
    set(undefined)
    return ()=>{active.current?.abort();active.current=null}
  },[scope])

  async function run(){
    if(active.current||!n)return
    const controller=new AbortController()
    active.current=controller
    let done=0
    set({scope,done,running:true})
    try{
      const result=await benchmarkQwen(props,controller.signal,count=>{
        done=count
        if(active.current===controller)set({scope,done,running:true})
      })
      if(active.current===controller)set({scope,done,report:result})
    }catch(e){
      if(active.current===controller)set({scope,done,error:e instanceof Error?e.message:"Check your local Qwen service."})
    }finally{
      if(active.current===controller)active.current=null
    }
  }
  function cancel(){
    active.current?.abort();active.current=null
    set({scope,done:state?.done??0,cancelled:true})
  }
  function save(){
    if(!report)return
    try{download(JSON.stringify(report,null,2),"qwen-check-"+report.adapterSHA256.slice(0,10)+".json")}
    catch{set({scope,done:n,report,error:"Could not start the download. Check browser permissions."})}
  }

  return <section className="q-bench" aria-label="Qwen benchmark">
    <div className="q-bench-head">
      <div>
        <h3>{agreement?"Agreement with previous decisions":synthetic?"Benchmark against generated targets":"Benchmark against reference tags"}</h3>
        <p>{n?n+" held-out "+(n===1?"conversation":"conversations")+" · Qwen reads each message locally, without its tag.":"Add a separate check file to test this adapter."}</p>
      </div>
      {n>0&&(state?.running?<button type="button" className="key" onClick={cancel}>Cancel</button>:
        <button type="button" className="key" onClick={run}>{report?"Run again":"Run benchmark"}</button>)}
    </div>
    {synthetic&&<small className="q-bench-warning">Includes synthetic data. Check real conversations before relying on these results.</small>}
    {agreement&&<small>Agreement measures how often Qwen repeats a decision. It cannot show whether that decision was correct.</small>}
    {state?.running&&<div className="q-bench-progress"><progress aria-label="Check progress" value={state.done} max={n}/><span>{state.done} / {n}</span></div>}
    {state?.cancelled&&<small role="status">Cancelled after {state.done} of {n}. No partial score saved.</small>}
    {state?.error&&<p role="alert" className="q-bench-warning">{state.error}</p>}
    {report&&c&&<>
      <div className="q-bench-result" role="status">
        <strong>{c.matches} / {c.n} {agreement?"agreed":"matched"}</strong>
        {!!c.paired&&<p>On {c.paired} with prior decisions, matches went from <b>{c.before} to {c.after}</b>.
          {" "}{c.changed} changed · {c.fixed} gained · {c.regressed} lost</p>}
      </div>
      <InspectDecisions key={report.completedAt} project={project} report={report}/>
      <details>
        <summary>Results by tag</summary>
        <div className="q-bench-table"><table>
          <thead><tr><th>{agreement?"Recorded":synthetic?"Target":"Reference"}</th><th>{agreement?"Agreed":"Matched"}</th>
            {!!c.paired&&<><th>Prior → Qwen</th><th>Changed</th><th>Gained</th><th>Lost</th></>}</tr></thead>
          <tbody>{report.byTag.map(r=><tr key={r.tag}><th>{r.tag}</th><td>{r.n?r.matches+" / "+r.n:"—"}</td>
            {!!c.paired&&<><td>{r.paired?r.before+" → "+r.after+" of "+r.paired:"—"}</td>
              <td>{r.paired?r.changed:"—"}</td><td>{r.paired?r.fixed:"—"}</td><td>{r.paired?r.regressed:"—"}</td></>}</tr>)}</tbody>
        </table></div>
        <small>Each row counts one tag in the check file. A dash means there were no examples to compare.</small>
      </details>
      <div className="q-bench-head"><small>Adapter {report.adapterSHA256.slice(0,12)} · Use fresh examples after tuning.</small>
        <button type="button" className="quiet" onClick={save}>Save decisions without text</button></div>
    </>}
  </section>
}
