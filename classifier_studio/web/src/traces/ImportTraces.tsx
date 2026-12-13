import {useEffect,useMemo,useRef,useState} from "react"
import {ArrowRight,Download,FileText,LockKeyhole,RefreshCw,Upload} from "lucide-react"
import {hasStudy} from "../examples"
import {download,readFile,type Project} from "../inbox/data"
import {labels} from "../inbox/fit"
import {parseTraces,type Mapping,type TraceFile} from "./parse"
import {prepareTraces,type TraceReport} from "./split"
import {exampleCSV,guide} from "./sample"
import "./traces.css"

export {validateTraceReport,type TraceReport} from "./split"
export {TraceComparison} from "./TraceComparison"

type Props={onReady:(project:Project,report:TraceReport)=>void;exampleRows?:unknown[];exampleTitle?:string}
type Source={name:string;file:TraceFile;map:Mapping}
const fields:[keyof Mapping,string,string][]=[
  ["id","Task ID","Missing task ID"],["input","Original request","Missing request"],
  ["prediction","Previous model decision","No previous decisions"],["reference","Independent reference","None · measure agreement"],
]
const errorText=(e:unknown)=>e instanceof Error?e.message:"Could not read that file. Try exporting CSV or JSONL again."

function FieldMap({source,onChange}:{source:Source;onChange:(map:Mapping)=>void}){
  return <div className="tr-fields">{fields.map(([key,title,empty])=>{
    const options=source.file.choices[key],required=key==="id"||key==="input"
    return <label key={key}>{key==="reference"&&source.file.synthetic?"Generated target":title}
      <select value={source.map[key]} disabled={!options.length} onChange={event=>{
        const map={...source.map,[key]:event.target.value}
        if(map.reference&&map.reference===map.prediction)map[key==="reference"?"prediction":"reference"]=""
        onChange(map)
      }}>
        {(!required||!options.length)&&<option value="">{empty}</option>}
        {options.map(o=><option key={o}>{o}</option>)}
      </select>
    </label>
  })}</div>
}

function Exceptions({result}:{result:ReturnType<typeof prepareTraces>}){
  return <>{([["Excluded records",result.excluded],["Related records set aside",result.related],["Missing predictions",result.unpaired]] as const)
    .map(([title,issues])=>issues.length?<details className="tr-issues" key={title}>
      <summary>{title} ({issues.length})</summary>
      <ul>{issues.map(({line,reason})=><li key={line}><b>Record {line}</b> · {reason}</li>)}</ul>
    </details>:null)}</>
}

function Split({project}:{project:Project}){
  const train=project.start.length,check=project.check.length
  return <>
    <div className="tr-scale" aria-label={train+" training tasks and "+check+" evaluation tasks"}>
      <span style={{width:(train/(train+check)*100)+"%"}}/>
    </div>
    <div className="tr-key"><span><b>{train}</b> Train</span><span><b>{check}</b> Evaluate</span></div>
    <details className="tr-distribution">
      <summary>Split by label</summary>
      <table><thead><tr><th>Label</th><th>Train</th><th>Evaluate</th></tr></thead>
        <tbody>{labels(project.start).map(tag=><tr key={tag}><td>{tag}</td>
          <td>{project.start.filter(r=>r.label===tag).length}</td>
          <td>{project.check.filter(r=>r.label===tag).length}</td></tr>)}</tbody>
      </table>
    </details>
  </>
}

export default function ImportTraces({onReady,exampleRows,exampleTitle}:Props){
  const picker=useRef<HTMLInputElement>(null)
  const [source,setSource]=useState<Source|null>(null),[error,setError]=useState("")
  const [confirmed,confirm]=useState(false),[busy,setBusy]=useState(false),[over,hover]=useState(false)
  const result=useMemo(()=>source?prepareTraces(source.file,source.map):null,[source])
  const project=result?.project, report=result?.report
  const exampleJSONL=useMemo(()=>exampleRows?.map(r=>JSON.stringify(r)).join("\n"),[exampleRows])
  const agreement=source&&!source.map.reference
  const verify=agreement||source?.map.reference==="label"||source?.map.reference==="tag"
  useEffect(()=>{document.title="Import decisions · Classifier Studio"},[])
  async function load(file?:File){
    if(busy)return
    setBusy(true);setSource(null);confirm(false);setError("");hover(false)
    try{
      const replay=!!exampleJSONL
      const data=file?await readFile(file):exampleJSONL||exampleCSV
      const parsed=parseTraces(data,file?.name??(replay?"demo.jsonl":"demo.csv"),!file)
      setSource({name:file?.name??(replay?exampleTitle||"Example model decisions":"Fictional support requests"),file:parsed,map:parsed.defaults})
    }catch(e){setError(errorText(e))}
    finally{setBusy(false)}
  }
  function open(){
    if(!project||!report||verify&&!confirmed)return
    try{onReady(project,report)}catch(e){setError(errorText(e))}
  }
  return <div className="tr-route">
    <header className="masthead"><div className="between">
      <a className="brand" href="./" aria-label="Classifier Studio home">
        <svg className="studio-logo" aria-hidden="true" viewBox="0 0 38 38" fill="none">
          <path d="M2 22.4 19 30l17-7.6v5.2L19 35 2 27.6Z" fill="#bc370d"/>
          <path d="m2 14 17 7.5L36 14v5.4L19 27 2 19.4Z" fill="#fa6223"/>
          <path d="m2 10.4 17-7.5 17 7.5L19 18Z" fill="#ff9950"/>
          <path d="m19 2.9 17 7.5L36 10.4 19 18Z" fill="#ff752b"/>
        </svg><strong>Classifier Studio</strong><span>Built on Halo</span>
      </a>
      <div className="mast-controls">
        {hasStudy&&<a className="quiet" href="?study=inbox">Tagger</a>}
        <a className="quiet" href="?study=case">Results</a>
      </div>
    </div></header>
    <main>
      <div className="tr-intro">
        <div className="tr-local"><LockKeyhole/>Import runs in your browser</div>
        <h1>Train a model from past decisions</h1>
        <p>Classifier Studio is a local app that teaches a small model to label new requests. For example, it can suggest <strong>Billing</strong> for a duplicate charge or <strong>Delivery</strong> for a missing parcel.</p>
        <p>Review the split, then choose <strong>Open in Studio</strong> for a browser preview. To train, select <strong>Open Qwen</strong> → <strong>Train on my project</strong>. With the local service running, save a kit or train with Halo on a configured GPU.</p>
      </div>
      <input type="file" hidden ref={picker} accept=".csv,.jsonl,.ndjson" aria-label="Decision trace file"
        onChange={e=>{const file=e.target.files?.[0];e.target.value="";if(file)void load(file)}}/>
      <div className="tr-grid">
        <section className="tr-card">
          {!source?<div className="tr-choose">
            <h2>Bring at least 30 tagged requests</h2>
            <div className={"tr-drop"+(over?" over":"")} onDragOver={e=>{e.preventDefault();hover(true)}}
              onDragLeave={()=>hover(false)} onDrop={e=>{
                e.preventDefault();hover(false)
                if(e.dataTransfer.files.length===1)void load(e.dataTransfer.files[0])
                else setError("Choose a single CSV or JSONL file.")
              }}>
              <Upload aria-hidden="true"/>
              <strong>Drop a CSV or JSONL file here</strong>
              <small>Up to 1,000 records · 3 MB</small>
              <button className="key primary" disabled={busy} onClick={()=>picker.current?.click()}>{busy?"Reading file…":"Choose a file"}</button>
            </div>
            <div className="tr-replay">
              <div><strong>{exampleTitle||"Fictional support requests"}</strong>
                <small>{exampleRows?.length||50} example tasks · Provisional targets</small></div>
              <button className="key" disabled={busy} onClick={()=>void load()}>Try example<ArrowRight/></button>
            </div>
          </div>:<>
            <div className="tr-source">
              <div><strong><FileText/>{source.name}</strong><small>{source.file.rows.length} records read</small></div>
              <button className="quiet" onClick={()=>picker.current?.click()}><RefreshCw/>Import another file</button>
            </div>
            <h2>Check your fields</h2>
            <FieldMap source={source} onChange={map=>{setSource({...source,map});confirm(false);setError("")}}/>
            {source.map.input.endsWith("messages")&&<small>Only the first user request is used as input. Assistant reasoning and other turns are ignored.</small>}
            {project&&<details className="tr-preview"><summary>Preview one training task</summary>
              <small>{project.start[0].group} · {project.start[0].label}</small><p>{project.start[0].text}</p>
            </details>}
            {result&&<Exceptions result={result}/>}
          </>}
          {error&&<div role="alert" className="tr-warn">{error}</div>}
          <div className="tr-tools">
            {!source&&exampleJSONL&&<button className="quiet" onClick={()=>download(exampleJSONL+"\n","studio-openrouter-example.jsonl")}><Download/>Example JSONL</button>}
            <button className="quiet" onClick={()=>download(exampleCSV,"studio-decisions.csv")}><Download/>CSV template</button>
            <button className="quiet" onClick={()=>download(guide.join("\n\n")+"\n","studio-import-guide.txt")}><Download/>Import guide</button>
          </div>
        </section>
        <aside className="tr-card tr-plan" aria-live="polite">
          {source&&result?<>
            <h2>{result.count} independent tasks</h2>
            {project&&report?<><Split project={project}/>
              {result.count<50&&<p className="tr-warn">Small sample. Aim for at least 50 independent tasks for a steadier comparison.</p>}
              {report.synthetic&&<p><b>Provisional targets.</b> These are generated examples. A match to the intended label does not establish accuracy on real requests.</p>}
              {agreement?<p>Studio will learn from the old decisions. Without an independent reference, the score measures agreement only.</p>:
                <p>{report.check.some(r=>r.previous!==null)?
                  "Both models will be compared on the same "+report.check.filter(r=>r.previous!==null).length+" held-out tasks with a prior prediction.":
                  "No paired predictions in the evaluation set. Studio can still score its own decisions against your references."}</p>}
              {verify&&<label className="tr-confirm">
                <input type="checkbox" checked={confirmed} onChange={e=>confirm(e.target.checked)}/>
                {agreement?"Use model predictions as training labels and measure agreement only.":"I confirm these labels are independent of the previous model’s decisions."}
              </label>}
              <small><LockKeyhole/>Evaluation tasks stay out of training. Add and review extra examples in Studio.</small>
              <button className="key primary" disabled={!!verify&&!confirmed} onClick={open}>Open in Studio<ArrowRight/></button>
            </>:<><p className="tr-warn" role="alert">{result.error}</p>
              <p>Keep one original per related group. Correct missing or conflicting fields before importing again.</p></>}
          </>:<>
            <h2>How the split works</h2>
            <ol>
              <li><strong>Start with 30 tasks or more</strong><p>We recommend 50. Related cases, traces and duplicate inputs count once.</p></li>
              <li><strong>Set aside about a quarter</strong><p>Studio balances labels across the two sets. Extra examples go into training only.</p></li>
              <li><strong>Compare the same tasks</strong><p>Supply independent answers for accuracy. With prior decisions alone, you can measure agreement.</p></li>
            </ol>
          </>}
        </aside>
      </div>
      <details className="tr-guide">
        <summary>File format and supported fields</summary>
        <pre>{'{"task_id":"t-01","text":"Can I change my delivery date?","prediction":"billing","reference":"delivery","case_id":"c-01"}'}</pre>
        {guide.map(p=><p key={p}>{p}</p>)}
      </details>
    </main>
  </div>
}
