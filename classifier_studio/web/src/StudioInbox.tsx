import {useState,useEffect,useRef,useMemo} from "react"
import {ArrowRight,ChevronDown,Download,LockKeyhole,Check,RefreshCw} from "lucide-react"
import Tagger from "./inbox/Tagger"
import {training,withTag,demo,batchMatches,overlaps,traits,type Project,type Decision} from "./inbox/data"
import {TraceComparison} from "./traces/TraceComparison"
import "./traces/traces.css"
import {reviewExample as batchExample} from "./examples"
import QwenBenchmark from "./QwenBenchmark"
import {chooseAdapter,demoAdapter,matchingRuns,recipeFor,recipeName,type Model,type Recipe} from "./qwenModels"
import {labels} from "./inbox/fit"
import TopicWriter from "./TopicWriter"
import {ChipArt} from "./Training"
import "./qwen.css"

const url="http://127.0.0.1:8788/api/qwen"
type State={training:boolean;classifierKit?:boolean;wordKit?:boolean;wordTraining?:boolean;available:boolean;models:Model[];evidence?:{unverified?:string[]}}
type Job={id:string;recipe?:Recipe;status:"training"|"failed"|"finished";error?:string;fingerprint:string;labels:string[];n:number}
type Prediction={model:string;ranking:string[];adapterSHA256:string;fingerprint:string|null}
type Props={project:Project;apply:(next:Project)=>void;current:string}
const label=(s:string)=>s.slice(0,1).toUpperCase()+s.slice(1)
const fail=(e:unknown)=>e instanceof Error?e.message:"Please retry."
async function service<T>(rest:string,body?:object):Promise<T>{
  let response:Response
  try{
    response=await fetch(url+rest,{cache:"no-store",credentials:"omit",redirect:"error",referrerPolicy:"no-referrer",
      signal:AbortSignal.timeout(45000),
      ...(body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{})})
  }catch{throw Error("No answer from local Studio. Check that typed/v5/sidecar.py is running on this computer.")}
  if(!response.ok)throw Error((await response.json()).error||"Check the selected model.")
  if(rest==="/kit")return await response.blob() as T
  return response.json()
}
async function hash(rows:{text:string;label:string}[]){
  const b=new TextEncoder().encode(JSON.stringify(rows.map(r=>[r.text,r.label])))
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256",b))].map(i=>i.toString(16).padStart(2,"0")).join("")
}
function download(blob:Blob){
  const a=document.createElement("a")
  a.href=URL.createObjectURL(blob);a.download="studio-qwen3-06b.zip"
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000)
}

function Qwen({project,apply,current}:Props){
  const root=useRef<HTMLElement>(null)
  const [open,expand]=useState(false), [state,update]=useState<State|null>(null)
  const [busy,work]=useState(""),[problem,error]=useState(""),[status,note]=useState("")
  const [selection,select]=useState<string|null>(null), [prediction,show]=useState<Prediction|null>(null)
  const [text,type]=useState(""), [choice,choose]=useState(""), [job,setJob]=useState<Job|null>(null)
  const [fingerprint,identify]=useState(""), [mode,change]=useState<"try"|"train">("try")
  const rows=useMemo(()=>training(project).map(({text,label})=>({text,label})),[project])
  const names=labels(rows)
  const personal:Model[]=job?.status==="finished"?[{id:job.id,recipe:recipeFor(job),title:"Your saved run · "+job.n+" chats",fingerprint:job.fingerprint,labels:job.labels}]:[]
  const [restored,list]=useState<Model[]>([])
  const models=personal.concat(restored.filter(x=>x.fingerprint===fingerprint&&x.id!==personal[0]?.id),state?.models||[])
  const params=new URLSearchParams(location.search),requested=params.get("method")
  const support=names.join(",")==="account,billing,delivery,refund,technical"
  const [method,setMethod]=useState<"default"|Recipe>("default")
  const useWords=support&&(method==="words"||method==="default"&&requested!=="classifier")
  const recipe:Recipe=useWords?"words":"classifier"
  const kitAvailable=useWords?state?.wordKit===true:state?.classifierKit!==false
  const matched=models.filter(x=>!!fingerprint&&x.fingerprint===fingerprint)
  // The browser's 70-chat sample has only a classifier head. An explicit recipe always wins.
  const original70=!requested&&method==="default"&&matched.some(m=>m.id==="studio70")
  const preferred=original70?"classifier":recipe
  const expected=original70?"studio70":demoAdapter(params,rows.length,preferred)
  const adapter=chooseAdapter(models,fingerprint,selection,preferred,expected)
  const scope=adapter?.fingerprint===fingerprint&&!!fingerprint
  const sameTags=!!adapter&&names.length===adapter.labels.length&&names.every(t=>adapter.labels.includes(t))
  const trainingNow=job?.status==="training"
  const canTrain=useWords?state?.wordTraining:state?.training
  const request=()=>useWords?{rows,fingerprint,recipe:"words"}:{rows,fingerprint}
  const enabled=!!state&&!!fingerprint&&!busy&&!trainingNow
  const missing=project.extras.filter(x=>x.pending).length
  async function run(title:string,fn:()=>Promise<void>){
    if(busy)return
    work(title);error("");note("")
    try{await fn()}catch(e){error(fail(e))}finally{work("")}
  }
  function reset(){show(null);error("");note("");choose("")}
  function launch(tab:"try"|"train"){
    expand(true);change(tab);reset()
    type(current.trim()||(support?"Customer: My package still has no tracking updates after eight days. Where is it?":""))
    void run("Checking local models…",async()=>{
      const [info,fp]=await Promise.all([service<State>(""),hash(rows)])
      update(info)
      try{
        const {models:saved}=await service<{models:Model[]}>("/runs",{fingerprint:fp})
        list(saved.filter(m=>m.fingerprint===fp))
      }catch{/* Restored runs remain optional. */}
      let previous=""
      try{previous=localStorage.getItem("studio.recent.qwen")||""}catch{}
      if(!job&&/^(word-)?[0-9a-f]{32}$/.test(previous)){
        try{
          const prev=await service<Job>("/training/"+previous)
          if(prev.fingerprint===fp||prev.status==="training")setJob(prev)
        }catch{/* The local runtime may be new. */}
      }
    })
  }
  const lastProject=useRef("")
  useEffect(()=>{
    let stale=false
    identify("")
    void hash(rows).then(s=>{
      if(stale)return
      if(lastProject.current&&lastProject.current!==s){select(null);show(null);choose("");note("")}
      lastProject.current=s
      identify(s)
      if(open){
        void service<{models:Model[]}>("/runs",{fingerprint:s})
          .then(({models:saved})=>{if(!stale)list(saved.filter(m=>m.fingerprint===s))})
          .catch(()=>{})
      }
    })
    return ()=>{stale=true}
  },[rows,open])
  useEffect(()=>{
    if(!job||job.status!=="training")return
    let stale=false,timer=0
    async function check(){
      try{
        const res=await service<Job>("/training/"+job!.id)
        if(stale)return
        if(res.id!==job!.id||res.fingerprint!==job!.fingerprint)throw Error("Training data changed.")
        if(res.status==="finished"){reset();select(res.id);change("try");note("Your adapter is ready. Test a new message.")}
        if(res.status==="failed")error(res.error||"Training stopped. Check the local log.")
        setJob(res)
      }catch(e){if(!stale){error(fail(e));timer=window.setTimeout(check,15000)}}
    }
    timer=window.setTimeout(check,5000)
    return ()=>{stale=true;clearTimeout(timer)}
  },[job])
  const openPanel=useRef(launch)
  openPanel.current=launch
  useEffect(()=>{
    function onLink(){
      const h=location.hash
      if(h==="#qwen"||h==="#train-project"){
        openPanel.current(h==="#qwen"?"try":"train")
        requestAnimationFrame(()=>root.current?.scrollIntoView({block:"start"}))
      }
      if(h==="#local-drafts"||h==="#write"){
        const box=document.getElementById("local-drafts")
        if(box instanceof HTMLDetailsElement)box.open=true
        requestAnimationFrame(()=>document.querySelector(h)?.scrollIntoView({block:"start"}))
      }
    }
    window.addEventListener("hashchange",onLink)
    window.addEventListener("studio-open-qwen",onLink)
    window.addEventListener("studio-open-practice",onLink)
    if(!open)onLink()
    return ()=>{window.removeEventListener("hashchange",onLink);window.removeEventListener("studio-open-qwen",onLink);window.removeEventListener("studio-open-practice",onLink)}
  },[])
  function ask(){
    if(!adapter)return
    reset()
    void run("Reading the conversation locally…",async()=>{
      const result=await service<Prediction>("/predict",{model:adapter.id,text})
      if(result.model!==adapter.id||result.fingerprint!==adapter.fingerprint||!adapter.labels.includes(result.ranking[0]))
        throw Error("This prediction belongs to a different model.")
      show(result);choose(result.ranking[0])
    })
  }
  function approve(){
    try{
      apply(withTag(project,{text,label:choice}))
      reset();note("Saved in this project. The browser preview updated. Train again for Qwen to learn the correction.")
    }catch(e){error(fail(e))}
  }
  function findRun(){
    void run("Matching saved runs…",async()=>{
      const {models}=await service<{models:Model[]}>("/runs",{fingerprint})
      const available=matchingRuns(models,fingerprint,recipe)
      list(models.filter(m=>m.fingerprint===fingerprint))
      if(!available.length){
        note("No matching run here yet for "+recipeName(recipe)+". Check the recipe and training rows or restore the finished GPU run first.")
        return
      }
      reset();select(available.length===1?available[0].id:"");change("try")
      note("Found "+available.length+" matching run"+(available.length===1?". Ready to test.":"s. Choose a saved adapter to test."))
    })
  }
  function train(){
    void run("Starting Halo…",async()=>{
      const result=await service<Job>("/train",request())
      if(result.fingerprint&&result.fingerprint!==fingerprint)throw Error("Training set changed. Check your local run.")
      try{localStorage.setItem("studio.recent.qwen",result.id)}catch{}
      setJob({...result,fingerprint})
    })
  }
  return <section id="qwen" className="q-work" ref={root} aria-labelledby="q-title">
    <span id="train-project" aria-hidden="true"/>
    <div className="q-header">
      <ChipArt working={!!busy||trainingNow}/>
      <div><div className="ib-by">White Circle Halo · ft-hf</div>
        <h2 id="q-title">Qwen3-0.6B</h2>
        <p>Try a trained adapter or train a new one on your selected chats.</p>
      </div>
      {open?<button className="quiet" onClick={()=>expand(false)}>Collapse <ChevronDown/></button>:
       <button className="key" onClick={()=>launch("try")}>Open Qwen <ArrowRight/></button>}
    </div>
    {open&&<div className="q-body">
      <div className="q-tabs">{(["try","train"] as const).map(k=><button key={k} disabled={!!busy} aria-pressed={mode===k} onClick={()=>{change(k);error("");note("")}}>
        {k==="try"?"Try a message":"Train on my project"}</button>)}</div>
      {!!state?.evidence?.unverified?.length&&<p role="status">Studio couldn’t verify these runs and left them out · {state.evidence.unverified.join(", ")}.</p>}
      {state&&mode==="try"&&(models.length>0&&state.available?<div className="q-split">
        <div className="q-form">
          <label>Conversation for Qwen
            <textarea value={text} disabled={!!busy} maxLength={6000} onChange={e=>{type(e.target.value);reset()}}/>
          </label>
          <div className="ib-actions">
            <button className="key primary" onClick={ask} disabled={!!busy||!adapter||!text.trim()}>Ask Qwen <ArrowRight/></button>
            {current.trim()&&current!==text&&<button className="quiet" onClick={()=>{type(current);reset()}}>Use message above</button>}
          </div>
          <small><LockKeyhole/>Only the text above goes to your local computer for this prediction.</small>
        </div>
        <div className="q-aside">
          <label>Saved adapter
            <select value={adapter?.id??""} disabled={!!busy||!fingerprint} onChange={e=>{select(e.target.value);reset()}}>
              {!adapter&&<option value="" disabled>Choose a saved adapter</option>}
              {models.map(m=><option key={m.id} value={m.id}>{m.title.toLowerCase().includes("tag words")?m.title:recipeName(recipeFor(m))+" · "+m.title}</option>)}
            </select>
          </label>
          {!adapter&&!!fingerprint&&<small role="status">
            {selection===""?"Several runs match. Select a run above.":expected?"The requested "+recipeName(preferred)+" demo is unavailable for these rows.":
              matched.length?"Select a saved adapter and check its recipe before testing.":"No saved adapter matches these training rows."}
            {" "}You can choose another adapter for a separate prediction or train this project.
          </small>}
          {adapter&&<small>{scope?"Matches your current training rows.":"Separate from your current project."} {adapter.n!==undefined&&
            <>{adapter.correct}/{adapter.n} matched on {adapter.id==="pilot"?"the earlier pilot check":adapter.n===15?"the 15 synthetic checks":"development chats"}. </>}Review each suggestion.</small>}
          {adapter&&prediction?.model===adapter.id&&<div className="q-pred" role="status">
            <small>Qwen suggests</small><strong>{label(prediction.ranking[0])}</strong>
            <small>Second choice · {label(prediction.ranking[1])}</small>
            {sameTags?<><label>Keep or correct the tag
              <select value={choice} onChange={e=>choose(e.target.value)}>{names.map(t=><option key={t} value={t}>{label(t)}</option>)}</select>
            </label><button className="key" onClick={approve}><Check/>Save to project</button></>:<p>This adapter uses different tags. Train on your project to use your own.</p>}
            <small>Adapter SHA-256 · {prediction.adapterSHA256.slice(0,12)}</small>
          </div>}
        </div>
      </div>:<p>Install the pinned Qwen weights and a verified adapter to enable predictions on this computer. You can still prepare training.</p>)}
      {state&&mode==="train"&&<div className="q-split">
        <div className="q-form">
          <h3>{rows.length} {rows.length===1?"example":"examples"} · {names.length} tags</h3>
          <div className="ib-counts">{names.map(t=><span key={t}>{label(t)} <b>{rows.filter(r=>r.label===t).length}</b></span>)}</div>
          <small>{project.check.length} checks and {missing} pending suggestions stay out. Only selected text and tags go to the training service on this computer.</small>
          {support&&<label>How Qwen learns
            <select disabled={!!busy||trainingNow} value={useWords?"words":"classifier"}
              onChange={e=>{setMethod(e.target.value==="words"?"words":"classifier");select(null);reset()}}>
              <option value="classifier">Classify chats · 70 updates</option>
              <option value="words">Predict tag words · 40 updates</option>
            </select>
            <small>{useWords?"Halo teaches Qwen to answer with one of your five topic words.":"Halo trains a new classifier on top of Qwen."}</small>
          </label>}
          <small>Qwen training rows · SHA-256 · {fingerprint.slice(0,12)}</small>
        </div>
        <div className="q-aside">
          <h3>{canTrain?"Your local GPU":"Train on a GPU"}</h3>
          <p>{canTrain?"Halo will keep these examples, logs and adapter on this computer.":"Local Halo training is unavailable for this recipe."+(kitAvailable?" Take the private kit to a Linux GPU with Halo installed. It includes the selected rows, recipe and runner.":"")}</p>
          {canTrain&&<button className="key primary" onClick={train} disabled={!enabled}>Train Qwen with Halo <ArrowRight/></button>}
          {!kitAvailable&&<p role="status">The local service cannot prepare a {recipeName(recipe)} kit. Check the selected recipe or reconnect to a compatible service.</p>}
          <button className={canTrain?"quiet":"key"} disabled={!enabled||!kitAvailable} onClick={()=>void run("Preparing your kit…",async()=>{
            download(await service<Blob>("/kit",request()))
            note("Kit prepared. Keep it private. The README explains how to run it.")
          })}><Download/>Save training kit</button>
          <details className="q-restore">
            <summary>Already trained this project?</summary>
            <p>On this computer, look for finished runs with the same training rows. If you trained elsewhere, bring your own run folder back first.</p>
            <small>In the Studio v5 folder run <code>python -B restore_run.py /path/to/run-folder</code></small>
            <button type="button" className="key" disabled={!enabled} onClick={findRun}>Find matching runs</button>
          </details>
        </div>
      </div>}
      {scope&&adapter&&state?.available&&project.check.length>0&&<QwenBenchmark key={fingerprint+adapter.id} project={project} model={adapter.id} fingerprint={fingerprint} synthetic={project.report?.synthetic??(project.check.length===60&&project.check[0]?.text===demo().check[0]?.text)}/>}
      {(busy||trainingNow||status)&&<p role="status" className="q-notice">{busy||(trainingNow?"Halo is training Qwen locally. This may take a few minutes.":status)}</p>}
      {problem&&<div className="q-notice" role="alert">{problem} {!state&&<button className="quiet" onClick={()=>launch(mode)}><RefreshCw/>Reconnect</button>}</div>}
    </div>}
  </section>
}


function Variations({project,apply}:Pick<Props,"project"|"apply">){
  const [slot,pick]=useState(0),[draft,put]=useState(""),[pending,wait]=useState(false)
  const [message,say]=useState("")
  const source=project.start[slot]||project.start[0]
  const example=batchExample.length>0&&project.report?.synthetic&&project.report.binding==="578274d6"&&
    project.start.length===44&&project.extras.length===0
  function add(extras:Decision[]){
    try{
      apply({...project,extras:[...project.extras,...extras]})
      put("");say("Added to review. Open Review under Training examples to choose what to keep.")
    }catch(e){say(fail(e))}
  }
  async function write(){
    wait(true);say("");put("")
    try{
      const r=await service<{text:string}>("/draft",{text:source.text,label:source.label})
      const proposed={text:r.text,label:source.label}
      const t=traits(r.text)
      if(batchMatches(project,[proposed])[0].kind!=="new"||
        [...project.start,...project.extras,...project.feedback].some(x=>overlaps(t,traits(x.text))))
        throw Error("Draft overlaps another example. Try another message.")
      put(r.text)
    }catch(e){say(fail(e))}finally{wait(false)}
  }
  return <section className="q-rewrite">
    {example&&<><h2>Practice with three more chats</h2>
      <p>Replay the saved drafts, then choose which ones to keep. This won’t spend any credits.</p></>}
    {example&&<button className="key" onClick={()=>add(pendingRows())}>Replay 3 OpenRouter drafts <ArrowRight/></button>}
    <details>
      <summary>Write locally with Qwen</summary>
      <p>Choose a training example. Qwen writes another version on this computer. Check the meaning before keeping it.</p>
      <label>Training example
        <select value={slot} disabled={pending} onChange={e=>{pick(+e.target.value);put("");say("")}}>
          {project.start.map((x,i)=><option key={i} value={i}>{i+1} · {label(x.label)} · {x.text.slice(0,54)}</option>)}
        </select>
      </label>
      <p>{source.text}</p>
      <button className="key" onClick={write} disabled={pending}>{pending?"Writing…":draft?"Try again":"Write a variation"}</button>
      {draft&&<div className="q-pred">
        <small>Suggested tag · {label(source.label)}</small>
        <p>{draft}</p><button className="key" onClick={()=>add([{text:draft,label:source.label,pending:true,group:source.group}])}>Send to review</button>
      </div>}
    </details>
    {message&&<p role="status">{message}</p>}
  </section>
}
function pendingRows():Decision[]{
  return batchExample.map(({text,label,group})=>({text,label,group,pending:true}))
}
function fromBatch(){
  const mode=new URLSearchParams(location.search).get("batch")
  if(mode==="starter")return {...demo(),extras:[]}
  return mode==="pending"||mode==="reviewed"?{...demo(),extras:mode==="pending"?pendingRows():batchExample}:undefined
}

export default function StudioInbox({initial}:{initial?:Project}){
  return <Tagger initial={initial??fromBatch()} extension={(project,apply,current)=><>
    {project.report&&<TraceComparison project={project} report={project.report}/>}
    <Qwen project={project} apply={apply} current={current}/>
    <details className="q-optional" id="local-drafts" open={batchExample.length>0&&!!(project.report?.synthetic&&project.report.binding==="578274d6"&&project.start.length===44&&project.extras.length===0)}>
      <summary>Add more practice examples (optional) <ChevronDown/></summary>
      <div className="q-optional-body">
        {project.start.length>0&&<Variations project={project} apply={apply}/>}
        <div id="write"><TopicWriter project={project} apply={apply}/></div>
      </div>
    </details>
  </>}/>
}
