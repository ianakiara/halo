import {useState,useEffect,useRef,useMemo} from "react"
import {ArrowRight,ChevronDown,Download,LockKeyhole,Check,RefreshCw} from "lucide-react"
import Tagger from "./inbox/Tagger"
import {training,withTag,demo,batchMatches,overlaps,traits,type Project,type Decision} from "./inbox/data"
import type {Step} from "./inbox/Workflow"
import "./traces/traces.css"
import {reviewExample as batchExample} from "./examples"
import QwenBenchmark from "./QwenBenchmark"
import {chooseAdapter,demoAdapter,matchingRuns,recipeFor,recipeName,type Model,type Recipe} from "./qwenModels"
import {labels} from "./inbox/fit"
import TopicWriter from "./TopicWriter"

import "./qwen.css"

const url="http://127.0.0.1:8788/api/qwen"
type State={training:boolean;classifierKit?:boolean;wordKit?:boolean;wordTraining?:boolean;available:boolean;models:Model[];evidence?:{unverified?:string[]}}
type Job={id:string;recipe?:Recipe;status:"training"|"failed"|"finished";error?:string;fingerprint:string;labels:string[];n:number}
type Prediction={model:string;ranking:string[];adapterSHA256:string;fingerprint:string|null}
type Props={project:Project;apply:(next:Project)=>void;current:string;step:Step;save:()=>void}
const label=(s:string)=>s.slice(0,1).toUpperCase()+s.slice(1)
const fail=(e:unknown)=>e instanceof Error?e.message:"Please retry."
async function service<T>(rest:string,body?:object):Promise<T>{
  let response:Response
  try{
    response=await fetch(url+rest,{cache:"no-store",credentials:"omit",redirect:"error",referrerPolicy:"no-referrer",
      signal:AbortSignal.timeout(45000),
      ...(body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{})})
  }catch{throw Error("Studio couldn’t reach the local service. Check that it’s running and try again.")}
  if(!response.ok)throw Error((await response.json()).error||"Check the selected model.")
  if(rest==="/kit"){
    const zip=await response.blob()
    if(zip.type!=="application/zip"||await zip.slice(0,2).text()!=="PK")throw Error("The service didn’t return a training ZIP. Check the local service and try again.")
    return zip as T
  }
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

function Qwen({project,apply,current,step,save}:Props){
  const visible=step==="Train"||step==="Validate"
  const [state,update]=useState<State|null>(null)
  const [retry,reconnect]=useState(0)
  const [checking,check]=useState(true)
  const [busy,work]=useState(""),[problem,error]=useState(""),[status,note]=useState("")
  const [selection,select]=useState<string|null>(null), [prediction,show]=useState<Prediction|null>(null)
  const [text,type]=useState(""), [choice,choose]=useState(""), [job,setJob]=useState<Job|null>(null)
  const [identity,identify]=useState<{project:Project;hash:string}>()
  const fingerprint=identity?.project===project?identity.hash:""
  const rows=useMemo(()=>training(project).map(({text,label})=>({text,label})),[project])
  const names=labels(rows)
  const personal:Model[]=job?.status==="finished"&&job.fingerprint===fingerprint?[{id:job.id,recipe:recipeFor(job),title:"Your saved run · "+job.n+" chats",fingerprint:job.fingerprint,labels:job.labels}]:[]
  const [restored,list]=useState<Model[]>([])
  const models=personal.concat(restored.filter(x=>x.fingerprint===fingerprint&&x.id!==personal[0]?.id),state?.models||[])
    .filter((m,i,all)=>all.findIndex(a=>a.id===m.id)===i)
  const params=new URLSearchParams(location.search),requested=params.get("method")
  const support=names.join(",")==="account,billing,delivery,refund,technical"
  const [method,setMethod]=useState<"default"|Recipe>("default")
  const useWords=support&&(method==="words"||method==="default"&&requested!=="classifier")
  const recipe:Recipe=useWords?"words":"classifier"
  const kitAvailable=useWords?state?.wordKit===true:state?.classifierKit===true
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
  const enabled=!!state&&!!fingerprint&&!busy&&!trainingNow&&!checking
  const missing=project.extras.filter(x=>x.pending).length
  async function run(title:string,fn:()=>Promise<void>){
    if(busy)return
    work(title);error("");note("")
    try{await fn()}catch(e){error(fail(e))}finally{work("")}
  }
  function reset(){show(null);error("");note("");choose("")}
  const started=useRef(false)
  useEffect(()=>{
    if(!visible||started.current)return
    started.current=true
    type(current.trim()||(support?"My package still has no tracking updates after eight days. Where is it?":""))
  },[visible,current,support])
  useEffect(()=>{
    if(!visible||state)return
    let stale=false
    check(true);error("")
    service<State>("").then(info=>{
      if(!Array.isArray(info.models)||typeof info.available!=="boolean")throw Error("This service needs an update. Use the version included with Studio.")
      if(!stale)update(info)
    }).catch(e=>{if(!stale)error(fail(e))}).finally(()=>{if(!stale)check(false)})
    return ()=>{stale=true}
  },[visible,state,retry])
  useEffect(()=>{
    let stale=false
    hash(rows).then(value=>{
      if(stale)return
      identify({project,hash:value})
      select(null);show(null);choose("");note("")
    }).catch(()=>{if(!stale)error("Couldn’t verify the training examples. Use the local preview at http://127.0.0.1:4173.")})
    return ()=>{stale=true}
  },[project,rows])
  useEffect(()=>{
    if(!state||!fingerprint)return
    let stale=false
    service<{models:Model[]}>("/runs",{fingerprint})
      .then(({models:saved})=>{if(!stale)list(saved.filter(m=>m.fingerprint===fingerprint))})
      .catch(()=>{/* Older services can train without restoration. */})
    let previous=""
    try{previous=localStorage.getItem("studio.recent.qwen")||""}catch{}
    if(!job&&/^(word-)?[0-9a-f]{32}$/.test(previous)){
      service<Job>("/training/"+previous).then(prev=>{
        if(!stale&&prev.id===previous&&(prev.fingerprint===fingerprint||prev.status==="training"))setJob(prev)
      }).catch(()=>{/* The local runtime may be new. */})
    }
    return ()=>{stale=true}
  },[state,fingerprint,job?.id])
  const active=useRef({step,fingerprint})
  active.current={step,fingerprint}
  useEffect(()=>{
    if(!job||job.status!=="training")return
    let stale=false,timer=0
    async function poll(){
      try{
        const res=await service<Job>("/training/"+job!.id)
        if(stale)return
        if(res.id!==job!.id||res.fingerprint!==job!.fingerprint||recipeFor(res)!==recipeFor(job!))throw Error("The service returned a different run. Check the training log.")
        if(res.status==="finished"){
          if(!Array.isArray(res.labels)||res.labels.length<2||!Number.isInteger(res.n)||res.n<2)
            throw Error("The local service returned an incomplete training result. Check the run log.")
          reset()
          if(active.current.fingerprint===res.fingerprint){
            select(res.id)
            note("Training finished. Your adapter is saved locally. Try a message or test it on reserved examples.")
            if(active.current.step==="Train")location.hash="#qwen"
          }else note("The earlier run finished. Train again to include your changes.")
        }else if(res.status==="failed")error(res.error||"Training stopped. Check the local log.")
        else if(res.status!=="training")throw Error("Couldn’t confirm training status. Studio will check again.")
        setJob(res)
      }catch(e){if(!stale){error(fail(e));timer=window.setTimeout(poll,15000)}}
    }
    timer=window.setTimeout(poll,5000)
    return ()=>{stale=true;clearTimeout(timer)}
  },[job])
  function ask(){
    if(!adapter)return
    reset()
    void run("Reading the conversation locally…",async()=>{
      const result=await service<Prediction>("/predict",{model:adapter.id,text})
      if(result.model!==adapter.id||result.fingerprint!==adapter.fingerprint||
        !/^[a-f0-9]{64}$/i.test(result.adapterSHA256)||!Array.isArray(result.ranking)||
        adapter.labels.length!==result.ranking.length||!adapter.labels.every(t=>result.ranking.includes(t)))
        throw Error("This prediction belongs to a different model.")
      if(fingerprint===active.current.fingerprint){show(result);choose(result.ranking[0])}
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
      if(active.current.fingerprint!==fingerprint)return
      reset();select(available.length===1?available[0].id:"");location.hash="#qwen"
      note("Found "+available.length+" matching run"+(available.length===1?state?.available?". Ready to test.":". Install the base model to make predictions.":"s. Choose a saved adapter to test."))
    })
  }
  function train(){
    void run("Starting Halo…",async()=>{
      const result=await service<Job>("/train",request())
      if((result.fingerprint&&result.fingerprint!==fingerprint)||result.status!=="training"||
        !/^(word-)?[0-9a-f]{32}$/.test(result.id)||recipeFor(result)!==recipe)
        throw Error("Couldn’t confirm the new training run. Check the local log before starting again.")
      try{localStorage.setItem("studio.recent.qwen",result.id)}catch{}
      setJob({...result,fingerprint})
    })
  }
  function refresh(){
    update(null);list([]);check(true);reconnect(n=>n+1);reset()
  }
  const restore=<details className="q-restore">
    <summary>Restore a completed run</summary>
    <p>Reopen the saved project with the same training messages, labels and order. If you trained elsewhere, bring back the trusted run folder. From classifier_studio, run</p>
    <code>python -B typed/v5/restore_run.py /path/to/completed/run</code>
    <button type="button" className="key" disabled={!enabled} onClick={findRun}>Find matching runs</button>
  </details>
  return <div hidden={!visible}>
    <section id={step==="Train"?"train-project":"qwen"} className="q-work" aria-label="Local Qwen">
      <div className="q-body">
        <div className="q-service">
          <strong>{checking?"Checking the local service…":state?"Local service connected":"Local service unavailable"}</strong>
          {!checking&&<button className="quiet" onClick={refresh} disabled={!!busy||trainingNow}><RefreshCw/>{state?"Refresh":"Reconnect"}</button>}
        </div>
        {checking&&<p role="status">Looking for Qwen on this computer…</p>}
        {!!state?.evidence?.unverified?.length&&<p role="status">Studio couldn’t verify these runs and left them out · {state.evidence.unverified.join(", ")}.</p>}
        {(busy||trainingNow||status)&&<p role="status" className="q-notice">{busy||(trainingNow?
          job?.fingerprint===fingerprint?"Halo is training Qwen locally. Studio will open validation when this run finishes.":
          "An earlier version of your project is training. New edits will need another run.":status)}</p>}
        {problem&&<div className="q-notice" role="alert">{problem}</div>}
        {!checking&&!state&&<div className="q-split studio-offline">
          <div className="q-form">
            <h3>Start the local service</h3>
            <p>From the <code>classifier_studio</code> folder, run this command with the Python dependencies installed.</p>
            <pre>python -B typed/v5/sidecar.py</pre>
            <small>Use the local app at <code>http://127.0.0.1:4173</code> and choose Reconnect. If you switch tabs, save your project and use Open project on the start page.</small>
          </div>
          <div className="q-aside">
            <h3>You can still work offline</h3>
            <p>Save your {rows.length} selected examples or try the word model in your browser. Qwen training, kits and predictions need the service.</p>
            <button className="key" onClick={save}><Download/>Save a local copy</button>
            <a className="quiet" href="#preview">Back to browser preview</a>
          </div>
        </div>}
        {state&&<div hidden={step!=="Train"}>
          <div className="q-split">
            <div className="q-form">
              <h3>{rows.length} training examples across {names.length} labels</h3>
              <div className="ib-counts">{names.map(t=><span key={t}>{label(t)} <b>{rows.filter(r=>r.label===t).length}</b></span>)}</div>
              <p>{project.check.length} test messages{missing?" and "+missing+" unapproved drafts":""} stay out. Only selected messages and labels go to the local trainer.</p>
              {support&&<label>How Qwen learns
                <select disabled={!!busy||trainingNow} value={useWords?"words":"classifier"}
                  onChange={e=>{setMethod(e.target.value==="words"?"words":"classifier");select(null);reset()}}>
                  <option value="words">Predict label words · 40 steps</option>
                  <option value="classifier">Classify messages · 70 steps</option>
                </select>
              </label>}
              <small>{useWords?"Qwen learns to answer with one of the five support labels.":"Halo trains a classifier on top of Qwen to choose one of your labels."}</small>
              <details className="q-restore">
                <summary>Training setup</summary>
                <small>Qwen3-0.6B · {recipeName(recipe)} · {useWords?40:70} steps</small>
                <small>Training rows · SHA-256 · {fingerprint.slice(0,12)||"Checking…"}</small>
                <p>For local training, start the service on a dedicated Linux GPU with Halo and the pinned Qwen model installed.</p>
                <code>python -B typed/v5/sidecar.py --local-halo /path/to/halo</code>
              </details>
            </div>
            <div className="q-aside">
              <h3>{canTrain?"Train on this GPU":kitAvailable?"Prepare a training kit":"Training is unavailable"}</h3>
              <p>{canTrain?"Halo saves training logs and the adapter on this computer. A run uses your local GPU.":
                "Local GPU training isn’t available for this method."}</p>
              {canTrain&&<button className="key primary" onClick={train} disabled={!enabled}>{trainingNow?"Training…":"Train Qwen with Halo"} <ArrowRight/></button>}
              {kitAvailable?<><p>The private ZIP includes your training rows, recipe and runner. Follow its README on a Linux GPU with Halo. You’ll get the trained model after that run.</p>
                <button className={canTrain?"key":"key primary"} disabled={!enabled} onClick={()=>void run("Preparing your kit…",async()=>{
                  const zip=await service<Blob>("/kit",request())
                  if(fingerprint!==active.current.fingerprint)throw Error("The examples changed. Save a fresh kit.")
                  download(zip)
                  note("Training kit download requested. Save your project too so you can come back and test the finished model.")
                })}><Download/>Save training kit</button></>:
                <p role="status">This service can’t prepare a kit for the selected method. Check the local setup and refresh.</p>}
              {state.available&&scope&&<a className="key" href="#qwen">Test saved model <ArrowRight/></a>}
              {restore}
            </div>
          </div>
        </div>}
        {state&&<div hidden={step!=="Validate"}>
          {models.length>0&&state.available?<div className="q-split">
        <div className="q-form">
          <label>Message for Qwen
            <textarea value={text} disabled={!!busy} maxLength={6000} onChange={e=>{type(e.target.value);reset()}}/>
          </label>
          <div className="ib-actions">
            <button className="key primary" onClick={ask} disabled={!!busy||!adapter||!text.trim()||trainingNow}>Ask Qwen <ArrowRight/></button>
            {current.trim()&&current!==text&&<button className="quiet" onClick={()=>{type(current);reset()}}>Use message from preview</button>}
          </div>
          <small><LockKeyhole/>Only the text above goes to your local computer for this prediction.</small>
        </div>
        <div className="q-aside">
          <label>Saved model
            <select value={adapter?.id??""} disabled={!!busy||!fingerprint} onChange={e=>{select(e.target.value);reset()}}>
              {!adapter&&<option value="" disabled>Choose a saved model</option>}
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
            {sameTags?<><label>Keep or correct the label
              <select value={choice} onChange={e=>choose(e.target.value)}>{names.map(t=><option key={t} value={t}>{label(t)}</option>)}</select>
            </label><button className="key" onClick={approve}><Check/>Save to project</button></>:<p>This model uses different labels. Train on your project to use your own.</p>}
            <small>Adapter SHA-256 · {prediction.adapterSHA256.slice(0,12)}</small>
          </div>}
        </div>

          </div>:<div className="q-form">
            <h3>{models.length?"The base model is missing":"No saved model found"}</h3>
            <p>{!models.length?"Train Qwen or restore a completed run to test it here. ":""}{!state.available&&"For predictions, install the pinned Qwen3-0.6B weights and restart the service."}</p>
            <a className="key" href="#train-project">Go to training <ArrowRight/></a>
          </div>}
          {scope&&adapter&&state.available&&project.check.length>0&&<QwenBenchmark key={fingerprint+adapter.id} project={project} model={adapter.id} fingerprint={fingerprint} synthetic={project.report?.synthetic??(project.check.length===60&&project.check[0]?.text===demo().check[0]?.text)}/>}
          {scope&&!project.check.length&&<p className="q-notice">There are no test messages in this project. Open your data with a separate test file to measure matches.</p>}
          {!!adapter&&!scope&&<p className="q-notice">This model was trained on different examples. Test a matching model to score this project.</p>}
          {restore}
        </div>}
      </div>
    </section>
  </div>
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
      put("");say("Drafts added. Choose Review drafts to keep or exclude them.")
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
      <p>With the local service and Qwen weights installed, choose a training example to rewrite. Check the meaning before keeping it.</p>
      <label>Training example
        <select value={slot} disabled={pending} onChange={e=>{pick(+e.target.value);put("");say("")}}>
          {project.start.map((x,i)=><option key={i} value={i}>{i+1} · {label(x.label)} · {x.text.slice(0,54)}</option>)}
        </select>
      </label>
      <p>{source.text}</p>
      <button className="key" onClick={write} disabled={pending}>{pending?"Writing…":draft?"Regenerate":"Write a variation"}</button>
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
  return <Tagger initial={initial??fromBatch()}
    trainer={(project,apply,current,step,save)=><Qwen project={project} apply={apply} current={current} step={step} save={save}/>}
    practice={(project,apply)=><details className="q-optional" id="local-drafts" open={batchExample.length>0&&!!(project.report?.synthetic&&project.report.binding==="578274d6"&&project.start.length===44&&project.extras.length===0)}>
      <summary>Add practice examples (optional) <ChevronDown/></summary>
      <div className="q-optional-body">
        {project.start.length>0&&<Variations project={project} apply={apply}/>}
        <div id="write"><TopicWriter project={project} apply={apply}/></div>
      </div>
    </details>}/>
}
