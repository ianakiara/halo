import {Fragment,useEffect,useRef,useState,type ReactNode} from "react"
import {ArrowLeft, ArrowRight, ArrowUpRight, ChartNoAxesColumn, Check, ChevronDown, Download, Files, Inbox, LockKeyhole, MessageSquare, Pencil, RefreshCw, Tag, Upload} from "lucide-react"
import {Drawer,Notice,message} from "../components/Controls"
import {features,fit,labels} from "./fit"
import {available,demo,download,encodeProject,fingerprint,indexProject,training,validate,withTag,type Project} from "./data"
import {Batch,Compare,ImportPanel,Review,title,plural,type Change} from "./Panels"
import {sample as evidence} from "../examples"
import "./tagger.css"

const mean=(n:number)=>evidence.curve.find(x=>x.n===n)!.correct
const samples=[
  "My order shipped last Monday. Tracking says it arrived, but the package is missing. Could you check the delivery address?",
  "My card was charged twice for the same subscription this month. Can you check the invoice?",
  "I returned the shoes a week ago. Can you tell me when the refund will reach my card?"
]
function build(project:Project) {
  const p=validate(project), base=fit(p.start), rows=training(p)
  const model=rows.length===p.start.length?base:fit(rows)
  const changes:Change[]=p.check.map(row=>({row,before:base(row.text).label,after:model(row.text).label}))
  const before=changes.filter(x=>x.before===x.row.label).length, after=changes.filter(x=>x.after===x.row.label).length
  const won=changes.filter(x=>x.before!==x.row.label&&x.after===x.row.label).length
  // A failed extension edit cannot mutate the last successful project.
  for(const source of [p.start,p.extras,p.feedback,p.check]){
    source.forEach(r=>Object.freeze(r))
    Object.freeze(source)
  }
  if(p.report){p.report.check.forEach(r=>Object.freeze(r));Object.freeze(p.report.check);Object.freeze(p.report)}
  Object.freeze(p)
  const counts=labels(p.start).map(label=>({label,n:rows.filter(r=>r.label===label).length}))
  return {p,model,changes,before,after,won,lost:before+won-after,n:rows.length,identify:indexProject(p),counts}
}

type WindowView="import"|"review"|"compare"|"save"|"source"|"decisions"|"study"|null
type Props={initial?:Project;extension?:(p:Project,apply:(next:Project)=>void,current:string)=>ReactNode}
export default function Tagger({initial,extension}:Props){
  const [run,setRun]=useState(()=>build(initial??demo())), active=useRef(run)
  const {p,model,changes,before,after,won,lost,n}=run
  const [isSample,setSample]=useState(!initial),[drawer,open]=useState<WindowView>(()=>location.hash==="#review"&&p.extras.length?"review":null)
  const [input,type]=useState(initial?"":samples[0]),[index,example]=useState(0)
  const [show,setShow]=useState(false),[tag,choose]=useState("")
  const [note,notify]=useState(""),[error,fail]=useState(""),[batch,switchMode]=useState(false)
  const [session,restart]=useState(0),[queueSize,setQueueSize]=useState(0)
  const [dirty,markDirty]=useState(!!initial&&!location.search.includes("batch=")),[previous,remember]=useState<Project|null>(null)
  const [revision,setRevision]=useState<string|null>(null),[saveError,setSaveError]=useState("")
  const pred=show?model(input):null, names=labels(p.start)
  const match=pred?run.identify({text:input,label:""}):null
  const chosen=tag||pred?.label||""
  const starter=p.start.length===evidence.start.length&&p.start.every((r,i)=>r.text===evidence.start[i].text&&r.label===evidence.start[i].label)
  const samplePractice=evidence.extras.length===100&&p.extras.length===50&&p.extras.every((r,i)=>r.text===evidence.extras[2*i].text)
  const sampleChecks=!!evidence.check.length&&p.check.length===evidence.check.length&&p.check.every((r,i)=>r.text===evidence.check[i].text&&r.label===evidence.check[i].label)
  const count=p.extras.filter(available).length, pending=p.extras.filter(r=>r.pending).length
  const close=()=>open(null)
  function clear(value:string){type(value);setShow(false);choose("");notify("");fail("")}
  function apply(next:Project,tell:string,mode:"edit"|"open"|"import"|"undo"="edit"){
    if(active.current!==run)throw Error("This project changed. Try again with the latest examples.")
    const result=build(next)
    const replacing=mode==="open"||mode==="import"
    if(replacing&&(dirty||queueSize)&&!window.confirm("Replace this project and its file queue? You can reopen any copy you downloaded."))throw Error("Your current project is unchanged.")
    active.current=result
    setRun(result);setRevision(null);close();fail("");setSaveError("")
    remember(mode==="edit"?p:null);markDirty(mode!=="open")
    if(replacing){
      clear("");setSample(false);switchMode(false);example(0);restart(id=>id+1);setQueueSize(0)
    }else if(tag&&!labels(result.p.start).includes(tag)){
      choose("");setShow(false)
    }
    notify(tell+" "+result.n+" examples in training.")
  }
  useEffect(()=>{
    let alive=true
    document.title="Conversation tagger · Classifier Studio"
    fingerprint(run.p).then(id=>{if(alive)setRevision(id)}).catch(()=>{if(alive)setRevision("")})
    return ()=>{alive=false}
  },[run])
  useEffect(()=>{
    if(!dirty)return
    function warn(e:BeforeUnloadEvent){e.preventDefault();e.returnValue=true}
    window.addEventListener("beforeunload",warn)
    return ()=>window.removeEventListener("beforeunload",warn)
  },[dirty])
  function record(){
    try{
      apply(withTag(p,{text:input,label:chosen}),"Saved as "+title(chosen)+" in this tab.")
      type("");setShow(false);choose("")
    }catch(e){fail(message(e))}
  }
  function save(project:boolean){
    try {
      if(project){
        download(encodeProject(p),"studio-"+(revision?.slice(0,10)||"project")+".json")
        markDirty(false)
      }else{
        download(training(p).map(({text,label,group})=>JSON.stringify({text,label,group})).join("\n")+"\n","training.jsonl")
      }
      close();setSaveError("");fail("")
      notify(project?"Project download requested. Choose Saved project to reopen the JSON file.":"Training data download requested. Save a project to keep your other decisions.")
    }catch(e){setSaveError(message(e))}
  }
  function studyLabel(){
    if(n===p.start.length)return "Starting examples only"
    if(samplePractice&&p.include&&count===50&&!p.feedback.length&&!p.extras.some(r=>r.reviewed))return "With 50 extra examples"
    return "Browser preview · "+n+" examples"
  }
  return <div className="ib">
    <header className="masthead"><div className="between">
      <a className="brand" href="./" aria-label="Classifier Studio home">
        <svg className="studio-logo" aria-hidden="true" viewBox="0 0 38 38" fill="none">
          <path d="M2 22.4 19 30l17-7.6v5.2L19 35 2 27.6Z" fill="#bc370d"/>
          <path d="m2 14 17 7.5L36 14v5.4L19 27 2 19.4Z" fill="#fa6223"/>
          <path d="m2 10.4 17-7.5 17 7.5L19 18Z" fill="#ff9950"/>
          <path d="m19 2.9 17 7.5L36 10.4 19 18Z" fill="#ff752b"/>
        </svg>
        <strong>Classifier Studio</strong><span>Built on Halo</span>
      </a>
      <div className="mast-controls"><a className="quiet" href="./"><ArrowLeft/>Import</a><a className="quiet" href="?study=case">Results</a>
        <button className="quiet" onClick={()=>{setSaveError("");open("save")}}><Download/>Save project</button></div>
    </div></header>
    <main>
      <div className="ib-intro">
        <div>
          <div className="ib-by"><LockKeyhole/>{isSample?"Sample project":starter?"Starter set + your review":"Your project"} · Browser preview</div>
          <h1>{p.report?"Your decision benchmark":isSample?"Tag support conversations":"Tag your conversations"}</h1>
          <p>{p.report?plural(p.start.length,"imported task")+" for training · "+p.check.length+" reserved for checking. "+(p.history?"Prior decisions stay separate from your edited tags.":"This older project retained prior predictions only for the checks."):isSample?"Start with 20 tagged chats. See what changes when Studio adds practice examples.":starter?"Compare 20 labeled starter chats with the same set plus your reviewed examples.":plural(p.start.length,"starting example")+" · "+plural(names.length,"tag")+" · Local preview."}</p>
        </div>
        <button className="key" onClick={()=>open("import")}><Upload/>{isSample?"Use my data":"Open a project"}</button>
      </div>
      {extension&&<nav className="ib-project-nav" aria-label="Project tools">
        <a href="#local-drafts" onClick={()=>{if(location.hash==="#local-drafts")window.dispatchEvent(new Event("studio-open-practice"))}}>Add practice</a>
        {pending>0?<button onClick={()=>open("review")}>Review {pending} pending</button>:<a href="#training-rows">Training examples</a>}
        <a href="#qwen" onClick={()=>{if(location.hash==="#qwen")window.dispatchEvent(new Event("studio-open-qwen"))}}>Test Qwen</a>
        <a href="#train-project" onClick={()=>{if(location.hash==="#train-project")window.dispatchEvent(new Event("studio-open-qwen"))}}>Train with Halo <ArrowRight/></a>
      </nav>}
      <div className="ib-desk">
        <section className="ib-paper">
          <div className="ib-tabs ib-main-tabs">{["One conversation","Tag a file"].map((t,i)=>
            <button key={t} aria-pressed={batch===!!i} onClick={()=>{switchMode(!!i);fail("");notify("")}}>{i?<Files/>:<MessageSquare/>}{t}</button>)}</div>
          <div hidden={!batch}><Batch key={session} project={p} predict={model} revision={revision??""} onQueue={setQueueSize}
            learn={row=>apply(withTag(p,row),"Tag saved in this tab. Suggestions updated.")}/></div>
          <div hidden={batch}>
            <div className="ib-write">
              <label htmlFor="ib-message">Conversation</label>
              {isSample?<button className="quiet" onClick={()=>{const j=(index+1)%samples.length;example(j);clear(samples[j])}}><RefreshCw/>Try another</button>:null}
            </div>
            <textarea id="ib-message" rows={5} maxLength={6000} placeholder="Paste a conversation to suggest a tag…" value={input} onChange={e=>clear(e.target.value)}/>
            {!pred?<div className="ib-actions ib-predict">
              <button className="key primary" disabled={!features(input).length} onClick={()=>{
                choose("");setShow(true);notify("");fail("")
              }}><Tag/>Suggest a tag</button>
              {input&&<button className="quiet" onClick={()=>clear("")}>Clear</button>}
            </div>:<div className="ib-output" aria-live="polite">
              <div className="between"><strong><Tag/>{title(pred.label)}</strong>
                <small>{pred.known?"Already in training":pred.label?"Suggested tag":pred.tied?"Two tags tied":"No familiar words"}</small></div>
              {pred.label&&!pred.known&&<p>{pred.terms.length?"Words that favored this tag over "+title(pred.other)+" include “"+pred.terms.join("”, “")+"”.":"The other leading tag was "+title(pred.other)+"."}</p>}
              {match?.kind==="held-out"?<p>This conversation overlaps the check set. It will stay out of training.</p>:
                match?.kind==="duplicate"?<p>This text repeats an existing example with different punctuation or single letters. Edit the existing tag using the original text.</p>:
                match?.kind==="inactive"?<p>This example is in practice. Review it there and enable practice to include it.</p>:<>
                  {match?.kind==="known"&&match.source==="start"&&<p>Correcting a starting tag also updates the comparison. Keep one example of every tag.</p>}
                  <label className="ib-write" htmlFor="ib-tag">Your tag</label>
                  <div className="ib-actions">
                    <select id="ib-tag" value={chosen} onChange={e=>{choose(e.target.value);fail("")}}><option value="" disabled>Choose a tag</option>
                      {names.map(t=><option key={t} value={t}>{title(t)}</option>)}</select>
                    <button className="key" disabled={!chosen||pred.known&&chosen===pred.label} onClick={record}><Check/>{pred.known?"Update tag":"Save tag"}</button>
                    {!pred.known&&<button className="quiet" onClick={()=>clear("")}>Skip</button>}
                  </div></>}
              {match?.kind!=="new"&&<button className="quiet" onClick={()=>clear("")}>Try a new chat <ArrowRight/></button>}
            </div>}
          </div>
          {note&&<div className="ib-done" role="status"><Check/>{note}</div>}
          {error&&<Notice>{error}</Notice>}
          <div className="ib-local"><LockKeyhole/>{dirty?"Changes in this tab · Save project to keep them":"Local word classifier · Runs on this device"}</div>
        </section>
        <section className="ib-score">
          <div className="between"><h2>{changes.length?"How many matched?":"Ready to tag"}</h2><ChartNoAxesColumn/></div>
          {changes.length?<><p>{changes.length} {p.report?.mode==="agreement"?"previous decisions":p.report?.synthetic?"synthetic targets":sampleChecks?"sample chats":"check conversations"} kept out of training</p>
            {([["Starting with "+p.start.length,before],[studyLabel(),after]] as const).map(([caption,num],i)=><div key={i} className={"ib-chart color"+i}>
              <div className="between"><span>{caption}</span><strong>{num}<small> / {changes.length}</small></strong></div>
              <div className="ib-rail"><div style={{width:100*num/changes.length+"%"}}/></div>
            </div>)}
            <div className="ib-marks" aria-hidden="true">
              {changes.slice(0,120).map(({row,before:a,after:b},i)=><i key={i} data-result={row.label===b?row.label===a?"same":"won":row.label===a?"lost":"miss"}/>)}
            </div>
            {!p.report&&<div className="ib-legend"><span><i data-result="won"/>{won} fixed</span><span><i data-result="lost"/>{lost} new errors</span>
              <span><i data-result="same"/>Both right</span><span><i data-result="miss"/>Both wrong</span></div>}
            {changes.length>120&&<small>First 120 shown. Counts use all check conversations.</small>}
            {names.some(t=>!p.check.some(r=>r.label===t))&&<small>Some tags have no check examples. These counts only cover the tags in the check file.</small>}
            {changes.some(c=>!c.after)&&<small>{changes.filter(c=>!c.after).length} without a suggestion count as misses.</small>}
            {p.report?<small>{p.report.mode==="agreement"?"Word classifier agreement with your previous model.":"Word classifier matches to the reference tags."} See the comparison below.</small>:<button className="quiet" onClick={()=>open("compare")}>Inspect predictions <ArrowRight/></button>}
          </>:<>
            <strong className="ib-count">{n}</strong>
            <p>Training examples across {names.length} tags.</p>
            <div className="ib-counts">{run.counts.map(({label,n})=><span key={label}>{title(label)} <b>{n}</b></span>)}</div>
            {run.counts.some(t=>t.n===1)&&<small>Some tags have just one example. Confirm another conversation to give the model more context.</small>}
            <p>To measure how well it works, include a separate check file when you open your data.</p>
            <button className="quiet" onClick={()=>open("import")}>Open with a check file <ArrowRight/></button>
          </>}
        </section>
      </div>
      <Fragment key={session}>{extension?.(p,next=>apply(next,"Project updated in this tab."),input)}</Fragment>
      <section className="ib-sources" id="training-rows">
        <div className="between"><h2>Training examples</h2><small>{n} in use · {names.length} tags</small></div>
        <div className="ib-line">
          <Inbox/><div><b>{starter?"Starter conversations":"Your starting set"}</b><small>{p.start.length} labeled examples{starter?" · Four per topic":""}</small></div>
          <button className="quiet" onClick={()=>open("source")}>View tags<ChevronDown/></button>
        </div>
        {!!p.extras.length&&<div className="ib-line">
          <Pencil/><div><b>{samplePractice?"Studio practice chats":"Practice examples"}</b>
            <small>{samplePractice?"One synthetic chat per scenario · ":""}{p.include?count:0} in use · {p.extras.filter(r=>r.reviewed).length} reviewed{pending?" · "+pending+" awaiting approval":""}{!p.include?" · Off":""}</small></div>
          <div className="ib-actions"><button className="quiet" onClick={()=>open("review")}>Review <ArrowRight/></button>
          <button className="ib-switch" role="switch" aria-label="Include practice examples" aria-checked={p.include}
            onClick={()=>{try{apply({...p,include:!p.include},p.include?"Practice examples turned off.":"Practice examples included.")}catch(e){fail(message(e))}}}><span/></button></div>
        </div>}
        {(!!p.feedback.length||previous)&&<div className="ib-line"><Check/><div><b>Your decisions</b><small>{plural(p.feedback.length,"conversation")} added in this project</small></div>
          <div className="ib-actions">
            {!!p.feedback.length&&<button className="quiet" onClick={()=>open("decisions")}>Review tags</button>}
            {previous&&<button className="quiet" onClick={()=>{try{apply(previous,"Last change undone.","undo")}catch(e){fail(message(e))}}}>Undo last</button>}
          </div></div>}
      </section>
      <footer className="ib-links">
        <button className="quiet" onClick={()=>open("study")}>What did 20 starting sets show? <ArrowRight/></button>
        <a href="?study=case" className="quiet">View the Halo results <ArrowUpRight/></a>
      </footer>
      <small>Changes stay in this tab until you save a project file. The word model runs on your CPU. It suggests tags for a person to check.</small>
    </main>
    {drawer==="import"&&<ImportPanel close={close} load={(next,saved)=>apply(next,saved?"Project reopened. "+next.feedback.length+" saved decisions restored.":"Your project is ready.",saved?"open":"import")}/>}
    {drawer==="review"&&<Review close={close} project={p} apply={next=>apply(next,"Preview updated. Use Train with Halo to teach Qwen these changes.")}/>}
    {drawer==="compare"&&<Compare changes={changes} names={names} close={close}/>}
    <Drawer title="Save a local copy" open={drawer==="save"} onClose={close}>
      <p>Keep this file private. It contains all saved text, tags and practice decisions. {p.report&&(p.history?"It includes task IDs and prior predictions for training and check rows. ":"This older project includes prior predictions for check rows only. ")} Open it under Saved project to rebuild the same classifier.</p>
      <small>{n} in training · {p.check.length} for checking · {p.feedback.length} added by you{pending?" · "+pending+" pending":""}</small>
      <p>File queues, drafts and unconfirmed choices stay in this tab. Save suggestions separately for a copy of the queue.</p>
      {saveError&&<Notice>{saveError}</Notice>}
      <button className="key primary" onClick={()=>save(true)}><Download/>Save project file</button>
      <p>Save only the current training rows as JSONL to use them elsewhere. This leaves out checks, pending and excluded examples.</p>
      <button className="key" onClick={()=>save(false)}><Download/>Save training data</button>
      {revision?<><small>Browser classifier fingerprint · SHA-256</small><code>{revision}</code>
        <small>This includes the browser method. Qwen uses a separate hash of the selected text and tags.</small></>:<small>{revision===null?"Checking training fingerprint…":"Browser classifier fingerprint unavailable. You can still save and reopen this project."}</small>}
    </Drawer>
    {drawer==="decisions"&&<Drawer title="Your saved tags" open onClose={close}>
      <p>Review a conversation to correct its tag without adding another copy.</p>
      {p.feedback.slice().reverse().map((r,i)=><section key={i} className="ib-case">
        <div className="between"><strong>{title(r.label)}</strong><button className="quiet" onClick={()=>{
          if(!batch&&input.trim()&&!samples.includes(input)&&input!==r.text&&!window.confirm("Replace the conversation in the editor with this saved example?"))return
          clear(r.text);setShow(true);switchMode(false);close()
          requestAnimationFrame(()=>document.getElementById("ib-message")?.focus())
        }}>Review tag <ArrowRight/></button></div>
        <p className="ib-chat">{r.text}</p>
      </section>)}
    </Drawer>}
    {drawer==="source"&&<Drawer title="Starting tags" open onClose={close}>
      <p>Only your starting set defines which tags are available.</p>
      {names.map(t=><details className="ib-optional" key={t}><summary>{title(t)} · {p.start.filter(r=>r.label===t).length}</summary>
        {p.start.filter(r=>r.label===t).map((r,i)=><p key={i} className="ib-chat">{r.text}</p>)}</details>)}
    </Drawer>}
    <Drawer title="How much labeling helps?" open={drawer==="study"} onClose={close}>
      <p>One small experiment on synthetic customer support chats. For each of 20 balanced starting sets, we trained a word classifier and checked the same 60 development conversations.</p>
      {([["20 benchmark labels",mean(20)],["30 benchmark labels",mean(30)],["20 + 50 practice chats",evidence.single],["20 + 100 paired endings",evidence.mixed],["35 benchmark labels",mean(35)],["50 benchmark labels",mean(50)]] as const).map(([caption,num],i)=><div key={i} className={"ib-chart color"+Number(i===2||i===3)}>
        <div className="between"><span>{caption}</span><strong>{num.toFixed(2)}<small> / 60</small></strong></div>
        <div className="ib-rail"><div style={{width:100*num/60+"%"}}/></div></div>)}
      <p>Adding one practice chat per scenario helped in {evidence.vs20.wins} of 20 draws compared with the starting set alone. Including a second ending made little difference on average. The sample project uses the first starting set and one ending, so its score can differ from these averages.</p>
      <p>These are exploratory results from previously studied training data. The check conversations are separate from the fit. Repeated changes can teach you what works on this particular check set. Reserve fresh examples before relying on a result.</p>
      <p>The 50 practice conversations were written for Studio using aggregate patterns from a larger pool. They were not generated from your own files. No time saving or Qwen performance is measured here.</p>
      <small>TF–IDF word features and balanced logistic regression · LocalLLaMA/typed-decisions, customer_service training partition · revision fa01e869d676 · Apache 2.0</small>
    </Drawer>
  </div>
}
