import {Fragment,useEffect,useRef,useState,type ReactNode} from "react"
import {ArrowRight, ArrowUpRight, ChartNoAxesColumn, Check, ChevronDown, Download, Files, Inbox, LockKeyhole, MessageSquare, Pencil, RefreshCw, Tag, Upload} from "lucide-react"
import {Drawer,Notice,message} from "../components/Controls"
import {features,fit,labels} from "./fit"
import {available,demo,download,encodeProject,fingerprint,indexProject,training,validate,withTag,type Project} from "./data"
import {Batch,Compare,ImportPanel,Review,title,plural,type Change} from "./Panels"
import {sample as evidence} from "../examples"
import {TraceComparison} from "../traces/TraceComparison"
import {StudioHeader} from "../StudioFrame"
import {useStep,Progress,StartingRows,SplitSummary,type Step} from "./Workflow"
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
type Props={
  initial?:Project
  practice:(p:Project,apply:(next:Project)=>void)=>ReactNode
  trainer:(p:Project,apply:(next:Project)=>void,current:string,step:Step,save:()=>void)=>ReactNode
}
export default function Tagger({initial,practice,trainer}:Props){
  const step=useStep()
  const [run,setRun]=useState(()=>build(initial??demo())), active=useRef(run)
  const {p,model,changes,before,after,won,lost,n}=run
  const [drawer,open]=useState<WindowView>(()=>location.hash==="#review"&&p.extras.length?"review":null)
  const [input,type]=useState(()=>!initial||initial.report?.synthetic&&labels(initial.start).includes("delivery")?samples[0]:""),[index,example]=useState(0)
  const [show,setShow]=useState(false),[tag,choose]=useState("")
  const [note,notify]=useState(""),[error,fail]=useState(""),[batch,switchMode]=useState(false)
  const [session,restart]=useState(0),[queueSize,setQueueSize]=useState(0)
  const [dirty,markDirty]=useState(false),[previous,remember]=useState<Project|null>(null)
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
      clear("");switchMode(false);example(0);restart(id=>id+1);setQueueSize(0)
      location.hash="#training-rows"
    }else if(tag&&!labels(result.p.start).includes(tag)){
      choose("");setShow(false)
    }
    notify(tell+" "+result.n+" examples selected for training.")
  }
  useEffect(()=>{
    let alive=true
    fingerprint(run.p).then(id=>{if(alive)setRevision(id)}).catch(()=>{if(alive)setRevision("")})
    return ()=>{alive=false}
  },[run])
  useEffect(()=>{
    document.title=step.name+" · Classifier Studio"
    notify("");fail("")
  },[step])
  const fictional=p.report?.synthetic||sampleChecks
  const support=names.join(",")==="account,billing,delivery,refund,technical"
  const review=step.name==="Review",preview=step.name==="Preview"
  const openSave=()=>{setSaveError("");open("save")}
  function update(next:Project){apply(next,"Project updated in this tab.")}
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
  return <div className="ib studio">
    <StudioHeader>
      <button className="quiet" onClick={openSave}><Download/>Save project</button>
    </StudioHeader>
    <main>
      <Progress current={step.name}/>
      <div className="project-heading">
        <div>
          <h1 id="project-heading" tabIndex={-1}>{step.title}</h1>
          <p>{fictional?<b>Fictional examples. </b>:null}
            {p.report?.mode==="agreement"&&<b>Labels come from earlier predictions. Scores measure agreement only. </b>}
            {review?"Read a few messages and correct any labels that look wrong.":
             preview?"This quick model learns from words in your examples. Qwen trains separately in the next step.":
             step.name==="Train"?"Use the local Studio service to train Qwen3-0.6B or download a kit for a GPU machine.":
             "Choose a saved model to label a new message or run a test on this project."}</p>
        </div>
        {review?<button className="key" onClick={()=>open("import")}><Upload/>Open other data</button>:
         preview?<a className="key primary" href="#train-project">Train with Halo <ArrowRight/></a>:null}
      </div>
      {note&&<div className="ib-done" role="status"><Check/>{note}
        {previous&&<button className="quiet" onClick={()=>{try{apply(previous,"Last change undone.","undo")}catch(e){fail(message(e))}}}>Undo</button>}
      </div>}
      {error&&<Notice>{error}</Notice>}
      <div hidden={!review}>
        {pending>0&&<div className="studio-queue"><strong>{plural(pending,"draft")} waiting for review</strong>
          <button className="key" onClick={()=>open("review")}>Review drafts <ArrowRight/></button>
        </div>}
        <div className="review-grid">
          <StartingRows key={session} project={p} apply={update} fail={reason=>{notify("");fail(reason)}}/>
          <SplitSummary project={p} n={n} counts={run.counts}/>
        </div>
        <Fragment key={session}>{practice(p,update)}</Fragment>
      <section className="ib-sources">
        <div className="between"><h2>Manage examples</h2><small>{n} in use · {names.length} tags</small></div>
        <div className="ib-line">
          <Inbox/><div><b>{starter?"Starter conversations":"Your starting set"}</b><small>{p.start.length} labeled examples{starter?" · Four per topic":""}</small></div>
          <button className="quiet" onClick={()=>open("source")}>View tags<ChevronDown/></button>
        </div>
        {!!p.extras.length&&<div className="ib-line">
          <Pencil/><div><b>{samplePractice?"Studio practice chats":"Practice examples"}</b>
            <small>{samplePractice?"One synthetic chat per scenario · ":""}{p.include?count:0} in use · {p.extras.filter(r=>r.reviewed).length} reviewed{pending?" · "+pending+" awaiting approval":""}{!p.include?" · Off":""}</small></div>
          <div className="ib-actions"><button className="quiet" onClick={()=>open("review")}>{pending?"Review "+pending+" pending":"Review"} <ArrowRight/></button>
          <button className="ib-switch" role="switch" aria-label="Include practice examples" aria-checked={p.include}
            onClick={()=>{try{apply({...p,include:!p.include},p.include?"Practice examples turned off.":"Practice examples included.")}catch(e){fail(message(e))}}}><span/></button></div>
        </div>}
        {(!!p.feedback.length||previous)&&<div className="ib-line"><Check/><div><b>Your decisions</b><small>{plural(p.feedback.length,"conversation")} added in this project</small></div>
          <div className="ib-actions">
            {!!p.feedback.length&&<button className="quiet" onClick={()=>open("decisions")}>Review tags</button>}
            {previous&&<button className="quiet" onClick={()=>{try{apply(previous,"Last change undone.","undo")}catch(e){fail(message(e))}}}>Undo last</button>}
          </div></div>}
      </section>

      </div>
      <div hidden={!preview}>
      <div className="ib-desk">
        <section className="ib-paper">
          <div className="ib-tabs ib-main-tabs">{["One conversation","Tag a file"].map((t,i)=>
            <button key={t} aria-pressed={batch===!!i} onClick={()=>{switchMode(!!i);fail("");notify("")}}>{i?<Files/>:<MessageSquare/>}{t}</button>)}</div>
          <div hidden={!batch}><Batch key={session} project={p} predict={model} revision={revision??""} onQueue={setQueueSize}
            learn={row=>apply(withTag(p,row),"Tag saved in this tab. Suggestions updated.")}/></div>
          <div hidden={batch}>
            <div className="ib-write">
              <label htmlFor="ib-message">New message</label>
              {support?<button className="quiet" onClick={()=>{const j=(index+1)%samples.length;example(j);clear(samples[j])}}><RefreshCw/>Try another example</button>:null}
            </div>
            <textarea id="ib-message" rows={5} maxLength={6000} placeholder="Type a message to get a suggested label…" value={input} onChange={e=>clear(e.target.value)}/>
            {!pred?<div className="ib-actions ib-predict">
              <button className="key primary" disabled={!features(input).length} onClick={()=>{
                choose("");setShow(true);notify("");fail("")
              }}><Tag/>Suggest a label</button>
              {input&&<button className="quiet" onClick={()=>clear("")}>Clear</button>}
            </div>:<div className="ib-output" aria-live="polite">
              <div className="between"><strong><Tag/>{title(pred.label)}</strong>
                <small>{pred.known?"Already in training":pred.label?"Suggested label":pred.tied?"Two tags tied":"No familiar words"}</small></div>
              {pred.label&&!pred.known&&<p>{pred.terms.length?"Words that favored this label over "+title(pred.other)+" include “"+pred.terms.join("”, “")+"”.":"The next most likely label was "+title(pred.other)+"."}</p>}
              {match?.kind==="held-out"?<p>This conversation overlaps the check set. It will stay out of training.</p>:
                match?.kind==="duplicate"?<p>This text repeats an existing example with different punctuation or single letters. Edit the existing tag using the original text.</p>:
                match?.kind==="inactive"?<p>This example is in practice. Review it there and enable practice to include it.</p>:<>
                  {match?.kind==="known"&&match.source==="start"&&<p>Correcting a starting tag also updates the comparison. Keep one example of every tag.</p>}
                  <label className="ib-write" htmlFor="ib-tag">Your label</label>
                  <div className="ib-actions">
                    <select id="ib-tag" value={chosen} onChange={e=>{choose(e.target.value);fail("")}}><option value="" disabled>Choose a tag</option>
                      {names.map(t=><option key={t} value={t}>{title(t)}</option>)}</select>
                    <button className="key" disabled={!chosen||pred.known&&chosen===pred.label} onClick={record}><Check/>{pred.known?"Update label":"Save label"}</button>
                    {!pred.known&&<button className="quiet" onClick={()=>clear("")}>Skip</button>}
                  </div></>}
              {match?.kind!=="new"&&<button className="quiet" onClick={()=>clear("")}>Try a new chat <ArrowRight/></button>}
            </div>}
          </div>
          <div className="ib-local"><LockKeyhole/>{dirty?"Changes in this tab · Save project to keep them":"Local word classifier · Runs on this device"}</div>
        </section>
        <section className="ib-score">
          <div className="between"><h2>{changes.length?"Browser test":"Ready to label"}</h2><ChartNoAxesColumn/></div>
          {changes.length?<><p>{changes.length} {p.report?.mode==="agreement"?"previous decisions":fictional?"fictional messages":"check conversations"} kept out of training</p>
            {(n===p.start.length?[["Matching labels",after] as const]:[["Starting with "+p.start.length,before],[studyLabel(),after]] as const).map(([caption,num],i)=><div key={i} className={"ib-chart color"+i}>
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
            {p.report?<small>{p.report.mode==="agreement"?"Matching the previous model does not establish accuracy.":fictional?"Matches to fictional labels only. Try real messages before relying on this model.":"Matches to the reference labels in your file."} Inspect individual decisions below.</small>:<button className="quiet" onClick={()=>open("compare")}>Inspect predictions <ArrowRight/></button>}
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
      {p.report&&<details className="preview-details">
        <summary>Inspect the browser results</summary>
        {preview&&<TraceComparison project={p} report={p.report}/>}
      </details>}
      </div>
      <Fragment key={session}>{trainer(p,update,input,step.name,openSave)}</Fragment>
      {preview&&<footer className="ib-links">
        <button className="quiet" onClick={()=>open("study")}>How did different training sets compare? <ArrowRight/></button>
        <a href="?study=case" className="quiet">Read the Halo study <ArrowUpRight/></a>
      </footer>}
      <small>Save a project file to keep your examples and edits. Training kits and models are saved separately.</small>
    </main>
    {drawer==="import"&&<ImportPanel close={close} load={(next,saved)=>apply(next,saved?"Project reopened. "+next.feedback.length+" saved decisions restored.":"Your project is ready.",saved?"open":"import")}/>}
    {drawer==="review"&&<Review close={close} project={p} apply={next=>apply(next,"Review saved. Train again for Qwen to learn these changes.")}/>}
    {drawer==="compare"&&<Compare changes={changes} names={names} close={close}/>}
    <Drawer title="Save a local copy" open={drawer==="save"} onClose={close}>
      <p>Keep this file private. It contains all saved text, tags and practice decisions. {p.report&&(p.history?"It includes task IDs and prior predictions for training and check rows. ":"This older project includes prior predictions for check rows only. ")} Open it under Saved project to rebuild the browser preview.</p>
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
          clear(r.text);setShow(true);switchMode(false);close();location.hash="#preview"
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
    <Drawer title="How many examples helped in the study?" open={drawer==="study"} onClose={close}>
      <p>In a separate study, we tried 20 different starting sets of fictional support chats. For each set, we trained a word model and checked it against the same 60 conversations. The chart shows average matches out of 60.</p>
      {([["20 benchmark labels",mean(20)],["30 benchmark labels",mean(30)],["20 + 50 practice chats",evidence.single],["20 + 100 paired endings",evidence.mixed],["35 benchmark labels",mean(35)],["50 benchmark labels",mean(50)]] as const).map(([caption,num],i)=><div key={i} className={"ib-chart color"+Number(i===2||i===3)}>
        <div className="between"><span>{caption}</span><strong>{num.toFixed(2)}<small> / 60</small></strong></div>
        <div className="ib-rail"><div style={{width:100*num/60+"%"}}/></div></div>)}
      <p>Adding one practice chat per scenario helped in {evidence.vs20.wins} of 20 draws compared with the starting set alone. Including a second ending made little difference on average. The built-in exercise is separate from these study results.</p>
      <p>These are exploratory results from previously studied training data. The check conversations are separate from the fit. Repeated changes can teach you what works on this particular check set. Reserve fresh examples before relying on a result.</p>
      <p>The 50 practice conversations in this study were written using patterns from a larger dataset. No time saving or Qwen performance is measured here.</p>
      <small>TF–IDF word features and balanced logistic regression · LocalLLaMA/typed-decisions, customer_service training partition · revision fa01e869d676 · Apache 2.0</small>
    </Drawer>
  </div>
}
