import {useEffect,useRef,useState} from "react"
import {ArrowRight,Check,ChevronDown,Download,PenLine,Plus,RefreshCw,Upload,X} from "lucide-react"
import {storedRoles,type Profile,type Roles} from "./ModelPicker"
import {batchMatches,download,readFile,validate,type Decision,type Project} from "./inbox/data"
import {labels} from "./inbox/fit"
import {plural,title} from "./inbox/Panels"
import {fits,writerStatus} from "./writerBudget"
import "./topicWriter.css"

const endpoint="http://127.0.0.1:8788/api/topic/"
const topics=["account","billing","delivery","refund","technical"]
const lastKey="studio.topic.lastJob"
const validId=(s:unknown):s is string=>typeof s==="string"&&/^[\w-]{1,96}$/.test(s)
const money=(n:number)=>"$"+n.toFixed(2)
const problem=(e:unknown)=>e instanceof Error?e.message:"Could not finish that step."
type Budget={chat:number;usd:number}
type Service={profile:Profile;remaining:Budget;ready:boolean;connected?:boolean;blocked?:boolean;busy?:boolean}
type Plan=Roles & {profile:string;topics:string[];rows:number;seed:number}
type Quote=Budget & {coverage:Record<string,number>}
type Chat={
  id:string;topic:string;conversation:{role:string;content:string}[];writer:string
  judges:{model:string;topic:string;quality:string}[];flags:string[]
}
type Result={
  id:string;status:"review"|"stopped";reason?:string;rows:Chat[];calls:number;usd:number
  withheld?:Record<string,number>;duplicates?:number;unattempted?:number;unknown?:number
}
type Job={id:string;status:"running"}
type Props={project:Project;apply:(p:Project)=>void}

async function request<T>(path:string,body?:Plan,signal?:AbortSignal):Promise<T>{
  const write=body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{}
  const controller=new AbortController(),cancel=()=>controller.abort()
  const timer=setTimeout(cancel,15000)
  signal?.addEventListener("abort",cancel,{once:true})
  const caution=path==="generate"?" The batch may have started. Check Studio before authorizing another.":""
  try{
    const response=await fetch(endpoint+path,{...write,signal:controller.signal,cache:"no-store",credentials:"omit",referrerPolicy:"no-referrer",redirect:"error"})
      .catch(()=>{throw Error("Can’t reach the local writer. Check that Studio is running on port 8788."+caution)})
    const data=await response.json().catch(()=>{throw Error("The local writer sent an unreadable reply."+caution)})
    if(!response.ok||data?.error)throw Error(data?.error||"The local writer couldn’t complete that request.")
    return data
  }finally{
    clearTimeout(timer)
    signal?.removeEventListener("abort",cancel)
  }
}

function preset({profile,remaining}:Service):Plan{
  const models=[...profile.models].sort((a,b)=>a.cents-b.cents)
  const cheapest={writers:[models[0].id],judges:[models.find(m=>m.family!==models[0].family)!.id]}
  const teams=[storedRoles(profile),profile.defaults,cheapest]
  const cents=(id:string)=>models.find(m=>m.id===id)!.cents
  // Prefer the chosen team when it can cover all five topics. The server prices the exact plan.
  const seed=crypto.getRandomValues(new Uint32Array(1))[0]>>>1
  for(let rows=topics.length;rows>=1;rows--){
    for(const {writers,judges} of teams){
      if(writers.length>rows)continue
      const calls=Array.from({length:rows},(_,i)=>[writers[i%writers.length],...judges]).flat()
      if(fits({chat:calls.length,usd:calls.reduce((n,id)=>n+cents(id),0)/100},remaining))
        return {writers,judges,rows,topics:topics.slice(0,rows),profile:profile.key,seed}
    }
  }
  return {...cheapest,rows:topics.length,topics,profile:profile.key,seed}
}

// Imported results are untrusted. Only the three turns, supported label and group can enter the project.
function checked(batch:Result){
  const bad=()=>{throw Error("Open a finished batch JSON from the support writer.")}
  if(!batch||!validId(batch.id)||!["review","stopped"].includes(batch.status)||
     !Array.isArray(batch.rows)||batch.rows.length>10||!Number.isInteger(batch.calls)||batch.calls<0||
     !Number.isFinite(batch.usd)||batch.usd<0||batch.reason!=null&&typeof batch.reason!=="string")bad()
  const ids=new Set<string>()
  for(const r of batch.rows){
    if(!r||!validId(r.id)||ids.has(r.id)||!topics.includes(r.topic)||typeof r.writer!=="string"||
      !Array.isArray(r.flags)||r.flags.length||!Array.isArray(r.judges)||!r.judges.length||r.judges.length>3||
      r.judges.some(j=>!j||typeof j.model!=="string"||j.topic!==r.topic||j.quality!=="clear")||
      !Array.isArray(r.conversation)||r.conversation.length!==3||r.conversation.some((turn,i)=>
        !turn||turn.role!==["customer","agent","customer"][i]||typeof turn.content!=="string"||!turn.content.trim()))bad()
    ids.add(r.id)
  }
  return batch
}

function pending(r:Chat):Decision{
  const text=r.conversation.map(({role,content})=>(role==="agent"?"Support: ":"Customer: ")+content.trim()).join("\n")
  return {text,label:r.topic,group:r.id,pending:true}
}

function ModelChoices({profile,plan,edit}:{profile:Profile;plan:Plan;edit:(p:Plan)=>void}){
  const {models}=profile
  const family=(id:string)=>models.find(m=>m.id===id)!.family
  return <div className="tw-models">
    {(["writers","judges"] as const).map(role=>{
      const writer=role==="writers", name=writer?"writer":"judge"
      const slots=plan[role]
      const blocked=(index:number)=>new Set([
        ...plan.judges.filter((_,i)=>writer||i!==index),...(writer?[]:plan.writers)
      ].map(family))
      const occupied=blocked(-1),next=models.find(m=>!occupied.has(m.family)&&!slots.includes(m.id))
      const update=(ids:string[])=>edit({...plan,[role]:ids,rows:Math.max(plan.rows,ids.length)})
      return <div key={role}>
        <strong>{title(role)}</strong>
        {slots.map((id,i)=>{
          const used=blocked(i)
          return <div key={i}>
            <select aria-label={title(name)+" "+(i+1)} value={id} onChange={e=>update(slots.map((v,j)=>i===j?e.target.value:v))}>
              {models.map(m=><option key={m.id} value={m.id} disabled={used.has(m.family)}>{m.name} · {m.cents?money(m.cents/100):"Free"}</option>)}
            </select>
            {slots.length>1&&<button type="button" className="quiet" aria-label={"Remove "+name+" "+(i+1)} onClick={()=>update(slots.filter((_,j)=>j!==i))}><X/></button>}
          </div>
        })}
        {slots.length<(writer?4:3)&&next&&<button type="button" className="quiet" onClick={()=>update([...slots,next.id])}><Plus/> Add {name}</button>}
      </div>
    })}
  </div>
}

function Settings({service,plan,edit}:{service:Service;plan:Plan;edit:(p:Plan)=>void}){
  const {profile,remaining}=service
  function toggle(topic:string){
    const selection=topics.filter(t=>t===topic?!plan.topics.includes(t):plan.topics.includes(t))
    if(selection.length)edit({...plan,topics:selection,rows:Math.max(plan.rows,selection.length)})
  }
  return <>
    <div className="tw-row">
      <label>Chats <select value={plan.rows} onChange={e=>{
        const rows=Number(e.target.value)
        edit({...plan,rows,topics:plan.topics.slice(0,rows)})
      }}>{Array.from({length:10},(_,i)=><option key={i} disabled={i+1<plan.writers.length}>{i+1}</option>)}</select></label>
      <span>{plan.topics.length===topics.length?"All 5 topics":plan.topics.map(title).join(" · ")}</span>
      <small>{profile.name} · {plural(remaining.chat,"call")} and {money(remaining.usd)} left</small>
    </div>
    <details>
      <summary>Choose topics, writers and judges <ChevronDown/></summary>
      <div className="tw-topics">
        {topics.map(t=><button key={t} type="button" aria-pressed={plan.topics.includes(t)}
          disabled={plan.topics.length===1&&plan.topics.includes(t)} onClick={()=>toggle(t)}>{plan.topics.includes(t)&&<Check/>}{title(t)}</button>)}
      </div>
      <small>One chat per topic first, then repeat in order. Writers take turns. Every judge reads each chat and must come from a separate model family.</small>
      <ModelChoices profile={profile} plan={plan} edit={edit}/>
      <small>Prices show the maximum per call. Models unavailable for a role appear dimmed.</small>
    </details>
  </>
}

function Batch({batch,project,apply}:Props & {batch:Result}){
  const [error,fail]=useState("")
  const drafts=batch.rows.map(pending),matches=batchMatches(project,drafts)
  const groups=new Set([...project.start,...project.feedback,...project.extras].map(r=>r.group))
  const fresh=drafts.filter((r,i)=>matches[i].kind==="new"&&!groups.has(r.group))
  const queued=drafts.filter(r=>project.extras.some(e=>e.pending&&e.group===r.group&&e.text===r.text)).length
  const skipped=drafts.length-fresh.length-queued
  const counts=Object.entries(batch.withheld??{}).filter(([,n])=>Number.isInteger(n)&&n>0)
  function queue(){
    try{
      apply(validate({...project,extras:[...project.extras,...fresh]}))
      fail("")
    }catch(e){fail(problem(e))}
  }
  return <div className="tw-batch">
    <div className="tw-row">
      <strong>{batch.status==="stopped"?"Stopped · ":""}{plural(batch.rows.length,"draft")} returned</strong>
      <small>{plural(batch.calls,"call")} · {batch.unknown?"Reserved or spent ":""}{"$"+batch.usd.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:6})}</small>
      <button type="button" className="quiet" onClick={()=>download(JSON.stringify(batch,null,2),batch.id+".json")}><Download/> Save batch</button>
    </div>
    {!!batch.reason&&<p>{batch.reason}</p>}
    {!!counts.length&&<small>Withheld · {counts.map(([key,n])=>n+" "+key.replaceAll("_"," ")).join(" · ")}</small>}
    {drafts.length>0&&<details>
      <summary>Read chats and judge votes <ChevronDown/></summary>
      {drafts.map((r,i)=><article key={r.group}>
        <strong>{title(r.label)}</strong>
        <p>{r.text}</p>
        <small>Writer · {batch.rows[i].writer}</small>
        {batch.rows[i].judges.map((j,k)=><small key={k}>Judge · {j.model} · {title(j.topic)} ({j.quality})</small>)}
      </article>)}
    </details>}
    {skipped>0&&<small>{skipped} already reviewed, duplicated or overlapping check data.</small>}
    {queued>0&&<small role="status">{queued} awaiting approval. Choose Review drafts to keep, relabel or exclude them.</small>}
    <div className="tw-row">
      {fresh.length>0&&<button type="button" className="key primary" onClick={queue}>Add to review <ArrowRight/></button>}
      <small>{!drafts.length?"Try another batch with a different writer.":fresh.length?
        plural(fresh.length,"new chat")+" · Only approved chats can train the tagger.":
        queued?"":"Try another batch for new chats."}
        {!project.include&&!!drafts.length&&" Practice is off. Turn it on to use approved chats."}</small>
    </div>
    {error&&<p role="alert">{error}</p>}
  </div>
}

function lastJob(){
  try{const id=sessionStorage.getItem(lastKey);return validId(id)?id:null}catch{return null}
}

export default function TopicWriter({project,apply}:Props){
  const names=labels(project.start)
  if(names.length!==topics.length||!topics.every(t=>names.includes(t)))
    return <small>The optional OpenRouter writer only supports projects with the five example labels. You can still rewrite a message locally.</small>
  return <Writer project={project} apply={apply}/>
}

function Writer(props:Props){
  const upload=useRef<HTMLInputElement>(null)
  const [service,connect]=useState<Service|null>(null),[plan,edit]=useState<Plan|null>(null)
  const [quote,price]=useState<Quote|null>(null),[busy,work]=useState(""),[error,fail]=useState("")
  const [job,poll]=useState<string|null>(null),[resume,remember]=useState(lastJob)
  const [batches,setBatches]=useState<Result[]>([])
  const active=!!busy||!!job
  function keep(batch:Result){
    const result=checked(batch)
    setBatches(old=>[result,...old.filter(r=>r.id!==result.id)])
  }
  async function step(label:string,action:()=>Promise<void>){
    if(active)return
    fail("");work(label)
    try{await action()}catch(e){fail(problem(e))}finally{work("")}
  }
  function setup(){
    void step("Loading local settings…",async()=>{
      const s=await request<Service>("profile")
      edit(preset(s));connect(s);price(null)
    })
  }
  function estimate(p:Plan){
    void step("Checking cost…",async()=>{
      const q=await request<Quote>("estimate",p)
      if(!Number.isInteger(q.chat)||q.chat!==p.rows*(1+p.judges.length)||!Number.isFinite(q.usd)||q.usd<0||
        !q.coverage||p.topics.some(t=>!Number.isInteger(q.coverage[t])||q.coverage[t]<1))
        throw Error("The local writer couldn’t confirm the cost. Check the settings and try again.")
      price(q)
    })
  }
  function start(p:Plan){
    if(!service||!writerStatus(service).ready||!quote||!fits(quote,service.remaining))return
    void step("Starting batch…",async()=>{
      price(null)
      const result=await request<Job>("generate",p)
      if(result.status!=="running"||!validId(result.id))throw Error("Couldn’t confirm the batch. Check Studio before starting another.")
      try{sessionStorage.setItem(lastKey,result.id)}catch{/* The active tab still tracks this job. */}
      connect(null);edit(null);remember(result.id);poll(result.id)
    })
  }
  useEffect(()=>{
    if(!job)return
    const controller=new AbortController()
    let timer:number
    async function check(){
      try{
        const result=await request<Job|Result>("jobs/"+job,undefined,controller.signal)
        if(controller.signal.aborted)return
        if(result.id!==job)throw Error("Unexpected batch. Check the local writer and try again.")
        if(result.status==="running"){timer=window.setTimeout(check,1800);return}
        keep(result);poll(null);remember(null)
      }catch(e){
        if(!controller.signal.aborted){poll(null);fail(problem(e)+" Recheck this batch without paying again.")}
      }
    }
    void check()
    return ()=>{controller.abort();window.clearTimeout(timer)}
  },[job])

  const availability=service&&writerStatus(service)
  const affordable=service&&quote&&fits(quote,service.remaining)
  return <section className="tw" aria-label="Practice chat writer">
    <div className="tw-head">
      <PenLine/><div>
        <h2>Generate fictional chats</h2>
        <small>OpenRouter can write and check fictional chats for the five support topics. Each new chat requires at least two calls. Check the allowance first or open a saved batch. Your files and messages stay here.</small>
      </div>
      {!plan&&!job&&<div className="ib-actions">
        <input hidden type="file" accept=".json,application/json" ref={upload} onChange={e=>{
          const file=e.target.files?.[0];e.target.value=""
          if(file)void step("Reading batch…",async()=>{
            const raw=await readFile(file)
            try{keep(JSON.parse(raw))}catch{throw Error("Open a finished batch JSON from the support writer.")}
          })
        }}/>
        <button type="button" className="quiet" disabled={active} onClick={()=>upload.current?.click()}><Upload/> Open batch</button>
        <button type="button" className="key" disabled={active} onClick={setup}>{batches.length?"Another batch":"Set up generation"}<ArrowRight/></button>
      </div>}
      {plan&&<button type="button" className="quiet" disabled={active} onClick={()=>{connect(null);edit(null);price(null);fail("")}}>Close <X/></button>}
    </div>
    {resume&&!job&&!plan&&<button type="button" className="quiet tw-recheck" disabled={active} onClick={()=>{fail("");poll(resume)}}><RefreshCw/> Recheck last batch</button>}
    {service&&plan&&<div className="tw-plan">
      {availability?.short
        ? <p role="status">This workspace has {plural(service.remaining.chat,"call")} and {money(service.remaining.usd)} left.
          {" "}New generation is unavailable. One chat needs two or more calls, one to write and one to check, with at least {money(availability.minimum.usd)} available.
          {" "}<a href="#local-drafts">Write locally with Qwen</a> or close setup and open a saved batch.</p>
        : <>
      {!availability?.ready&&<p role="status">{availability?.reason==="busy"?"A batch is running.":availability?.reason==="paused"?"Provider calls are paused.":availability?.reason==="offline"?"OpenRouter is offline.":"The writer is unavailable."} You can still check the cost. Reconnect after the local writer is ready. <button type="button" className="quiet" disabled={active} onClick={setup}>Reconnect</button></p>}
      {!quote?<fieldset disabled={active}>
        <Settings service={service} plan={plan} edit={p=>{edit(p);fail("")}}/>
        <button type="button" className="key" onClick={()=>estimate(plan)}>Check cost <ArrowRight/></button>
      </fieldset>:<>
        <div className="tw-row">
          <strong>{plural(quote.chat,"call")} · up to {money(quote.usd)}</strong>
          <span>{plan.topics.map(t=>quote.coverage[t]+" "+title(t)).join(" · ")}</span>
        </div>
        <small>Writers · {plan.writers.join(", ")}<br/>Judges · {plan.judges.join(", ")}</small>
        <p>Generating authorizes this batch only. You may receive fewer chats if judges disagree or duplicates are found.</p>
        {!affordable&&<p role="alert">Over the remaining allowance of {money(service.remaining.usd)} and {plural(service.remaining.chat,"call")}. Choose fewer chats or lower-cost models.</p>}
        <div className="ib-actions">
          <button type="button" className="quiet" disabled={active} onClick={()=>price(null)}>Change settings</button>
          <button type="button" className="key primary" disabled={active||!availability?.ready||!affordable} onClick={()=>start(plan)}>Generate {plural(plan.rows,"chat")} · up to {money(quote.usd)}</button>
        </div>
      </>}
      </>}
    </div>}
    {(busy||job)&&<p role="status">{busy||"Writing and checking chats… You can keep tagging while this runs."}</p>}
    {error&&<p role="alert">{error}</p>}
    {batches.map(batch=><Batch key={batch.id} {...props} batch={batch}/>)}
  </section>
}
