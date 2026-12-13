import {useEffect,useRef,useState} from "react";
import {ArrowRight,Check,ChevronDown,GitFork,RefreshCw,SlidersHorizontal,Square,History} from "lucide-react";
import {StepArt} from './components/StepArt';
import {Drawer,Heading,StepSection} from "./components/Controls";
import "./live.css";
import { TeamLine, ModelPicker, saveModels, storedRoles, estimate, type Profile, type Roles } from "./ModelPicker";

const endpoint="http://127.0.0.1:8787/api/v1/quality/live";
const key="studio.customer.review.guided";
const names:Record<string,string>={mixed:"Balanced mix",action:"Next action",churn_risk:"Risk of leaving",urgency:"Urgency",needs_human:"Human help",category:"Topic",quality:"Clarity"};
const focusKeys=["mixed","action","churn_risk","urgency"];
const topics=["any","account","billing","delivery","refund","technical"];
const named=(x:string)=>names[x]??(x.charAt(0).toUpperCase()+x.slice(1)).replaceAll("_"," ");
const answer=(k:string,v:string)=>({urgency:["No deadline","Routine","This week","Today"],churn_risk:["None","Mild","Repeated complaint","Imminent"]} as Record<string,string[]>)[k]?.[+v]??named(v);
type Opt={rows:number;passes:number;focus:string;topic:string};
type Vote=Record<string,string>;
type Example={ending:string;votes:Vote[];unclear:string[];quality:string|string[]};
type Attempt={writerSlot?:number;writer?:string;id:string;title:string;round:number;slot:number;topic:string;focus:string;passed:boolean;recheck?:string|null;reasons:string[];targets:string[];examples:Example[];history:{role:string;text:string}[]};
type Job={id:string;mode:string;raw:number;passed:number;state:string;started:string};
type Run=Job&{reader?:string;secondReader?:string;attempts:Attempt[];settings:Opt&Partial<Roles>&{writer?:string};round:number;stage:string;usage?:{chat:number;jev:number;cost:number;unknown:number}};
type Data={profile:Profile;version:string;revision:string;running:string|null;budget:{remaining:{chat:number;jev:number};usd:number;limit:number;blocked:boolean};jobs:Job[];selected:Run|null};
const allAgree=(e:Example,field:string)=>e.votes.length>1&&e.votes.every(v=>v[field]===e.votes[0][field]);
function recorded(run:Run){
  return {writers:run.settings.writers??[run.settings.writer],judges:run.settings.judges??[run.reader,run.secondReader]};
}
const defaults:Opt={rows:6,passes:2,focus:"mixed",topic:"any"};
function options():Opt{
  try{
    const x=JSON.parse(localStorage.getItem(key)||"null");
    if(x&&focusKeys.includes(x.focus)&&topics.includes(x.topic)&&[1,2,3].includes(x.passes)&&Number.isInteger(x.rows)&&x.rows>0&&x.rows<=24&&x.rows%2===0)return x;
  }catch{/* local persistence is optional */}
  return defaults;
}
function save(x:Opt){try{localStorage.setItem(key,JSON.stringify(x))}catch{/* keep in memory */}}
export function planAgain(topic:string,focus?:string){
  const settings={...options(),rows:2,topic:topics.includes(topic)?topic:"any",focus:focus&&focusKeys.includes(focus)?focus:"mixed"};
  save(settings); location.hash="generate";
}
async function request(path:string,payload?:object):Promise<Data>{
  const r=await fetch(endpoint+path,{cache:"no-store",...(payload?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)}:{})});
  const data=await r.json();
  if(!r.ok)throw new Error(data?.error?.message||data?.message||"Couldn’t read this run.");
  return data;
}
function reason(code:string){
  const [field,problem]=code.split(".");
  if(problem==="off_target")return named(field)+" missed the intended contrast";
  if(problem==="uncertain")return "Low confidence on "+named(field).toLowerCase();
  if(problem==="disagree")return "Judges disagree on "+named(field).toLowerCase();
  return named(problem||field);
}
function Receipt({a,pilot,live,inspect,again,locked}:{a:Attempt;pilot:boolean;live:boolean;inspect:(id:string)=>void;again:(a:Attempt)=>void;locked:boolean}){
  const issues=[...new Set(a.reasons.map(r=>named(r.split(".")[0])))];
  if(a.recheck)issues.unshift("Prompt echo");
  const ok=a.passed&&!a.recheck;
  return <details className="lc-attempt" data-pass={ok}>
    <summary><i>{ok?<Check/>:<GitFork/>}</i><span><b>{a.title}</b><small>Pass {a.round} · {named(a.topic)} · {named(a.focus)}</small></span><span>{ok?"Passed":"Held"}<small>{issues.slice(0,2).join(", ")}</small></span><ChevronDown/></summary>
    <div className="lc-story">
      {a.writerSlot&&<p className="mp-history">Writer {a.writerSlot} · {a.writer}</p>}
      {a.recheck&&<p>Local recheck · {named(a.recheck)}. {a.passed?"The original readers agreed, but the wording gives the task away.":""}</p>}
      {a.reasons.length>0&&<p>{a.reasons.map(reason).join(" · ")}</p>}
      {!!a.history.length&&<details><summary>Shared conversation</summary>{a.history.map((t,i)=><p key={i}><b>{named(t.role)}</b> {t.text}</p>)}</details>}
      <div className="lc-examples">{a.examples.map((e,i)=><article key={i}>
        <small>Ending {i?"B":"A"} · Target was {answer(a.focus,a.targets[i])}</small>
        <p>{e.ending}</p>{!!e.unclear?.length&&<small>Unclear · {e.unclear.map(named).join(", ")}</small>}
        <div className="lc-votes"><b>Decision</b>{e.votes.map((_,j)=><b key={j}>{pilot?["HY4","Jev"][j]:"Judge "+(j+1)}</b>)}</div>
        {Object.keys(e.votes[0]).map(k=><div className="lc-votes" data-diff={e.votes.length>1&&!allAgree(e,k)} key={k}>
          <span>{named(k)}</span>{e.votes.map((v,j)=><span key={j}>{answer(k,v[k])}</span>)}
        </div>)}
      </article>)}</div>
      {a.passed&&live?<button className="qq-link" onClick={()=>inspect(a.id)}>Review these endings <ArrowRight/></button>:
      <button className="qq-link" disabled={locked} onClick={()=>again(a)}>Try {named(a.topic).toLowerCase()} again <ArrowRight/></button>}
    </div>
  </details>
}
function RunHistory({state,view,inspect,again,locked}:{state:Data;view:(job:string)=>void;inspect:(id:string)=>void;again:(a:Attempt)=>void;locked:boolean}){
  const s=state.selected;
  if(!s)return <p className="qq-small">Your first run will appear here with the judges’ decisions.</p>;
  const pilot=s.mode==="simulation",done=["complete","partial"].includes(s.state);
  const pairs=s.attempts;
  const {writers,judges}=recorded(s);
  const single=judges.length===1;
  const removed=pairs.filter(a=>a.passed&&a.recheck).length*2;
  const passed=s.passed-removed;
  const first=pairs.filter(a=>a.round===1).length*2;
  const cleared=pairs.filter(a=>a.round===1&&a.passed&&!a.recheck).length*2;
  const ready=pairs.find(a=>a.passed);
  const examples=pairs.flatMap(a=>a.examples);
  function match(n:number){
    const group=pairs.filter(p=>p.round===n).flatMap(p=>p.examples);
    const agree=group.filter(r=>Object.keys(r.votes[0]).every(k=>allAgree(r,k))).length;
    return group.length?agree+" of "+group.length:"No completed readings";
  }
  const agreements=Object.keys(examples[0]?.votes[0]||{}).map(f=>({f,n:examples.filter(r=>allAgree(r,f)).length}));
  return <StepSection title="Run history" className="lc-history" action={
    <select aria-label="Choose run" value={s.id} disabled={locked} onChange={e=>view(e.target.value)}>
      {state.jobs.map((j,i)=><option value={j.id} key={j.id}>{j.mode==="simulation"?"Simulation":"Your run"} {state.jobs.length-i} · {j.raw} rows</option>)}
    </select>}>
    <div className="lc-results">
      <div className="lc-count"><div><b>{s.raw}</b><small>Generated</small></div><div><b>{s.raw-passed}</b><small>Held back</small></div><div><b>{passed}</b><small>Passed</small></div></div>
      {first>0&&removed===0&&<p className="qq-small">{cleared} of {first} passed on the first try. {s.raw>first?(passed-cleared)+" more passed from "+(s.raw-first)+" replacements.":""}</p>}
      {pilot?<p className="lc-banner">{removed>0?<>{s.passed} rows passed the original review. The new wording check caught {removed} that echoed the brief. </>:""}Simulation only · Your draft is unchanged.</p>:
      done&&ready?<button className="qq-link" onClick={()=>inspect(ready.id)}>Review passing rows <ArrowRight/></button>:
      <p className="qq-small" role="status">{done?"No pair passed the checks. Try a narrower focus.":s.stage}</p>}
      {single&&<p className="qq-small">One judge reviewed this batch. Agreement needs at least two judges.</p>}
      {!single&&examples.length>0&&<details className="lc-agreement">
        <summary>Where the judges agreed</summary>
        <p>All five decisions matched on the first pass · {match(1)}</p>
        {s.round>1&&<p>Last pass, replacements only · {match(s.round)}</p>}
        <small>{pilot?"Earlier simulation with HY4 and Jev.":"All judges must agree and find the answer clear."}</small>
        {agreements.map(({f,n})=><div key={f}><span>{named(f)}</span><meter min={0} max={examples.length} value={n} aria-label={named(f)}/><b>{n} / {examples.length}</b></div>)}
        <small>All reviewed rows in this run, including replacements. Agreement measures consistency. It does not establish correctness.</small>
      </details>}
      {!pilot&&<details className="mp-history"><summary>Models for this run</summary>
        {writers.map((id,i)=><p key={i}>Writer {i+1} · {id}{pairs.some(a=>a.writerSlot)&&" · "+(2*pairs.filter(a=>a.writerSlot===i+1).length)+" examples"}</p>)}
        {judges.map((id,i)=><p key={i}>Judge {i+1} · {id}</p>)}
      </details>}
      <div className="lc-divider">Inspect each pair</div>
      {pairs.map(a=><Receipt key={a.id} a={a} pilot={pilot} inspect={inspect} live={done&&!pilot} again={again} locked={locked}/>)}
      {s.usage&&<p className="qq-small">{s.usage.chat} chat calls · {pilot&&s.usage.jev+" Jev decisions · "}${s.usage.cost.toFixed(6)} reported{s.usage.unknown?" · "+s.usage.unknown+" costs unknown":""}</p>}
    </div>
  </StepSection>
}


export function LiveCycle({refresh,inspect,pending,kept}:{pending:string[];kept:number;refresh:()=>Promise<unknown>;inspect:(id:string)=>void}){
  const [plan,set]=useState(options),[state,update]=useState<Data>();
  const [panel,show]=useState<"settings"|"history"|"models"|null>(null);
  const [team,setTeam]=useState<Roles>();
  const [saved,savedOnDisk]=useState(true);
  const [draft,change]=useState(plan);
  const [latest,remember]=useState<Run|null>(null);
  const [newRun,againMode]=useState(false);
  const [message,warn]=useState(""),[saving,busy]=useState(false),[stopping,stop]=useState(false);
  const last=useRef(0),mounted=useRef(false),finished=useRef("");
  const adjust=(p:Partial<Opt>)=>change(old=>({...old,...p}));
  const configure=()=>{change(plan);show("settings")};
  async function load(path="",payload?:object,quiet=false){
    const id=++last.current;
    if(!quiet)busy(true);
    warn("");
    try{
      const data=await request(path,payload);
      if(!mounted.current||id!==last.current)return;
      if(data.version!=="5.2"||!data.profile)throw new Error("The review service is updating. Use existing examples or refresh in a moment.");
      if(data.profile.key!==state?.profile.key){
        const roles=storedRoles(data.profile);
        setTeam(roles);
        set(old=>({...old,rows:Math.max(roles.writers.length*2,old.rows)}));
        const url=new URL(location.href);
        if(url.searchParams.get("models")==="open"){
          if(!data.running){show("models");againMode(true)}
          url.searchParams.delete("models");
          history.replaceState(null,"",url);
        }
      }
      if(!path.startsWith("?")&&data.selected?.mode==="interactive")remember(data.selected);
      update(data);
      if(!data.running){
        stop(false);
        const s=data.selected;
        if(s?.mode==="interactive"&&s.id!==finished.current&&s.passed&&["complete","partial"].includes(s.state)){
          finished.current=s.id;await refresh();
        }
      }
    }catch(e){
      if(mounted.current&&id===last.current){stop(false);warn(e instanceof Error&&e.message!=="Failed to fetch"?e.message:"The local review service is offline. Refresh to check the run before starting another.")}
    }finally{if(mounted.current&&!quiet)busy(false)}
  }
  useEffect(()=>{mounted.current=true;void load();return()=>{mounted.current=false;last.current++}},[]);
  useEffect(()=>{
    if(!state?.running||saving||message)return;
    const timer=window.setTimeout(()=>void load("",undefined,true),1900);
    return()=>window.clearTimeout(timer)
  },[state,saving,message]);
  const running=!!state?.running;
  const lock=running||saving;
  const money=state?.budget;
  const minRows=2*(team?.writers.length??1);
  const price=(o:Opt)=>state&&team?estimate(state.profile,team,o):{calls:0,usd:0};
  const requests=(o:Opt)=>price(o).calls;
  const fee=(o:Opt)=>price(o).usd;
  const fits=(o:Opt)=>!!money&&!!team&&!money.blocked&&o.rows>=minRows&&requests(o)<=money.remaining.chat&&money.usd+fee(o)<=money.limit+1e-8;
  const canRun=money&&!money.blocked&&money.remaining.chat>=3&&!!team;
  const left=latest?.attempts.filter(a=>a.passed&&pending.includes(a.id))??[];
  const available=!newRun&&!running&&left.length>0&&latest&&["complete","partial"].includes(latest.state);
  const interrupted=!newRun&&!running&&latest&&["failed","stopped"].includes(latest.state);
  const empty=!newRun&&!running&&latest&&latest.state==="partial"&&!latest.passed;
  function again(a:Attempt){
    const next={...plan,topic:a.topic,focus:a.focus,rows:minRows};
    set(next);save(next);show(null);againMode(true);
  }
  function begin(){
    if(lock||!fits(plan)||!!message||!state||!team)return;
    const {rows,focus,topic,passes}=plan;
    againMode(false);void load("/run",{options:{rows,focus,topic,passes,...team,profile:state.profile.key},revision:state.revision});
  }
  const reset=()=>{configure()};
  return <>
    <Heading title={running?"Checking your examples":available?"Ready to review":"Make practice examples"}>
      {running?"Studio checks both replies and tries again when the answers are unclear.":available?(recorded(latest).judges.length===1?"One judge suggested answers. Check each reply before keeping it.":"The judges agree on these examples. You decide what to keep."):"Studio writes customer conversations and checks the suggested answers before you see them."}
    </Heading>
    {message&&<div role="alert" className="qq-error">{message} <button className="key" onClick={()=>void load()}>Refresh</button></div>}
    <section className="easy-plan">
      <div className="easy-art"><StepArt kind={available?"review":"generate"}/></div>
      <div className="easy-body">
      {running?<div className="lc-progress" role="status">
        <h2>Pass {latest?.round||1} of {latest?.settings.passes}</h2>
        <p>{latest?.stage}</p><progress aria-label="Checking examples"/>
        <button disabled={saving||stopping} className="quiet" onClick={()=>{stop(true);void load("/stop",{id:state?.running})}}><Square/>{stopping?"Stopping after this call":"Stop"}</button>
      </div>:available?<div className="easy-result" role="status">
        <h2>{left.length*2} examples to check</h2><p>{latest.raw-latest.passed?String(latest.raw-latest.passed)+" examples were set aside. ":""}Each conversation has two possible replies.</p>
        <div className="easy-line"><button className="key primary" disabled={saving} onClick={()=>inspect(left[0].id)}>Review examples <ArrowRight/></button>
        <button className="quiet" onClick={()=>againMode(true)}>Make more</button></div>
      </div>:<>
        <div className="between"><h2>{plan.rows} examples</h2>
          <button type="button" className="quiet" disabled={lock} onClick={configure}><SlidersHorizontal/> Settings</button></div>
        <p>{plan.rows===2?"One conversation":(plan.rows/2)+" conversations"}{plan.topic==="any"?"":" about "+plan.topic}{plan.rows===2?" with two possible replies.":", each with two possible replies."}
          {plan.focus!=="mixed"?" Focus on "+named(plan.focus).toLowerCase()+".":""} {plan.passes===1?"Check once.":plan.passes===2?"Studio will try once more if the answers are unclear.":"Studio will try up to twice more if the answers are unclear."}</p>
        {state&&team&&<TeamLine profile={state.profile} roles={team} open={()=>show("models")} locked={lock}/>}
        {!saved&&<small>These choices are available until you leave this page.</small>}
        {interrupted&&<p role="status">{latest.stage}</p>}
        {empty&&<p role="status">The last batch had no clear pairs. Try a different topic or use the existing examples.</p>}
        {money&&(!canRun||!fits(plan))&&<p role="status">{!canRun?"New examples are paused. Your saved work is available.":"This batch is over budget. Reduce the examples, passes or model count."}</p>}
        <div className="easy-line">
          {canRun&&!message&&<button type="button" className="key primary lc-make" disabled={lock||!fits(plan)} onClick={begin}><RefreshCw/>Review &amp; improve</button>}
          <button className={!canRun&&money||message?"key primary":"quiet"} disabled={running} onClick={()=>inspect("")}>{kept?"Resume review":"Use existing examples"}</button>
        </div>
        {canRun&&!message&&<small>{fee(plan)?"Up to $"+fee(plan).toFixed(2)+" on OpenRouter.":"Free OpenRouter routes."} Existing examples are free.</small>}
        {!money&&!message&&<small role="status">Checking availability…</small>}
      </>}
      </div>
    </section>
    <div className="easy-links">
      <button className="quiet" onClick={()=>location.hash="shape"}><ArrowRight className="easy-back"/> Back</button>
      {state&&<button className="quiet" disabled={lock} onClick={()=>show("history")}><History/> Run history</button>}
    </div>
    {panel==="models"&&state&&team&&money&&<ModelPicker profile={state.profile} roles={team} plan={plan} remaining={money.remaining.chat}
      available={money.limit-money.usd} close={()=>show(null)} onSave={(v,adjusted)=>{
        const next={...plan,...adjusted};set(next);save(next);
        setTeam(v);savedOnDisk(saveModels(state.profile,v));show(null);
      }}/>}
    <Drawer open={panel==="settings"} title="Generation settings" onClose={()=>show(null)} footer={<>
      <button className="quiet" onClick={()=>change({...defaults,rows:Math.max(minRows,defaults.rows)})}>Reset</button>
      <button className="key primary" disabled={lock||!fits(draft)} onClick={()=>{set(draft);save(draft);show(null);againMode(true)}}>Save settings</button></>}>
            <fieldset className="lc-settings" disabled={lock}>
              <label>Examples per batch<select id="lc-rows" value={draft.rows} onChange={e=>adjust({rows:+e.target.value})}>
                {Array.from({length:12},(_,i)=><option key={i} disabled={2*(i+1)<minRows} value={2*(i+1)}>{(i+1)*2} examples · {i+1} {i?"pairs":"pair"}</option>)}
              </select></label>
              <label>Review passes<select value={draft.passes} onChange={e=>adjust({passes:+e.target.value})}>
                <option value={1}>1 · Check once</option><option value={2}>2 · Rewrite once</option><option value={3}>3 · Rewrite twice</option>
              </select></label>
              <label>Focus<select value={draft.focus} onChange={e=>adjust({focus:e.target.value})}>{focusKeys.map(k=><option key={k} value={k}>{named(k)}</option>)}</select></label>
              <label>Topic<select value={draft.topic} onChange={e=>adjust({topic:e.target.value})}>{topics.map(k=><option key={k} value={k}>{k==="any"?"Any topic":named(k)}</option>)}</select></label>
            </fieldset>
            {minRows>2&&<p className="qq-small">Each writer gets at least one conversation, so this team needs {minRows} or more examples.</p>}
            {draft.focus==="churn_risk"&&<p className="qq-small">The first pair tests a repeated complaint against a threat to leave. Choose six examples to also cover mild frustration and calm requests.</p>}

      <p className="qq-small">{fits(draft)?"Up to USD "+fee(draft).toFixed(2)+". Saving settings doesn’t start a run.":"Reduce examples or review passes to fit the remaining allowance."}</p>
      <details className="easy-more"><summary>Models and cost</summary>
        {state&&team&&<div className="mp-history">
          {team.writers.map((id,i)=><p key={i}>Writer {i+1} · {id}</p>)}
          {team.judges.map((id,i)=><p key={i}>Judge {i+1} · {id}</p>)}
          <p>Thinking is off. Change models from the example setup.</p>
        </div>}
        <p>This batch can use {requests(draft)} calls. {money?.remaining.chat} remain in this pilot. {money&&"$"+Math.floor((money.limit-money.usd)*100)/100+" left."}</p>
      </details>
    </Drawer>
    <Drawer open={panel==="history"} title="Previous batches" onClose={()=>show(null)}>
      {state&&<RunHistory state={state} view={id=>void load("?job="+id)} locked={lock} inspect={inspect} again={again}/>}
      <button className="quiet" disabled={lock} onClick={reset}>Adjust next batch</button>
    </Drawer>
    <details className="easy-more">
      <summary>How examples are checked</summary>
      <p>Studio flags likely copies, repeated openings, personal details and instructions that give away the answer. Each judge checks all five decisions for both replies. When you choose more than one judge, they must all agree. You confirm the answers before they can be included.</p>
      <p>Only new fictional conversations go to the judges. Providers may retain requests. Your uploads and test examples stay out of this process. White Circle policies are included as drafts only.</p>
    </details>
  </>
}
