import { useEffect, useState, type ReactNode } from "react";
import { ArrowLeft, ArrowRight, Check, Download, Play, RefreshCw } from "lucide-react";
import { Heading, Notice, Working } from "./components/Controls";
import "./training.css";
import { HaloChoice, targetName, storedTarget, saveModels, type Profile } from "./ModelPicker";

const service="http://127.0.0.1:8787/api/v1/quality";
type Source="sample"|"reviewed";
type Rows={rows:number;groups:number;topics:Record<string,number>};
type Plan={splits:Record<"train"|"validation"|"check",Rows>,maxTrigramJaccard:Record<string,number>};
type Prediction={conversation:string;topic:string;predicted:string};
type Result={fit?:number;epochs:number;examples:Prediction[];steps:number;checkpoint:string;seconds:number;trainSeconds:number;correct:number;n:number;validation:number;gpu:string;maxLogitDelta:number;manifest:string;halo:string;revision:string;weights:Record<string,string>};
type Job={id:string;state:string;compute:"shared"|"local";created:string;note?:string;result?:Result};
type Overview={model:string;sharedModel:string;profile:Profile;followup?:Job|null;sample:Job|null;reviewed:Job|null;sampleRevision:string;reviewedRevision:string;
  samplePlan:Plan;reviewedPlan:Plan|null;local:boolean;reason:string;kept:number};
const show=(s:string)=>s[0].toUpperCase()+s.slice(1);
const time=(n:number)=> n<60?n+"s":Math.floor(n/60)+"m "+n%60+"s";
const phase:Record<string,string>={requested:"Waiting for GPU review",queued:"In the GPU queue",preparing:"Preparing your examples",fetching:"Loading the base model",training:"Training Qwen",verifying:"Checking the saved model",finished:"Training complete",failed:"Training interrupted"};
const stageNames=["Prepare","Train","Check"];
const stageIndex=(s:string)=>["training"].includes(s)?1:s==="verifying"?2:s==="finished"?3:0;

export function ChipArt({working=false}:{working?:boolean}){
  return <svg viewBox="0 0 320 238" className={"halo-art"+(working?" working":"")} aria-hidden="true">
    <defs>
      <linearGradient id="whiteTop" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#fff"/><stop offset="1" stopColor="#f9f6ec"/></linearGradient>
      <linearGradient id="orangeTop" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#ff9139"/><stop offset="1" stopColor="#f8540d"/></linearGradient>
      <linearGradient id="chipSide"><stop stopColor="#522c1a"/><stop offset=".48" stopColor="#9e3f12"/><stop offset=".5" stopColor="#753215"/><stop offset="1" stopColor="#542705"/></linearGradient>
    </defs>
    <g fill="none" stroke="#b9b59f" strokeWidth="1.8" strokeLinecap="round">
      <path d="M35 87h40q12 0 12 12v19h35M22 153h39l24-24h40m67-13h36l28-45h26M202 126h90m-90 9h37l20 34h30"/>
      <path stroke="#dd6220" strokeDasharray="4 10" className="chip-current" d="M35 87h40q12 0 12 12v19h35m75 8h95"/>
    </g>
    <g fill="#f9f5eb" stroke="#ad9d7e" strokeWidth="1.5"><circle cx="35" cy="87" r="3.5"/><circle cx="22" cy="153" r="3.5"/></g>
    {[[256,52,"#a6c4ff","#3868ac"],[270,111,"#b7e0ce","#287556"],[254,163,"#ffe08f","#a87418"]].map(([x,y,color,ink])=>
      <g key={x} transform={"translate("+x+" "+y+")"} stroke={ink.toString()}><rect y="3" width="39" height="26" rx="6" fill={ink.toString()}/><rect width="39" height="26" rx="6" fill={color.toString()}/><path d="M9 10h21M9 16h13" strokeWidth="2" strokeLinecap="round"/></g>)}
    <ellipse cx="154" cy="190" rx="75" ry="15" fill="#9b571a" opacity=".10"/>
    {[139,114,82].map((y,i)=><g key={i} transform={"translate(152 "+y+")"} strokeLinejoin="round">
      <path d="M-75 -1v12q0 5 5 7l63 31q7 3 14 0l63-31q5-2 5-7V-1" fill={i===2?"url(#chipSide)":"#e3c8a1"} stroke="#8d572b" strokeWidth="1.4"/>
      <path d="M-75 0q0-4 6-7l62-31q7-3 14 0l62 31q12 7 0 13L7 37q-7 4-14 0L-69 6q-6-2-6-6Z" fill={i===2?"url(#orangeTop)":"url(#whiteTop)"} stroke={i===2?"#b73502":"#996332"} strokeWidth="1.6"/>
      <path d="M-70 1l63 31q7 3 14 0L70 1" fill="none" stroke="white" strokeOpacity=".7" strokeWidth="1.3"/>
      {i===2?<g fill="white" transform="translate(-32 -1) scale(1 .52)"><path d="M0 0 32-17 64 0 32 17Z"/><path d="m0 10 32 17 32-17v9L32 36 0 19Zm0-29 32-17 32 17v9L32-27 0-10Z"/></g>:
      <g fill="#946039">{[0,1,2,3,4].map(k=><rect key={k} x={12+8*k} y={42-4*k} width="4.5" height="4" rx="1.5"/>)}</g>}
    </g>)}
    <g transform="translate(14 71) rotate(-7)"><path d="M0 6q0-6 6-6h44q6 0 6 6v23q0 6-6 6H24l-10 9v-9H6q-6 0-6-6Z" fill="#fff" stroke="#60665e" strokeWidth="1.4"/><path d="M10 12h34M10 20h22" stroke="#889085" strokeWidth="3" strokeLinecap="round"/></g>
    <path d="M198 19q0 15 14 15-14 0-14 15 0-15-14-15 14 0 14-15Z" fill="#ffb747" stroke="#bc5402"/>
  </svg>
}

function Inspection({result}:{result:Result}){
  const [index,choose]=useState(0);
  const p=result.examples[index];
  const turns=p.conversation.split("\n");
  const move=(step:number)=>choose((index+step+result.n)%result.n);
  return <section className="try-check" aria-label="Saved model predictions">
    <div className="between"><h2>What did Qwen pick?</h2><div className="move">
      <button aria-label="Previous example" onClick={()=>move(-1)}><ArrowLeft/></button>
      <span>{index+1} / {result.n}</span><button aria-label="Next example" onClick={()=>move(1)}><ArrowRight/></button></div></div>
    <p>Five conversations, each with two endings. Pick a saved prediction to see where Qwen agreed or missed.</p>
    <div className="check-strip" role="group" aria-label="All ten predictions">
      {result.examples.map((ex,i)=><button key={i} onClick={()=>choose(i)} aria-pressed={i===index} aria-label={"Example "+(i+1)+(ex.topic===ex.predicted?" matched":" missed")} data-match={ex.topic===ex.predicted}><span>{Math.floor(i/2)+1}{i%2?"B":"A"}</span><span>{ex.topic===ex.predicted?"✓":"×"}</span></button>)}
    </div>
    <div className="inspect-row" aria-live="polite">
      <div><p className="opening-turn">{turns[0].replace(/^Customer: /,"")}</p><blockquote>“{turns.at(-1)?.replace(/^Customer: /,"")}”</blockquote>
        <details><summary>Full conversation</summary>{turns.map((t,i)=><p key={i}>{t}</p>)}</details></div>
      <div className="answer-book">
        <div>Qwen chose <b>{show(p.predicted)}</b></div><div>Expected <b>{show(p.topic)}</b></div>
        <small data-match={p.predicted===p.topic}>{p.predicted===p.topic?"Match":"Different topic"}</small>
      </div>
    </div>
  </section>
}

async function query(options?:object,model?:string){
  const res=await fetch(service+"/training"+(model?"?model="+encodeURIComponent(model):""),{cache:"no-store",...(options?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(options)}:{})});
  const data=await res.json();
  if(!res.ok)throw new Error(data?.error?.message??"Refresh to check your saved training run.");
  return data;
}

export function useRun(){
  const [data,set]=useState<Overview>(),[error,fail]=useState(""),[posting,post]=useState(false);
  const [requestError,requestFailed]=useState("");
  const [tick,update]=useState(0);
  const [target,prefer]=useState("");
  const [saved,persisted]=useState(true);
  const selectModel=(id:string)=>{
    if(!data||posting||id===data.model)return;
    persisted(saveModels(data.profile,id));prefer(id);set(undefined);fail("");requestFailed("");
  };
  const refresh=()=>{requestFailed("");update(v=>v+1)};
  useEffect(()=>{
    if(posting)return;
    let alive=true,timer:number;
    const fetchOverview=async()=>{
      try{
        let next:Overview=await query(undefined,target);
        if(!target){
          const savedTarget=storedTarget(next.profile);
          if(savedTarget!==next.model)next=await query(undefined,savedTarget);
        }
        if(!alive)return;
        set(next);fail("");
        if([next.sample,next.reviewed,next.followup].some(j=>j&&!["finished","failed"].includes(j.state)))
          timer=window.setTimeout(fetchOverview,15000);
      }catch{
        if(alive)fail("Couldn’t refresh training. Check the local Studio service and try again.");
      }
    };
    void fetchOverview();
    return ()=>{alive=false;clearTimeout(timer)};
  },[tick,posting,target]);
  async function start(source:Source){
    if(!data||posting||data[source])return;
    post(true);fail("");
    try{
      const job=await query({source,model:data.model,revision:source==="sample"?data.sampleRevision:data.reviewedRevision});
      set({...data,[source]:job});
    }catch(e){requestFailed(e instanceof Error&&e.message!=="Failed to fetch"?e.message:"Couldn’t start training. Refresh to check for an existing run first.");}
    finally{post(false)}
  }
  return {data,posting,error:error||requestError,refresh,start,selectModel,saved};
}

const plans=["train","validation","check"] as const;
function Split({plan}:{plan:Plan}){
  const n=plans.reduce((acc,k)=>acc+plan.splits[k].rows,0);
  return <div className="split-book">
    <div className="split-line" aria-hidden="true">{plans.map(k=><i key={k} style={{width:plan.splits[k].rows*100/n+"%"}}/>)}</div>
    <div className="split-legend">{plans.map((k,i)=><span key={k}><i/><b>{plan.splits[k].rows}</b> {["train","validate","check"][i]}</span>)}</div>
  </div>
}
function Recipe({plan,job,model}:{plan:Plan;job?:Job|null;model:string}){
  const out=job?.result;
  return <details className="easy-more receipt-book">
    <summary>{out?"Run details and files":"How training works"}</summary>
    <p>Halo fits a small adapter on {targetName(model)}. It picks the best checkpoint using ten examples, then checks it on ten more. Both endings of a conversation always stay in the same group.</p>
    <table><caption>Examples per support topic</caption><thead><tr><th>Topic</th><th>Train</th><th>Select</th><th>Check</th></tr></thead>
      <tbody>{Object.keys(plan.splits.train.topics).map(t=><tr key={t}><td>{show(t)}</td>{plans.map(k=><td key={k}>{plan.splits[k].topics[t]}</td>)}</tr>)}</tbody></table>
    <p>LoRA rank 16 · {out?.epochs??3} epochs · learning rate 0.0001 · seed 17 · best weighted F1 on the selection set</p>
    {job&&<p>Run <code>{job.id}</code> · {job.compute==="shared"?"Shared GPU":"Local GPU"}</p>}
    {out&&<>
      {out.fit!=null&&<p>Training set · {out.fit} of 80 matched after fitting. This checks whether the model learned the examples it saw.</p>}
      <p>Selection set · {out.validation} of 10 matched. These ten messages were used to choose the checkpoint.</p>
      <p>{out.gpu} · {out.steps} steps · {time(out.trainSeconds)} training · {time(out.seconds)} for the full job</p>
      <p>After we reloaded the saved adapter on a fresh base model, all ten predictions stayed the same. The largest change in a raw model score was {out.maxLogitDelta.toExponential(2)}.</p>
      <p>Halo <code>{out.halo.slice(0,10)}</code> · Qwen <code>{out.revision.slice(0,10)}</code> · {out.checkpoint}</p>
      <p>Receipt SHA-256 <code>{out.manifest}</code></p>
      <a className="qq-link" href={service+"/adapter?job="+job?.id}><Download/> Save adapter and run details</a>
    </>}
  </details>
}

export function Training({children}:{children:ReactNode}){
  const {data,posting,error,refresh,start,selectModel,saved}=useRun();
  const [choice,pick]=useState<Source>();
  const [run,showRun]=useState<"initial"|"followup">("followup");
  const retry=error&&<div role="alert" className="qq-error"><Notice>{error}</Notice><button className="key" onClick={refresh}><RefreshCw/> Refresh</button></div>;
  if(!data)return retry||<Working>Checking for a saved run</Working>;
  const available=!!(data.local&&data.reviewedPlan);
  const source:Source=available?(choice??"reviewed"):"sample";
  const comparison=source==="sample"?data.followup:null;
  const later=run==="followup"&&!!comparison?.result;
  const job=later?comparison:data[source],plan=source==="sample"?data.samplePlan:data.reviewedPlan!;
  const state=job?.state??"",out=job?.result,shared=job?job.compute==="shared":!data.local;
  const working=!!job&&!["finished","failed"].includes(state);
  const n=plans.reduce((s,k)=>s+plan.splits[k].rows,0);
  const sample=source==="sample";
  const needsGPU=!data.local&&data.model!==data.sharedModel&&!job;
  return <div className="training">
    <Heading title={out?"Training complete":job?phase[state]:needsGPU?"Your training plan":"Train a small Qwen model"}>
      {out?"Qwen chose a support topic for each of ten messages it hadn’t seen during training.":"Teach Qwen to sort support conversations into five topics, from billing to delivery."}
    </Heading>
    {retry}
    {available&&<div className="source-pick" role="group" aria-label="Training examples">
      <button disabled={posting} aria-pressed={!sample} onClick={()=>pick("reviewed")}>My selection · {data.kept}</button>
      <button disabled={posting} aria-pressed={sample} onClick={()=>pick("sample")}>Studio sample</button>
    </div>}
    {comparison?.result&&data.sample?.result&&<div className="training-picks" role="group" aria-label="Compare training runs">
      <button onClick={()=>showRun("initial")} aria-pressed={!later}><span>First run · 15 updates</span><strong>{data.sample.result.correct} of 10</strong></button>
      <button onClick={()=>showRun("followup")} aria-pressed={later}><span>Follow-up · 160 updates</span><strong>{comparison.result.correct} of 10</strong></button>
    </div>}
    <section className="easy-plan model-run" aria-label="Halo training">
      <div className="easy-art"><ChipArt working={working}/></div>
      <div className="easy-body">
        <div className="run-label"><HaloChoice profile={data.profile} local={data.local} value={data.model} locked={posting||working} change={selectModel}/> White Circle Halo</div>
        {!saved&&<small>Your browser can keep this choice only while this page stays open.</small>}
        <h2 aria-live="polite">{out?<><b data-low={out.correct<=2}>{out.correct} of {out.n}</b> predictions matched</>:sample?"Studio sample":"My selection"}</h2>
        <p>{out?(later?"Exploratory rerun on the same ten messages. ":sample?"Studio sample. ":"Your selection. ")+(out.correct<=2?"Always choosing a single topic would match two examples here. The model needs more work before use.":"This small test checks the workflow. It can’t establish an improvement on real tickets."):(sample?"This run uses "+n+" synthetic examples. Your saved choices stay separate.":"Only the "+n+" examples you kept will be used. Training runs on your local GPU.")}</p>
        {!out&&<Split plan={plan}/>}
        {needsGPU?<div className="halo-launch">
          <small role="status">{targetName(data.model)} needs a local Halo GPU. The shared sample runs on Qwen3-0.6B.</small>
          {data.profile.halo.some(m=>m.id===data.sharedModel)&&<button className="key" onClick={()=>selectModel(data.sharedModel)}>Switch to Qwen3-0.6B</button>}
        </div>:!job?<div className="halo-launch">
          <button className="key primary" disabled={posting||!!error} onClick={()=>void start(source)}>{posting?<Working>Starting</Working>:<><Play/>{shared?"Request GPU training":"Train Qwen"}</>}</button>
          <small>{shared?"One shared GPU run. The team reviews the request before training starts.":"Studio will run Halo here with the recommended settings."}</small>
        </div>:out?<div className="halo-launch"><a className="key primary" href="#predictions" onClick={e=>{e.preventDefault();document.getElementById("predictions")?.scrollIntoView({block:"start"});}}>See predictions <ArrowRight/></a><small className="reloaded"><Check/> Adapter reloaded</small></div>:state==="failed"?<Notice>{job.note||"The run stopped. Your examples are safe. Check the run details before trying again."}</Notice>:<>
          <ol className="run-track">{stageNames.map((s,i)=><li key={s} data-done={stageIndex(state)>i} aria-current={stageIndex(state)===i?"step":undefined}>{stageIndex(state)>i?<Check/>:<i/>}{s}</li>)}</ol>
          <small role="status">{state==="queued"?"Waiting for a shared GPU. You can leave this page and come back.":state==="requested"?"Your request is saved. Training starts after the team checks the run.":"Studio will update this page automatically. You can come back any time."}</small>
        </>}
      </div>
    </section>
    {comparison?.result&&data.sample?.result?<div className="run-context">
      <p>We cut the batch from 16 examples to 4 and increased training from 3 passes to 8. We’d seen the first result, so this comparison needs a fresh test before we can claim an improvement.</p>
      <span>Both runs used the same data and seed. On the ten messages used to select a checkpoint, the first run matched {data.sample.result.validation} and the second matched {comparison.result.validation}.</span>
    </div>:comparison&&<p className="follow-state">{comparison.state==="failed"?"The follow-up stopped before verification.":"A separate follow-up is pending. This first result will stay available."}</p>}
    {out&&<div id="predictions"><Inspection key={job?.id} result={out}/></div>}
    <div className="train-notes">
      <Recipe plan={plan} job={job} model={data.model}/>
      {sample&&<details className="easy-more"><summary>Why start with topics?</summary>
        <p>In the pilot, a second model agreed with the writer on the topic of all 100 messages. They agreed on cancellation risk just 64 times. The run teaches Qwen the topic only. Agreement gives us a consistency check, and human corrections remain separate.</p>
      </details>}
      {data.local&&!available&&data.reason&&<p className="selection-status">{data.reason}</p>}
      {children}
    </div>
    <div className="case-jump"><a className="qq-link" href="?study=halo">The Halo competition study <ArrowRight/></a></div>
  </div>
}
