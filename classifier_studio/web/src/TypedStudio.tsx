import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Check, ChevronDown, Download, ExternalLink, LockKeyhole, RefreshCw, X } from "lucide-react";
import { Heading, StepSection, Notice, Working } from "./components/Controls";
import { StepArt, LabelArt } from "./components/StepArt";
import { TopShell, type StepId } from "./components/TopShell";
import "./typed.css";

const url = "http://127.0.0.1:8787/api/v1/typed";
const title = (s:string) => s.replaceAll("_"," ").replace(/^./, c => c.toUpperCase());
const percent = (n:number) => (100*n).toFixed(1)+"%";
const options = ["account","billing","delivery","refund","technical"];
const steps = ["task","shape","generate","review","export"];

type Question = {instructions:string;type:string;criteria?: Record<string,string> | string[]};
type Decisions=Record<string,{probabilities:Record<string,number>}>;
type Example={split:"studio-train"; state:Row["state"]; prompted:Decisions; ensemble:Decisions};
const decisionName=(q:string)=>({action:"Next action", category:"Topic", churn_risk:"Risk of leaving", needs_human:"Needs a person", urgency:"Urgency"} as Record<string,string>)[q]||title(q);
function answer(q:string,v:Decisions[string]){
  const [k,p]=Object.entries(v.probabilities).sort((a,b)=>b[1]-a[1])[0];
  const scales:Record<string,string[]>={urgency:["No deadline","Routine","This week","Today"],churn_risk:["None","Mild","High","Imminent"]};
  return [scales[q]?.[Number(k)]??({true:"Yes",false:"No"} as Record<string,string>)[k]??title(k),percent(p)]
}
export function ExampleDetail({sample}:{sample:Example}){
  return <details className="td-method td-example">
    <summary>See a training example before and after fitting</summary>
    <p>Studio trained on this conversation. It is separate from the 100 test cases.</p>
    <blockquote>{sample.state.thread.map((turn,i)=><p key={i}><b>{title(turn.role)}</b> · {turn.text}</p>)}</blockquote>
    <div className="td-comparison"><table><thead>
      <tr><th scope="col">Decision</th><th scope="col">Plain Qwen</th><th scope="col">Studio</th></tr>
    </thead><tbody>
    {Object.keys(sample.prompted).map(q=><tr key={q}>
      <th scope="row">{decisionName(q)}</th>
      {[sample.prompted,sample.ensemble].map((a,i)=>{
        const [label,confidence]=answer(q,a[q]);
        return <td key={i}>{label}<small>{confidence}</small></td>
      })}
    </tr>)}
    </tbody></table><small>Percentages show the probability each model gave its top answer. Studio averages the probabilities from three fits.</small></div>
  </details>
}
type Row = {id:string;writer:string;review:string;intended:string;state:{thread:{text:string;role:string}[]};label:Decisions};
type Wave = {mode:string;state:string;failure?:number;judged:number|null;accepted:number|null;rejected:number|null;groups:{writer:string;count:number;returned:number|null}[]};
type Contrast = { delta:number; ci95:[number,number]; outcome:"win"|"null"|"regression" };
type Result = {
  accuracy:Record<string,number>; primary:Contrast; secondary_matched_official:Contrast; n:number;
  seeds:number[]; metrics:Record<string,{by_question:Record<string,{strict_accuracy:number}>}>;
};
const points=(value:number)=>(value>0?"+":"")+(value*100).toFixed(1);
export function ResultsDetail({score}:{score:Result}){
  const [comparison, setComparison]=useState<"prompted"|"official">("prompted");
  const contrast=comparison==="prompted"?score.primary:score.secondary_matched_official;
  const name=comparison==="prompted"?"Plain Qwen":"Reference";
  const average=(arm:string,q:string)=>score.seeds.reduce((n,seed)=>
    n+score.metrics[arm+"-"+seed].by_question[q].strict_accuracy,0)/score.seeds.length;
  return <StepSection title="Which decisions changed?" className="td-results" action={
    <div role="group" aria-label="Compare Studio against">
      {(["prompted","official"] as const).map(v=><button key={v} className="quiet" aria-pressed={comparison===v}
        onClick={()=>setComparison(v)}>{v==="prompted"?"Plain Qwen":"Reference"}</button>)}
    </div>}>
    <div className="td-comparison" aria-live="polite">
      <p><b>Studio vs {name} · {points(contrast.delta)} points</b> · 95% interval from {points(contrast.ci95[0])} to {points(contrast.ci95[1])} points.</p>
      <table>
        <thead><tr><th scope="col">Decision</th><th scope="col">{name}</th><th scope="col">Studio</th><th scope="col">Change</th></tr></thead>
        <tbody>{Object.keys(score.metrics.prompted.by_question).map(q=>{
          const ref=comparison==="prompted"?score.metrics.prompted.by_question[q].strict_accuracy:average("official",q);
          const trained=average("app",q);
          return <tr key={q}><th scope="row">{decisionName(q.split("/")[1])}</th>
            <td>{percent(ref)}</td><td>{percent(trained)}</td><td><span data-sign={Math.sign(trained-ref)}>{points(trained-ref)} pt</span></td></tr>
        })}</tbody>
      </table>
      <small>Each row covers 100 support cases. The interval above uses all five decisions together. Only the comparison with plain Qwen determines the outcome.</small>
    </div>
  </StepSection>
}
type Snapshot = {split:{revision:string;train_cases:number};model:string;questions:{customer_service:Record<string,Question>};
  waves:Wave[];generation_enabled:boolean;running:boolean;rows:Row[];admission:null|{n:number};judge:string;
  product?:{training:boolean;result:Result|null;pack:boolean;locked:boolean;topic?:boolean;example:Example|null};samples?:Row[]};
const selected = (value: string): StepId => (Math.max(0,steps.indexOf(value))+1) as StepId;
async function request(suffix="",init?:RequestInit) {
  const r=await fetch(url+suffix,{...init,signal:AbortSignal.timeout(10000)});
  const data=await r.json();
  if (!r.ok) throw new Error(data.error?.message || "Studio could not complete that request.");
  return data;
}
function DownloadLink({name,children}:{name:string;children:string}) {
  return <a className="info-line" href={url+"/download/"+name} download><Download/><span>{children}</span><ArrowRight/></a>
}
function Writers({wave}:{wave:Wave}) {
  const models=Array.from(new Set(wave.groups.map(x=>x.writer)));
  return <article className="td-wave">
    <div className="between"><h3>{wave.mode==="smoke"?"Free smoke test":"Training candidates"}</h3>
    <span className="td-state" data-ok={wave.state==="done"}>{({ready:"Ready",done:"Complete",started:"Started",stopped:"Stopped",attention:"Check batch"} as Record<string,string>)[wave.state]}</span></div>
    {models.map(name=>{
      const batches=wave.groups.filter(x=>x.writer===name);
      const returned=batches.filter(x=>x.returned!=null).reduce((s,x)=>s+Number(x.returned),0);
      return <p key={name} className="between"><span>{name}</span><strong>{returned ? returned+" chats" : wave.failure && name.startsWith("meta/")?"HTTP "+wave.failure:"—"}</strong></p>
    })}
    {wave.judged!=null && <small>{wave.judged} judged · {wave.accepted} matched the topic · {wave.rejected} excluded</small>}
    {wave.failure===429 && <small>Muse hit its rate limit. Four DeepSeek replies hit the length limit. With thinking off, one reply had the wrong format and two produced all 20 chats.</small>}
  </article>
}
function CaseFile({row}:{row:Row}) {
  return <article className="td-case">
    <div className="between"><strong>{title(row.intended)}</strong><small>{row.writer.split("/").pop()}</small></div>
    {row.state.thread.map((t,i)=><p key={i}><b>{t.role==="agent"?"Agent":"Customer"}</b> {t.text}</p>)}
    <details open><summary>Jev’s five decisions <ChevronDown/></summary>
    {Object.entries(row.label).map(([question,a])=>{
      const [option,confidence]=answer(question,a);
      return <div key={question} className="td-prob"><span>{decisionName(question)}</span><strong>{option}</strong><span>{confidence}</span></div>
    })}</details>
  </article>
}
export function TypedStudio(){
  const [data,setData]=useState<Snapshot|null>(null);
  const [step,setStep]=useState<StepId>(()=>selected(location.hash.slice(1)));
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const [index,setIndex]=useState(0);
  const [question,setQuestion]=useState("category");
  const refresh=useCallback(async()=>{
    try { setData(await request());setError(""); }
    catch(e){setError(e instanceof TypeError ? "Start the local Studio API on port 8787 to load your run." : (e as Error).message);}
  },[]);
  useEffect(()=>{void refresh();},[refresh]);
  useEffect(()=>{
    const change=()=>{setStep(selected(location.hash.slice(1)));window.scrollTo(0,0)};
    window.addEventListener("hashchange",change);
    return ()=>window.removeEventListener("hashchange",change)
  },[]);
  useEffect(()=>{
    if (!data?.running && (step!==5 || !data || data.product?.result)) return;
    const id=setInterval(()=>void refresh(),data?.running?5000:30000);
    return ()=>clearInterval(id)
  },[data?.running,step,!!data,!!data?.product?.result,refresh]);
  const go=(n:number)=>{location.hash=steps[n-1]};
  const saveReview=async(body:unknown)=>{
    setBusy(true);
    try {await request("/review",{method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});await refresh();return true;}
    catch(e){setError((e as Error).message);return false;}
    finally {setBusy(false);}
  };
  const readOnly=!data?.rows.length;
  const rows=readOnly ? data?.samples??[] : data.rows;
  const current=rows[index]??rows[0];
  const kept=rows.filter(r=>r.review==="keep").length;
  const ready=options.every(k=>rows.some(r=>r.intended===k&&r.review==="keep"));
  const review=async(decision:string)=>{
    if (!current||busy||readOnly)return;
    if (await saveReview({id:current.id,decision})){
      const next=rows.findIndex((r,i)=>i>index&&r.review==="pending");
      setIndex(next>=0?next:Math.min(index+1,rows.length-1));
    }
  };
  useEffect(()=>{
    if (step!==4||readOnly)return;
    const key=(e:KeyboardEvent)=>{
      if(e.metaKey||e.ctrlKey||e.altKey||e.repeat||e.target instanceof HTMLInputElement)return;
      if(e.key.toLowerCase()==="k")void review("keep");
      if(e.key.toLowerCase()==="x")void review("exclude");
    };
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key)
  });
  const schema=data?.questions.customer_service;
  const spec=schema?.[question];
  const product=data?.product;
  const score=product?.result;
  return <>
    <TopShell activeStep={step} onSelectStep={go} activeTask={null} tasks={[]} onSwitchTask={()=>{}} mode="live"
      apiBaseUrl={url} onChangeConnection={()=>{}} typed busy={busy}/>
    <main className="td">
    <a className="qq-link" href="?study=quality#task">Review the new conversations <ArrowRight/></a>
    {error&&<div className="td-error"><Notice>{error}</Notice><button className="key" onClick={()=>void refresh()}>Retry</button></div>}
    {!data&&!error&&<Working>Reading the local run</Working>}
    {data&&<div className="screen" key={step}>
      {step===1&&<>
        <Heading title="Route a support request">Can a small Qwen model learn from conversations written in Studio?</Heading>
        <div className="step-grid">
          <StepSection title="The comparison">
          {[
            ["Plain Qwen","Answer five questions with no training."],
            ["Trained on Studio","Learn from reviewed, AI-written conversations."],
            ["Trained on reference data","Use the same number of official training cases."]
          ].map(([t,b],i)=><div className="label-row" key={t}><LabelArt index={i}/><div className="label-body"><strong>{t}</strong><small>{b}</small></div></div>)}
          </StepSection>
          <StepSection title="Held-out test" className="summary-panel">
            <div className="task-overview"><StepArt kind="shape"/><h3>100 conversations</h3><small>Five decisions each · 500 answers</small></div>
            <a className="info-line" href={"https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/"+data.split.revision} target="_blank" rel="noreferrer"><ExternalLink/><span>LocalLLaMA / typed-decisions<small>Customer service · synthetic labels</small></span></a>
          </StepSection>
        </div>
      </>}
      {step===2&&schema&&spec&&<>
        <Heading title="What should Qwen decide?">Choose a question to see its answer choices. Writers receive no test examples.</Heading>
        <div className="step-grid">
          <StepSection title="Five questions">{Object.entries(schema).map(([k,v],i)=><button key={k} className="label-row mix td-choice" aria-pressed={question===k} onClick={()=>setQuestion(k)}>
            <LabelArt index={i}/><div className="label-body"><strong>{decisionName(k)}</strong><small>{v.instructions}</small></div><ArrowRight/></button>)}</StepSection>
          <StepSection title={decisionName(question)} className="summary-panel">
            {Object.entries(spec.criteria??{}).map(([k,v])=><div className="td-criterion" key={k}><strong>{title(k)}</strong><p>{v}</p></div>)}
          </StepSection>
        </div>
      </>}
      {step===3&&<>
        <Heading title="How the chats were written">This run is complete. The writers received fictional scenarios and never saw the test set.</Heading>
        <div className="step-grid">
        <StepSection title="Writer batches" action={<button className="quiet" disabled={busy} onClick={()=>void refresh()}><RefreshCw/> Refresh</button>}>
          {data.waves.map(w=><Writers key={w.mode} wave={w}/>)}
        </StepSection>
        <StepSection title="Independent checks" className="summary-panel">
          <div className="task-overview"><StepArt kind="generate"/><h3>Blind review by Jev</h3><small>The judge checks each topic without seeing the writer’s label. Ten follow-ups were corrected and judged again.</small></div>
          <div className="info-line"><LockKeyhole/><span>Smoke cases stay out of training.<small>{data.judge} · local capture</small></span></div>
        </StepSection>
        </div>
      </>}
      {step===4&&<>
        <Heading title={readOnly?"Inspect the smoke test":"Review the conversations"}>{readOnly?"These examples check the pipeline. They cannot be kept for training.":"The AI review kept these cases. Make your own selection for the Halo package."}</Heading>
        {current?<div className="step-grid">
          <StepSection title={"Conversation "+(index+1)+" of "+rows.length+" · "+(current.review==="exclude"?"Excluded":"Kept")} action={<div className="inline">
            <button className="quiet" disabled={busy||index<=0} aria-label="Previous conversation" onClick={()=>setIndex(i=>i-1)}><ArrowLeft/></button>
            <button className="quiet" disabled={busy||index>=rows.length-1} aria-label="Next conversation" onClick={()=>setIndex(i=>i+1)}><ArrowRight/></button></div>}>
            <CaseFile row={current}/>
            {!readOnly&&<div className="td-decide">
              <button className="key" disabled={busy} aria-pressed={current.review==="exclude"} onClick={()=>void review("exclude")}><X/> Exclude <kbd>X</kbd></button>
              <button className="key primary" disabled={busy} aria-pressed={current.review==="keep"} onClick={()=>void review("keep")}><Check/> Keep <kbd>K</kbd></button>
            </div>}
          </StepSection>
          <StepSection title={readOnly?"Smoke only":"Your selection"} className="summary-panel">
            <div className="task-overview"><StepArt kind="review"/><h3>{readOnly?"Trial examples":kept+" kept"}</h3>
            {!readOnly&&<><progress max={rows.length} value={kept}/><small>{kept} of {rows.length} selected for export</small></>}
            <small>{data.admission?"Your choices change your Halo download. The benchmark stays frozen.":readOnly?"Training candidates appear here after generation.":"Every kept case must pass the training checks."}</small></div>
            {!readOnly&&<DownloadLink name="review">Download review decisions</DownloadLink>}
          </StepSection>
        </div>:<p>There are no candidate conversations yet.</p>}
      </>}
      {step===5&&<>
        <Heading title="Export for Qwen3-0.6B">Five decisions per support case. Both trained models use the same frozen Qwen with thinking off.</Heading>
        <div className="step-grid">
        <StepSection title="Accuracy across 500 decisions">
        {[["prompted","Plain Qwen"],["app","Studio examples"],["official","Reference examples"]].map(([k,label],i)=>{
          const value=score?.accuracy[k];
          return <div key={k} className="label-row"><LabelArt index={i}/><div className="label-body">
            <div className="between"><strong>{label}</strong><span>{value==null?"Not scored":percent(value)}</span></div>
            {value!=null&&<div className="td-track"><i style={{width:percent(value)}}/></div>}
          </div></div>
        })}
        <div className="td-note">{score ? <><strong>{{win:"Studio improved accuracy",null:"No clear difference",regression:"Studio reduced accuracy"}[score.primary.outcome]} · {points(score.primary.delta)} points</strong><p>Compared with plain Qwen on 100 unseen cases. Each trained model used {score.n} examples. Scores average three training seeds.</p></>:<p>{product?.training?"Training complete. Waiting for the sealed evaluation.":"Scores appear after training and evaluation. No test answers are shown here."}</p>}</div>
        </StepSection>
        <StepSection title="Local downloads" className="summary-panel">
          <div className="task-overview"><StepArt kind="export"/><h3>{product?.training?"Checkpoint ready":"Training recipe"}</h3>
            <small>{product?.pack?"The study uses five classifiers. The topic LoRA is a separate training example.":"The recipe includes code and Studio examples. Weights are a separate download."}</small></div>
          {product?.pack&&(ready?<DownloadLink name="halo">Download Halo package</DownloadLink>:<button className="info-line" onClick={()=>go(4)}>Keep a chat for each topic to download</button>)}
          {product?.training&&<DownloadLink name="checkpoint">Trained Qwen heads</DownloadLink>}
          {product?.topic&&<DownloadLink name="topic">Topic LoRA and example</DownloadLink>}
          <DownloadLink name="recipe">Study recipe and training data</DownloadLink>
          {score&&<DownloadLink name="report">Results and receipts</DownloadLink>}
        </StepSection>
        </div>
        {score&&<ResultsDetail score={score}/>}
        {product?.example&&<ExampleDetail sample={product.example}/>}
        <details className="td-method">
          <summary>What is in each download?</summary>
          <p><b>Study</b> · All 20 conversations from 10 scenarios, plus code for training five decision heads. Related conversations stay together during validation. Review changes leave this comparison intact.</p>
          <p><b>Halo</b> · {kept} selected conversations for a separate Qwen LoRA training example. {kept===20?"The default split has 18 training rows and two validation rows from one technical support case.":"The split is rebuilt after an edit."} Use this small validation set to test the workflow. The White Circle policy is a template.</p>
          {product?.topic&&<p><b>Topic LoRA</b> · A separate adapter trained directly with PEFT on the original export. Review changes only affect the next Halo package. This adapter is outside the 500-decision study.</p>}
        </details>
      </>}
      <div className="actions">
        {step===1 ? <a className="quiet" href="./"><ArrowLeft/> All tasks</a>:<button className="quiet" disabled={busy} onClick={()=>go(step-1)}><ArrowLeft/> Back</button>}
        {step<5?<button className="key primary" disabled={busy} onClick={()=>go(step+1)}>{["See questions","See generation","Inspect rows","View export"][step-1]}<ArrowRight/></button>:<a href="./" className="key">Return to tasks</a>}
      </div>
    </div>}
    </main>
  </>
}
