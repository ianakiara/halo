import { lazy, Suspense, useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, ArrowUpRight, Check, Download, Pencil, GitFork, Plus, RefreshCw, RotateCcw, X } from "lucide-react";
import { TopShell, type StepId } from "./components/TopShell";
import { Heading, StepSection, Working, Notice, Drawer } from "./components/Controls";
import { StepArt } from "./components/StepArt";
import "./quality.css";
import "./simple.css";
import { Training } from "./Training";
import { LiveCycle, planAgain } from "./LiveCycle";

import type {Project} from "./inbox/data";
const Tagger=lazy(()=>import("./StudioInbox"));
const api = "http://127.0.0.1:8787/api/v1/quality";
const steps = ["task","shape","generate","review","train"];
const fieldNames:Record<string,string>={urgency:"Urgency",churn_risk:"Risk of leaving",category:"Topic",action:"Next action",needs_human:"Needs a person",tier:"Plan",turns:"Turns",words:"Words",tickets:"Recent tickets",seats:"Seats"};
const fields=["category","action","needs_human","urgency","churn_risk"];
const choices: Record<string,string[]>={urgency:["No deadline","Routine","This week","Today"],churn_risk:["No concern","Mild frustration","Clear complaint","May leave soon"]};
const printName=(s:string)=>s.replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
const name=(k:string)=>k.split(" × ").map(f=>fieldNames[f]||printName(f)).join(" × ");
const label=(k:string,x:string):string=>k.includes(" × ")?k.split(" × ").map((f,i)=>label(f,x.split(" · ")[i])).join(" · "):
    choices[k]?.[Number(x)]??({false:"No",true:"Yes",escalate_to_human:"Hand off to a person",request_information:"Ask for details",execute_refund:"Issue refund",tie:"Tied scores"} as Record<string,string>)[x]??printName(x);
const pct=(x:number)=>Number.isFinite(x)?(Math.floor(x*10000+1e-8)/100).toFixed(2).replace(/\.?0+$/,"")+"%":"—";
type Answers=Record<string,string>;
type Spec={instructions:string;criteria:Record<string,string>|string[]};
type Case={id:string;labels:Answers;peer:Answers|null;conflicts:string[];state:{account:{tier:string;seats:number;prior_tickets_90d:number;tenure_months:number};thread:{text:string;role:string}[]}};
type Weakness={field:string;expected:string;predicted:string;misses:number};
type Gap={field:string;value:string;actual:number;target:number;change?:number;weakness?:Weakness};
type Pair={id:string;live?:{job:string;focus:string;round:number;writer:string;writerSlot?:number;judges?:string[];reader?:string;secondReader?:string};title:string;topic:string;kind:"agree"|"conflict"|"single";change:{status:"keep"|"pending"|"exclude";answers?:Record<string,Answers>};rows:Case[];differences:number;replacement:string|null;replaces:string|null;reason?:Gap};
type Profile={n:number;summary:Record<string,number>;hist:Record<string,Record<string,number>>};
type Experiment={arms:Record<string,{accuracy:number;byField:Record<string,number>;n:number}>;primary:{delta:number;ci95:number[];result:string};n:number};
type Snapshot={weakness:Weakness|null;weakCount:number;revision:string;digest:string;schema:Record<string,Spec>;active:Profile;pilot:Profile;kept:Profile;remaining:Record<string,number>;suggested:Gap|null;gaps:Gap[];profile:{previous:Profile;reference:Profile;devCount:number};pairs:Pair[];audit:{n:number;complete:number;fields:Record<string,{exact:number;higher:number;lower:number;large:number}>};generated:string[];split:{train:number;validation:number};development:Experiment|null};
const kinds={agree:"Both agree",conflict:"Disagreement",single:"One opinion"};
const status={keep:"Kept",exclude:"Excluded",pending:"Pending"};

const metric=(p:Profile,key:string)=>!p.n?"—":key.startsWith("median")?String(p.summary[key]):pct(p.summary[key]/p.n);
const jump=(id:string)=>{location.hash=id};
const share=(p:Profile,k:string,v:string)=>p.n?(p.hist[k]?.[v]??0)/p.n:0;
function Bars({rows}:{rows:[string,number][]}) {
  return <div className="qq-bars">{rows.map(([text,n])=><div key={text}><span>{text}</span><span className="qq-rail"><i style={{width:pct(n)}}/></span><strong>{pct(n)}</strong></div>)}</div>
}
function Audit({d}:{d:Snapshot}){
  const a=d.audit;
  return <StepSection title="Blind review" action={<span className="qq-small">{a.n} of {d.pairs.length*2} chats</span>}>
    <div className="qq-pad"><p>These chats have at least two readings. How often did they match?</p>
    <Bars rows={fields.map(k=>[name(k),a.fields[k].exact/a.n])}/>
    <p className="qq-small">The readings matched on all five decisions in {a.complete} of {a.n} chats. {a.fields.churn_risk.higher} first ratings were higher on risk of leaving. Agreement alone can’t establish accuracy.</p></div>
  </StepSection>
}

function Start({d}:{d:Snapshot}){
  return <>
    <Heading title="Customer service">Teach a model what to do when a customer asks for help.</Heading>
    <section className="easy-plan">
      <div className="easy-art"><StepArt kind="review"/></div>
      <div className="easy-body">
        <h2>From messages to decisions</h2>
        <p>Check the suggested answers, keep useful examples and see how Halo trains Qwen to sort messages by topic.</p>
        <div className="easy-line">
          <button className="key primary" onClick={()=>jump("shape")}>See an example <ArrowRight/></button>
          <button className="quiet" onClick={()=>jump("review")}>{d.kept.n?"Resume review":"Use existing examples"}</button>
        </div>
      </div>
    </section>
    <details className="easy-more"><summary>What the model learns</summary>
      <p>You can review five answers for each conversation, covering the topic, the next action, whether a person needs to step in, the deadline and the risk of losing the customer.</p>
      <p>The guided run teaches Qwen one decision, the support topic. Choose the model size on the Train step.</p>
      <Audit d={d}/>
      <a className="qq-link" href="?study=typed#export">Original research and scores <ArrowUpRight/></a>
    </details>
  </>
}
function Preview({d}:{d:Snapshot}){
  const sample=d.pairs.find(p=>p.title==="Returned boots")??d.pairs[0];
  const turns=sample.rows[0].state.thread;
  return <>
    <Heading title="One chat, two replies">The same question can lead to different next steps. Studio builds examples in pairs so the model can learn the difference.</Heading>
    <section className="easy-preview">
      <div className="easy-history">{turns.slice(0,-1).map((t,i)=><p key={i}><b>{t.role==="agent"?"Support":"Customer"}</b><span>{t.text}</span></p>)}</div>
      <div className="easy-fork"><GitFork/> Two ways the customer might reply</div>
      <div className="easy-sides">{sample.rows.map((r,i)=><article key={r.id}>
        <div><b className="easy-letter">{i?"B":"A"}</b><p>{r.state.thread.at(-1)?.text}</p></div>
        <strong><ArrowRight/> {label("action",r.labels.action)}</strong>
      </article>)}</div>
    </section>
    <div className="actions"><button className="quiet" onClick={()=>jump("task")}><ArrowLeft/> Back</button><button className="key primary" onClick={()=>jump("generate")}>Set up examples <ArrowRight/></button></div>
    <details className="easy-more"><summary>Compare the data mix</summary><Coverage d={d}/></details>
  </>
}

function Coverage({d}:{d:Snapshot}){
  const [k,set]=useState("turns");
  const [selection,select]=useState("active");
  const ref=d.profile.reference;
  const v1=d.profile.previous;
  const current=selection==="pilot"?d.pilot:selection==="kept"?d.kept:d.active;
  const labels=Array.from(new Set([ref,v1,current].flatMap(p=>Object.keys(p.hist[k]??{})))).sort((a,b)=>a.localeCompare(b,"en",{numeric:true}));
  const multi=k==="urgency × churn_risk";
  const table=[["medianWords","Median words"],["medianTurns","Median turns"],["single","One seat"],["long","3+ turns"],["customerFirst","Customer first"],["medianTickets","Median tickets"]];
  return <>
    <Heading title="How close is the mix?">Compare the original 20 chats with your batch and the 240 training cases used to set targets.</Heading>
    <div className="qq-grid">
      <StepSection title="Decision coverage" action={<select aria-label="Distribution" value={k} onChange={e=>set(e.target.value)}>
        {["turns","words",...fields,"urgency × churn_risk","tier × seats","action × needs_human","category × action","category × turns"].map(x=><option key={x} value={x}>{name(x)}</option>)}</select>}>
        <div className="qq-pad">
        {multi?<><div className="qq-heat">{["",...choices.churn_risk].map(x=><b key={x}>{x}</b>)}
        {choices.urgency.flatMap((u,i)=>[<b key={u}>{u}</b>,...choices.churn_risk.map((c,j)=>{
          const value=i+" · "+j,actual=share(current,k,value),target=share(ref,k,value);
          const under=target>actual;
          return <span key={u+c} title={u+" / "+c} style={{backgroundColor:"rgba("+(under?"215,96,23":"28,132,110")+","+Math.min(.34,.025+Math.abs(actual-target)*2)+")"}}>
            <b>{current.n?pct(actual):"—"}</b><small>{pct(target)}</small></span>
        })])}</div><p className="qq-small">Urgency runs down the left. Risk runs across the top. Each cell shows your share above the target. Orange marks gaps.</p></>:
        <div className="qq-hist">{labels.map(v=><div key={v}>
          <div className="between"><b>{label(k,v)}</b><span>{current.n?pct(share(current,k,v)):"—"} <small>of {pct(share(ref,k,v))} target</small></span></div>
          <div className="qq-track"><span style={{width:pct(share(current,k,v))}}/><i style={{left:pct(share(ref,k,v))}}/></div>
        </div>)}</div>}
        <p className="qq-small">Counts use the leading label for each decision. Ties stay separate. The reference excludes the {d.profile.devCount} development conversations.</p>
        </div>
      </StepSection>
      <StepSection title="Conversation profile" action={<select aria-label="Compare cohort" value={selection} onChange={e=>select(e.target.value)}>
          <option value="active">Draft · {d.active.n}</option><option value="pilot">Pilot · {d.pilot.n}</option><option value="kept">Kept · {d.kept.n}</option></select>}>
        <div className="qq-pad"><table className="qq-table"><thead><tr><th>Measure</th><th>First</th><th>Yours</th><th>Target</th></tr></thead>
          <tbody>{table.map(([v,t])=><tr key={v}><th>{t}</th>{[v1,current,ref].map((p,i)=><td key={i}>{metric(p,v)}</td>)}</tr>)}</tbody>
        </table><p className="qq-small">The draft includes pending and kept pairs. Exclusions and your label edits update the comparison.</p>
        <button className="qq-link" onClick={()=>set(multi?"turns":"urgency × churn_risk")}>{multi?"See conversation lengths":"See urgency against risk"} <ArrowRight/></button></div>
      </StepSection>
    </div>
  </>
}
function OfflineGenerate({d,busy,submit,inspect}:{d:Snapshot;busy:boolean;submit:(focus:string,count:number)=>void;inspect:(g:string)=>void}){
  const [focus,focusOn]=useState("auto"),[count,amount]=useState(1);
  const total=Object.values(d.remaining).reduce((n,k)=>n+k,0);
  const n=focus==="auto"?total:focus==="weak"?d.weakCount:d.remaining[focus]??0;
  const plan=d.suggested;
  return <>
    <Heading title="Offline practice">Create new pairs from unused support scenarios. These drafts are separate from the fixed 100-chat pilot.</Heading>
    <div className="qq-grid">
      <StepSection title="Underrepresented cases" action={<span className="qq-small">{d.active.n} draft chats</span>}>
        <div className="qq-pad">
        {d.gaps.slice(0,5).map(g=><div className="qq-gap" key={g.field+g.value}>
          <div><small>{name(g.field)}</small><b>{label(g.field,g.value)}</b></div>
          <div><b>{pct(g.actual)} <ArrowRight/> {pct(g.target)}</b><small>Draft to target</small></div>
        </div>)}
        {!d.gaps.length&&<p>Choose a topic to start a fresh group.</p>}
        <p className="qq-small">Studio compares the mix of topics, decisions, accounts and chat lengths. It ranks each unused pair by its effect on the whole mix.</p>
        </div>
      </StepSection>
      <StepSection title="New batch" action={<span className="qq-small">{total} scenarios left</span>}>
        <div className="qq-pad">
        <div className="qq-art"><StepArt kind="generate"/><p>{focus==="weak"&&d.weakness?<>Target this confusion<br/><b>{label(d.weakness.field,d.weakness.expected)}</b> vs. {label(d.weakness.field,d.weakness.predicted)}</>:plan&&focus==="auto"?<>Next priority<br/><strong>{name(plan.field)}</strong><br/>{label(plan.field,plan.value)}</>:n?<>Focus on <b>{printName(focus)}</b></>:"All available families used"}</p></div>
        <label className="qq-input">Focus<select value={focus} onChange={e=>{focusOn(e.target.value);amount(1)}}>
          <option value="auto">Balance the mix</option>
          {!!d.weakCount&&<option value="weak">Qwen mistakes · {d.weakCount} left</option>}
          {Object.keys(d.schema.category.criteria).map(x=><option key={x} value={x} disabled={!d.remaining[x]}>{printName(x)} · {d.remaining[x]??0} left</option>)}
        </select></label>
        <label className="qq-input">Pairs<select value={Math.min(count,n)} disabled={!n} onChange={e=>amount(+e.target.value)}>{Array.from({length:Math.min(5,n)},(_,i)=><option key={i} value={i+1}>{i+1} · {(i+1)*2} chats</option>)}</select></label>
        {d.weakness&&<div className="qq-guidance"><p>On {d.weakness.misses} development chats the 20-chat model chose <b>{label(d.weakness.field,d.weakness.predicted)}</b> instead of <b>{label(d.weakness.field,d.weakness.expected)}</b>.</p>
        {focus!=="weak"&&<button className="qq-link" onClick={()=>{focusOn("weak");amount(1)}}>Target this mistake <ArrowRight/></button>}</div>}
        <button className="key primary" disabled={!n||busy} onClick={()=>submit(focus,Math.min(n,count))}><Plus/> Generate locally</button>
        <p className="qq-small">Uses written scenarios and new account profiles. No API charges. Check both replies before keeping them.</p>
        </div>
      </StepSection>
    </div>
    {d.generated.length>0&&<div className="qq-created" role="status"><Check/> Added {d.generated.length} {d.generated.length===1?"pair":"pairs"} to this draft.
      <button className="qq-link" onClick={()=>inspect(d.generated[0])}>Read new conversations <ArrowRight/></button></div>}
  </>
}
export function startingAnswers(p:Pair) {
  const out:Record<string,Answers>={};
  for (const r of p.rows) out[r.id]=p.change.answers?.[r.id]??Object.fromEntries(fields.map(k=>[k,!p.live&&r.peer&&r.labels[k]===r.peer[k]?r.labels[k]:""]));
  return out;
}
// Proposals are visible before approval. Unresolved answers stay blank.
// Prefill only after unanimous review. A single opinion needs a human decision.
export function proposals(p:Pair) {
  const values=startingAnswers(p);
  if(p.live&&!p.change.answers)for(const r of p.rows){
    if(r.peer)for(const k of fields)if(r.peer[k]&&r.peer[k]===r.labels[k])values[r.id][k]=r.peer[k];
  }
  return values;
}

function ReviewPair({pair:p,d,save,busy,open}:{pair:Pair;d:Snapshot;open:(id:string)=>void;save:(status:string,answers?:Record<string,Answers>)=>void;busy:boolean}){
  const [answers,update]=useState(()=>proposals(p));
  const judges=p.live?.judges??[p.live?.reader,p.live?.secondReader];
  const solo=!!p.live&&judges.length===1;
  const useSuggestions=()=>{
    const next=Object.fromEntries(p.rows.map(r=>[r.id,Object.fromEntries(fields.map(k=>[k,answers[r.id][k]||r.labels[k]]))]));
    update(next);
  };
  const [editing,edit]=useState(false);
  const [guide,show]=useState("churn_risk");
  const history=p.rows[0].state.thread.slice(0,-1);
  const needsChoice=(r:Case,k:string)=>(!solo&&!r.peer)||r.conflicts.includes(k);
  const a=p.rows[0].state.account;
  const pending=p.rows.reduce((n,r)=>n+fields.filter(k=>!answers[r.id][k]).length,0);
  const same=fields.every(k=>answers[p.rows[0].id][k]===answers[p.rows[1].id][k]);
  const change=(r:Case,k:string,value:string)=>update({...answers,[r.id]:{...answers[r.id],[k]:value}});
  const retry=()=>planAgain(p.topic,p.live?.focus??p.rows.flatMap(r=>r.conflicts).map(k=>k==="needs_human"?"action":k).find(k=>["action","churn_risk","urgency"].includes(k)));
  return <div className="easy-review">
    <div className="easy-conversation">
      <div className="between"><h2>{p.title}</h2><small>{p.change.status!=="pending"?status[p.change.status]:p.live?"New":"Sample"}</small></div>
      {p.replaces&&<p className="qq-source">Replacement for “{p.replaces}”.</p>}
      {p.replacement&&<button className="qq-link" onClick={()=>open(p.replacement!)}>Open replacement <ArrowRight/></button>}
      {history.length>2&&<details className="easy-earlier"><summary>Earlier messages ({history.length-2})</summary>{history.slice(0,-2).map((t,i)=><p key={i}><b>{t.role==="agent"?"Support":"Customer"}</b> {t.text}</p>)}</details>}
      {history.slice(-2).map((t,i)=><p key={i}><b>{t.role==="agent"?"Support":"Customer"}</b> {t.text}</p>)}
      <div className="easy-replies">{p.rows.map((r,i)=><div key={r.id}><b className="easy-letter">{i?"B":"A"}</b><p>{r.state.thread.at(-1)?.text}</p></div>)}</div>
    </div>
    <section className="easy-check">
      <div className="between"><h2>{pending?"Check the answers":p.change.status==="keep"?"Your answers":"Suggested answers"}</h2><button type="button" className="quiet" onClick={()=>edit(!editing)}><Pencil/>{editing?"Done":"Edit"}</button></div>
      {solo&&<p className="qq-small">One judge suggested these answers. Check both replies and edit any mistakes.</p>}
      <table className="easy-grid"><thead><tr><th>Decision</th><th>Reply A</th><th>Reply B</th></tr></thead>
        <tbody>{fields.map(k=><tr key={k} data-changed={p.rows.every(r=>!!answers[r.id][k])&&answers[p.rows[0].id][k]!==answers[p.rows[1].id][k]}><th scope="row">{name(k)}</th>{p.rows.map((r,i)=>{
          const value=answers[r.id][k];
          return <td key={r.id} data-unset={!value}>
            {editing||needsChoice(r,k)?<select aria-label={name(k)+" for ending "+(i?"B":"A")} value={value} onFocus={()=>show(k)} onChange={e=>change(r,k,e.target.value)}>
              <option value="">{solo?label(k,r.labels[k]):"Choose…"}</option>{Object.keys(d.schema[k].criteria).map(v=><option key={v} value={v}>{label(k,v)}</option>)}
            </select>:label(k,value||(solo?r.labels[k]:value))}
          </td>
        })}</tr>)}</tbody>
      </table>
      <p className="easy-status" role="status">{pending?solo?"Confirm the remaining suggestions or edit the answers.":pending===1?"One answer needs your input.":pending+" answers need your input.":same?"The answers are identical. Edit the pair or leave it out.":"Keeping the pair approves the answers shown for both replies."}</p>
      <div className="easy-line">
        {solo&&pending>0&&<button className="key" disabled={busy} onClick={useSuggestions}>Use suggestions</button>}
        <button className="key primary" disabled={busy||!!pending||same} onClick={()=>save("keep",answers)}><Check/>{p.change.status==="keep"?"Save answers":"Keep both"}</button>
        {p.change.status!=="exclude"&&<button className="quiet" disabled={busy} onClick={()=>save("exclude")}><X/> Leave out</button>}
        {p.change.status!=="pending"&&<button disabled={busy} className="quiet" onClick={()=>save("pending")}><RotateCcw/> Reopen</button>}
      </div>
    </section>
    <details className="easy-more">
      <summary>Decision guide and other options</summary>
      <div className="easy-line">
        <button className="key" disabled={busy} onClick={retry}><RefreshCw/> Try another example</button>
        {!p.live&&!p.replacement&&p.change.status==="pending"&&!!d.remaining[p.topic]&&<button className="quiet" disabled={busy} onClick={()=>save("replace")}>Replace offline</button>}
      </div>
      <p>{printName(a.tier)} plan · {a.seats} {a.seats===1?"seat":"seats"} · {a.tenure_months} months · {a.prior_tickets_90d} recent tickets</p>
      {p.reason&&<p>Added to cover {name(p.reason.field)} · {label(p.reason.field,p.reason.value)}</p>}
      <div className="qq-guide">
        <label>Decision <select value={guide} onChange={e=>show(e.target.value)}>{fields.map(k=><option key={k} value={k}>{name(k)}</option>)}</select></label>
        {p.live&&<div className="mp-history">
          <p>Writer {p.live.writerSlot} · {p.live.writer}</p>
          {judges.map((id,i)=><p key={i}>Judge {i+1} · {id}</p>)}
        </div>}
        <strong>{d.schema[guide].instructions}</strong>
        {Object.entries(d.schema[guide].criteria).map(([v,desc])=><p key={v}><strong>{label(guide,v)}</strong> · {desc}</p>)}
        {p.rows.map((r,i)=><p key={r.id}><strong>Reply {i?"B":"A"}</strong> · {p.live?(solo?"Single judge":"All "+judges.length+" judges"):"Author"} · {label(guide,r.labels[guide])}{!p.live&&(r.peer?" · Reader "+label(guide,r.peer[guide]):" · No second opinion")}</p>)}
      </div>
    </details>
  </div>
}
type Save=(path:string,method:string,payload:object)=>Promise<Snapshot|undefined>;
function Review({d,mutate,initial,busy}:{d:Snapshot;mutate:Save;initial:string;busy:boolean}){
  const [which,choose]=useState(initial),[filter,focus]=useState(initial?"all":"pending"),[topic,setTopic]=useState("");
  const [browse,showList]=useState(false);
  const rank=(p:Pair)=>p.live?0:p.kind==="agree"?1:p.kind==="conflict"?2:3;
  const pool=d.pairs.filter(p=>!topic||topic===p.topic).sort((a,b)=>rank(a)-rank(b));
  const matches=(p:Pair,v:string)=>v==="all"||v===p.change.status||(p.change.status==="pending"&&(v===p.kind||(v==="new"&&(!!p.reason||!!p.live))));
  const list=pool.filter(p=>matches(p,filter));
  const open=(id:string)=>{showList(false);focus("all");choose(id);setTopic("");window.scrollTo(0,0)};
  const current=list.find(p=>p.id===which)??list[0];
  const [message,set]=useState("");
  const change=async(status:string,answers?:Record<string,Answers>)=>{
    if(status==="replace"){
      const fresh=await mutate("replace","POST",{id:current.id});
      if(fresh){set(current.title+" excluded. A new "+current.topic+" pair is ready to review.");open(fresh.generated[0])}
      return;
    }
    const index=list.indexOf(current);
    const queue=[...list.slice(index+1),...list.slice(0,index)];
    const next=queue.find(pair=>pair.change.status==="pending")??queue[0]??current;
    const result=await mutate("review","PATCH",{status,id:current.id,answers});
    if(!result)return;
    set(current.title+(status==="keep"?" kept.":status==="exclude"?" excluded.":" reopened."));
    choose(next.id);
    window.scrollTo(0,0);
  };
  return <>
    <Heading title="Check the replies" settings="Browse examples" onSettings={()=>showList(true)}>
      {d.kept.n?d.kept.n+" examples saved. ":"Keep good examples and skip the rest. "}<button className="qq-link easy-inline" onClick={()=>jump("train")}>See training <ArrowRight/></button>
    </Heading>
    {message&&<p className="qq-saved" role="status"><Check/> {message}</p>}
    <Drawer title="Browse examples" open={browse} onClose={()=>showList(false)}>
      <div className="easy-line"><button className="qq-link" onClick={()=>jump("generate")}><Plus/> Make more examples</button></div>
      <div className="qq-list">
        <select value={topic} aria-label="Review topic" onChange={e=>{setTopic(e.target.value);choose("")}}>
          <option value="">All topics</option>{Object.keys(d.schema.category.criteria).map(t=><option key={t} value={t}>{printName(t)}</option>)}
        </select>
        <select value={filter} aria-label="Review queue" onChange={e=>{focus(e.target.value);choose("")}}>
        {Object.entries({pending:"Pending",conflict:"Pending disagreements",single:"Pending one opinion",agree:"Pending agreement",new:"Pending generated",keep:"Kept",exclude:"Excluded",all:"All pairs"}).map(([v,l])=>
            <option key={v} value={v}>{l} · {pool.filter(p=>matches(p,v)).length}</option>)}</select>
        <div>{list.map(p=><button key={p.id} onClick={()=>{choose(p.id);set("");showList(false);window.scrollTo(0,0)}} aria-pressed={current?.id===p.id}>
          <b>{p.title}</b><small>{printName(p.topic)} · {p.change.status==="pending"?(p.live?"Live pair":kinds[p.kind]):status[p.change.status]}</small></button>)}</div>
      </div>

    </Drawer>
      {current?<ReviewPair key={current.id+current.change.status} pair={current} d={d} busy={busy} save={change} open={open}/>:
      <div className="qq-pad"><h2>No pairs in this view</h2><button onClick={()=>open(d.pairs[0].id)} className="qq-link">Show all pairs <ArrowRight/></button></div>}
  </>
}
function Results({experiment:e}:{experiment:Experiment}){
  const [field,choose]=useState("all");
  const groups:Record<string,string>={prompted:"Plain Qwen",v1:"First batch · 20",v2_20:"New batch · 20",official:"Reference · 20",v2_100:"New batch · 100",v2_100_prior:"Frequency · 100"};
  const point=(n:number)=>((n>0?"+":"")+(Math.floor(n*10000+1e-8)/100).toFixed(2));
  const outcome=e.primary.result==="win"?"Improved on development":e.primary.result==="loss"?"Lower on development":"Inconclusive";
  return <StepSection title="Exploratory results" action={<select value={field} aria-label="Development metric" onChange={x=>choose(x.target.value)}>
     <option value="all">All decisions</option>{fields.map(k=><option key={k} value={k}>{name(k)}</option>)}</select>}>
    <div className="qq-pad"><p>Same {e.n} development chats. The 100-chat run changes both sample size and content.</p>
    <Bars rows={Object.entries(groups).map(([k,title])=>[title,field==="all"?e.arms[k].accuracy:e.arms[k].byField[field]])}/>
    {field==="action"&&<p className="qq-guidance">On next actions the 100-chat model got <strong>{Math.round(e.arms.v2_100.byField.action*e.n)} of {e.n}</strong> right. Always picking the most frequent training action got {Math.round(e.arms.v2_100_prior.byField.action*e.n)}. <button className="qq-link" onClick={()=>jump("generate")}>Build harder pairs <ArrowRight/></button></p>}
    {field!=="action"&&<button className="qq-link" onClick={()=>choose("action")}>Where does the simple baseline win? <ArrowRight/></button>}
    <p><b>{outcome}</b> · Across all decisions at 20 chats each, the change was {point(e.primary.delta)} points. The paired 95% interval runs from {point(e.primary.ci95[0])} to {point(e.primary.ci95[1])}.</p>
    <details className="qq-control"><summary>How much came from the label mix?</summary>
      <p>At 20 chats, a frequency-only rule went from {Math.round(e.arms.v1_prior.accuracy*300)} to {Math.round(e.arms.prior.accuracy*300)} correct. The trained models went from {Math.round(e.arms.v1.accuracy*300)} to {Math.round(e.arms.v2_20.accuracy*300)}. The difference above those baselines is only 4 of 300 decisions. The exploratory 95% interval includes zero.</p>
    </details>
    <p className="qq-small">Qwen3-0.6B stayed frozen. Three fits of five decision heads used the original pilot labels. Frequency always picks the most common training answer. The gain from 20 to 100 chats is inconclusive. Your edits change only the download.</p></div>
  </StepSection>
}
function Train({d,inspect,openLocal}:{d:Snapshot;inspect:(id:string)=>void;openLocal:(p:Project)=>void}){
  const topics=["account","billing","delivery","refund","technical"];
  const picked=d.pairs.filter(p=>p.change.status==="keep");
  const counts=topics.map(topic=>({topic,count:picked.filter(p=>p.rows.every(r=>p.change.answers?.[r.id]?.category===topic)).length}));
  const missing=counts.filter(c=>c.count<3).sort((a,b)=>a.count-b.count);
  const candidates=missing.map(c=>d.pairs.find(p=>p.topic===c.topic&&p.change.status==="pending"&&p.kind==="agree")??d.pairs.find(p=>p.topic===c.topic&&p.change.status==="pending"));
  const next=candidates.find(p=>!!p);
  const mismatched=picked.find(p=>!p.rows.every(r=>p.change.answers?.[r.id]?.category===p.change.answers?.[p.rows[0].id]?.category));
  const ready=d.kept.n>=4;
  const [opening,setOpening]=useState(false),[problem,report]=useState("");
  const tagCount=new Set(picked.map(p=>p.change.answers?.[p.rows[0].id]?.category)).size;
  async function tryKept(){
    setOpening(true);report("");
    try{
      const {validate,demo}=await import("./inbox/data");
      const start=picked.map(({change,rows})=>{
        const row=rows[0], label=change.answers?.[row.id]?.category
        if(!label||!topics.includes(label))throw Error("Confirm a topic for every kept conversation.")
        return {text:row.state.thread.map(t=>(t.role==="agent"?"Support: ":"Customer: ")+t.text.trim()).join("\n"),label}
      })
      const project=tagCount>=2?{start,extras:[],feedback:[],include:false,check:[]}:{
        ...demo(),extras:start.map(r=>({...r,reviewed:true}))
      }
      openLocal(validate(project))
    }catch(e){report(e instanceof Error?e.message:"Check your saved conversations.")}
    finally{setOpening(false)}
  }
  return <Training>
    <details className="easy-more">
      <summary>My saved examples · {d.kept.n}</summary>
      <p>{ready?"Your data package includes only the examples you kept, your labels and the training script.":"Keep at least four examples to save your own data package."} Training on your selection needs a local Halo GPU and at least three conversations per topic. The White Circle Guard policies in the package are drafts.</p>
      <div className="topic-meter">{counts.map(c=><span key={c.topic}>{printName(c.topic)} <b>{c.count}{c.count>=3?" ✓":" / 3"}</b></span>)}</div>
      {mismatched&&<p>One conversation has different topics for its two endings. Check the labels before training.</p>}
      <div className="easy-line">
        {mismatched?<button className="qq-link" onClick={()=>inspect(mismatched.id)}>Check topics <ArrowRight/></button>:next?<button className="qq-link" onClick={()=>inspect(next.id)}>Review {next.topic} examples <ArrowRight/></button>:<button className="qq-link" onClick={()=>jump("review")}>Review examples <ArrowRight/></button>}
        {ready&&<a className="qq-link" href={api+"/data?revision="+d.revision}><Download/> Download ZIP</a>}
        <a className="qq-link" href={api+"/report?revision="+d.revision}><Download/> Download quality report</a>
      </div>
    </details>
    {!!picked.length&&<section className="easy-more">
      <h3>Try your own tags now</h3>
      <p>Fit a word classifier here on one ending from each kept conversation. Your original review and the Halo run stay unchanged.</p>
      {mismatched?<p>Check that each pair has one topic.</p>:<>
        {tagCount<2&&<p>All your examples have the same tag. Compare them alongside the 20 labeled starter chats or keep another topic to train on your own data alone.</p>}
        <button className="qq-link" disabled={opening} onClick={()=>void tryKept()}>{tagCount<2?"Compare with 20 starter chats":"Try my "+picked.length+" conversations"} <ArrowRight/></button>
      </>}
      {problem&&<Notice>{problem}</Notice>}
    </section>}
    <details className="easy-more"><summary>Earlier study of all five answers</summary>{d.development?<Results experiment={d.development}/>:<Audit d={d}/>}</details>
  </Training>
}
function stepAtHash():StepId{return (Math.max(0,steps.indexOf(location.hash==="#export"?"train":location.hash.slice(1)))+1) as StepId}
export function QualityStudio(){
  const [local,startLocal]=useState<Project|null>(null);
  const [step,go]=useState<StepId>(stepAtHash);
  const [data,set]=useState<Snapshot>(),[busy,working]=useState(false),[error,fail]=useState(""),[initial,choose]=useState("");
  const load=async(path="",method="GET",payload?:object)=>{
    working(true);fail("");
    try{
      const res=await fetch(api+(path?"/"+path:""),{method,cache:"no-store",...(payload?{headers:{"Content-Type":"application/json"},body:JSON.stringify({...payload,revision:data?.revision})}:{})});
      const body=await res.json();
      if(!res.ok)throw new Error(body?.error?.message??body?.message??"Review changed. Refresh before continuing.");
      set(body);return body as Snapshot;
    }catch(e){fail(e instanceof Error&&e.message!=="Failed to fetch"?e.message:"Start the local quality service on port 8787, then retry.")}
    finally{working(false)}
  };
  useEffect(()=>{
    void load();
    const change=()=>{
      const current=stepAtHash();startLocal(null);go(current);window.scrollTo(0,0);
      if(current===4||current===5)void load();
    };
    window.addEventListener("hashchange",change);
    return ()=>window.removeEventListener("hashchange",change);
  },[]);
  function inspect(id:string){choose(id);jump("review")}
  const advance=(s:StepId)=>{choose("");jump(steps[s-1])};
  if(local)return <Suspense fallback={<main>Fitting your examples…</main>}><Tagger initial={local}/></Suspense>
  return <>
    <TopShell activeStep={step} onSelectStep={advance} activeTask={null} tasks={[]} onSwitchTask={()=>{}} mode="live" apiBaseUrl={api} onChangeConnection={()=>{}} typed training busy={busy}/>
    <main className="qq simple">
    {error&&<div role="alert" className="qq-error"><Notice>{error}</Notice><button className="key" onClick={()=>void load()}><RefreshCw/> Refresh</button></div>}
    {!data&&!error&&<Working>Checking the local batch</Working>}
    {data&&<div className="screen" key={step}>
      {step===1&&<Start d={data}/>}
      {step===2&&<Preview d={data}/>}
      {step===3&&<>
        <LiveCycle refresh={()=>load()} inspect={inspect} pending={data.pairs.filter(p=>p.change.status==="pending").map(p=>p.id)} kept={data.kept.n}/>
        <details className="lc-offline"><summary>More ways to create examples offline <ArrowRight/></summary>
          <OfflineGenerate d={data} busy={busy} submit={(focus,count)=>void load("generate","POST",{focus,count})} inspect={inspect}/>
        </details>
      </>}
      {step===4&&<Review d={data} busy={busy} initial={data.pairs.some(p=>p.id===initial&&p.change.status==="pending")?initial:""} mutate={load}/>}
      {step===5&&<Train d={data} inspect={inspect} openLocal={p=>{startLocal(p);window.scrollTo(0,0)}}/>}
    </div>}
    </main>
  </>
}
