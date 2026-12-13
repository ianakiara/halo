import { useRef, useState } from "react";
import { Minus, Plus, Check, ChevronRight, Cpu, PenLine, Search, X, CheckCheck, Radio } from "lucide-react";
import { Drawer } from "./components/Controls";
import "./models.css";

const groups = ["writers","judges"] as const;
type Role = typeof groups[number];
const labels = {writers:"Writers", judges:"Judges"};
const icons = {writers:PenLine, judges:CheckCheck};
const limits = {writers:4, judges:3};
export type Roles = Record<Role,string[]>;
type Model = {id:string; name:string; family:string; tier:"Free"|"Budget"|"Frontier"; prompt:number; completion:number; cents:number};
export type Profile = {name:string; key:string; asOf:string; models:Model[]; defaults:Roles; halo:{id:string;revision:string}[]};
const familyNames:Record<string,string>={deepseek:"DeepSeek",nvidia:"NVIDIA",google:"Google","z-ai":"Z.ai",qwen:"Qwen",meta:"Meta",tencent:"Tencent",mistralai:"Mistral AI",minimax:"MiniMax"};
const currency=(value:number)=>"$"+value;
const model=(p:Profile,id:string)=>p.models.find(m=>m.id===id)!;
const storageKey=(p:Profile,kind:string)=>"studio.models."+p.key+"."+kind;
export function storedRoles(p:Profile):Roles {
  try {
    const values=JSON.parse(localStorage.getItem(storageKey(p,"team"))||"null");
    // Migrate the previous one-writer/two-judge format in memory.
    const writers=values?.writers??[values?.writer];
    const judges=values?.judges??[values?.reader,values?.secondReader];
    if(Array.isArray(writers)&&Array.isArray(judges)&&writers.length>=1&&writers.length<=limits.writers&&
       judges.length>=1&&judges.length<=limits.judges&&[...writers,...judges].every(id=>model(p,id))){
      const families=new Set(judges.map(id=>model(p,id).family));
      if(families.size===judges.length&&writers.every(id=>!families.has(model(p,id).family)))
        return {writers,judges};
    }
  } catch { /* In-memory settings still work in private windows. */ }
  return p.defaults;
}
export function storedTarget(p:Profile):string {
  try {
    const value=localStorage.getItem(storageKey(p,"halo"));
    if(value&&p.halo.some(m=>m.id===value))return value;
  } catch { /* use the environment default */ }
  return p.halo[0].id;
}
type Plan={rows:number;passes:number};
export function estimate(p:Profile,r:Roles,plan:Plan){
  // Match the server's waves of three pairs. Two identical model IDs still
  // represent separate slots, each writing its own conversations.
  const pairs=plan.rows/2;
  const judgeCents=r.judges.reduce((n,id)=>n+model(p,id).cents*2,0);
  let cents=0,calls=0;
  for(let start=0;start<pairs;start+=3){
    const active=new Set<number>();
    for(let i=start;i<Math.min(pairs,start+3);i++)active.add(i%r.writers.length);
    for(const i of active)cents+=model(p,r.writers[i]).cents;
    cents+=judgeCents;
    calls+=active.size+r.judges.length*2;
  }
  return {calls:calls*plan.passes,usd:cents*plan.passes/100};
}
export function saveModels(p:Profile,selection:Roles|string){
  try {
    if(typeof selection==="string")localStorage.setItem(storageKey(p,"halo"),selection);
    else localStorage.setItem(storageKey(p,"team"),JSON.stringify(selection));
    return true;
  } catch { return false; }
}

function Mark({m}:{m:Model}){
  const letter={deepseek:"D",nvidia:"N",tencent:"T",google:"G",qwen:"Q","z-ai":"Z",mistralai:"M"}[m.family] || m.family[0].toUpperCase();
  return <i aria-hidden="true" className="mp-mark" data-brand={m.family}>{letter}</i>
}

export function TeamLine({profile:p,roles,open,locked}:{profile:Profile;roles:Roles;open:()=>void;locked:boolean}){
  const {writers,judges}=roles;
  const names=Array.from(new Set(writers)).map(id=>{
    const n=writers.filter(v=>v===id).length;
    return (n>1?n+"× ":"")+model(p,id).name;
  });
  const label=writers.length+" writer"+(writers.length>1?"s":"")+" · "+judges.length+" judge"+(judges.length>1?"s":"");
  return <button type="button" className="mp-line" disabled={locked} onClick={open} aria-label="Choose models">
    <span className="mp-stack">{Array.from(new Set([...writers,...judges])).slice(0,3).map(id=><Mark key={id} m={model(p,id)}/>)}</span>
    <span><strong>{label}</strong><span>{names.join(", ")} · {judges.map(id=>familyNames[model(p,id).family]??model(p,id).name).join(", ")}</span></span>
    <ChevronRight/>
  </button>
}

type PickerProps={profile:Profile;roles:Roles;plan:Plan;close:()=>void;onSave:(roles:Roles,plan:Plan)=>void;available:number;remaining:number};
export function ModelPicker({profile:p,roles,plan,close,onSave,available,remaining}:PickerProps){
  const [active,choose]=useState<Role>("writers");
  const [draft,set]=useState(roles);
  const [passes,setPasses]=useState(plan.passes);
  const [search,query]=useState("");
  const [tier,filter]=useState("All");
  const list=useRef<HTMLDivElement>(null);
  const first=()=>list.current?.scrollTo(0,0);
  const options=p.models.filter(m=>(tier==="All"||m.tier===tier)&&
    search.trim().toLowerCase().split(/\s+/).every(q=>[m.name,m.family,m.id,m.tier,familyNames[m.family]].join(" ").toLowerCase().includes(q)));
  const writing=active==="writers";
  const selected=draft[active];
  const full=selected.length===limits[active];
  const rows=Math.max(plan.rows,2*draft.writers.length);
  const missing=!draft.writers.length?"writer":!draft.judges.length?"judge":null;
  const total=missing?null:estimate(p,draft,{rows,passes});
  const over=total&&(total.usd>available+1e-8||total.calls>remaining);
  const fitsOnce=over&&passes>1&&total.calls/passes<=remaining&&total.usd/passes<=available+1e-8;
  const count=(id:string)=>selected.filter(value=>value===id).length;
  const sameFamily=(ids:string[],m:Model)=>ids.some(id=>model(p,id).family===m.family);
  function conflict(m:Model){
    if(!writing&&sameFamily(draft.writers,m))return draft.writers.includes(m.id)?"Already writing":"Shares a writer’s family";
    if((writing||!count(m.id))&&sameFamily(draft.judges,m))return draft.judges.includes(m.id)?"Already judging":"Shares a judge’s family";
    return "";
  }
  function change(id:string,delta:1|-1){
    if(delta>0&&(full||conflict(model(p,id))||(!writing&&count(id))))return;
    const next=[...selected];
    if(delta===1)next.push(id);
    else if(next.includes(id))next.splice(next.lastIndexOf(id),1);
    set({...draft,[active]:next});
  }
  function switchTo(group:Role){
    choose(group);query("");filter("All");first();
  }
  const hint=writing?"Use + to give a writer another share of the conversations. Each one gets two replies.":
    draft.judges.length===1?"One judge suggests answers for you to check. Add another to compare decisions.":
    "Judges check every reply independently. Use a different model family for each judge and keep writers separate.";
  return <Drawer title="Choose models" open onClose={close} footer={<div className="mp-footer">
    <div aria-live="polite">{total?<><strong>{total.usd?"Up to $"+total.usd.toFixed(2):"Free routes"}</strong>
      <small>{rows} examples · {total.calls} calls max</small>
      {over&&<small className="mp-warning">{total.calls>remaining?remaining+" calls left.":"Over budget."} {fitsOnce&&<button onClick={()=>setPasses(1)}>Use one pass</button>}</small>}
      {passes!==plan.passes&&<small>One pass · <button onClick={()=>setPasses(plan.passes)}>Undo</button></small>}
    </>:<strong>Choose at least one {missing}</strong>}</div>
    <button className="key primary" disabled={!!missing} onClick={()=>onSave(draft,{rows,passes})}>Save models</button>
  </div>}>
    <div className="mp-panel">
      <div className="mp-caption"><span>OpenRouter · {p.name}</span><button onClick={()=>{set(p.defaults);setPasses(plan.passes);switchTo("writers")}}>Use defaults</button></div>
      <div className="mp-roles" role="group" aria-label="Choose a role">
        {groups.map(k=>{const Icon=icons[k];return <button key={k} type="button" aria-pressed={active===k}
          aria-label={labels[k]+", "+draft[k].length+" of "+limits[k]} onClick={()=>switchTo(k)}>
          <Icon/>{labels[k]}<span>{draft[k].length} / {limits[k]}</span>
        </button>})}
      </div>
      <div className="mp-selected" role="group" aria-label={"Selected "+active}>
        {Array.from(new Set(selected)).map(id=>{
          const m=model(p,id),n=count(id);
          if(writing){
            const assigned=Array.from({length:rows/2},(_,i)=>selected[i%selected.length]).filter(v=>v===id).length;
            return <div key={id} className="mp-quantity" role="group" aria-label={m.name+", "+n+" of "+selected.length+" writers"} title={assigned+" conversation"+(assigned===1?"":"s")}>
              <button onClick={()=>change(id,-1)} aria-label={"Remove "+(n>1?"one ":"")+m.name+" from writers"}><Minus/></button>
              <span>{n>1&&<b>{n}× </b>}{m.name}</span>
              <button onClick={()=>change(id,1)} disabled={full} aria-label={"Add another "+m.name+" writer"}><Plus/></button>
            </div>
          }
          return <button key={id} onClick={()=>change(id,-1)} aria-label={"Remove "+m.name+" from judges"}>
            <span>{m.name}</span><X/>
          </button>
        })}
        {!selected.length&&<span>Pick at least one {writing?"writer":"judge"} below.</span>}
      </div>
      <p className="mp-hint" role="status">{writing&&rows>plan.rows?"The batch grows to "+rows+" examples so each writer gets a pair.":full?"All "+limits[active]+" "+active+" selected. Remove one to choose another.":hint}</p>
      <label className="mp-search"><Search/><input type="search" autoComplete="off" placeholder="Find a model or provider" aria-label="Search OpenRouter models" value={search} onChange={e=>{query(e.target.value);first()}}/>
        {search&&<button aria-label="Clear search" onClick={()=>{query("");first()}}><X/></button>}</label>
      <div className="mp-tiers" role="group" aria-label="Price range">{["All","Free","Budget","Frontier"].map(t=><button key={t} aria-pressed={t===tier} onClick={()=>{filter(t);first()}}>{t}</button>)}</div>
      <div className="mp-caption"><span aria-live="polite">{options.length} model{options.length===1?"":"s"}</span><span>Input / output per 1M tokens</span></div>
      <div className="mp-list" ref={list} role="group" aria-label={"Models for "+active}>
        {options.map(m=>{
          const n=count(m.id),reason=conflict(m),toggle=!writing&&n>0;
          const blocked=!!reason||(full&&!toggle);
          return <div key={m.id} className="mp-option" data-picked={n>0} title={m.id}>
            <Mark m={m}/><span><strong>{m.name}</strong><small>{familyNames[m.family]??m.family}{reason&&" · "+reason}</small></span>
            <span className="mp-price" data-free={m.tier==="Free"}>{m.tier==="Free"?"Free":currency(m.prompt)+" / "+currency(m.completion)}</span>
            <div className="mp-actions">
              {writing&&n>0&&<><button aria-label={"Decrease "+m.name+" writers"} onClick={()=>change(m.id,-1)}><Minus/></button><b>{n}</b></>}
              <button className="mp-add" aria-label={(toggle?"Remove ":"Add ")+m.name+" as "+(writing?"writer":"judge")}
                disabled={blocked} aria-pressed={writing?undefined:toggle}
                onClick={()=>change(m.id,toggle?-1:1)}>
                {toggle?<Check/>:<Plus/>}
              </button>
            </div>
          </div>
        })}
        {!options.length&&<div className="mp-empty"><b>No matches here</b><button className="qq-link" onClick={()=>{filter("All");query("")}}>Show all models</button></div>}
        <small className="mp-stamp">Catalog prices from {p.asOf}. Thinking stays off. If a route refuses, Studio stops and keeps your selection. Paid runs are for local experiments only.</small>
      </div>
    </div>
  </Drawer>
}

const advice:Record<string,string>={
  "Qwen/Qwen3-0.6B":"Smallest model. Start here to check the workflow.",
  "Qwen/Qwen3-1.7B":"A middle option for a local GPU.",
  "Qwen/Qwen3-4B":"Largest option. Needs the most GPU memory."
};
export const targetName=(id:string)=>id.split("/").at(-1)!;
export function HaloChoice({profile:p,local,value,change,locked}:{profile:Profile;local:boolean;value:string;change:(v:string)=>void;locked:boolean}){
  const [open,show]=useState(false);
  const [selected,set]=useState(value);
  return <>
    <button className="mp-target" type="button" aria-label={"Choose Halo model, "+targetName(value)} disabled={locked} onClick={()=>{set(value);show(true)}}>
      <Cpu/>{targetName(value)}<ChevronRight/>
    </button>
    <Drawer title="Model to train" open={open} onClose={()=>show(false)} footer={<button className="key primary" onClick={()=>{change(selected);show(false)}}>Use {targetName(selected)}</button>}>
      <div className="mp-device"><Radio/> {p.name} · {local?"Local Halo GPU":"Shared sample"}</div>
      <p className="mp-hint">Halo fits a small adapter on the model you choose. Your writers and judges stay the same.</p>
      <div className="mp-bases" role="group" aria-label="Halo models">{p.halo.map((m,i)=>
        <button key={m.id} onClick={()=>set(m.id)} aria-pressed={selected===m.id}>
          <span className="mp-chip"><Cpu/></span><span><strong>{targetName(m.id)}{!i&&<em>Default</em>}</strong><small>{advice[m.id]}</small></span>
          <span className="mp-dot">{selected===m.id&&<Check/>}</span>
        </button>)}</div>
      {!local&&<p className="mp-hint">The shared sample uses Qwen3-0.6B. Other choices need a Linux computer with a local NVIDIA GPU. Selecting a model won’t start a run.</p>}
      <details className="easy-more"><summary>Environment settings</summary>
        <p>The model list comes from <code>models.yaml</code>. Start Studio with <code>--models</code> and your own file to change the list or default.</p>
        <p>{selected} · revision <code>{p.halo.find(m=>m.id===selected)?.revision.slice(0,10)}</code></p>
      </details>
    </Drawer>
  </>
}
