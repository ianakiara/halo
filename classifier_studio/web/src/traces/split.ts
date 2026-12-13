import {cleanedLabel,overlaps,traits,validate,type Project} from "../inbox/data"
import {features,labels,type Row} from "../inbox/fit"
import {groupPaths,type Mapping,type SourceRow,type TraceFile} from "./parse"

const seed="studio-traces/1"
type Mode="reference"|"agreement"
type Task=Row & {group:string;previous:string|null;line:number;index:number}
type Check={id:string;text:string;label:string;previous:string|null}
type Prior={id:string;previous:string|null}
export type TraceHistory={start:Prior[];binding:string}
export type TraceReport={seed:typeof seed;mode:Mode;synthetic:boolean;check:Check[];binding:string}
type Issue={line:number;reason:string}
type Preparation={count:number;excluded:Issue[];related:Issue[];unpaired:Issue[];error?:string;project?:Project;report?:TraceReport}

function hash(s:string){
  let n=2166136261
  for(let i=0;i<s.length;i++)n=Math.imul(n^s.charCodeAt(i),16777619)
  n=Math.imul(n^(n>>>16),0x85ebca6b)
  n=Math.imul(n^(n>>>13),0xc2b2ae35)
  return (n^(n>>>16))>>>0
}
const canonical=(s:string)=>s.normalize("NFKC").toLowerCase()
function identifier(v:unknown):string {
  if(typeof v==="number"&&Number.isSafeInteger(v))return String(v)
  if(typeof v!=="string"||!/^[\p{L}\p{N}][\p{L}\p{N}_:./@-]{0,95}$/u.test(v.trim())||v.trim().length>96)
    throw Error("Use a task or group ID of 1–96 letters, digits or _ : . / @ - with no spaces.")
  return v.trim()
}
function tag(v:unknown):string|null {
  if(typeof v==="boolean"||typeof v==="number"&&Number.isSafeInteger(v))return String(v)
  if(typeof v!=="string"||/[<>{}\[\]\x00-\x1F]/.test(v))return null
  try{return cleanedLabel(v)}catch{return null}
}
function input(v:unknown) {
  if(typeof v!=="string"||v.length>6000||!features(v).length)throw Error("Use a text input of up to 6,000 characters with at least one word of two or more characters.")
  if(/<\s*\/?\s*(?:think|thinking|reasoning|analysis|scratchpad)\b|(?:^|\n)\s*(?:assistant|system|reasoning|chain of thought|analysis|reviewer|ground truth|prediction|reference label)\s*:/i.test(v))
    throw Error("Export only the original request. Remove reasoning, answers and reviews.")
  return v.trim()
}
const missing=(v:unknown)=>v==null||v===""
function groupKeys(row:SourceRow){
  const result:string[]=[]
  for(const path of groupPaths(row)){
    const value=row.values.get(path)
    if(missing(value))continue
    const kind=path.replace(/\.id$/,"").split(".").pop()!.replace(/_id$/,"")
    const scope=["parent","parent_task","source_task"].includes(kind)?"task":kind
    result.push(scope+":"+canonical(identifier(value)))
  }
  return result
}

// Connected components prevent an indirect link (case → family → trace) crossing the split.
function components(size:number){
  const roots=Array.from({length:size},(_,i)=>i), seen=new Map<string,number>()
  function root(i:number):number{
    while(i!==roots[i]){roots[i]=roots[roots[i]];i=roots[i]}
    return i
  }
  const join=(a:number,b:number)=>{roots[root(a)]=root(b)}
  function link(i:number,key:string){
    const other=seen.get(key)
    if(other===undefined)seen.set(key,i)
    else join(i,other)
  }
  return {root,join,link}
}
function order(a:Task,b:Task){
  const left=canonical(a.group),right=canonical(b.group)
  return hash(seed+left)-hash(seed+right)||(left<right?-1:left>right?1:0)||Number(!a.previous)-Number(!b.previous)||a.line-b.line
}
function partition(rows:Task[]){
  const names=labels(rows)
  if(names.length<2||names.length>12)throw Error("Use 2 to 12 distinct training labels.")
  const strata=names.map(label=>({label,total:rows.filter(r=>r.label===label).length,n:0})).filter(s=>s.total>=2)
  if(strata.length<2)throw Error("At least two labels each need two independent tasks to appear in training and evaluation.")
  // Keep rare singleton tags in training. Represent other tags in both sets, then fill to the nearest quarter.
  for(const s of strata)s.n=1
  for(let n=strata.length;n<Math.round(rows.length/4);n++){
    const next=strata.filter(s=>s.n+1<s.total).sort((a,b)=>(b.total/4-b.n)-(a.total/4-a.n))[0]
    if(!next)break
    next.n++
  }
  const start:Row[]=[],check:Row[]=[],saved:Check[]=[],prior:Prior[]=[]
  for(const {group,text,label,previous} of rows){
    const stratum=strata.find(s=>s.label===label)
    if(stratum&&stratum.n>0){
      stratum.n--
      check.push({group,text,label})
      saved.push({id:group,text,label,previous})
    }else{
      start.push({group,text,label})
      prior.push({id:group,previous})
    }
  }
  return {project:validate({start,check,extras:[],feedback:[],include:true}),saved,prior}
}

export function prepareTraces(file:TraceFile,map=file.defaults,mode:Mode=map.reference?"reference":"agreement"):Preparation {
  const result:Preparation={count:0,excluded:[],related:[],unpaired:[]}
  const fail=(error:string)=>({...result,error})
  if(!map.id||!map.input)return fail("Supply an explicit task_id and text, input or user messages on each record.")
  if(mode==="reference"&&!map.reference)return fail("Choose an independent reference or switch to agreement with prior decisions.")
  if(mode==="reference"&&map.reference===map.prediction)return fail("Reference and prior prediction must come from separate fields.")
  if(mode==="agreement"&&!map.prediction)return fail("Choose the field containing previous model decisions.")
  for(const key of Object.keys(map) as (keyof Mapping)[])if(map[key]&&!file.choices[key].includes(map[key]))return fail("Choose a recognized field for each role.")
  const sets=components(file.rows.length), all:Task[]=[], textTraits=new Map<string,{index:number;value:ReturnType<typeof traits>}>()
  const byId=new Map<string,Task>(),byInput=new Map<string,Task>()
  let conflict="",chars=0
  for(const [i,row] of file.rows.entries()){
    const {line,values}=row
    try{
      if(row.error)throw Error(row.error)
      for(const key of groupKeys(row))sets.link(i,key)
      const group=identifier(values.get(map.id)), id=canonical(group)
      sets.link(i,"task:"+id)
      const text=input(values.get(map.input)), value=traits(text)
      const prior=textTraits.get(value.key)
      if(prior)sets.join(i,prior.index)
      else {
        chars+=text.length
        if(chars>300000)return fail("Limit original inputs to 300,000 characters in total.")
        for(const other of textTraits.values())if(overlaps(value,other.value))sets.join(i,other.index)
        textTraits.set(value.key,{index:i,value})
      }
      const previous=tag(values.get(map.prediction))
      const label=mode==="reference"?tag(values.get(map.reference)):previous
      if(!label)throw Error("Missing or invalid "+(mode==="reference"?"reference":"decision")+". Use a single label up to 60 characters.")
      const task={group,text,label,previous,line,index:i}
      const duplicate=byInput.get(value.key), same=byId.get(id)
      if(same&&traits(same.text).key!==value.key||duplicate&&(duplicate.label!==label||duplicate.previous&&previous&&duplicate.previous!==previous)){
        conflict="Resolve conflicting task IDs, labels or predictions on records "+(same??duplicate)!.line+" and "+line+" before splitting."
        continue
      }
      byId.set(id,task)
      if(!duplicate||!duplicate.previous)byInput.set(value.key,task)
      all.push(task)
    }catch(e){result.excluded.push({line,reason:(e as Error).message})}
  }
  if(conflict)return fail(conflict)
  const keep=new Map<number,Task>()
  for(const task of all.sort(order)){
    const root=sets.root(task.index), other=keep.get(root)
    if(!other)keep.set(root,task)
    else result.related.push({line:task.line,reason:"Related or duplicate input. Kept record "+other.line+"."})
  }
  const rows=[...keep.values()]
  result.count=rows.length
  if(map.prediction)result.unpaired=rows.filter(r=>!r.previous).map(r=>({line:r.line,reason:"No valid prior decision. Excluded from paired scores."}))
  if(rows.length<30)return fail("Need "+(30-rows.length)+" more independent tasks to reach the minimum of 30. Aim for 50 or more.")
  try{
    const {project,saved,prior}=partition(rows)
    const report={seed,mode,synthetic:file.synthetic,check:saved,binding:binding(project,mode,file.synthetic,saved)} satisfies TraceReport
    // Keep the v1 check report unchanged. Prior decisions are never training features.
    const history={start:prior,binding:historyBinding(report,prior)}
    return {...result,project:{...project,report,history},report}
  }catch(e){return fail((e as Error).message)}
}

// Detect stale files and misaligned scores, not authenticity. Reviewed starter labels and practice may change.
function binding(p:Project,mode:Mode,synthetic:boolean,check:Check[]){
  return hash(JSON.stringify([seed,mode,synthetic,p.start.map(row=>[row.group,row.text]),check])).toString(16)
}
function historyBinding(report:TraceReport,start:Prior[]){
  return hash(JSON.stringify([report.binding,start.map(r=>[r.id,r.previous])])).toString(16)
}
export function validateHistory(p:Project,report:TraceReport,history:TraceHistory){
  const invalid=()=>{throw Error("The saved prior decisions no longer match the imported training tasks. Reimport the original file.")}
  if(!history||!Array.isArray(history.start)||history.start.length!==p.start.length)return invalid()
  const start=p.start.map(({group},i)=>{
    const row=history.start[i]
    if(!group||!row||row.id!==group||(row.previous!==null&&tag(row.previous)!==row.previous))return invalid()
    return {id:group,previous:row.previous}
  })
  if(history.binding!==historyBinding(report,start))return invalid()
  return {start,binding:history.binding}
}
export function validateTraceReport(p:Project,raw:unknown):TraceReport {
  const invalid=()=>{throw Error("This comparison no longer matches its original tasks and held-out decisions. Reopen the saved project or import the trace file again.")}
  const data=raw as TraceReport
  if(!data||data.seed!==seed||!["agreement","reference"].includes(data.mode)||typeof data.synthetic!=="boolean"||
    !Array.isArray(data.check)||data.check.length!==p.check.length||p.start.length+p.check.length<30||labels(p.check).length<2)return invalid()
  const ids=new Set<string>()
  for(const r of [...p.start,...p.check]){
    if(!r.group||identifier(r.group)!==r.group||ids.has(canonical(r.group)))return invalid()
    ids.add(canonical(r.group))
  }
  const check=p.check.map(({group,text,label},i)=>{
    const r=data.check[i]
    if(!r||!group||r.id!==group||r.text!==text||r.label!==label||
      (r.previous!==null&&tag(r.previous)!==r.previous)||data.mode==="agreement"&&r.previous!==label)return invalid()
    return {id:group,text,label,previous:r.previous}
  })
  if(data.binding!==binding(p,data.mode,data.synthetic,check))return invalid()
  return {seed,mode:data.mode,synthetic:data.synthetic,check,binding:data.binding}
}
