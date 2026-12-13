import {exactKey,features,labels,words,type Row} from "./fit"
import {sample as sample} from "../examples"
import {validateHistory,validateTraceReport,type TraceHistory,type TraceReport} from "../traces/split"

// Practice files already have labels. Fresh suggestions require an explicit review.
export type Decision=Row & {excluded?:boolean; reviewed?:boolean; pending?:boolean}
export type Project={report?:TraceReport;history?:TraceHistory;start:Row[]; extras:Decision[]; check:Row[]; feedback:Row[]; include:boolean}
export const available=(r:Decision)=>!r.excluded&&!r.pending
export function demo():Project {
  return {start:sample.start.map(r=>({...r})),extras:studioRows(),check:sample.check.map(r=>({...r})),feedback:[],include:true}
}
// One ending per independently authored conversation, in the same order as prepare.py.
export function studioRows(){return sample.extras.filter((_,i)=>i%2===0).map(r=>({...r}))}
export function training(p:Project) {
  return [...p.start,...(p.include?p.extras.filter(available):[]),...p.feedback]
}
export function cleanedLabel(x:unknown) {
  if(typeof x!=="string"||!x.trim()||x.trim().length>60||/[\r\n]/.test(x))throw Error("Use a short tag on every training and check row.")
  return x.trim().toLowerCase()
}
function cleanText(t:unknown) {
  if(typeof t!=="string" || !t.trim() || t.length>6000 || !features(t).length)
    throw Error("Use up to 6,000 characters and include a word of at least two characters.")
  return t.trim()
}
function cleanRow(r:Partial<Decision>, requireLabel:boolean, practice=false):Row {
  if(requireLabel&&!practice&&(r?.pending||r?.excluded))throw Error("Remove pending and excluded rows from labeled files before importing.")
  const out:Row={text:cleanText(r?.text),label:requireLabel?cleanedLabel(r?.label):""}
  if(r.group!==undefined && r.group!==""){
    if(typeof r.group!=="string"||!r.group.trim()||r.group.length>96)throw Error("Use a short conversation ID in the group column.")
    out.group=r.group.trim()
  }
  return out
}
function csv(s:string) {
  const rows:string[][]=[]
  let cell="", quote=false, closed=false, line:string[]=[]
  for(let i=0;i<s.length;i++){
    const c=s[i]
    if(quote) {
      if(c!=='"')cell+=c
      else if(s[i+1]==='"'){cell+=c;i++}
      else {quote=false;closed=true}
    } else if(c===','||c==='\n'||c==='\r'){
      line.push(cell);cell="";closed=false
      if(c!==','){
        if(line.some(x=>x.trim()))rows.push(line)
        line=[];if(c==='\r'&&s[i+1]==='\n')i++
      }
    } else if(closed || (c==='"'&&cell))throw Error("Check quotation marks on CSV row "+(rows.length+1)+".")
    else if(c==='"')quote=true
    else cell+=c
  }
  if(quote)throw Error("A quoted CSV field is missing its closing quote.")
  line.push(cell);if(line.some(x=>x.trim()))rows.push(line)
  const header=(rows.shift()??[]).map(s=>s.trim().toLowerCase())
  if(!header.includes("text") || new Set(header).size!==header.length)throw Error("Use a CSV header with text and label, or a JSONL file.")
  return rows.map((r,i)=>{
    if(r.length!==header.length)throw Error("Check the number of columns on row "+(i+2)+". Quote any text containing commas.")
    return {text:r[header.indexOf("text")],label:r[header.indexOf("label")],group:r[header.indexOf("group")]}
  })
}
function checkSize(rows:Row[]){
  if(rows.length>1000||rows.reduce((n,r)=>n+r.text.length,0)>300000)throw Error("Use up to 1,000 rows and 300,000 characters overall.")
}
export function parseRows(data:string,labeled=true):Row[]{
  const s=data.trim()
  if(!s)throw Error("This file is empty.")
  const rows=s.startsWith("{")?s.split(/\r?\n/).filter(x=>x.trim()).map((line,i)=>{
    try{return JSON.parse(line)}catch{throw Error("Check JSON on line "+(i+1)+". Use one object per line.")}
  }):csv(s)
  if(rows.length<1||rows.length>1000)throw Error("Choose a file with 1 to 1,000 rows.")
  const clean=rows.map((r,i)=>{
    try{return cleanRow(r,labeled)}catch(e){throw Error("Row "+(i+1)+" · "+(e as Error).message)}
  })
  checkSize(clean)
  return clean
}

export const norm=(s:string)=>words(s.normalize("NFKC")).join(" ")
const rowKey=(t:string)=>features(t.normalize("NFKC")).join(" ")
const groupKey=(r:Row)=>r.group?.trim().normalize("NFKC").toLowerCase()
export function traits(t:string) {
  const w=features(t.normalize("NFKC"))
  const opening=t.split(/[\r\n]+\s*(?:Support|Agent|Assistant)\s*:/i,1)[0].replace(/^\s*(?:Customer|User)\s*:\s*/i,"")
  return {key:w.join(" "),opening:norm(opening),openingSize:words(opening).length,tri:new Set(w.slice(2).map((_,i)=>w.slice(i,i+3).join(" ")))}
}
type Traits=ReturnType<typeof traits>
export function overlaps(a:Traits,b:Traits) {
  if(a.key===b.key||a.opening&&a.opening===b.opening)return true
  const [short,long]=a.key.length<b.key.length?[a,b]:[b,a]
  const [head,extended]=a.opening.length<b.opening.length?[a,b]:[b,a]
  if(head.openingSize>=3&&(extended.opening.startsWith(head.opening+" ")||extended.opening.endsWith(" "+head.opening)))return true
  if(short.tri.size>=1 && (long.key.startsWith(short.key+" ")||long.key.endsWith(" "+short.key)))return true
  const small=Math.min(a.tri.size,b.tri.size)
  if(small<4 || small<.65*Math.max(a.tri.size,b.tri.size))return false
  let same=0
  for(const x of a.tri)if(b.tri.has(x))same++
  return same>=.65*(a.tri.size+b.tri.size-same)
}
function checkedRows(rows:Row[]) {
  const groups=new Set<string>(), checks:Traits[]=[]
  function blocked(row:Row) {
    const group=groupKey(row)
    if(group&&groups.has(group))return true
    const t=traits(row.text)
    return checks.some(c=>overlaps(c,t))
  }
  for(const [i,row] of rows.entries()){
    if(blocked(row))throw Error("Check row "+(i+1)+" repeats a conversation or group. Use one independent row per conversation.")
    const group=groupKey(row)
    if(group)groups.add(group)
    checks.push(traits(row.text))
  }
  return blocked
}

function cleanPractice(r:Decision):Decision{
  const row:Decision=cleanRow(r,true,true)
  for(const flag of ["excluded","reviewed","pending"] as const){
    if(r[flag]===undefined)continue
    if(typeof r[flag]!=="boolean")throw Error("Invalid practice decision. Use a project file saved from Studio.")
    row[flag]=r[flag]
  }
  if(row.pending&&(row.reviewed||row.excluded))throw Error("A pending example cannot also be reviewed or excluded.")
  return row
}
export function validate(raw:Project):Project {
  if(!raw||typeof raw.include!=="boolean"||![raw.start,raw.extras,raw.check,raw.feedback].every(Array.isArray))
    throw Error("Choose a Studio tagger project, or import a CSV or JSONL file instead.")
  const clean=(r:Row)=>cleanRow(r,true)
  const p={start:raw.start.map(clean),extras:raw.extras.map(cleanPractice),check:raw.check.map(clean),feedback:raw.feedback.map(clean),include:raw.include}
  checkSize([...p.start,...p.extras,...p.feedback,...p.check])
  const names=labels(p.start)
  if(names.length<2||names.length>12)throw Error("Use 2 to 12 different tags in your starting examples.")
  const blocked=checkedRows(p.check), seen=new Map<string,{source:string;label:string}>()
  for(const [source,rows] of [["check",p.check],["starting",p.start],["practice",p.extras],["correction",p.feedback]] as const){
    for(const [i,row] of rows.entries()) {
      const where=source+" row "+(i+1)
      if(!names.includes(row.label))throw Error("The tag on "+where+" must appear in your starting examples.")
      if(source!=="check"&&blocked(row))throw Error("The "+where+" overlaps a check conversation or group. Keep check data separate.")
      const key=rowKey(row.text), prev=seen.get(key)
      if(prev)throw Error((prev.label===row.label?"Duplicate conversation":"Conflicting tags")+" in "+prev.source+" and "+where+". Keep one copy.")
      seen.set(key,{source:where,label:row.label})
    }
  }
  if(raw.report!==undefined){
    const report=validateTraceReport(p,raw.report)
    if(raw.history!==undefined)return {...p,report,history:validateHistory(p,report,raw.history)}
    return {...p,report}
  }
  if(raw.history!==undefined)throw Error("Reopen a saved project with the original comparison report.")
  return p
}

type Source="start"|"extras"|"feedback"
type Match={kind:"known";source:Source;index:number;label:string}|{kind:"new"|"held-out"|"inactive"|"duplicate"}
// Use the same overlap rule in both the file queue and the single-message editor.
export function indexProject(p:Project) {
  const blocked=checkedRows(p.check)
  const byKey=new Map<string,{row:Decision;source:Source;index:number}>()
  for(const source of ["start","extras","feedback"] as const)
    p[source].forEach((row,index)=>byKey.set(rowKey(row.text),{row,index,source}))
  return (row:Row):Match=>{
    if(blocked(row))return {kind:"held-out"}
    const match=byKey.get(rowKey(row.text))
    if(!match)return {kind:"new"}
    const {row:saved,source,index}=match
    if(exactKey(saved.text)!==exactKey(row.text))return {kind:"duplicate"}
    if(source==="extras"&&(!p.include||!available(saved)))return {kind:"inactive"}
    return {kind:"known",source,index,label:saved.label}
  }
}
export function withTag(p:Project,input:Row):Project {
  const row=cleanRow(input,true), match=indexProject(p)(row)
  if(!labels(p.start).includes(row.label))throw Error("Choose a tag from your starting examples.")
  if(match.kind==="new")return {...p,feedback:[...p.feedback,row]}
  if(match.kind!=="known")throw Error("This row overlaps an existing conversation. Keep it out of training.")
  const {source,index}=match
  if(match.label===row.label)throw Error("That tag is already in training.")
  if(source==="start"&&p.start.filter(r=>r.label===match.label).length<2)
    throw Error("Keep at least one starting example for each tag.")
  const updated=p[source].map((r,i)=>i!==index?r:{...r,label:row.label,...(source==="extras"?{reviewed:true}:{})})
  return {...p,[source]:updated}
}
export function batchMatches(p:Project,rows:Row[]) {
  const identify=indexProject(p), first=new Map<string,number>()
  const matches=rows.map(identify), held=new Set(rows.filter((_,i)=>matches[i].kind==="held-out").map(r=>rowKey(r.text)))
  return rows.map((row,i)=>{
    const key=rowKey(row.text), prev=first.get(key)
    if(held.has(key))return {kind:"held-out"} as const
    if(prev!==undefined)return {kind:"duplicate",duplicateOf:prev+1} as const
    first.set(key,i)
    return matches[i]
  })
}
export function nextReview(rows:Decision[],after=-1) {
  for(const test of [(r:Decision)=>r.pending,(r:Decision)=>!r.reviewed&&!r.excluded]){
    for(let step=1;step<=rows.length;step++){
      const i=(after+step)%rows.length
      if(test(rows[i]))return i
    }
  }
  return Math.max(0,after)
}
export function decodeProject(raw:string):Project{
  let obj
  try{obj=JSON.parse(raw)}catch{throw Error("Open a JSON project previously saved from the tagger.")}
  if(!["studio-tags/v1","studio-tags/v2","studio-traces/v1"].includes(obj?.format)||(obj.format==="studio-traces/v1")!==(obj.report!==undefined))throw Error("Choose a Studio tagger project, or import a CSV or JSONL file instead.")
  return validate(obj)
}
export function encodeProject(p:Project){
  const clean=validate(p)
  // An older reader would train on newly suggested rows. Refuse that downgrade.
  const format=clean.report?"studio-traces/v1":clean.extras.some(r=>r.pending)?"studio-tags/v2":"studio-tags/v1"
  return JSON.stringify({format,...clean},null,2)
}
// Existing browser exports bind the method as well as the data. Qwen hashes just the rows.
export async function fingerprint(p:Project) {
  const content=JSON.stringify({method:"studio-tags/v1",rows:training(p).map(r=>[r.text,r.label])})
  const sha=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(content))
  return Array.from(new Uint8Array(sha),x=>x.toString(16).padStart(2,"0")).join("")
}
export function download(text:string,file:string){
  const link=document.createElement("a")
  const url=URL.createObjectURL(new Blob([text],{type:"application/octet-stream"}))
  link.href=url;link.download=file;link.click()
  setTimeout(()=>URL.revokeObjectURL(url),10000)
}
export async function readFile(file:File){
  if(file.size>3*1024*1024)throw Error("Choose a CSV, JSONL or project under 3 MB.")
  return file.text()
}
