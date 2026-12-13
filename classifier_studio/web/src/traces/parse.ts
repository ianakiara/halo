// Project only the fields useful for classification. No raw events, tools or reasoning go into Studio.
export type Mapping = {id:string; input:string; reference:string; prediction:string}
export type SourceRow = {line:number; values:Map<string,unknown>; error?:string}
export type TraceFile = {rows: SourceRow[]; choices:Record<keyof Mapping,string[]>; defaults:Mapping; synthetic:boolean}
type RecordObject = Record<string,unknown>
const object = (v:unknown):v is RecordObject => !!v && typeof v==="object" && !Array.isArray(v)
const key=(name:string)=>name.trim().replace(/([a-z\d])([A-Z])/g,"$1_$2").toLowerCase().replace(/[\s-]+/g,"_")
const taskIds=["task_id","task.id","id","example_id","request_id","request.id","event_id","record_id","run_id"]
const inputs=["text","input","input_text","prompt","question","query","request","task","user_input","messages","conversation","description","message","context","content"]
const references=["reference","reference_label","reference_decision","expected_decision","ground_truth","ground_truth_label","gold","gold_label","expected","expected_output","expected_label","truth","correct_label","human_label","human_decision","reviewed_label","reviewed_decision","verified_label","target","target_label"]
const predictions=["prediction","predicted_label","predicted_decision","model_label","previous_prediction","previous_decision","model_decision","model_prediction","decision","predicted","answer","action","output","result","completion","response","model_output","tag","label","classification","assistant_decision"]
const groups=["group","group_id","case","case_id","trace_id","family","family_id","conversation_id","session_id","thread_id","parent_id","parent_task_id","ticket_id","chat_id","source_task_id"]
const containers=["metadata","meta","data","record","trace","example","event","payload","body","choices","inputs","outputs","attributes","model","args","arguments"]
const scopes=new Set([...containers,...inputs,...references,...predictions,...groups])
const choiceKeys=["id","input","reference","prediction"] as const
const hints=["reference_source","label_source","source"]
function field(path:string): keyof Mapping | "group" | "hint" | undefined {
  const names=path.split("."), name=names.pop()!, root=names[0]
  if(names.some(n=>!scopes.has(n)))return
  if(hints.includes(name))return "hint"
  if(name==="id"&&root&&groups.includes(root+"_id"))return "group"
  if(groups.includes(name))return "group"
  if(taskIds.includes(name)&&(!root||name!=="id"||["task","request","example"].includes(root)))return "id"
  const trusted=names.some(n=>references.includes(n))
  const previous=names.some(n=>predictions.includes(n)||n==="model"||n==="outputs")
  if(previous||trusted){
    if(["value","name","class","content","text",...predictions,...references].includes(name))return previous?"prediction":"reference"
    return
  }
  if(references.includes(name))return "reference"
  if(predictions.includes(name))return "prediction"
  if(inputs.includes(name))return "input"
}

function userMessage(value:unknown) {
  if(!Array.isArray(value))return
  const first=value.find(m=>object(m)&&m.role==="user")
  if(!first)return
  const parts=first.content
  if(typeof parts==="string")return parts
  if(Array.isArray(parts))return parts.filter(p=>object(p)&&typeof p.type==="string"&&["text","input_text"].includes(p.type)&&typeof p.text==="string").map(p=>p.text).join("\n")
}

// For implicit chat completions, accept a single tag or an explicit JSON decision.
// Ignore analysis channels, explanations and every other part of the assistant event.
function assistantDecision(message:unknown){
  if(!object(message)||message.role!=="assistant"||message.channel&&message.channel!=="final")return
  let v=message.content
  if(Array.isArray(v))v=v.find(p=>object(p)&&(p.type==="output_text"||p.type==="text"))?.text
  if(typeof v==="string"&&v.trim().startsWith("{")){
    try{v=JSON.parse(v)}catch{return}
  }
  if(object(v))return v.decision??v.prediction??v.label??v.tag
  if(typeof v==="string"&&/^[\p{L}\p{N}_./-]{1,60}$/u.test(v.trim()))return v.trim()
}

function selectFields(row:RecordObject,line:number):SourceRow {
  const values=new Map<string,unknown>()
  function visit(record:RecordObject,prefix:string,depth:number){
    if(depth>5||record.role!==undefined&&record.role!=="user")return
    for(const [raw,value] of Object.entries(record)){
      const name=key(raw), path=prefix+name
      if(!scopes.has(name)&&!field(path))continue
      let v=value
      if(typeof v==="string"&&/^\s*[[{]/.test(v)){
        try{v=JSON.parse(v)}catch{/* Plain text can start with punctuation. */}
      }
      if(Array.isArray(v)&&name==="choices"){
        const decision=assistantDecision(v[0]?.message)
        if(decision!==undefined)values.set("assistant_decision",decision)
        continue
      }
      if(Array.isArray(v)&&name==="messages"&&v.filter(m=>m?.role==="user").length===1){
        const after=v.slice(v.findIndex(m=>m?.role==="user")+1)
        const decision=assistantDecision(after.at(-1))
        if(decision!==undefined)values.set("assistant_decision",decision)
      }
      if(object(v)){visit(v,path+".",depth+1);continue}
      if(!field(path))continue
      if(values.has(path))throw Error("Ambiguous field names. Use one column per field.")
      if(Array.isArray(v)||name==="messages")v=userMessage(v)
      values.set(path,v)
    }
  }
  try{
    visit(row,"",0)
    for(const [path,value] of values){
      const kind=path.split(".").pop()
      if((kind==="reference_source"||kind==="label_source")&&typeof value==="string"&&
        /^(model|llm|teacher|model_generated|previous_model|prediction|pseudo_label)$/.test(key(value))){
        for(const [name,decision] of values){
          if(kind==="reference_source"?field(name)!=="reference":!["label","tag"].includes(name))continue
          if(!values.has("model_decision"))values.set("model_decision",decision)
          values.delete(name)
        }
      }
    }
    return {line,values}
  }
  catch{return {line,values:new Map(),error:"Ambiguous field names. Use one column per field."}}
}

// Preserve embedded newlines and escaped quotes. A broken quote makes record boundaries unreliable.
function csv(data:string) {
  const records:string[][]=[]
  let row:string[]=[], cell="", quoted=false, closed=false
  for(let i=0;i<=data.length;i++){
    const c=data[i]??"\n"
    if(quoted){
      if(c!=='"')cell+=c
      else if(data[i+1]==='"'){cell+=c;i++}
      else {quoted=false;closed=true}
    }else if(c===","||c==="\n"||c==="\r"){
      row.push(cell);cell="";closed=false
      if(row.length>256)throw Error("Export a CSV with up to 256 columns.")
      if(c!==","){
        if(row.some(x=>x.trim()))records.push(row)
        row=[]
        if(records.length>1001)throw Error("Choose up to 1,000 task records.")
        if(c==="\r"&&data[i+1]==="\n")i++
      }
    }else if(closed||c==='"'&&cell)throw Error("Check the CSV quotation marks near record "+(records.length+1)+".")
    else if(c==='"')quoted=true
    else cell+=c
  }
  if(quoted)throw Error("Close the last quoted CSV field.")
  const names=(records.shift()??[]).map(key)
  if(names.some(n=>!n)||new Set(names).size!==names.length)throw Error("Each CSV column needs a unique header.")
  return records.map((cells,i)=>cells.length===names.length?
    selectFields(Object.fromEntries(names.map((n,j)=>[n,cells[j]])),i+2):
    {line:i+2,values:new Map<string,unknown>(),error:"Column count differs from the CSV header. Quote text containing commas."})
}

function jsonRows(data:string) {
  const rows:SourceRow[]=[]
  let line=0
  for(const record of data.split(/\r?\n/)){
    line++
    if(!record.trim())continue
    if(rows.length===1000)throw Error("Choose up to 1,000 task records.")
    let row
    try{row=JSON.parse(record)}catch{/* Show the affected line and keep reading. */}
    rows.push(object(row)?selectFields(row,line):{line,values:new Map(),error:"Use one JSON object per line."})
  }
  return rows
}

export function parseTraces(data:string,filename="",synthetic=false):TraceFile {
  if(data.length>3*1024*1024)throw Error("Choose a file under 3 MB.")
  const source=data.replace(/^\uFEFF/,"").trim()
  const rows:SourceRow[]=/\.(jsonl|ndjson)$/i.test(filename)||source.startsWith("{")?jsonRows(source):csv(source)
  if(!rows.length)throw Error("No task records found. Include your data below the CSV header or use JSONL.")
  const names=new Set<string>()
  for(const row of rows)for(const [path,value] of row.values){
    if(field(path)==="hint"&&typeof value==="string"&&/synthetic|generated|provisional/i.test(value))synthetic=true
    if(value!==undefined&&value!==null&&value!=="")names.add(path)
  }
  const ranks={id:taskIds,input:inputs,reference:references,prediction:predictions}
  const choices:TraceFile["choices"]={id:[],input:[],reference:[],prediction:[]}
  for(const type of choiceKeys){
    const rank=(path:string)=>{if(path==="assistant_decision")return 2000;const i=ranks[type].indexOf(path);return i<0?1000:i}
    choices[type]=[...names].filter(n=>field(n)===type).sort((a,b)=>rank(a)-rank(b)||a.localeCompare(b))
  }
  // A generic label can be a human decision or another model output. Ask before treating it as a reference.
  const defaults={id:choices.id[0]??"",input:choices.input[0]??"",reference:choices.reference[0]??"",prediction:choices.prediction[0]??""}
  for(const path of choices.prediction)if(path==="label"||path==="tag")choices.reference.push(path)
  return {rows,choices,defaults,synthetic}
}

export const groupPaths=(row:SourceRow)=>[...row.values.keys()].filter(n=>field(n)==="group")
