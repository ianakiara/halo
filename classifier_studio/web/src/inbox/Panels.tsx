import {useEffect,useMemo,useState} from "react"
import {ArrowRight, Check, ChevronLeft, ChevronRight, Download, FileText, FolderOpen, Upload} from "lucide-react"
import {Drawer,Notice,message} from "../components/Controls"
import {available,batchMatches,decodeProject,download,nextReview,parseRows,readFile,studioRows,validate,type Project} from "./data"
import {labels,type Row,type Predictor} from "./fit"

export const title=(tag:string)=>tag?tag[0].toUpperCase()+tag.slice(1):"Needs review"
export const plural=(n:number,noun:string)=>n+" "+noun+(n===1?"":"s")
export type Change={row:Row;before:string;after:string}
export function ImportPanel({close,load,initialMode="new"}:{initialMode?:"new"|"open";close:()=>void;load:(p:Project,saved:boolean)=>void}){
  const [files,setFiles]=useState<Record<string,File|undefined>>({})
  const [mode,setMode]=useState<"new"|"open">(initialMode)
  const [add,setAdd]=useState(false), [error,fail]=useState(""), [busy,work]=useState(false)
  const select=(id:string,name:string,required=false)=><label className="ib-file">
    <strong>{name}</strong>{!required&&<small>Optional</small>}
    <input type="file" aria-label={name} disabled={busy} accept={id==="project"?".json":".csv,.jsonl,.ndjson"}
      onChange={e=>{setFiles({...files,[id]:e.target.files?.[0]});fail("")}}/>
  </label>
  async function submit(){
    fail("");work(true)
    try{
      if(mode==="open")load(decodeProject(await readFile(files.project!)),true)
      else {
        const start=parseRows(await readFile(files.start!))
        const check=files.check?parseRows(await readFile(files.check)):[]
        const extras=add?studioRows():files.extras?parseRows(await readFile(files.extras)):[]
        if(add&&labels(start).join("|")!==labels(extras).join("|"))throw Error("The sample uses account, billing, delivery, refund and technical. Uncheck the sample option for your own tags.")
        load(validate({start,check,extras,include:extras.length>0,feedback:[]}),false)
      }
    }catch(e){fail(message(e));work(false)}
  }
  return <Drawer title="Your project" open onClose={close} busy={busy} footer={<>
    {error&&<Notice>{error}</Notice>}
    <small>Opening a project replaces this tab’s work. Save a copy first if you want to return to it.</small>
    <button className="key primary" disabled={busy||!files[mode==="open"?"project":"start"]} onClick={submit}>{busy?"Working…":mode==="open"?"Open project":"Review examples"}<ArrowRight/></button>
  </>}>
    <div className="ib-tabs">{(["new","open"] as const).map(k=><button key={k} disabled={busy} onClick={()=>{if(k!==mode){setMode(k);setFiles({});setAdd(false);fail("")}}} aria-pressed={mode===k}>
      {k==="new"?<><Upload/>New data</>:<><FolderOpen/>Saved project</>}</button>)}</div>
    {mode==="open"?<><p>Choose a Studio project saved as JSON. Studio rebuilds the classifier locally from your examples and decisions.</p>{select("project","Studio project",true)}</>:<>
      <p>Start with a few examples of each tag. Use a CSV or JSONL file with <b>text</b> and <b>label</b>. Add a <b>group</b> column to identify related conversations.</p>
      <div className="ib-template"><code>text,label<br/>My invoice is wrong,billing<br/>Where is my order?,delivery</code>
        <button className="quiet" onClick={()=>download('text,label\n"My invoice is wrong",billing\n"Where is my order?",delivery\n',"example.csv")}><Download/>Example CSV</button></div>
      {select("start","Starting examples",true)}
      {select("check","Separate check examples")}
      <small>Use conversations the model hasn’t seen. Without these, you can still tag messages. Studio won’t report an accuracy score.</small>
      <details className="ib-optional"><summary>Compare with extra examples</summary>
        <p>Use extra labeled practice data with the same tags. It will train the second classifier only.</p>
        {!add&&select("extras","Extra examples")}
        {studioRows().length>0&&<label className="ib-choice"><input type="checkbox" checked={add} disabled={busy} onChange={e=>{setAdd(e.target.checked);setFiles({...files,extras:undefined});fail("")}}/>Use 50 synthetic Studio chats instead. These cover account, billing, delivery, refund and technical only.</label>}
      </details>
      <small>2–12 tags · Up to 1,000 rows and 300,000 characters total. Files stay in this tab.</small>
    </>}
  </Drawer>
}

export function Batch({predict,revision,project,learn,onQueue}:{predict:Predictor;revision:string;project:Project;learn:(row:Row)=>void;onQueue:(size:number)=>void}){
  const [file,set]=useState<{rows:Row[];name:string}>({rows:[],name:""})
  const [error,fail]=useState(""),[working,work]=useState(false)
  const [editing,edit]=useState(false),[skipped,skip]=useState<number[]>([])
  const [pick,choose]=useState<{i:number;label:string}|null>(null)
  const results=useMemo(()=>{
    const matches=batchMatches(project,file.rows)
    return file.rows.map((row,i)=>({row,i,match:matches[i],...predict(row.text)}))
  },[file,project,predict])
  const queue=results.filter(r=>r.match.kind==="new")
  const review=queue.filter(r=>!skipped.includes(r.i)).sort((a,b)=>a.margin-b.margin||a.i-b.i)
  const selected=pick&&review.find(r=>r.i===pick.i)
  const next=selected||review[0]
  const label=selected&&pick?pick.label:next?.label
  const held=results.filter(r=>r.match.kind==="held-out").length
  const done=results.filter(r=>r.match.kind==="known").length
  const ignored=results.length-queue.length-done-held
  const passed=queue.length-review.length
  useEffect(()=>{
    if(pick&&!selected){
      choose(null)
      fail("The example you were editing changed. Your pending selection was cleared. Check the next row before confirming.")
    }
  },[pick,selected])
  async function run(f:File) {
    if(file.rows.length&&queue.length&&!window.confirm("Replace this review queue? Only confirmed tags are kept in the project."))return
    work(true);fail("")
    try{
      const rows=parseRows(await readFile(f),false)
      set({rows,name:f.name});skip([]);edit(false);choose(null);onQueue(rows.length)
    }catch(e){fail(message(e))}finally{work(false)}
  }
  function saveTag(){
    try{
      learn({...next.row,label})
      choose(null);fail("")
    }catch(e){fail(message(e))}
  }
  function exportRows(){
    try{
      const rows=results.map(r=>{
        const state=r.match.kind!=="new"?r.match.kind:skipped.includes(r.i)?"skipped":r.label?"suggested":"needs-review"
        return JSON.stringify({...r.row,label:undefined,suggestion:r.match.kind==="known"||r.match.kind==="new"?r.label||null:null,
          previouslyTagged:r.match.kind==="known",reviewStatus:state,duplicateOf:"duplicateOf" in r.match?r.match.duplicateOf:undefined,model:revision||null})
      })
      download(rows.join("\n")+"\n","suggestions.jsonl")
      fail("")
    }catch(e){fail(message(e))}
  }
  return <div className="ib-batch">
    <label className="ib-file"><strong>Choose a CSV or JSONL file</strong><small>One conversation per row in a text column. Only confirmed tags train the model.</small>
      <input aria-label="Conversations to tag" disabled={working} type="file" accept=".jsonl,.ndjson,.csv" onChange={e=>{const f=e.target.files?.[0];e.target.value="";if(f)void run(f)}}/></label>
    {error&&<Notice>{error}</Notice>}
    {working&&<small role="status">Reading conversations…</small>}
    {results.length>0&&<>
      <small className="ib-filename">{file.name} · {plural(results.length,"row")}</small>
      <strong role="status">{review.length} to review · {done} in training · {passed} skipped</strong>
      {!!held&&<small>{held} kept out for overlap with your check data.</small>}
      {!!ignored&&<small>{ignored} set aside as duplicate or inactive practice examples.</small>}
      {editing&&next?<div className="ib-review-file">
        <div className="between"><h3>Check a tag</h3><button className="quiet" onClick={()=>edit(false)}>Done</button></div>
        <small>Row {next.i+1} of {results.length} · {next.label?title(next.label)+" leads "+title(next.other):next.tied?"Two tags tied":"No familiar words"}</small>
        <p>{next.row.text}</p>
        <select aria-label="Confirm batch tag" value={label} onChange={e=>choose({i:next.i,label:e.target.value})}>
          <option value="" disabled>Choose a tag</option>
          {labels(project.start).map(t=><option value={t} key={t}>{title(t)}</option>)}
        </select>
        <div className="ib-actions"><button className="key" onClick={saveTag} disabled={!label||working}><Check/>Confirm tag</button>
          <button className="quiet" disabled={working} onClick={()=>{choose(null);fail("");skip([...skipped,next.i])}}>Skip</button></div>
        <small>Each confirmation updates the queue. We show missing suggestions and close calls first.</small>
      </div>:<>
        {results.slice(0,3).map(r=><div key={r.i} className="ib-batchrow"><span>{r.row.text}</span><b>{r.match.kind==="held-out"?"Check data":r.match.kind==="inactive"?"Inactive":r.match.kind==="duplicate"?"Duplicate":title(r.label)}</b></div>)}
        {!!next&&<button className="key" disabled={working} onClick={()=>edit(true)}>{pick?"Resume review":"Review uncertain tags"} <ArrowRight/></button>}
      </>}
      {!!passed&&<button className="quiet" disabled={working} onClick={()=>{skip([]);fail("");edit(true)}}>Revisit skipped rows</button>}
      <button className="key primary" disabled={working} onClick={exportRows}><Download/>Save suggestions</button>
      <small>Exports every row in file order with its review status. The queue stays in this tab.</small>
    </>}
  </div>
}

export function Review({project,apply,close}:{project:Project;apply:(p:Project)=>void;close:()=>void}){
  const [rows,set]=useState(project.extras), [idx,move]=useState(()=>nextReview(project.extras))
  const [choice,pick]=useState(""),[error,fail]=useState("")
  const row=rows[idx], count=rows.filter(available).length, pending=rows.filter(r=>r.pending).length
  const dirty=rows!==project.extras, changed=!!choice&&choice!==row.label
  function go(i:number){move(i);pick("");fail("")}
  function decide(excluded:boolean){
    const next=rows.map((r,i)=>i!==idx?r:{...r,label:excluded?r.label:choice||r.label,excluded,reviewed:true,pending:false})
    set(next)
    go(nextReview(next,idx))
  }
  function finish(){
    if(!changed&&!dirty||window.confirm("Discard the practice edits you haven’t applied?"))close()
  }
  return <Drawer title="Review practice examples" open onClose={finish} footer={<>
    <small>{rows.filter(r=>r.reviewed).length} reviewed · {count} available{pending?" · "+pending+" awaiting approval":""}. {project.include?"Labeled practice rows stay in training unless excluded.":"Practice is off. Turn it on after applying to train with these rows."}</small>
    {error&&<Notice>{error}</Notice>}
    <button className="key primary" disabled={changed||!dirty} onClick={()=>{try{apply({...project,extras:rows})}catch(e){fail(message(e))}}}>Apply changes<ArrowRight/></button></>}>
    <div className="between"><button aria-label="Previous conversation" className="key" disabled={!idx||changed} onClick={()=>go(idx-1)}><ChevronLeft/></button>
      <strong>{idx+1} of {rows.length} · {row.pending?"Awaiting approval":row.excluded?"Excluded":row.reviewed?"Reviewed":"Labeled"}</strong>
      <button aria-label="Next conversation" className="key" disabled={idx===rows.length-1||changed} onClick={()=>go(idx+1)}><ChevronRight/></button></div>
    <p className="ib-chat">{row.text}</p>
    <label className="ib-file"><strong>Which tag fits?</strong>
      <select value={choice||row.label} onChange={e=>pick(e.target.value)}>{labels(project.start).map(t=><option key={t} value={t}>{title(t)}</option>)}</select></label>
    <div className="ib-actions"><button className="key" onClick={()=>decide(false)}><Check/>Keep tag</button>
      {changed?<button className="quiet" onClick={()=>pick("")}>Cancel change</button>:<button className="quiet" onClick={()=>decide(true)}>Exclude example</button>}</div>
    <small>{changed?"Keep the new tag or cancel this change to continue.":"Keep or exclude examples, then apply once. Fresh suggestions stay out until you keep them."}</small>
  </Drawer>
}

export function Compare({changes,names,close}:{changes:Change[];names:string[];close:()=>void}){
  const [filter,set]=useState("changed")
  const options=[["changed","Changed"],["won","Fixed"],["lost","New errors"],["wrong","All errors"],["all","All"]]
  const filtered=changes.filter(({row,before,after})=>filter==="all"|| (filter==="wrong"?after!==row.label:before!==after&&
    (filter==="changed"||(filter==="won"?after===row.label:before===row.label))))
  return <Drawer title="Check the predictions" open onClose={close}>
    <p>These conversations stay out of training. Each match uses the reference tag in the check file. After repeated edits, use fresh examples to check your results.</p>
    <details className="ib-optional"><summary>Matches by reference tag</summary>
      <table className="ib-summary"><thead><tr><th>Tag</th><th>Checks</th><th>Start</th><th>Now</th></tr></thead><tbody>
        {names.map(tag=>{
          const rows=changes.filter(c=>c.row.label===tag)
          return <tr key={tag}><th>{title(tag)}</th><td>{rows.length}</td>
            <td>{rows.length?rows.filter(c=>c.before===tag).length:"—"}</td>
            <td>{rows.length?rows.filter(c=>c.after===tag).length:"—"}</td></tr>
        })}
      </tbody></table></details>
    <div className="ib-tabs">{options.map(([id,name])=><button key={id} aria-pressed={id===filter} onClick={()=>set(id)}>{name}</button>)}</div>
    <strong>{plural(filtered.length,"conversation")}</strong>
    {filtered.map(({row,before,after},idx)=><section key={idx} className="ib-case">
      <div><FileText/>Reference · {title(row.label)}</div>
      <p className="ib-chat">{row.text}</p>
      <small>Starting model → Current model</small>
      <strong className={after===row.label?"ib-good":"ib-miss"}>{title(before)} → {title(after)}</strong>
    </section>)}
    {!filtered.length&&<p>No conversations in this view. Choose All to see the full check set.</p>}
  </Drawer>
}
