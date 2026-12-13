import {useEffect,useState} from "react"
import ImportTraces from "./traces/ImportTraces"
import {traceExample as exampleRows,reviewExample as reviewed} from "./examples"
import {validate,type Project} from "./inbox/data"
import {ImportPanel} from "./inbox/Panels"
import {Welcome} from "./StudioFrame"
import StudioInbox from "./StudioInbox"
import {parseTraces} from "./traces/parse"
import {prepareTraces} from "./traces/split"
import {starterProject} from "./traces/starter"

// Deep links replay the same import path as the file picker. Never auto-run inference.
function sample(){
  const n=new URLSearchParams(location.search).get("example")
  if(!exampleRows.length || (n!=="44"&&n!=="46"))return null
  const file=parseTraces(exampleRows.map(r=>JSON.stringify(r)).join("\n"),"demo.jsonl",true)
  const {project,report}=prepareTraces(file)
  if(!project||report?.binding!=="578274d6")return null
  return validate({...project,report,extras:n==="46"?reviewed:[]})
}

export default function TraceStart(){
  const [project,open]=useState<Project|null>(sample)
  const [panel,setPanel]=useState<"new"|"open"|null>(null)
  const [error,fail]=useState("")
  const [hash,setHash]=useState(location.hash)
  const importing=hash==="#import"||new URLSearchParams(location.search).get("study")==="traces"
  useEffect(()=>{
    function navigate(){setHash(location.hash);window.scrollTo(0,0)}
    window.addEventListener("hashchange",navigate)
    return ()=>window.removeEventListener("hashchange",navigate)
  },[])
  useEffect(()=>{
    if(!project)document.title=importing?"Import data · Classifier Studio":"Classifier Studio — Built on Halo"
  },[project,importing])
  function begin(next:Project){
    const checked=validate(next)
    history.replaceState(null,"",location.pathname+"#training-rows")
    open(checked)
    window.scrollTo(0,0)
  }
  function start(){
    try{begin(starterProject())}
    catch(e){fail(e instanceof Error?e.message:"Couldn’t open the example. Try importing a file.")}
  }
  if(project)return <StudioInbox initial={project}/>
  return <div className="studio">
    {importing?<ImportTraces exampleRows={exampleRows} exampleTitle={exampleRows.length?"OpenRouter · HY4 Flash decisions":undefined}
      openPanel={setPanel} onReady={(p,report)=>begin({...p,report})}/>:
      <Welcome start={start} open={()=>setPanel("open")}/>}
    {panel&&<ImportPanel initialMode={panel} close={()=>setPanel(null)} load={begin}/>}
    {error&&<p role="alert" className="tr-warn">{error}</p>}
  </div>
}
