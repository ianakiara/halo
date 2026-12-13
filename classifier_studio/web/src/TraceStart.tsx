import {useState} from "react"
import ImportTraces from "./traces/ImportTraces"
import {traceExample as exampleRows} from "./examples"
import {validate,type Project} from "./inbox/data"
import StudioInbox from "./StudioInbox"

import {parseTraces} from "./traces/parse"
import {prepareTraces} from "./traces/split"
import {reviewExample as reviewed} from "./examples"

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
  if(project)return <StudioInbox initial={project}/>
  return <ImportTraces exampleRows={exampleRows} exampleTitle={exampleRows.length?"OpenRouter · HY4 Flash decisions":undefined}
    onReady={(p,report)=>{open(validate({...p,report}));window.scrollTo(0,0)}}/>
}
