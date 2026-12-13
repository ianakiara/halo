import {fit} from "../inbox/fit"
import {training,type Project} from "../inbox/data"
import {validateTraceReport,type TraceReport} from "./split"

export function compareTraces(project:Project,report:TraceReport){
  const {check,mode}=validateTraceReport(project,report)
  const rows=training(project), initial=fit(project.start)
  const updated=rows.length!==project.start.length
  const current=updated?fit(rows):initial
  const scores=check.map(({id,label,previous,text})=>({
    id,label,previous,initial:initial(text).label,current:current(text).label
  }))
  const paired=scores.filter(s=>s.previous!==null)
  // Never fill a missing baseline with a correct label or silently change the score denominator.
  const matched=paired.length?paired:scores
  const count=(key:"current"|"initial"|"previous")=>matched.filter(s=>s[key]===s.label).length
  const vsPrevious=mode==="reference"&&paired.length>0
  return {
    scores,n:matched.length,paired:paired.length,updated,training:rows.length,
    previous:vsPrevious?count("previous"):null,current:count("current"),initial:count("initial"),
    gained:vsPrevious?paired.filter(s=>s.previous!==s.label&&s.current===s.label).length:null,
    lost:vsPrevious?paired.filter(s=>s.previous===s.label&&s.current!==s.label).length:null,
    abstained:matched.filter(s=>!s.current).length,
  }
}
