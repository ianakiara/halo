import {useEffect, useState} from "react"
import {ArrowRight, ChevronLeft, ChevronRight} from "lucide-react"
import {withTag, type Project} from "./data"
import {labels} from "./fit"
import {title} from "./Panels"

export const steps = [
  {name:"Review", hash:"#training-rows", title:"Review your examples"},
  {name:"Preview", hash:"#preview", title:"Try the browser model"},
  {name:"Train", hash:"#train-project", title:"Train Qwen with Halo"},
  {name:"Validate", hash:"#qwen", title:"Test your Qwen model"},
] as const
export type Step = typeof steps[number]["name"]

export function useStep() {
  const readStep = () => steps.find(s=>s.hash===location.hash) ?? steps[0]
  const [step, set] = useState(readStep)
  useEffect(()=>{
    function navigate() {
      set(readStep())
      requestAnimationFrame(()=>{
        if(location.hash==="#local-drafts"||location.hash==="#write"){
          const box=document.getElementById("local-drafts")
          if(box instanceof HTMLDetailsElement) box.open=true
          document.querySelector(location.hash)?.scrollIntoView({block:"start"})
        }else{
          document.getElementById("project-heading")?.focus({preventScroll:true})
          window.scrollTo(0,0)
        }
      })
    }
    const events=["hashchange","studio-open-qwen","studio-open-practice"]
    for(const e of events) window.addEventListener(e,navigate)
    navigate()
    return ()=>{for(const e of events) window.removeEventListener(e,navigate)}
  },[])
  return step
}

export function Progress({current}:{current:Step}) {
  return <nav className="project-steps" aria-label="Project steps">
    {steps.map(({name,hash},i)=><a key={name} aria-current={current===name?"step":undefined} href={hash}>
      <span>{i+1}</span>{name}
    </a>)}
  </nav>
}

type ReviewProps={project:Project;apply:(next:Project)=>void;fail:(reason:string)=>void}

export function StartingRows({project,apply,fail}:ReviewProps) {
  const {start} = project
  const [first,move]=useState(0)
  const tags=labels(start), length=5, last=Math.min(first+length,start.length)
  return <section className="review-list">
    <div className="between">
      <h2>Starting examples</h2>
      <small aria-live="polite">{first+1}–{last} of {start.length}</small>
    </div>
    {start.slice(first,last).map((row,i)=><label className="review-row" key={first+i}>
      <span>{row.text}</span>
      <select aria-label={"Label for example "+(first+i+1)} value={row.label} onChange={event=>{
        try{apply(withTag(project,{text:row.text,label:event.target.value}))}
        catch(e){fail(e instanceof Error?e.message:"Couldn’t update this label. Try again.")}
      }}>
        {tags.map(t=><option value={t} key={t}>{title(t)}</option>)}
      </select>
    </label>)}
    <div className="between">
      <button className="quiet" disabled={!first} onClick={()=>move(first-length)}><ChevronLeft/>Previous</button>
      <button className="quiet" disabled={last===start.length} onClick={()=>move(last)}>Next examples<ChevronRight/></button>
    </div>
  </section>
}

export function SplitSummary({counts,n,project}:{counts:{label:string;n:number}[];n:number;project:Project}) {
  const tests=project.check.length
  return <aside className="split-note">
    <h2>What the model learns</h2>
    <div className="tr-scale" aria-hidden="true"><span style={{width:100*n/(n+tests)+"%"}}/></div>
    <div className="tr-key"><span><b>{n}</b> to train</span><span><b>{tests}</b> to test</span></div>
    <p>{tests?"Studio keeps the test messages out of training. Use them to see how often the model matches "+
      (project.report?.mode==="agreement"?"earlier predictions.":"the expected label."):
      "This project has no test messages. To measure matches, open your data with a separate test file."}</p>
    <details>
      <summary>{counts.length} labels in training</summary>
      {counts.map(t=><div className="between" key={t.label}><span>{title(t.label)}</span><b>{t.n}</b></div>)}
    </details>
    <a className="key primary" href="#preview">Try the preview <ArrowRight/></a>
  </aside>
}
