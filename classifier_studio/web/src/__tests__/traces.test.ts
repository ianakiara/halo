import {describe,expect,it} from "vitest"
import {decodeProject,encodeProject,indexProject,training,validate} from "../inbox/data"
import {compareTraces} from "../traces/compare"
import {parseTraces} from "../traces/parse"
import {exampleCSV} from "../traces/sample"
import {traceExample as traceExample} from "../examples"
import {prepareTraces,validateTraceReport} from "../traces/split"

const original=(i:number)=>({
  task_id:"id-"+i,text:(i%2?"Billing":"Delivery")+" request number "+(100+i),
  prediction:i%3?"delivery":"billing",reference:i%2?"billing":"delivery"
})
const records=(n=50)=>Array.from({length:n},(_,i)=>original(i))
const lines=(rows:unknown[])=>rows.map(row=>JSON.stringify(row)).join("\n")
const read=(rows:unknown[])=>prepareTraces(parseTraces(lines(rows)))
function ready(rows:unknown[]=records()){
  const r=read(rows)
  if(!r.project||!r.report)throw Error(r.error)
  return {project:r.project,report:r.report}
}

describe("Import existing decisions",()=>{
  it("reads the supplied sample, escaped quotes, commas and multiline fields",()=>{
    const sample=prepareTraces(parseTraces(exampleCSV))
    expect(sample.count).toBe(50)
    expect(sample.report?.synthetic).toBe(true)
    expect(sample.project?.check).toHaveLength(13)
    const file=parseTraces('\uFEFFTask ID,Input,Previous Decision,Ground Truth\r\n01,"quoted ""words"",\r\nanother line",yes,no\r\n02,short')
    expect(file.defaults).toEqual({id:"task_id",input:"input",prediction:"previous_decision",reference:"ground_truth"})
    expect(file.rows[0].values.get("input")).toBe('quoted "words",\r\nanother line')
    expect(prepareTraces(file).excluded).toEqual([{line:3,reason:expect.stringMatching(/column count/i)}])
    expect(()=>parseTraces("id,decision,Decision\n01,x,y")).toThrow(/unique header/)
    expect(()=>parseTraces('task_id,text\n02,"unclosed')).toThrow(/quote/)
    expect(()=>parseTraces(exampleCSV.repeat(30))).toThrow(/1,000/)
  })
  it("uses the first user request, never system, tools, reasoning or later review",()=>{
    const data=records().map(({task_id,text,prediction,reference})=>({
      task:{id:task_id}, request:{messages:[
        {role:"system",content:"hidden system"},
        {role:"user",content:[{type:"reasoning",text:"hidden chain"},{type:"text",text}]},
        {role:"assistant",content:"hidden answer",reasoning:"hidden chain"},
        {role:"tool",content:"hidden tool"},
        {role:"user",content:"hidden review"}]},
      output:{decision:prediction,analysis:"hidden notes"},groundTruth:{label:reference},reasoning:"hidden reason",
    }))
    const {project,report}=ready(data)
    expect(report.mode).toBe("reference")
    expect(report.check.every(r=>r.previous!==null)).toBe(true)
    expect(JSON.stringify({project,report})).not.toContain("hidden")
    const expected=new Map(records().map(r=>[r.task_id,r.text]))
    expect([...project.start,...project.check].every(r=>r.text===expected.get(r.group!))).toBe(true)
  })
  it("reads nested completion tags and never promotes a model-sourced reference",()=>{
    const {project,report}=ready(records().map(({task_id,text,prediction,reference})=>({
      task_id,request:{body:{messages:[{role:"user",content:text}]}},reference,
      response:{body:{choices:[{message:{role:"assistant",content:JSON.stringify({decision:prediction,reasoning:"hidden"})}}]}}
    })))
    expect(report.check.every(r=>r.previous!==null)).toBe(true)
    expect(JSON.stringify({project,report})).not.toContain("hidden")
    const fromChat=ready(records().map(({task_id,text,prediction})=>({task_id,messages:[
      {role:"user",content:text},{role:"assistant",content:prediction,reasoning_content:"hidden"}
    ]})))
    expect(fromChat.report.mode).toBe("agreement")
    const pseudo=ready(records().map(({task_id,text,reference})=>({task_id,text,reference,reference_source:"previous model"})))
    expect(pseudo.report.mode).toBe("agreement")
    const noAnswer=parseTraces(lines([{task_id:"x",messages:[{role:"user",content:"I need help"},{role:"assistant",channel:"analysis",content:"secret"}]}]))
    expect(noAnswer.defaults.prediction).toBe("")
  })
  it("excludes malformed lines, missing IDs, hidden content and invalid labels with record numbers",()=>{
    const file=parseTraces(lines([...records(),{...original(50),task_id:""},
      {...original(51),task_id:1.25},{...original(52),text:"<think>private</think> yes"},
      {...original(53),reference:""}, {...original(54),text:"new message\nAssistant: approved"}])+"\n{broken")
    const r=prepareTraces(file)
    expect(r.excluded.map(x=>x.line)).toEqual([51,52,53,54,55,56])
    expect(r.count).toBe(50)
    expect(r.project?.start).toHaveLength(37)
    expect(read(records().map(({text,reference})=>({text,reference}))).error).toMatch(/task_id/)
  })
  it("requires 30 independent originals, supports 30 and recommends 50",()=>{
    expect(read(records(29)).error).toMatch(/minimum of 30.*50/)
    expect(read(records(30)).project?.check).toHaveLength(8)
    expect(read(records(40).map((r,i)=>({...r,group:i%20}))).count).toBe(20)
    expect(read(records().map((r,i)=>({...r,reference:i===0?"rare":"common"}))).error).toMatch(/two labels/)
  })
  it("uses stable task-ID ordering and keeps train and check disjoint with both labels represented",()=>{
    const {project,report}=ready(), reverse=ready(records().reverse())
    expect(reverse).toEqual({project,report})
    expect(project.start).toHaveLength(37)
    expect(project.check).toHaveLength(13)
    expect(new Set(project.start.map(r=>r.label)).size).toBe(2)
    expect(new Set(project.check.map(r=>r.label)).size).toBe(2)
    expect(project.start.every(r=>!project.check.some(c=>c.group===r.group))).toBe(true)
    expect(project.check.every(r=>indexProject(project)(r).kind==="held-out")).toBe(true)
    expect(()=>validate({...project,extras:[{...project.check[0],pending:true}]})).toThrow(/overlap/)
  })
  it("joins transitive metadata links, normalized duplicates and near-duplicates before sampling once",()=>{
    const rows:unknown[]=records(40)
    rows[0]={...original(0),case_id:"same-case"}
    rows[1]={...original(1),metadata:{case_id:"same-case",trace_id:"trace"}}
    rows[2]={...original(2),trace_id:"trace",conversation_id:"chat"}
    rows[3]={...original(3),conversation_id:"chat",family_id:"family"}
    rows[4]={...original(4),family_id:"family"}
    rows.push({...original(5),task_id:"copy",text:original(5).text.toUpperCase()+"!"})
    rows.push({...original(7),task_id:"more",text:original(7).text+" extended"})
    const r=read(rows)
    expect(r.count).toBe(36)
    expect(r.related).toHaveLength(6)
    expect([...r.project!.start,...r.project!.check].filter(row=>/^id-[0-4]$/.test(row.group!))).toHaveLength(1)
    expect(read([...records(29),original(0),original(1)]).project).toBeUndefined()
  })
  it("refuses conflicting duplicates instead of choosing the convenient answer",()=>{
    for(const record of [
      {...original(0),text:"Another input"}, {...original(0),task_id:"duplicate",reference:"billing"},
      {...original(0),task_id:"copy",prediction:"delivery"},
    ]){
      const r=read([...records(),record])
      expect(r.error).toMatch(/conflicting/)
      expect(r.project).toBeUndefined()
    }
  })
  it("never substitutes a previous decision for a missing reference",()=>{
    const r=read(records().map((r,i)=>i%2?{...r,reference:undefined}:r))
    expect(r.excluded).toHaveLength(25)
    expect(r.project).toBeUndefined()
    const only=records().map(({task_id,text,prediction})=>({task_id,input:{text},decision:prediction}))
    const {project,report}=ready(only)
    expect(report.mode).toBe("agreement")
    expect(report.check.every(r=>r.previous===r.label)).toBe(true)
    const s=compareTraces(project,report)
    expect(s.previous).toBeNull()
    expect(s.gained).toBeNull()
    expect(s.lost).toBeNull()
  })
  it("pairs only observed predictions and counts abstentions as non-matches",()=>{
    const all=ready(), missing=all.report.check[0].id
    const {project,report}=ready(records().map(r=>r.task_id===missing?{...r,prediction:null}:r))
    const scores=compareTraces(project,report)
    expect(scores.n).toBe(project.check.length-1)
    expect(scores.previous).toBe(report.check.filter(c=>c.label===c.previous).length)
    expect(scores.current).toBe(scores.scores.filter(c=>c.previous!==null&&c.current===c.label).length)
    expect(scores.gained!-scores.lost!).toBe(scores.current-scores.previous!)
    const missingAll=ready(records().map(({task_id,text,reference})=>({task_id,text,reference})))
    expect(compareTraces(missingAll.project,missingAll.report).previous).toBeNull()
    const unique=ready(records().map((r,i)=>({...r,text:"term"+i})))
    const abstain=compareTraces(unique.project,unique.report)
    expect(abstain.abstained).toBe(abstain.n)
    expect(abstain.current).toBe(0)
  })
  it("retains earlier training predictions through review without putting them in training rows",()=>{
    const source=records()
    const {project,report}=ready(source)
    const before=structuredClone(project.history!)
    expect(before.start).toEqual(project.start.map(r=>({
      id:r.group,previous:source.find(x=>x.task_id===r.group)!.prediction
    })))
    expect(before.start.some((r,i)=>r.previous!==project.start[i].label)).toBe(true)
    project.start[0].label=project.start[0].label==="billing"?"delivery":"billing"
    const restored=decodeProject(encodeProject(project))
    expect(restored.history).toEqual(before)
    expect(restored.report).toEqual(report)
    expect(training(restored).every(r=>!("previous" in r))).toBe(true)
    const missing=ready(source.map(r=>({...r,prediction:null})))
    expect(missing.project.history!.start.every(r=>r.previous===null)).toBe(true)
  })
  it.skipIf(!traceExample.length)("rejects misaligned history and retains the original report for older trace exports",()=>{
    const {project,report}=ready(traceExample)
    expect(report.binding).toBe("578274d6")
    expect(project.history!.start).toHaveLength(44)
    const exported=JSON.parse(encodeProject(project))
    expect(exported.format).toBe("studio-traces/v1")
    expect(exported.report).toEqual(report)
    for(const field of ["id","previous"]){
      const tampered=structuredClone(exported)
      tampered.history.start[0][field]="changed"
      expect(()=>decodeProject(JSON.stringify(tampered))).toThrow(/prior decisions/)
    }
    delete exported.history
    expect(decodeProject(JSON.stringify(exported))).toEqual({...project,history:undefined})
  })
  it("reopens paired scores after reviewing training rows and rejects stale or reordered checks",()=>{
    const {project,report}=ready()
    const p={...project,report,extras:[{text:"Order tracking status",label:"delivery",pending:true}]}
    const reopened=decodeProject(encodeProject(p))
    expect(reopened).toEqual(p)
    expect(training(reopened)).toHaveLength(project.start.length)
    const updated=validate({...reopened,extras:[{...p.extras[0],pending:false,reviewed:true}]})
    expect(compareTraces(updated,updated.report!).updated).toBe(true)
    const edited=structuredClone(p)
    edited.start[0].label=edited.start[0].label==="billing"?"delivery":"billing"
    expect(validateTraceReport(edited,report)).toEqual(report)
    for(const tamper of [
      (q:typeof p)=>{q.check.reverse()},
      (q:typeof p)=>{q.report.check[0].previous="different"},
      (q:typeof p)=>{q.start[0].text="replacement"},
      (q:typeof p)=>{q.check[0].label="replacement"},
      (q:typeof p)=>{q.report.mode="agreement"},
      (q:typeof p)=>{q.report.check.pop()},
    ]){
      const changed=structuredClone(p)
      tamper(changed)
      expect(()=>validateTraceReport(changed,changed.report)).toThrow()
      expect(()=>decodeProject(JSON.stringify({...changed,format:"studio-traces/v1"}))).toThrow()
    }
  })
})
