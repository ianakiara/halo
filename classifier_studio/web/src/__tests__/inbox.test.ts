import {describe, expect, it} from "vitest"
import {fit} from "../inbox/fit"
import {demo,studioRows,decodeProject,encodeProject,parseRows,training,validate} from "../inbox/data"
import {sample as sample} from "../examples"
import expected from "./inbox-parity.json"

describe("Support tagger",()=>{
  it.skipIf(!sample.start.length)("checks every development prediction against independent Python fits",()=>{
    const p=validate(demo())
    for(const key of ["20","20+50","20+100"] as const){
      const run=fit(key==="20"?p.start:key==="20+50"?training(p):p.start.concat(sample.extras))
      const preds=p.check.map(r=>run(r.text))
      expect(preds.every(x=>!x.known)).toBe(true)
      expect(preds.map(x=>x.label)).toEqual(expected[key])
    }
  })
  it.skipIf(!sample.start.length)("keeps projects, corrections and exclusions stable through reload",()=>{
    const p=demo()
    p.extras[2].excluded=true
    p.feedback.push({text:"The invoice is wrong since our last renewal",label:"billing"})
    const restored=decodeProject(encodeProject(p))
    expect(training(restored).length).toBe(70)
    expect(training(restored).map(r=>r.text)).not.toContain(studioRows()[2].text)
    expect(fit(training(restored))(p.feedback[0].text).known).toBe(true)
    restored.include=false
    expect(training(restored)).toHaveLength(21)
    expect(()=>decodeProject("{}")).toThrow()
  })
  it.skipIf(!sample.start.length)("keeps check examples, groups, close copies and new tags out of training",()=>{
    const p=demo(), target=p.check[0]
    for(const text of [target.text.toUpperCase(),target.text+" a tiny edit",target.text.split("\n")[0]+"\nSupport: different followup"]){
      expect(()=>validate({...p,feedback:[{...target,text}]})).toThrow()
    }
    expect(()=>validate({...p,check:[{...target,label:"absent"}]})).toThrow()
    expect(()=>validate({...p,check:[{...target,group:"same"}],start:p.start.map(r=>({...r,group:"same"}))})).toThrow()
  })
  it("reads quoted CSV and JSONL and rejects ambiguous files",()=>{
    const rows=parseRows('text,label,group\r\n"I said ""stop"",\nplease",Cancel,t1\r\n"thank you",Thanks,t2')
    expect(rows[0]).toEqual({text:'I said "stop",\nplease',label:"cancel",group:"t1"})
    expect(parseRows(rows.map(r=>JSON.stringify(r)).join("\n"))).toEqual(rows)
    expect(parseRows("text\njust this",false)[0].text).toBe("just this")
    expect(()=>parseRows("text\nmissing tag")).toThrow()
    expect(()=>parseRows("label,text\ncharge,extra,comma")).toThrow()
    expect(()=>parseRows("")).toThrow()
    expect(()=>parseRows('{"text":"hello"}')).toThrow()
    expect(()=>fit([rows[0]])).toThrow()
    expect(fit(rows)("zzunknown").label).toBe("")
  })
})
