import {hasStudy} from "../examples"
import {describe,expect,it} from "vitest"
import {fit} from "../inbox/fit"
import {batchMatches,decodeProject,demo,encodeProject,indexProject,nextReview,parseRows,studioRows,training,validate,withTag,type Project} from "../inbox/data"

function few():Project {
  return {
    start:[{text:"Open this invoice",label:"billing",group:"alpha"},{text:"Pay my invoice",label:"billing"},{text:"Track a package",label:"shipping"}],
    extras:[],feedback:[],include:true,check:[{text:"Customer: Where is that parcel?\nAgent: I'll look.",label:"shipping",group:"parcel-5"}],
  }
}
describe("A few labels and a review queue",()=>{
  it.skipIf(!hasStudy)("gives every demo and import independent rows",()=>{
    const p=demo()
    p.start[0].text="Edited"
    p.extras[0].excluded=true
    p.check[0].label="wrong"
    expect(demo().start[0].text).not.toBe("Edited")
    expect(demo().check[0].label).not.toBe("wrong")
    expect(studioRows()[0]).not.toHaveProperty("excluded")
    const project=few()
    const loaded=validate(project)
    project.start[0].label="changed"
    expect(loaded.start[0].label).toBe("billing")
  })
  it("keeps pending and excluded examples out after a save and a toggle",()=>{
    const p=few()
    p.extras=[
      {text:"Find a late parcel",label:"shipping",pending:true},
      {text:"Card statement unpaid",label:"billing",excluded:true,reviewed:true},
      {text:"What does this fee mean?",label:"billing"},
    ]
    const raw=encodeProject(p)
    expect(JSON.parse(raw).format).toBe("studio-tags/v2")
    const loaded=decodeProject(raw)
    expect(training(loaded)).toEqual([...p.start,p.extras[2]])
    expect(training({...loaded,include:false})).toEqual(p.start)
    expect(indexProject(loaded)(p.extras[0]).kind).toBe("inactive")
    expect(nextReview(loaded.extras,1)).toBe(0)
    loaded.extras[0]={...loaded.extras[0],pending:false,reviewed:true,label:"billing"}
    expect(nextReview(loaded.extras,0)).toBe(2)
    expect(training(decodeProject(encodeProject(loaded)))).toHaveLength(5)
    expect(fit(training(loaded))(p.extras[0].text).label).toBe("billing")
  })
  it("rejects ambiguous review flags and malformed or conflicting project data",()=>{
    const p=few(), row={text:"Delivery rescheduled",label:"shipping"}
    const project=JSON.parse(encodeProject(p))
    expect(project.format).toBe("studio-tags/v1")
    for(const flags of [{pending:true,reviewed:true},{pending:true,excluded:true},{pending:"false"},{excluded:1},{reviewed:null}]){
      expect(()=>decodeProject(JSON.stringify({...project,extras:[{...row,...flags}]}))).toThrow()
    }
    expect(()=>validate({...p,feedback:[{...row,text:" "}] })).toThrow()
    expect(()=>parseRows(JSON.stringify({...row,pending:true}))).toThrow(/pending/)
    expect(()=>fit([p.start[0],{...p.start[0],label:"shipping"}])).toThrow(/repeats/)
    expect(()=>validate({...p,feedback:[{...row,text:"OPEN this INVOICE!"}] })).toThrow(/Conflicting/)
    expect(()=>validate({...p,extras:[{...row,text:"Track package"}]})).toThrow(/Duplicate/)
  })
  it("updates an existing tag in place and preserves its original ID and text",()=>{
    const p=few(), input={text:"My order arrived late",label:"billing",group:"o-88"}
    const saved=withTag(p,input), corrected=withTag(saved,{text:"MY ORDER  ARRIVED LATE",label:"shipping"})
    expect(saved.feedback).toEqual([input])
    expect(corrected.feedback).toEqual([{...input,label:"shipping"}])
    expect(training(corrected)).toHaveLength(4)
    const reopened=decodeProject(encodeProject(corrected))
    expect(fit(training(reopened))(input.text)).toMatchObject({known:true,label:"shipping"})
    expect(()=>withTag(p,{...p.start[2],label:"billing"})).toThrow(/one starting/)
    expect(withTag(p,{...p.start[0],label:"shipping"}).start[0].group).toBe("alpha")
    const practice=withTag({...p,extras:[input]},{...input,label:"shipping"})
    expect(practice.feedback).toEqual([])
    expect(practice.extras[0]).toMatchObject({reviewed:true,label:"shipping",group:"o-88"})
  })
  it("holds out related groups, alternate endings and repeated check rows",()=>{
    const p=few()
    const related=[
      {text:"Change delivery address",label:"shipping",group:"PARCEL-5"},
      {text:"User: where IS that parcel...\r\n  Assistant: New ending",label:"shipping"},
      {text:"Where is that parcel?",label:"shipping"},
      {text:"Where is that parcel again?",label:"shipping"},
      {...p.check[0],group:undefined,text:p.check[0].text+" Yes."},
    ]
    for(const row of related){
      expect(indexProject(p)(row).kind).toBe("held-out")
      expect(()=>validate({...p,feedback:[row]})).toThrow(/check/)
      expect(()=>withTag(p,row)).toThrow()
      expect(()=>validate({...p,check:p.check.concat(row)})).toThrow()
    }
  })
  it("preserves file positions and blocks a duplicate of a held-out group",()=>{
    const p=few(), label=""
    const rows=[
      {text:"Watch my shipment",label},{text:"Watch MY shipment!",label},
      {text:"Another issue",label},{text:"Another issue",label,group:"parcel-5"},
      {...p.start[0],label},{text:"OPEN THIS INVOICE!",label}
    ]
    const matches=batchMatches(p,rows)
    expect(matches.map(r=>r.kind)).toEqual(["new","duplicate","held-out","held-out","known","duplicate"])
    expect(matches[1]).toMatchObject({duplicateOf:1})
    const after=withTag(p,{...rows[0],label:"shipping"})
    expect(batchMatches(after,rows).map(r=>r.kind)).toEqual(["known","duplicate","held-out","held-out","known","duplicate"])
  })
  it("asks for a tag on both tied and unfamiliar messages",()=>{
    const model=fit([{text:"ask billing",label:"a"},{text:"ask delivery",label:"b"}])
    expect(model("ask")).toMatchObject({label:"",tied:true})
    expect(model("unseen")).toMatchObject({label:"",tied:false})
    expect(model("Ask   delivery")).toMatchObject({label:"b",known:true})
  })
  it("rejects stray CSV quotes, unusable words and files over the local text cap",()=>{
    for(const data of ['text,label\n"hi"junk,yes','text,label\nh"i",yes',"text,label\na b c,yes"])expect(()=>parseRows(data)).toThrow()
    expect(()=>parseRows("text\n"+("ff".repeat(3000)+"\n").repeat(51),false)).toThrow(/300,000/)
  })
})
