import {describe,expect,it} from "vitest"
import {decodeProject,encodeProject,training,validate,withTag} from "../inbox/data"
import {fit,labels} from "../inbox/fit"
import {starterProject} from "../traces/starter"

describe("Fictional support exercise",()=>{
  it("uses all five training topics and records no invented predictions",()=>{
    const p=starterProject()
    expect(p.report).toMatchObject({synthetic:true,mode:"reference"})
    expect(p.start).toHaveLength(37)
    expect(p.check).toHaveLength(13)
    expect(labels(p.start)).toEqual(["account","billing","delivery","refund","technical"])
    expect(labels(p.check)).toEqual(labels(p.start))
    expect([...p.history!.start,...p.report!.check].every(r=>r.previous===null)).toBe(true)
    expect(new Set([...p.start,...p.check].map(r=>r.group)).size).toBe(50)
    expect(starterProject()).toEqual(p)
  })

  it("fits a browser model and preserves the test set when correcting a training label",()=>{
    const p=starterProject()
    const prediction=fit(training(p))("My order shipped but the package is missing. Check my delivery address.")
    expect(prediction.label).toBe("delivery")
    expect(prediction.known).toBe(false)
    const edited=withTag(p,{...p.start[0],label:"refund"})
    const loaded=decodeProject(encodeProject(edited))
    expect(loaded.start[0].label).toBe("refund")
    expect(loaded.report).toEqual(p.report)
    expect(loaded.check).toEqual(p.check)
    expect(loaded.history).toEqual(p.history)
    expect(()=>withTag(loaded,loaded.check[0])).toThrow(/overlaps/)
  })

  it("keeps suggestions out until review and excludes checks from the training export",()=>{
    const p=starterProject()
    const draft={text:"A replacement card arrived but I still need my membership fee reversed.",label:"refund",pending:true}
    const waiting=validate({...p,extras:[draft]})
    expect(training(waiting)).toEqual(p.start)
    const accepted=validate({...waiting,extras:[{...draft,pending:false,reviewed:true}]})
    const rows=training(decodeProject(encodeProject(accepted)))
    expect(rows).toHaveLength(38)
    expect(rows.some(r=>r.text===draft.text)).toBe(true)
    expect(rows.some(r=>p.check.some(c=>c.text===r.text))).toBe(false)
  })
})
