import {afterEach,describe,expect,it,vi} from "vitest"
import {createHash} from "node:crypto"
import {benchmarkQwen} from "../QwenBenchmark"
import {training,type Project} from "../inbox/data"

const project:Project={
  start:[{text:"Account locked",label:"access"},{text:"Card statement",label:"billing"}],
  extras:[],feedback:[],include:false,
  check:[{text:"Reset my password",label:"access"},{text:"Review my invoice",label:"billing"},{text:"Login failed yesterday",label:"access"}]
}
const fingerprint=createHash("sha256").update(JSON.stringify(training(project).map(r=>[r.text,r.label]))).digest("hex")
const props={project,model:"chosen",fingerprint,previous:["billing","billing",null],synthetic:true}
const response={model:"chosen",fingerprint,ranking:["access","billing"],adapterSHA256:"a".repeat(64)}
const controller=()=>new AbortController()
function fake(outputs:unknown[]){
  const fetch=vi.fn(async (_url:string,_init:RequestInit)=>Response.json(outputs.shift()))
  vi.stubGlobal("fetch",fetch)
  return fetch
}
afterEach(()=>vi.unstubAllGlobals())

describe("Qwen checks on held-out traces",()=>{
  it("sends each check text once without tags or identifiers and compares only paired decisions",async()=>{
    const fetch=fake([response,response,response]),step=vi.fn()
    const result=await benchmarkQwen(props,controller().signal,step)
    expect(fetch.mock.calls.map(([url,init])=>[url,init.method,JSON.parse(String(init.body))])).toEqual(
      project.check.map(r=>["http://127.0.0.1:8788/api/qwen/predict","POST",{model:"chosen",text:r.text}]))
    expect(step.mock.calls).toEqual([[1],[2],[3]])
    expect(result.counts).toEqual({matches:2,n:3,paired:2,before:1,after:1,changed:2,fixed:1,regressed:1})
    expect(result.byTag[0]).toMatchObject({tag:"access",n:2,matches:2,paired:1,fixed:1,regressed:0})
    expect(result.byTag[1]).toMatchObject({tag:"billing",n:1,matches:0,paired:1,fixed:0,regressed:1})
    expect(result).toMatchObject({metric:"reference",synthetic:true})
    for(const r of project.check)expect(JSON.stringify(result)).not.toContain(r.text)
  })
  it("keeps agreement distinct from correctness and never uses the target as a baseline",async()=>{
    fake([response,response,response])
    const result=await benchmarkQwen({...props,agreement:true,previous:project.check.map(r=>r.label)},controller().signal,vi.fn())
    expect(result.metric).toBe("agreement")
    expect(result.counts).toMatchObject({n:3,matches:2,paired:0})
  })
  it("fails closed on a different adapter, fingerprint, model or invalid ranking",async()=>{
    for(const wrong of [{adapterSHA256:"b".repeat(64)},{adapterSHA256:""},{model:"wrong"},{fingerprint:null},{ranking:["billing","billing"]},{ranking:["access"]}]){
      const fetch=fake([response,{...response,...wrong},response])
      await expect(benchmarkQwen(props,controller().signal,vi.fn())).rejects.toThrow(/row 2/)
      expect(fetch).toHaveBeenCalledTimes(2)
    }
  })
  it("checks the input binding and split before sending any requests",async()=>{
    const fetch=fake([])
    for(const invalid of [{previous:[null]},{agreement:true},{fingerprint:"stale"},{project:{...project,check:[project.start[0]]}}]){
      await expect(benchmarkQwen({...props,...invalid},controller().signal,vi.fn())).rejects.toThrow()
    }
    expect(fetch).not.toHaveBeenCalled()
  })
  it("stops a cancelled run without a partial report",async()=>{
    const fetch=fake([response,response,response]),abort=controller()
    await expect(benchmarkQwen(props,abort.signal,()=>abort.abort())).rejects.toMatchObject({name:"AbortError"})
    expect(fetch).toHaveBeenCalledTimes(1)
  })
})
