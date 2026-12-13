import {describe,expect,it} from "vitest"
import {chooseAdapter,demoAdapter,matchingRuns,recipeFor,type Model} from "../qwenModels"
import {writerStatus} from "../writerBudget"

const model=(id:string,fingerprint="A"):Model=>({id,title:id,fingerprint,labels:["a","b"]})
const head=model("a".repeat(32)),words=model("word-"+"b".repeat(32))
const builtin=model("sft-import44"),other=model("studio70","B")

describe("Saved Qwen adapters",()=>{
  it("separates both recipes on old and updated services",()=>{
    expect(recipeFor(words)).toBe("words")
    expect(recipeFor(builtin)).toBe("words")
    expect(recipeFor(head)).toBe("classifier")
    expect(recipeFor({id:"personal",recipe:"words"})).toBe("words")
    expect(matchingRuns([head,other,words],"A","words")).toEqual([words])
    expect(matchingRuns([head,other,words],"A","classifier")).toEqual([head])
  })
  it("pins each demo to its requested recipe and training rows",()=>{
    for(const [query,n,w,c] of [
      ["batch=starter",20,"sft-public20","starter20"],
      ["batch=reviewed",22,"sft-reviewed22","reviewed22"],
      ["example=44",44,"sft-import44","direct"],
      ["example=46",46,"sft-import46","practice"],
    ] as const){
      const params=new URLSearchParams(query)
      expect(demoAdapter(params,n,"words")).toBe(w)
      expect(demoAdapter(params,n,"classifier")).toBe(c)
      expect(demoAdapter(params,n+1,"words")).toBeUndefined()
      const candidates=[words,head,other,model(c),model(w)]
      expect(chooseAdapter(candidates,"A",null,"words",w)?.id).toBe(w)
      expect(chooseAdapter(candidates,"A",null,"classifier",c)?.id).toBe(c)
      expect(chooseAdapter(candidates,"B",null,"words",w)).toBeUndefined()
      expect(chooseAdapter([words,model(c),other],"A",null,"words",w)).toBeUndefined()
    }
  })
  it("does not substitute another method, project, or arbitrarily selected saved run",()=>{
    expect(chooseAdapter([head,other],"A",null,"words")).toBeUndefined()
    expect(chooseAdapter([words,builtin],"A",null,"words")).toBeUndefined()
    expect(chooseAdapter([words],"A","missing","words")).toBeUndefined()
    expect(chooseAdapter([head,other],"A","","classifier")).toBeUndefined()
    expect(chooseAdapter([head,other],"A",null,"classifier")).toEqual(head)
    expect(chooseAdapter([head,other],"A","studio70","classifier")).toEqual(other)
  })
})

describe("Fictional support writer availability",()=>{
  const service={ready:true,profile:{models:[
    {family:"A",cents:1},{family:"A",cents:1},{family:"B",cents:4}
  ]},remaining:{chat:2,usd:0.05}}
  it("requires the cheapest legal cross-family pair and enough calls even for a legacy service",()=>{
    expect(writerStatus(service)).toMatchObject({ready:true,minimum:{chat:2,usd:0.05}})
    for(const remaining of [{chat:1,usd:1},{chat:12,usd:0.04}])
      expect(writerStatus({...service,remaining})).toMatchObject({reason:"allowance",ready:false})
  })
  it("keeps paused, offline and busy states separate",()=>{
    expect(writerStatus({...service,blocked:true}).reason).toBe("paused")
    expect(writerStatus({...service,connected:false}).reason).toBe("offline")
    expect(writerStatus({...service,busy:true}).reason).toBe("busy")
    expect(writerStatus({...service,ready:false}).ready).toBe(false)
  })
})
