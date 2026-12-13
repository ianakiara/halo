import { describe, expect, it } from "vitest";
import { startingAnswers } from "../QualityStudio";
const labels={category:"refund",action:"request_information",urgency:"2",needs_human:"true",churn_risk:"2"};
const rows=[{id:"a",labels,peer:{...labels,churn_risk:"0"}},{id:"b",labels,peer:null}];
describe("Two endings",()=>{
  it("requires explicit decisions for disagreements and single-source rows",()=>{
    const initial=startingAnswers({rows,change:{}} as unknown as Parameters<typeof startingAnswers>[0]);
    expect(initial.a).toEqual({...labels,churn_risk:""});
    expect(Object.values(initial.b)).toEqual(["","","","",""]);
  });
  it("preserves a saved override and the other branch on revisit",()=>{
    const answers={a:{...labels,churn_risk:"1"},b:{...labels,urgency:"1"}};
    expect(startingAnswers({rows,change:{answers}} as unknown as Parameters<typeof startingAnswers>[0])).toEqual(answers);
  });
});
