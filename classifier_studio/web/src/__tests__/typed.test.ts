import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ExampleDetail, ResultsDetail } from "../TypedStudio";
describe("Typed result presentation", () => {
  it("describes the sample as a training conversation and prints the most likely answers", () => {
    const html=renderToStaticMarkup(createElement(ExampleDetail,{sample:{
      split:"studio-train",state:{thread:[{role:"customer",text:"A training-only chat"}]},
      prompted:{needs_human:{probabilities:{false:0.8,true:0.2}},urgency:{probabilities:{"1":1}}},
      ensemble:{needs_human:{probabilities:{false:0.1,true:0.9}},urgency:{probabilities:{"3":1}}}
    }}));
    for(const text of ["separate from the 100 test cases","A training-only chat","80.0%","90.0%","Routine","Today","Needs a person"]){
      expect(html).toContain(text)
    }
  });
  it("uses the mean of seed accuracies, even if the ensemble scores higher", () => {
    const metric=(value:number)=>({by_question:{"customer_service/churn_risk":{strict_accuracy:value}}});
    const contrast={outcome:"null" as const,delta:-0.1,ci95:[-0.3,0.1] as [number,number]};
    const html=renderToStaticMarkup(createElement(ResultsDetail,{score:{
      accuracy:{},n:20,seeds:[17,29,43],metrics:{prompted:metric(0.6),"app-ensemble":metric(1),
        "app-17":metric(0.3),"app-29":metric(0.5),"app-43":metric(0.7)},
      primary:contrast,secondary_matched_official:contrast
    }}));
    for(const text of ["Risk of leaving","50.0%","60.0%","-10.0","-30.0","+10.0"]){
      expect(html).toContain(text)
    }
    expect(html).not.toContain("100.0%");
  });
});
