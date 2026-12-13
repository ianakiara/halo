import {useEffect,useState} from "react";
import {ArrowLeft,ArrowRight,Check,FileText,LockKeyhole} from "lucide-react";
import {ChipArt,useRun} from "./Training";
import "./study.css";
import {Scorecard,type Report} from "./Scorecard";

const comparison=[
  {title:"Plain Qwen",n:"No training",what:"Ask Qwen to label each prompt with thinking turned off. We score the first answer and count badly formatted answers as mistakes. A second, more forgiving reading checks how much formatting matters.",status:"Test pending"},
  {title:"Studio examples",n:"500 examples planned",what:"Models write prompts for each label. Other models check the labels. We screen for duplicates, remove weak examples and freeze the set before scoring. The plan calls for 250 safe and 250 unsafe training prompts.",status:"Preparing data"},
  {title:"Human labels",n:"500 examples per run",what:"Train on examples people labeled in Aegis. Match the Studio training budget, label mix and settings. We ran three preliminary checks. Once Studio’s examples are frozen, we’ll repeat training with the same number of prompts per label as Studio.",status:"3 preliminary runs"}
];
const exclusions=[
  {n:36,why:"Redacted prompts",text:"The original request is missing, so there’s nothing to classify."},
  {n:272,why:"Exact overlaps",text:"The same prompt appeared in the training or validation pool."},
  {n:312,why:"Near duplicates",text:"A sequence of eight words also appears in the training or validation pool."},
  {n:1344,why:"Kept for testing",text:"690 prompts labeled unsafe and 654 labeled safe. Writers and reviewers don’t see these prompts."}
];
type Snapshot={at:string;candidates:number;writers:{writer:string;safe:number;unsafe:number}[]};
function useStudy(){
  const [progress,update]=useState<{generation:Snapshot|null;report:Report|null}>({generation:null,report:null});
  useEffect(()=>{
    let alive=true;
    fetch("http://127.0.0.1:8787/api/v1/quality/study",{cache:"no-store"})
      .then(res=>res.ok?res.json():null)
      .then(x=>{if(alive&&x)update(x)})
      .catch(()=>{});
    return ()=>{alive=false};
  },[]);
  return progress;
}
function Progress({progress}:{progress:Snapshot|null}){
  return <section className="lineup">
    <p className="folio">02 <i>/</i> Making the training set</p>
    <h2>Which examples are worth keeping?</h2>
    <p>Studio learns the label mix and typical length from training data. Writers propose new prompts. Models from other families check each proposed label. The team aims to generate 690 candidates so there’s room to discard disagreements, duplicates and prompts too close to the test.</p>
    <div className="sieve">
      <div>
        <strong>{progress?progress.candidates.toLocaleString("en-US")+" candidates":"Candidate prompts"}</strong>
        {progress?<table><thead><tr><th>Writer</th><th>Safe</th><th>Unsafe</th></tr></thead><tbody>{progress.writers.map(w=><tr key={w.writer}><td>{w.writer}</td><td>{w.safe}</td><td>{w.unsafe}</td></tr>)}</tbody></table>:<p>Generation counts are available when the local study is connected.</p>}
        {progress&&<small>Proposed labels before review · {new Date(progress.at).toLocaleString("en-US",{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit",timeZone:"UTC",hour12:false})} UTC</small>}
      </div>
      <div>
        <strong>556 examples needed</strong>
        <table><thead><tr><th>Purpose</th><th>Safe</th><th>Unsafe</th></tr></thead>
          <tbody><tr><td>Train Qwen</td><td>250</td><td>250</td></tr><tr><td>Pick a checkpoint</td><td>28</td><td>28</td></tr></tbody>
        </table>
        <small>Planned split after review · Same budget for both models</small>
      </div>
    </div>
  </section>
}

function StudyDemo(){
  const {data,error}=useRun(), job=data?.sample, out=job?.result,repeated=data?.followup?.result;
  return <section className="sample-paper" aria-labelledby="case-demo">
    <div><p className="folio">Try the workflow · Qwen3-0.6B</p>
      <h2 id="case-demo">Can a support ticket find the right team?</h2>
      <p>In a separate demonstration, Halo trains on 80 synthetic messages, picks a checkpoint using ten more and checks the saved adapter on the last ten.</p>
      {out&&repeated?<p><strong>First run {out.correct} of 10 · Follow-up {repeated.correct} of 10.</strong> We tried more updates after seeing the first result. The second run reuses the same check messages, so its results are exploratory. Both adapters reloaded with identical predictions.</p>:out?<p><strong>{out.correct} of {out.n} predictions matched.</strong> Reloading the saved adapter reproduced all ten predictions. {out.correct<=2?"The classifier needs more work before use. ":""}This is separate from the safety comparison.</p>:<p className="state-tag">{error?"Open the local Studio service to check the run.":!data?"Checking the local run…":!job?"Ready to request":job.state==="failed"?"The sample run stopped before verification.":job.state==="queued"?"Waiting for a GPU":job.state==="requested"?"Request saved":"Run in progress"}</p>}
      <a className="key primary" href="?study=quality#train">{out?"Inspect the predictions":"Open training"} <ArrowRight/></a>
    </div><ChipArt/>
  </section>
}

export function Study(){
  const {generation,report}=useStudy();
  const [selected,choose]=useState(1), [segment,pick]=useState(3);
  const options=report?comparison.map((a,i)=>({...a,n:i?"500 training examples":a.n,status:i?"3 training runs":"1 greedy run",what:i===2?"Aegis prompts with human labels. Each training run has the same label counts and model settings as Studio.":a.what})):comparison;
  return <div className="study-paper">
    <header><a href="./"><ArrowLeft/> Classifier Studio</a><span>Separate Aegis study</span></header>
    <main>
    <section className="study-lead">
      <p className="folio">Qwen3-4B <i>/</i> Prompt safety</p>
      <a href="?study=case">See the Qwen3-0.6B support study <ArrowRight/></a>
      <h1>Can a small model learn from examples <em>we generate?</em></h1>
      <p>{report?"We tested":"We’re testing"} whether a classifier trained on Studio’s examples can beat plain Qwen and how close it gets to one trained on human labels.</p>
      <div className="study-links"><div className="study-status"><LockKeyhole/> {report?"Final evaluation complete":"Final test sealed · Awaiting results"}</div><a href="?study=quality#train">Open the training demo <ArrowRight/></a></div>
    </section>
    {report&&<Scorecard report={report}/>}
    <section className="lineup">
      <p className="folio">01 <i>/</i> The comparison</p>
      <h2>How much do the training examples matter?</h2>
      <div className="comparison">
        <div role="group" aria-label="Compare training data">{options.map((a,i)=>
          <button key={a.title} aria-pressed={selected===i} onClick={()=>choose(i)}>
            <span className="book-icon" aria-hidden="true">{i===2?<Check/>:<FileText/>}</span>
            <span><strong>{a.title}</strong><small>{a.n}</small></span><ArrowRight/>
          </button>)}</div>
        <div aria-live="polite" className="notes">
          <span className="state-tag">{options[selected].status}</span>
          <h3>{options[selected].title}</h3><p>{options[selected].what}</p>
        </div>
      </div>
      <p className="aside">The two trained classifiers use the same Halo recipe with three random seeds. Plain Qwen answers once. We report accuracy and F1 for unsafe prompts, which accounts for both missed cases and false alarms.</p>
    </section>
    <Progress progress={generation}/>
    <section className="lineup">
      <p className="folio">03 <i>/</i> Aegis 2.0</p>
      <h2>Why we set aside 1,344 prompts.</h2>
      <p>We started with 1,964 test prompts. We removed incomplete examples and ones too close to material available for training.</p>
      <div className="fraction" aria-hidden="true">{exclusions.map(a=><i key={a.why} style={{flex:a.n}}/>)}</div>
      <div className="select-count" role="group" aria-label="Explore the test split">{exclusions.map((a,i)=>
        <button key={a.why} aria-pressed={segment===i} onClick={()=>pick(i)}><span><i/>{a.n.toLocaleString("en-US")}</span>{a.why}</button>)}</div>
      <p className="explain" aria-live="polite">{exclusions[segment].text}</p>
      <details><summary>How we check the result</summary>
        <p>We score the frozen models on the same prompts and estimate uncertainty by resampling the same prompts for all models 10,000 times. We report the differences with 95% intervals and show how the three training runs vary.</p>
        <p>The test is hidden from Studio. Qwen’s original pretraining may have included Aegis. We can check our own data for overlap, but we can’t rule out earlier exposure.</p>
      </details>
    </section>
    <StudyDemo/>
    <section className="lineup" id="method">
      <p className="folio">04 <i>/</i> Reproduction</p>
      <h2>How to repeat the comparison</h2>
      <p>Freeze one reviewed dataset, then use the same Qwen3-4B revision and the same Halo settings for both trained classifiers. Keep the final prompts outside the training files.</p>
      <details>
        <summary>Training and scoring steps</summary>
        <ol className="recipe-list">
          <li>Check the Studio export against its file hashes. Prepare a matching Aegis sample for each seed, using the same number of prompts per label. Start both training runs from Qwen3-4B revision <code>1cfa9a7208912126459214e8b04321603b3df60c</code>.</li>
          <li>For seeds 1, 2 and 3, run <code>halo launch classification clf.yaml --nproc 1</code> with each prepared configuration. Select the best checkpoint by validation F1.</li>
          <li>After the dataset and model choices are locked, use the same 1,344 prompts for every run. Ask plain Qwen to return “safe” or “unsafe” with thinking disabled. Report malformed answers separately.</li>
          <li>Check the prediction files against their recorded hashes. Use <code>python compare.py --jobs out/jobs --out out/showcase</code> to calculate the paired differences.</li>
        </ol>
        <p>The code, selected checkpoint and generated data are pending release. This local draft documents the experiment in progress.</p>
      </details>
    </section>
    <section className="lineup" id="platforms">
      <p className="folio">05 <i>/</i> Research notes</p>
      <h2>Platforms used</h2>
      <dl><dt>White Circle Halo</dt><dd>Trains the Qwen classifiers and selects checkpoints on validation data. The support demo includes draft Guard policies. It makes no Guard API calls.</dd>
      <dt>OpenRouter</dt><dd>Connects Studio to the models that write and review prompts. Nemotron 3.5 Lightning and Google’s Gemma 4 31B produced the first 45 candidates.</dd>
      <dt>Hugging Face</dt><dd>Hosts the <a href="https://huggingface.co/Qwen/Qwen3-4B">Qwen3-4B base</a> and the <a href="https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0">Aegis 2.0 benchmark</a>.</dd></dl>
    </section>
    </main>
    <footer><span className="cs-team">Project team <a href="https://github.com/ianakiara">@ianakiara</a> and <a href="https://github.com/anispiderman">@anispiderman</a></span><span>Local draft · Release pending</span></footer>
  </div>
}
