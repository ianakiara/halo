import {useState,useEffect} from "react"
import {ArrowDown, ArrowLeft, ArrowRight, ChevronDown, Download, Inbox} from "lucide-react"
import {
  bothMean, budgets, checkCount, comparisons, directMean, firstDraw, practiceMean,
  type Budget, type Outcome,
} from "./evidence"
import {matchedGpu,scoreFile} from "./matched"
import "./showcase.css"

import {Package, ReceiptText, PackageOpen, KeyRound, Camera, WalletCards, ArrowUpRight,
  ChevronRight, ChevronLeft, MessagesSquare, ListChecks, ChartNoAxesColumn, Tag} from "lucide-react"
import examples from "./replays.json"
import {traceExample as imports} from "../examples"
import "./product.css"
import {TopicResults, Roadmap, FirstContact, Highlights} from "./Research"

const inCollection = document.documentElement.hasAttribute("data-collection")
const standalone = document.documentElement.hasAttribute("data-standalone")
const app = (route = "") => route || "./"
const importFile = imports.map(row=>JSON.stringify(row)).join("\n")+"\n"
const firstModel = "?study=inbox&batch=starter#qwen"

const subjects = [
  {name:"Missing parcel", Icon:Package},
  {name:"Second charge", Icon:ReceiptText},
  {name:"Sending boots back", Icon:PackageOpen},
  {name:"New phone", Icon:KeyRound},
  {name:"App crash", Icon:Camera, note:"This looks like a Technical issue. Would you retag it?"},
  {name:"Waiting for credit", Icon:WalletCards, note:"Refund or Billing? Both come up in this request."},
]

function MailTray() {
  const [current,select] = useState(0)
  const {name,Icon,note} = subjects[current]
  const {text,answer} = examples[current]
  const move = (step:number) => select(index => (index + step + examples.length) % examples.length)
  return <figure id="examples" className="cs-mail" aria-label="Recorded examples from the 20-chat Qwen adapter">
    <div className="cs-pocket">
      <div className="cs-sheet" key={current} aria-live="polite" aria-atomic="true">
        <div className="cs-paper-head">
          <div><span>Customer message</span><h3>{name}</h3></div>
          <div className="cs-postage" aria-hidden="true">
            <svg width="63" height="32" viewBox="0 0 63 32" fill="none" stroke="currentColor" strokeWidth="1.3">
              {[0,7,14].map(d=><path key={d} transform={`translate(0 ${d})`} d="M1 8Q10 -1 21 6T42 7T62 6"/>)}
            </svg><Icon/>
          </div>
        </div>
        <blockquote>“{text}”</blockquote>
        <div className="cs-stamped">
          <span>Qwen’s tag</span>
          <strong><Tag aria-hidden="true"/>{answer.ranking[0]}</strong>
        </div>
        <p className="cs-check">{note || "Recorded locally with the 20-chat adapter."}</p>
      </div>
      <div className="cs-tab" aria-hidden="true"><MessagesSquare/> Support inbox</div>
    </div>
    <figcaption>
      <button onClick={()=>move(-1)} aria-label="Previous message"><ChevronLeft/></button>
      <span>Replay <b>{current+1} / {examples.length}</b></span>
      <button onClick={()=>move(1)} aria-label="Next message"><ChevronRight/></button>
    </figcaption>
  </figure>
}

function Introduction() {
  const dev=matchedGpu?.words?.dev
  return <section className="cs-wrap cs-split cs-lead" aria-labelledby="cs-title">
    <div className="cs-pitch">
      <div className="cs-overline">Qwen3-0.6B <i/> Support inbox</div>
      <h1 id="cs-title"><span>Turn <em>20 chats</em></span> into a support classifier.</h1>
      <p>We trained Qwen on four chats per topic. Try it on a support request, or import your team’s decisions to build your own classifier.</p>
      {dev && <Highlights/>}
      <nav aria-label="Start using Classifier Studio">
        {inCollection?<a className="key primary" href="#examples">Replay six messages <ArrowRight aria-hidden="true"/></a>:<a className="key primary" href={app(firstModel)}>Try a message <ArrowRight aria-hidden="true"/></a>}
        {inCollection?<a className="cs-link" href="#import">Explore imports <ArrowDown aria-hidden="true"/></a>:<a className="cs-link" href={app("?study=traces")}>Import decisions <ArrowRight aria-hidden="true"/></a>}
      </nav>
      {inCollection&&<small className="cs-local">Recorded predictions · <a href="#reproduce">Get the training recipe</a></small>}
    </div>
    <MailTray/>
  </section>
}

function GettingStarted(){
  return <section className="cs-steps" id="setup" aria-labelledby="cs-steps-title">
    <div className="cs-wrap">
      <h2 id="cs-steps-title">How your inbox becomes a training set</h2>
      <ol>
        <li><MessagesSquare/><h3>Start with past decisions</h3>
          <p>Try our 20 tagged chats, or import 30 or more of your own decisions. Studio sets some aside to check the model later.</p>
          {inCollection?<a className="cs-link" href="#import">See the import study <ArrowDown/></a>:<a className="cs-link" href={app("?study=traces")}>Open the importer <ArrowUpRight/></a>}</li>
        <li><ListChecks/><h3>Review new examples</h3>
          <p>For the five support topics, AI models can draft and check extra chats. Read each one and keep the examples you trust.</p>
          <a className="cs-link" href="#review">See the review process <ArrowDown/></a></li>
        <li><ChartNoAxesColumn/><h3>Train and compare</h3>
          <p>Preview a simple classifier in your browser. Train Qwen on a GPU with White Circle Halo, then compare both on the same requests.</p>
          <a className="cs-link" href="#reproduce">Get the recipe <ArrowDown/></a></li>
      </ol>
      {!inCollection&&<details><summary>Run the support example in Studio <ChevronDown/></summary>
        <p>With the local Studio and Qwen services running, open <a href={app(firstModel)}>the saved adapter</a> and type a fictional support request. To benchmark existing tags, open <a href={app("?study=traces&example=44#qwen")}>the 44-decision project</a>, choose <strong>Run benchmark</strong>, then <strong>Inspect decisions</strong>.</p>
        <p>Our Halo recipe used Qwen3-0.6B, rank 16 LoRA, 40 updates, four examples per batch and a 1,024-token limit. Training requires a compatible GPU. Predictions use the saved adapter locally. Generating or judging new examples uses OpenRouter.</p>
      </details>}
    </div>
  </section>
}

function Masthead() {
  return <header className="masthead"><div className="between">
    <a className="brand" href={standalone?"#top":inCollection?"../index.html#writeups":app()} aria-label={inCollection&&!standalone ? "Halo field notes home" : "Classifier Studio home"}>
      <svg className="studio-logo" aria-hidden="true" viewBox="0 0 38 38" fill="none">
        <path d="M2 22.4 19 30l17-7.6v5.2L19 35 2 27.6Z" fill="#bc370d"/>
        <path d="m2 14 17 7.5L36 14v5.4L19 27 2 19.4Z" fill="#fa6223"/>
        <path d="m2 10.4 17-7.5 17 7.5L19 18Z" fill="#ff9950"/>
        <path d="m19 2.9 17 7.5L36 10.4 19 18Z" fill="#ff752b"/>
      </svg>
      <strong>Classifier Studio</strong><span>Built on Halo</span>
    </a>
    <nav className="cs-menu" aria-label="On this page">
      <a href="#setup">How it works</a><a href="#import">Import study</a><a href="#results">Results</a><a href="#roadmap">Roadmap</a>
      {standalone?<a className="quiet" href="#reproduce"><Download/>Recipe</a>:
        inCollection?<a className="quiet" href="../index.html#writeups"><ArrowLeft/>All tracks</a>:
        <><a className="quiet" href={app("?study=inbox")}>Tagger</a><a className="quiet" href={app()}>Import</a></>}
    </nav>
  </div></header>
}

function Bubble({outcome}: {outcome: Outcome}) {
  return <svg className={"cs-bubble cs-" + outcome} aria-hidden="true" viewBox="0 0 20 21">
    <path fill="currentColor" d="M5 1h10q4 0 4 4v8q0 4-4 4H9l-5 3v-3q-3-.5-3-4V5q0-4 4-4Z"/>
    {outcome === "miss" ? <circle cx="10" cy="9" r="1.6"/> :
      <path d={outcome === "loss" ? "M7 6l6 6m0-6-6 6" : "m5.8 9.2 2.8 2.7L14.3 6"}
        fill="none" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round"/>}
  </svg>
}

function FirstSample() {
  const [practice, setPractice] = useState(true)
  const {byTopic, correct, miss, fixes, losses} = firstDraw
  const total = correct + (practice ? fixes : losses)
  return <figure className="cs-sample" aria-labelledby="cs-sample-title">
    <div className="cs-sample-top">
      <h2 id="cs-sample-title"><Inbox aria-hidden="true"/> First sample</h2>
      <div role="group" aria-label="Training data for the first sample" className="cs-switch">
        <button aria-pressed={!practice} onClick={() => setPractice(false)}>20 labels</button>
        <button aria-pressed={practice} onClick={() => setPractice(true)}>20 + 50 practice</button>
      </div>
    </div>
    <div className="cs-total" aria-live="polite" aria-atomic="true">
      <span><strong>{total}</strong> / {checkCount} correct</span>
      <span>{practice ? fixes + " fixed, " + losses + " new errors" : "Four examples per topic"}</span>
    </div>
    <ul className="cs-topic-list" aria-label="Correct suggestions by topic">
      {byTopic.map(({name, checks}) => {
        const score = checks.filter(c => practice ? c.second : c.first).length
        return <li key={name}>
          <span>{name}</span>
          <span className="cs-line">
            {checks.map((c, i) => <Bubble key={i} outcome={practice ? c.outcome : c.first ? "correct" : "miss"}/>)}
          </span>
          <strong>{score}/{checks.length}</strong>
        </li>
      })}
    </ul>
    <figcaption>
      <div className="cs-legend">
        <span><Bubble outcome="correct"/>{practice ? correct + " stayed right" : total + " right"}</span>
        {practice && <span><Bubble outcome="fix"/>{fixes} fixed</span>}
        {practice && <span><Bubble outcome="loss"/>{losses} new errors</span>}
        <span><Bubble outcome="miss"/>{practice ? miss + " still wrong" : checkCount - total + " wrong"}</span>
      </div>
      <p>{practice
        ? "Practice fixed five billing mistakes. Two account chats now get tagged as billing."
        : "Each bubble represents one chat. Add practice to see which suggestions change."}</p>
    </figcaption>
  </figure>
}

function MeanBar({label, score, studio = false}: {label: string, score: number, studio?: boolean}) {
  return <div className="cs-mean">
    <div><span>{label}</span><strong>{score.toFixed(2)} <span>/ {checkCount}</span></strong></div>
    <div className="cs-track" aria-hidden="true">
      <div className={studio ? "cs-studio-bar" : "cs-direct-bar"} style={{width: score / checkCount * 100 + "%"}}/>
    </div>
  </div>
}

const signed = (value: number) => (value > 0 ? "+" : "") + value.toFixed(2)

function Comparison() {
  const [budget, setBudget] = useState<Budget>(20)
  const {wins, ties, losses, meanDeltaPP, conditional95PP: [lo, hi]} = comparisons[budget]
  return <section className="cs-comparison" id="compare" aria-labelledby="cs-budget-title">
    <div className="cs-wrap cs-split">
      <div className="cs-decision">
        <h2 id="cs-budget-title">What if we tag more chats ourselves?</h2>
        <p>Compare extra labels with a fixed recipe of 20 labels plus 50 practice chats.
          Each larger set keeps the original 20 and adds equal numbers per topic.</p>
        <p><strong>Review time is still unknown.</strong> Could you tag another 10 or 15 chats faster
          than you could check 50 synthetic ones? The scores alone can’t tell us.</p>
        <details>
          <summary>How we measured this <ChevronDown aria-hidden="true"/></summary>
          <p>We drew 20 starting sets from the training portion of LocalLLaMA/typed-decisions.
            Both the benchmark and the practice chats are synthetic. The practice writers had
            seen patterns from a larger reference pool.</p>
          <p>Every fit used the same word and word-pair classifier (TF–IDF and balanced logistic regression)
            and the same {checkCount} previously studied development chats. The first draw powers the sample above.</p>
          <p>We used one ending per practice chat. Using both endings averaged {bothMean.toFixed(2)} correct.
            The 95% intervals resample the same {checkCount} chats in pairs across methods, holding the 20 starts fixed.
            These are exploratory results. They can’t establish how many labels a team could save.</p>
        </details>
      </div>
      <div className="cs-budget">
        <fieldset>
          <legend>Direct labels to compare</legend>
          <div className="cs-options">
            {budgets.map(n => <button key={n} aria-pressed={budget === n} onClick={() => setBudget(n)}>{n}</button>)}
          </div>
        </fieldset>
        <div className="cs-results" aria-live="polite" aria-atomic="true">
          <MeanBar label={budget + " direct labels"} score={directMean(budget)}/>
          <MeanBar label="20 labels + 50 practice chats" score={practiceMean} studio/>
          <p className="cs-caption">Mean correct across 20 starting sets</p>
          <div className="cs-paired">
            <h3>With practice</h3>
            <strong>{wins} wins, {ties} {ties === 1 ? "tie" : "ties"}, {losses} losses</strong>
          </div>
          <p>The average difference was <strong>{signed(meanDeltaPP)} percentage points</strong>.
            The paired 95% interval runs from {signed(lo)} to {signed(hi)} points.
            {lo < 0 && hi > 0 && " Either approach could be ahead."}</p>
        </div>
      </div>
    </div>
  </section>
}

function LiveBatch() {
  return <section className="cs-wrap cs-split cs-hero cs-review" id="review" aria-labelledby="cs-review-title">
    <div className="cs-intro">
      <div className="cs-overline">OpenRouter <i/> Example review</div>
      <h2 id="cs-review-title">Both judges agreed. Would you keep the chat?</h2>
      <p>A refund request had the right tag, but the item changed halfway through. See how a simulated review caught a detail both models missed.</p>
      <nav aria-label="Explore the OpenRouter batch">
        {inCollection?<a className="key primary" href="#drafts">Follow the five drafts <ArrowDown/></a>:<><a className="key primary" href={app("?study=inbox&batch=pending#review")}>Review the three chats <ArrowRight aria-hidden="true"/></a>
        <a className="cs-link" href={app("?study=inbox&batch=reviewed#qwen")}>Try the result <ArrowRight aria-hidden="true"/></a></>}
      </nav>
      <div className="cs-platforms">
        <h2>Platforms used</h2>
        <ul>
          <li><strong>OpenRouter</strong><span>11 calls for the draft experiment and 7 for the import. The providers reported $0.00165 in total, excluding GPU time. The 20 starter chats all came from Typed Decisions.</span></li>
          <li><strong>White Circle Halo</strong><span>On one RunPod RTX PRO 6000, the full command took 8 min 15 s from an empty cache through scoring. Training itself took 2 min 10 s.</span></li>
          <li><strong>Hugging Face</strong><span><a href="https://huggingface.co/Qwen/Qwen3-0.6B">Qwen3-0.6B</a> and the <a href="https://huggingface.co/datasets/LocalLLaMA/typed-decisions">Typed Decisions</a> support examples.</span></li>
        </ul>
      </div>
    </div>
    <div className="cs-batch" id="drafts">
      <h2>How five drafts became two</h2>
      <ol>
        <li><span>5</span><p><strong>Written.</strong> DeepSeek V4.1 Flash wrote a fictional
          conversation for each topic.</p></li>
        <li><span>3</span><p><strong>Passed local checks.</strong> Studio withheld
          one draft after a privacy or format check and one for unclear wording.</p></li>
        <li><span>3</span><p><strong>Unanimous tags.</strong> HY4 Flash and Nemotron 3.5 Super VL
          agreed on all three topics without seeing the intended labels.</p></li>
        <li><span>2</span><p><strong>Kept in simulated review.</strong> Billing and technical support
          joined the 20 public examples in the Halo training job.</p></li>
      </ol>
      <details>
        <summary>What both judges missed <ChevronDown aria-hidden="true"/></summary>
        <p>The customer wanted to return a <strong>speaker</strong>. By their next message it was a
          <strong> sleeve</strong>. The refund tag fit, but the story changed. Simulated review dropped it.</p>
      </details>
      <p className="cs-cost"><span>11 calls</span><span>3,532 tokens</span><span>Batch cost under $0.001</span></p>
    </div>
  </section>
}

type Scores = number | readonly number[]

function readings(value?: Scores) {
  if (value === undefined) return []
  const values = typeof value === "number" ? [value] : value
  return (values.length === 1 || values.length === 3) &&
    values.every(n => Number.isInteger(n) && n >= 0 && n <= checkCount) ? values : []
}

function MeanScore({values}: {values: readonly number[]}) {
  if (!values.length) return <span className="cs-pending">Pending</span>
  const mean = values.reduce((sum, n) => sum + n, 0) / values.length
  return <strong>{Number.isInteger(mean) ? mean : mean.toFixed(2)}<span> / {checkCount}</span></strong>
}

function RecipeChoice({words,change}:{words:boolean;change:(value:boolean)=>void}) {
  if (!matchedGpu?.words) return null
  return <div className="cs-switch cs-recipe" role="group" aria-label="Choose a training method">
    <button aria-pressed={words} onClick={()=>change(true)}>Tag words</button>
    <button aria-pressed={!words} onClick={()=>change(false)}>Classifier head</button>
  </div>
}

function ModelEvidence() {
  const [words,setWords]=useState(!!matchedGpu?.words)
  const fit = words ? matchedGpu?.words?.dev : undefined
  const [allRuns, setAllRuns] = useState(false)
  const reviewed = readings(fit?.reviewed22??matchedGpu?.reviewed22)
  const delta=matchedGpu?.delta22
  const pairs=matchedGpu?.words?.pairs
  const seeds = matchedGpu?.seeds ?? [17, 29, 43]
  const models = fit ? [
    {name: "Plain Qwen · same tag words", scores: readings(fit.base)},
    {name: "20 starter chats", scores: readings(fit.public20)},
    {name: "20 + 2 reviewed chats", scores: reviewed},
  ] : [
    {name: "Prompted Qwen", scores: readings(matchedGpu?.prompted)},
    {name: "20 public labels", scores: readings(matchedGpu?.direct20)},
    {name: "20 + 50 practice chats", scores: readings(matchedGpu?.practice50)},
    {name: "30 public labels", scores: readings(matchedGpu?.direct30)},
  ]
  return <section id="results" className="cs-models" aria-labelledby="cs-model-title">
    <div className="cs-wrap">
      <div className="cs-overline">Training results <i/> Typed Decisions</div>
      <h2 id="cs-model-title">{fit ? "What changed after 20 chats?" : "What if we train a classifier head?"}</h2>
      <p>For this study we used synthetic chats from the <a href="https://huggingface.co/datasets/LocalLLaMA/typed-decisions">Typed Decisions</a> training split. We trained on 20 and reserved 60 with machine-generated tags to compare methods during development.</p>
      <RecipeChoice words={words} change={setWords}/>
      <div className="cs-split">
        <div className="cs-export">
          <h3>{fit?"20 starter chats":"20 starters + 2 reviewed drafts"}</h3>
          <div className="cs-main-score"><MeanScore values={fit?readings(fit.public20):reviewed}/></div>
          {fit&&pairs?<p>Training helped Qwen match <strong>{fit.public20[0]-fit.base[0]} more tags</strong>. The 20-chat model scored highest. Two extra drafts fixed {pairs.gains} errors and introduced {pairs.losses} new ones.</p>
            :<p>{delta===undefined?"One classifier, three evaluation orders.":"We scored this classifier in three orders. Compared with 20 examples alone at seed 17, the mean changed by "+(delta>0?"+":"")+delta+" out of 60."}</p>}
          {fit && inCollection && <a className="cs-link" href="#topics">Inspect each topic <ArrowDown/></a>}
          {!inCollection&&<>{fit&&<a className="cs-link" href={app("?study=inbox&batch=starter#qwen")}>Try the 20-chat model <ArrowRight aria-hidden="true"/></a>}
          {fit&&<br/>}
          <a className="cs-link" href={app("?study=inbox&batch=reviewed&method="+(words?"words":"classifier")+"#qwen")}>Try the 22-chat model <ArrowRight aria-hidden="true"/></a></>}
        </div>
        <div className="cs-matched">
          <div className="cs-sample-top">
            <h3>{fit?"Matching tags out of 60":"Separate training comparison"}</h3>
            <div className="cs-switch" role="group" aria-label="Qwen score display">
              <button aria-pressed={!allRuns} onClick={() => setAllRuns(false)}>Mean</button>
              <button aria-pressed={allRuns} onClick={() => setAllRuns(true)}>All scores</button>
            </div>
          </div>
          <ul className="cs-gpu" aria-live="polite" aria-atomic="true">
            {models.map(({name, scores}) => <li key={name}>
              <span>{name}</span>
              {scores.length>0 && <div className="cs-meter" aria-hidden="true"><i style={{width:(100*scores.reduce((sum,n)=>sum+n,0)/scores.length/checkCount)+"%"}}/></div>}
              {allRuns && scores.length === 3
                ? <strong>{scores.join(" · ")}</strong> : <MeanScore values={scores}/>}
            </li>)}
          </ul>
          {fit?<p>Before training, Qwen chose “technical” 52 times. We checked the same 60 chats in three orders. Each model kept its predictions. A fresh training run on the original 20 chats matched 52 of 60. A simple browser classifier trained on the same 20 chats matched <strong>{firstDraw.correct+firstDraw.losses}/60</strong>.</p>
          :<p>Prompted Qwen chooses a letter. Each classifier gets 70 Halo updates per seed with two examples
             per batch. The 50 practice chats come from a separate Codex library.</p>}
          {allRuns && !fit && <p>Scores are out of 60 in seed order {seeds.join(", ")}.
            For prompted Qwen, only the evaluation order changes.</p>}
        </div>
      </div>
      {fit&&<TopicResults/>}
      {!fit&&matchedGpu?.vs20&&<p className="cs-note">
        With 50 practice chats, mean agreement was {matchedGpu.vs20.pp>0?"higher":matchedGpu.vs20.pp<0?"lower":"unchanged"}
        {matchedGpu.vs20.pp!==0&&<> by <strong>{Math.abs(matchedGpu.vs20.pp)} percentage points</strong></>} compared with 20 starter labels alone.
        {" "}The paired 95% interval across chats runs from {matchedGpu.vs20.interval[0]} to {matchedGpu.vs20.interval[1]} points.
        {matchedGpu.vs20.interval[0]<=0&&matchedGpu.vs20.interval[1]>=0&&" It includes zero, so the direction is uncertain."}
      </p>}
      {matchedGpu?.note && <p className="cs-note">{matchedGpu.note}</p>}
      <a className="cs-link" href={"data:application/json;charset=utf-8,"+encodeURIComponent(scoreFile)}
        download="studio-qwen-results.json"><Download aria-hidden="true"/>Download scores and run details</a>
      <details className="cs-earlier">
        <summary>Earlier runs on a different split <ChevronDown aria-hidden="true"/></summary>
        <p>Two earlier Halo adapters got 0/10 and 3/10 right on the same messages from five
          conversations. We saw the first result before scheduling the longer run.</p>
      </details>
    </div>
  </section>
}

function TraceImport() {
  const [words,setWords]=useState(!!matchedGpu?.words)
  const different = words?matchedGpu?.words?.changed:undefined
  const benchmark = words?matchedGpu?.words?.trace:matchedGpu?.trace
  const [topic, pick] = useState("All")
  const tags = ["Account", "Billing", "Delivery", "Refund", "Technical"]
  const series = [
    ["prior", "Previous model · HY4"],
    ["base", "Qwen · no training"],
    ["direct", "Qwen · 44 imports"],
    ["practice", "Qwen · 44 + 2 reviewed"],
  ] as const
  const groups = tags.map(tag => ({
    tag,
    positions: (benchmark?.tags ?? []).flatMap((t, i) => t.toLowerCase() === tag.toLowerCase() ? [i] : []),
  }))
  const ready = benchmark && benchmark.tags.length === 15 && groups.every(g => g.positions.length === 3)
    && series.every(([key]) => {
      const row = benchmark.matches[key]
      return row?.length === 15 && row.every(value => value === 0 || value === 1)
    })
  const visible = groups.filter(g => topic === "All" || g.tag === topic)

  return <section id="import" className="cs-wrap cs-split cs-traces" aria-labelledby="cs-trace-title">
    <div className="cs-trace-copy">
      <div className="cs-overline">Import study <i/> A fictional support inbox</div>
      <h2 id="cs-trace-title">Can Qwen learn your team’s tags?</h2>
      <p>Bring a CSV or JSONL file with each request and the decision your previous model made. Studio keeps related messages together and reserves about a quarter for comparison.</p>
      {ready&&<figure className="cs-split-study">
        <figcaption>How we split 59 requests</figcaption>
        <div className="cs-split-ruler" aria-hidden="true">
          {Array.from({length:59},(_,i)=><i key={i}/>)}
        </div>
        <div className="cs-split-labels"><span><b>44</b> to train</span><span><b>15</b> to check</span></div>
      </figure>}
      {words&&ready&&<p>Across all 15 reserved requests, Qwen went from <strong>{matchedGpu?.words?.checks.base[0]} to {matchedGpu?.words?.checks.import44[0]} matching tags</strong>. HY4, the previous model, matched all 15.</p>}
      {!words&&<p>We also tried a classifier head on the same split. Compare the 44 imported examples with the same set plus two reviewed chats.</p>}
      <details className="cs-import-method">
        <summary>Where the tags came from <ChevronDown aria-hidden="true"/></summary>
        <p>We gave DeepSeek a topic for each fictional request. HY4 tagged each request without seeing that topic and agreed on all 59. Both models ran through OpenRouter. We reserved three requests per topic.</p>
        <p>If you import only past decisions, the score measures agreement with the previous model. Add independently verified labels to compare accuracy.</p>
      </details>
      {!inCollection&&<><a className="key" href={app("?study=traces")}>Import past decisions <ArrowRight aria-hidden="true"/></a>
      <a className="cs-link cs-file" href={"data:application/x-ndjson;charset=utf-8,"+encodeURIComponent(importFile)} download="studio-59-decisions.jsonl"><Download aria-hidden="true"/>Sample data · JSONL</a>
      {ready && <nav aria-label="Replay import training projects">
        <a className="cs-link" href={app("?study=traces&example=44&method="+(words?"words":"classifier")+"#qwen")}>Try the 44-chat model <ArrowRight aria-hidden="true"/></a>
        <a className="cs-link" href={app("?study=traces&example=46&method="+(words?"words":"classifier")+"#qwen")}>Try the 46-chat model <ArrowRight aria-hidden="true"/></a>
      </nav>}</>}
      {!!different?.length&&<details className="cs-changes">
        <summary>Which two decisions changed? <ChevronDown aria-hidden="true"/></summary>
        {different.map(row=><div className="cs-change" key={row.text}>
          <p>“{row.text}”</p>
          <dl>{[["Target",row.target],["44 imports",row.before],["44 + 2",row.after]].map(([title,value])=>
            <div key={title}><dt>{title}</dt><dd data-match={value===row.target}>{value}</dd></div>)}</dl>
        </div>)}
        <small>These are the only requests where the two trained models disagreed.</small>
      </details>}
    </div>
    {ready ? <div className="cs-trace-chart" data-single={topic !== "All"}>
      <div className="cs-trace-head">
        <h3>{topic==="All"?"Matches by model":topic+" matches"}</h3>
        <select aria-label="Compare one topic" value={topic} onChange={e => pick(e.target.value)}>
          <option value="All">All topics</option>
          {tags.map(t => <option key={t}>{t}</option>)}
        </select>
      </div>
      <RecipeChoice words={words} change={setWords}/>
      <div className="cs-trace-axis" aria-hidden="true">
        {visible.map(({tag}) => <span key={tag}>{tag === "Technical" ? "Tech" : tag}</span>)}
      </div>
      <ul aria-live="polite" aria-atomic="true">
        {series.map(([key, title]) => {
          const flags = visible.flatMap(g => g.positions.map(i => benchmark.matches[key][i]))
          return <li key={key}>
            <span>{title}</span>
            <strong>{flags.filter(Boolean).length} / {flags.length}</strong>
            <div className="cs-check-row" aria-hidden="true">
              {visible.map(({tag, positions}) => <span key={tag}>
                {positions.map(i => <i key={i} className={benchmark.matches[key][i] ? "hit" : "miss"}
                  title={tag + (benchmark.matches[key][i] ? " · match" : " · mismatch")}/>)}
              </span>)}
            </div>
          </li>
        })}
      </ul>
      <div className="cs-trace-key">
        <span><i className="hit"/> Match</span><span><i className="miss"/> Mismatch</span>
      </div>
      <small>Each column is one request. Read down to compare models. {words?"Qwen picks the most likely tag word.":"A separate classification layer predicts the topic."} Scores use the first evaluation order (seed 17).</small>
    </div> : <div className="cs-trace-chart cs-trace-pending">
      <h3>Qwen comparison pending</h3>
      <p>Three requests per topic are reserved for the comparison. We’ll count matches on the same
        15 requests for each model.</p>
      <ul>{series.map(([key, title]) => <li key={key}><span>{title}</span>
        <span className="cs-pending">{key === "prior" ? "Recorded" : "Pending"}</span></li>)}</ul>
    </div>}
  </section>
}

export default function Showcase() {
  useEffect(()=>{
    const jump = () => {
      const id=location.hash.slice(1)
      if (!id) return
      const target=document.getElementById(id)
      const lab=target?.closest("details.cs-lab")
      if(lab instanceof HTMLDetailsElement)lab.open=true
      target?.scrollIntoView()
    }
    const initial=requestAnimationFrame(jump)
    window.addEventListener("hashchange",jump)
    return () => { cancelAnimationFrame(initial); window.removeEventListener("hashchange",jump) }
  },[])
  return <div className="cs-case" id="top">
    <Masthead/>
    <main>
      <Introduction/>
      <GettingStarted/>
      <TraceImport/>
      <ModelEvidence/>
      <FirstContact story={inCollection && !standalone}/>
      <LiveBatch/>
      <details className="cs-lab" open={["#compare","#cs-preview-title"].includes(location.hash)}>
        <summary className="cs-wrap">Explore a second approach with a browser classifier <ChevronDown/></summary>
      <section className="cs-wrap cs-split cs-hero cs-preview" aria-labelledby="cs-preview-title">
        <div className="cs-intro">
          <h2 id="cs-preview-title">A quick browser experiment</h2>
          <p>Try the same five topics with a local word classifier. It starts with 20 public
            labels and can add 50 practice chats from the Codex library.</p>
          <p>Across 20 starting sets, it averaged <strong>{directMean(20).toFixed(2)} out of {checkCount}</strong> correct.
            Adding practice raised that to <strong>{practiceMean.toFixed(2)} out of {checkCount}</strong>.
            The first sample shows which tags changed.</p>
          <nav aria-label="Explore the browser experiment">
            {!inCollection&&<a className="key" href={app("?study=inbox")}>Try the 70-chat sample <ArrowRight aria-hidden="true"/></a>}
            <a className="cs-link" href="#compare">Compare label counts <ArrowDown aria-hidden="true"/></a>
          </nav>
        </div>
        <FirstSample/>
      </section>
      <Comparison/>
      </details>
      <Roadmap collection={inCollection} standalone={standalone}/>
    </main>
    <footer className="cs-wrap">
      <span className="cs-team">Project team <a href="https://github.com/ianakiara">@ianakiara</a> and <a href="https://github.com/anispiderman">@anispiderman</a></span>
      {inCollection?<a className="cs-link" href="#examples">Replay a message <ArrowRight/></a>:<a className="cs-link" href={app(firstModel)}>Try Qwen locally <ArrowRight aria-hidden="true"/></a>}
    </footer>
  </div>
}
