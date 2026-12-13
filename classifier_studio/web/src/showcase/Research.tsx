import {useState} from "react"
import {ArrowDown, ArrowRight, Check, ChevronDown, Download} from "lucide-react"
import study from "./support-study.json"
import "./research.css"

const names=["Account","Billing","Delivery","Refund","Technical"]
const approaches=[["base","Plain Qwen"],["browser20","Browser model"],["public20","20 chats"],["reviewed22","22 chats"]] as const
const scopes=[["all","All messages"],["direct","One clear cue"],["competing","Competing cues"]] as const

export function Highlights(){
  const samples = [
    ["Support chats", "results", study.development],
    ["First messages", "first-contact", study.firstContact.all],
  ] as const
  return <div className="cs-highlights">
    <div>Matching tags <span>Before and after training</span></div>
    {samples.map(([title,id,row])=><a key={id} href={"#"+id}><b>{title}</b><span>{row.base} <ArrowRight/> <strong>{row.public20}</strong> / {row.n}</span></a>)}
    <small>20 training chats · Two synthetic sets of 60</small>
  </div>
}

export function TopicResults(){
  const [focus,choose]=useState(0)
  const rows=study.conversations
  const item=rows[focus]
  return <section id="topics" className="cs-stamps" aria-labelledby="cs-why">
    <div>
      <h3 id="cs-why">Which topics improved?</h3>
      <p>Pick a topic to see how training changed the result. Each dot represents a conversation. A filled dot means the tags matched.</p>
      <div className="cs-postmarks" role="group" aria-label="Conversation topic">{names.map((name,i)=>
        <button key={name} aria-pressed={i===focus} onClick={()=>choose(i)}>{name}</button>)}</div>
    </div>
    <figure aria-live="polite" aria-atomic="true">
      <figcaption>{names[focus]} <small>{item.n} conversations</small></figcaption>
      {([[item.base,"Plain Qwen"],[item.public20,"20 chats"],[item.reviewed22,"22 chats"]] as const).map(([n,title])=>
        <div key={title} className="cs-stamp-line">
          <span>{title}</span><div aria-hidden="true">{Array.from({length:item.n},(_,k)=><i key={k} className={k<n?"marked":""}/>)}</div>
          <b>{n}/{item.n}</b>
        </div>)}
      <p>{["The 20-chat model matched all 15 account tags. Adding two drafts brought that to 11.","One more billing chat matched after adding the drafts.","Delivery slipped by one match.","Both adapters matched every refund tag here.","Technical support gained three matches with the extra drafts."][focus]}</p>
    </figure>
  </section>
}

export function FirstContact({story=false}:{story?:boolean}){
  const [tab,select]=useState(0)
  const key=scopes[tab][0]
  const rows=study.firstContact[key]
  return <section id="first-contact" className="cs-wrap cs-split cs-front" aria-labelledby="cs-front-title">
    <div>
      <div className="cs-overline">A separate test <i/> First messages</div>
      <h2 id="cs-front-title">What if we only see the first message?</h2>
      <p>In 51 of the 60 chats above, a support reply gave Qwen extra context. We wrote 60 new fictional requests to see how it would do before anyone replied.</p>
      <p>Training on 20 chats took Qwen from <strong>{study.firstContact.all.base} to {study.firstContact.all.public20} matches</strong>. It matched {study.firstContact.direct.public20} of {study.firstContact.direct.n} direct requests and {study.firstContact.competing.public20} of {study.firstContact.competing.n} requests that pointed to more than one topic.</p>
      <details>
        <summary>How we checked <ChevronDown/></summary>
        <p>One Codex agent wrote 12 messages per topic. Another Codex agent assigned tags without seeing the answers. They agreed on all 60 before scoring. No customer records or human labels were used.</p>
        <p>The models saw one message at a time. Giving untrained Qwen one example per topic in its prompt produced {study.firstContact.all.five_shot}/60 matches. All models saw the same 60 messages.</p>
      </details>
      {story && <a className="cs-link" href="../blog/before-the-first-reply.html">Read the story and explore all 60 messages <ArrowRight/></a>}
    </div>
    <figure className="cs-envelope">
      <div role="group" className="cs-postmarks" aria-label="First-message difficulty">
        {scopes.map(([k,name],i)=><button key={k} aria-pressed={i===tab} onClick={()=>select(i)}>{name}</button>)}
      </div>
      <div aria-live="polite" aria-atomic="true">
        <figcaption>Matching tags <span>{rows.n} messages</span></figcaption>
        {approaches.map(([id,title])=><div key={id} className={"cs-contact-bar "+id}>
          <span>{title}</span><div aria-hidden="true"><i style={{width:100*rows[id]/rows.n+"%"}}/></div>
          <b>{rows[id]}/{rows.n}</b>
        </div>)}
        <p>{["Some customers mention one topic but ask for help with another.","A direct request gives a single strong clue, such as asking for a receipt.","A message can mention a broken tablet but ask for a refund. We score the action the customer wants."][tab]}</p>
      </div>
      <a download="studio-support-study.json" className="cs-link" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(study,null,2))}><Download/>Get both breakdowns</a>
    </figure>
  </section>
}

export function Roadmap({collection,standalone}:{collection:boolean;standalone:boolean}){
  return <>
  <section className="cs-wrap cs-route" id="roadmap" aria-labelledby="cs-road">
    <div className="cs-overline">Roadmap <i/> Support teams</div>
    <h2 id="cs-road">What we’ll test with support teams</h2>
    <ol>
      <li><span><Check/>Measured</span><h3>Learn five topics</h3><p>We compared Qwen before and after training on full conversations and first messages. Requests with overlapping topics were the hardest.</p></li>
      <li><span><ArrowRight/>Next study</span><h3>Know when to ask</h3><p>Have staff tag new messages independently. Test whether sending uncertain cases to a teammate reduces routing errors.</p></li>
      <li><span><ArrowRight/>Planned pilot</span><h3>Measure the work saved</h3><p>With a team that opts in, count corrections and minutes per 100 requests. Include the time spent checking practice examples.</p></li>
    </ol>
  </section>
  <section id="reproduce" className="cs-run">
    <div className="cs-wrap cs-split">
      <div><div className="cs-overline">Research notes <i/> ft-hf</div>
        <h2>Run the 20-chat study</h2>
        <p>Qwen3-0.6B predicts one of five possible tag words with thinking off. White Circle Halo trained a rank-16 LoRA adapter for 40 steps, with four chats per batch and a 1,024-token limit.</p>
        {collection?<a className="cs-link" href="studio-recipe.zip" download><Download/>Download the code and guide</a>:<a href="?study=inbox&batch=starter#qwen" className="cs-link">Try the saved adapter <ArrowRight/></a>}
      </div>
      <div>
        <details open><summary>What you need <ChevronDown/></summary>
          <p>Training requires the pinned <a href="https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32">Halo 1.3.0 checkout</a>, a compatible Linux GPU host and public Hugging Face downloads. {collection?"The download includes the training code, scoring script and guide. ":""}The scripts fetch the base model separately. You can score a saved adapter on CPU.</p>
          <p>The original adapter matched 53 of 60 chats and 35 of 60 first messages. Training again with the same data and seed produced a different adapter. It matched 52 chats and 39 first messages. We checked first messages separately on CPU.</p>
        </details>
        <details><summary>How the split works <ChevronDown/></summary>
          <p>We selected four conversations per topic from the public training split, then checked 60 separate conversations. All 20 starters included a reply. Only nine development cases had a single message. We also ran the <a href="#first-contact">separate first-message study</a>.</p>
        </details>
        <details><summary>What runs here <ChevronDown/></summary>
          <p>{collection?"This page replays saved predictions and compares recorded results offline.":"The Studio app uses local services for predictions. Live generation depends on the provider allowance, and training needs a configured GPU."} The reviewed drafts and 59 fictional import requests are separate comparisons.</p>
        </details>
        {collection&&<a className="cs-link cs-paper" href="one-gpu.json">Compare both training runs <ArrowRight/></a>}
        {standalone&&<a className="cs-link cs-paper" href="writeup.html">Competition writeup <ArrowRight/></a>}
        <a href="#results" className="cs-link"><ArrowDown style={{transform:"rotate(180deg)"}}/>Back to the results</a>
      </div>
    </div>
  </section></>
}
