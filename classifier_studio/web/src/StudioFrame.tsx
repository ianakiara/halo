import {useState, type ReactNode} from "react"
import {ArrowDown, ArrowRight, FolderOpen, Inbox, LockKeyhole, RefreshCw, Tag, Upload} from "lucide-react"
import "./studio.css"

export function StudioHeader({children}:{children:ReactNode}) {
  return <header className="masthead"><div className="between">
    <a className="brand" href={location.pathname} aria-label="Classifier Studio home">
      <svg className="studio-logo" aria-hidden="true" viewBox="0 0 38 38" fill="none">
        <path d="M2 22.4 19 30l17-7.6v5.2L19 35 2 27.6Z" fill="#bc370d"/>
        <path d="m2 14 17 7.5L36 14v5.4L19 27 2 19.4Z" fill="#fa6223"/>
        <path d="m2 10.4 17-7.5 17 7.5L19 18Z" fill="#ff9950"/>
        <path d="m19 2.9 17 7.5L36 10.4 19 18Z" fill="#ff752b"/>
      </svg>
      <strong>Classifier Studio</strong><span>Built on Halo</span>
    </a>
    <div className="mast-controls">{children}</div>
  </div></header>
}

export function OpenProject({open}:{open:()=>void}) {
  return <button className="quiet" onClick={open}><FolderOpen/>Open project</button>
}

const illustrations = [
  ["I’ve been charged twice for the same order.", "Billing"],
  ["My parcel is a week late. Can you track it?", "Delivery"],
  ["Can I return this jacket for a full refund?", "Refund"],
]

function ExampleRoute() {
  const [i, change] = useState(0)
  const [request, tag] = illustrations[i]
  return <section className="route-paper" aria-label="Fictional routing example">
    <div className="between">
      <strong>Example request</strong>
      <button className="quiet" onClick={()=>change((i+1)%illustrations.length)}><RefreshCw/>Another example</button>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <blockquote>“{request}”</blockquote>
      <div className="route-line"><ArrowDown/> Suggested label</div>
      <div className="route-result"><span><Tag/>{tag}</span><ArrowRight/><b><Inbox/>{tag} queue</b></div>
    </div>
    <small>Illustration only. Your team decides where to send it.</small>
  </section>
}

export function Welcome({start,open}:{start:()=>void;open:()=>void}) {
  return <>
    <StudioHeader><OpenProject open={open}/></StudioHeader>
    <main className="welcome">
      <div className="welcome-start">
        <div>
          <h1>Teach a model to sort messages.</h1>
          <p>Help your support team route incoming requests. Show the model a few labeled messages and it can suggest where the next one belongs.</p>
          <div className="welcome-actions">
            <button className="key primary" onClick={start}>Try example <ArrowRight/></button>
            <a className="key" href="#import"><Upload/>Import data</a>
          </div>
          <small><LockKeyhole/>Try 50 fictional requests in your browser. No setup needed.</small>
        </div>
        <ExampleRoute/>
      </div>
      <ol className="welcome-path">
        <li><strong>Review the labels</strong><p>Start with the example or your own CSV or JSONL file. Set aside messages for testing.</p></li>
        <li><strong>Try a quick preview</strong><p>See how a simple word model sorts a new message. Correct its label if needed.</p></li>
        <li><strong>Train and test Qwen</strong><p>Use Halo on a local GPU or prepare a kit for another machine. Check the model on unseen messages.</p></li>
      </ol>
      <a className="quiet" href="?study=case">Explore the Halo case study <ArrowRight/></a>
    </main>
  </>
}
