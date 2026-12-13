import {lazy, StrictMode, Suspense} from "react"
import {createRoot} from "react-dom/client"
import {hasStudy} from "./examples"
import "./index.css"
import "./task.css"
import "./workflow.css"
import "./simple.css"
import "./models.css"
import "./showcase/showcase.css"
import "./showcase/product.css"
import {TopicResults, FirstContact} from "./showcase/Research"

const Import = lazy(() => import("./TraceStart"))
const Inbox = lazy(() => import("./StudioInbox"))
const Study = lazy(() => import("./showcase/Showcase"))

function App() {
  const page = new URLSearchParams(location.search).get("study")
  if (page === "case" || page === "halo") {
    if (hasStudy) return <Study/>
    return <div className="cs-case" id="top">
      <main>
        <div className="cs-wrap" style={{paddingBlock: 36}}>
          <a className="cs-link" href="./">← Import decisions</a>
          <h1>Where did 20 examples help?</h1>
          <p>We trained Qwen3 0.6B to route support conversations to five queues. On 60 development chats it matched 53 labels, up from 20. We then tested a harder setting using only the opening message.</p>
          <TopicResults/>
        </div>
        <FirstContact/>
      </main>
    </div>
  }
  if (hasStudy && page === "inbox") return <Inbox/>
  return <Import/>
}

createRoot(document.getElementById("root")!).render(
  <StrictMode><Suspense fallback={<p role="status">Opening Classifier Studio…</p>}><App/></Suspense></StrictMode>
)
