import React from "react";
import ReactDOM from "react-dom/client";
import { Study } from "./Study";
import App from "./App";
import { QualityStudio } from "./QualityStudio";
import { TypedStudio } from "./TypedStudio";
import "./index.css";
import "./task.css";
import "./workflow.css";

const StudioInbox = React.lazy(() => import("./StudioInbox"));
const Showcase = React.lazy(() => import("./showcase/Showcase"));
const TraceStart = React.lazy(() => import("./TraceStart"));
const study = new URLSearchParams(location.search).get("study");
function Page(){
  if(study==="traces")return <TraceStart/>
  if(study==="case"||study==="halo")return <Showcase/>
  if(study==="inbox")return <StudioInbox/>
  if(study==="quality")return <QualityStudio/>
  if(study==="typed")return <TypedStudio/>
  if(study==="aegis")return <Study/>
  return <App/>
}
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <React.Suspense fallback={<main role="status">Opening Studio…</main>}><Page/></React.Suspense>
  </React.StrictMode>,
);
