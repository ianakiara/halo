// Offline entry imports the case study alone. The Studio app mounts it via main.tsx.
import {createRoot} from "react-dom/client"
import Showcase from "./Showcase"
createRoot(document.getElementById("root")!).render(<Showcase/>)
